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
 * @file device_compress_only_validation.cu
 * @brief zero_any::DeviceArray(n, CompressOnly{...}): the chunks fold only to T{} and the
 *        values of the list, on every path that folds a chunk on the device.
 * @details For double and int, S = 256 and 1024: the list (duplicates dropped); the
 *          compression pass after a write kernel (compress_chunks), a whole-chunk write
 *          (fill_range: Writer::fold_whole), a mix of listed and unlisted chunks, T{}
 *          always; an empty list and set_compress_only({}) are plain zero_any; resize() keeps
 *          the list; assign(state) of a plain array's image materialises the unlisted
 *          constants; a DynArray re-chunk (rechunk_copy, the advisor's analysis) keeps it.
 *          Each step compares every element with a host mirror, and the chunks holding a
 *          buffer with the count the list gives. Built with -DCHUNK_DEVICE_CORE_CHECK=ON,
 *          CUDA or HIP.
 */

#include <cstdint> // std::int64_t
#include <algorithm>   // std::fill
#include <cstdio>  // std::printf, std::snprintf
#include <type_traits> // std::remove_cvref_t
#include <vector>  // std::vector

#include "chunk/device/dyn_array.h"      // device::DynArray
#include "chunk/device/range_ops.h"      // fill_range
#include "chunk/device/zero_any_array.h" // zero_any::DeviceArray, DeviceWriter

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

/// @brief w(i) = (chunk of i odd ? odd : even) on every element: one value per chunk.
template <unsigned int S, typename WriterT, typename T>
__global__ void write_by_chunk(WriterT w, std::int64_t n, T even, T odd)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n; i += stride)
    {
        w.assign(i, ((i / S) & 1) != 0 ? odd : even);
    }
}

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

/// @brief Every element of @p a written by a kernel, chunk c at @p even or @p odd, then
///        finish() and compress(); the mirror follows.
template <typename Arr, typename T>
void write_phase(Arr& a, std::vector<T>& mirror, T even, T odd)
{
    constexpr auto     S = Arr::chunk_size();
    const std::int64_t n = a.size();
    write_by_chunk<S><<<256, 256>>>(a.writer(), n, even, odd);
    a.finish();
    (void)a.compress();
    for (std::int64_t i = 0; i < n; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = ((i / S) & 1) != 0 ? odd : even;
    }
}

template <typename T, unsigned int S>
void run()
{
    using Arr              = sa::zero_any::DeviceArray<T, S>;
    const std::int64_t n   = 37 * static_cast<std::int64_t>(S) + 5; // a tail chunk
    const std::int64_t nc  = (n + S - 1) / S;
    const std::int64_t odd = nc / 2; // chunks 1, 3, ...
    std::printf("[zero_any, %s, S=%u] n=%lld\n", sizeof(T) == 8 ? "double" : "int", S, static_cast<long long>(n));
    char line[160];

    Arr            a(n, sa::CompressOnly<T>{T{1}, T{-1}, T{5}, T{1}});
    std::vector<T> mirror(static_cast<std::size_t>(n), T{});
    {
        const auto l = a.compress_only_values();
        bool       has[3] = {false, false, false};
        for (const T& v : l)
        {
            has[0] = has[0] || v == T{1};
            has[1] = has[1] || v == T{-1};
            has[2] = has[2] || v == T{5};
        }
        expect(l.size() == 3 && has[0] && has[1] && has[2],
               "compress_only_values(): {1, -1, 5}, the duplicate dropped");
    }
    expect(a.written_chunk_count() == 0, "a fresh array holds no buffer");

    // The pass (compress_chunks): a listed value folds, an unlisted one stays materialised.
    write_phase(a, mirror, T{5}, T{5});
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == 0, "pass: every chunk at 5 (listed) folds");
    write_phase(a, mirror, T{7}, T{7});
    std::snprintf(line, sizeof line, "pass: every chunk at 7 (unlisted) stays materialised (%llu of %lld)",
                  a.written_chunk_count(), static_cast<long long>(nc));
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == static_cast<unsigned long long>(nc), line);
    write_phase(a, mirror, T{-1}, T{9});
    std::snprintf(line, sizeof line, "pass: -1 (listed) and 9 (unlisted) by chunk: %llu buffers, %lld expected",
                  a.written_chunk_count(), static_cast<long long>(odd));
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == static_cast<unsigned long long>(odd), line);
    write_phase(a, mirror, T{}, T{});
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == 0, "pass: T{} always folds");

    // Whole-chunk writes (fill_range: Writer::fold_whole), then the pass.
    sd::fill_range(a, 0, n, T{7});
    std::fill(mirror.begin(), mirror.end(), T{7});
    (void)a.compress();
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == static_cast<unsigned long long>(nc),
           "fill_range(7): unlisted, every chunk materialised");
    sd::fill_range(a, 0, n, T{1});
    std::fill(mirror.begin(), mirror.end(), T{1});
    const unsigned long long after_fill = a.written_chunk_count();
    (void)a.compress();
    std::snprintf(line, sizeof line, "fill_range(1): listed, folds (%llu buffers before the pass)", after_fill);
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == 0, line);
    sd::fill_range(a, 0, n, T{5});
    std::fill(mirror.begin(), mirror.end(), T{5});
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == 0,
           "fill_range(5) over compressed chunks: listed, no buffer taken (fold_whole)");
    sd::fill_range(a, 0, n, T{1});
    std::fill(mirror.begin(), mirror.end(), T{1});

    // resize() keeps the list.
    a.resize(2 * n);
    mirror.resize(static_cast<std::size_t>(2 * n), T{});
    const std::int64_t nc2  = (2 * n + S - 1) / S;
    const std::int64_t odd2 = nc2 / 2;
    write_phase(a, mirror, T{5}, T{8});
    std::snprintf(line, sizeof line, "resize(2n): the list kept, 8 unlisted: %llu buffers, %lld expected",
                  a.written_chunk_count(), static_cast<long long>(odd2));
    expect(a.compress_only_values().size() == 3 && wrong(a, mirror) == 0 &&
               a.written_chunk_count() == static_cast<unsigned long long>(odd2),
           line);

    // set_compress_only({}): plain zero_any, the unlisted chunks fold at the next pass.
    a.set_compress_only(std::vector<T>{});
    (void)a.compress();
    expect(a.compress_only_values().empty() && wrong(a, mirror) == 0 && a.written_chunk_count() == 0,
           "set_compress_only({}): plain zero_any, 8 folds");
    a.set_compress_only(sa::CompressOnly<T>{T{3}});
    expect(a.compress_only_values().size() == 1 && wrong(a, mirror) == 0 && a.written_chunk_count() == 0,
           "set_compress_only({3}): the chunks already folded keep their value");

    // An empty CompressOnly: plain zero_any.
    {
        Arr            b(n, sa::CompressOnly<T>{});
        std::vector<T> mb(static_cast<std::size_t>(n), T{});
        write_phase(b, mb, T{7}, T{9});
        expect(b.compress_only_values().empty() && wrong(b, mb) == 0 && b.written_chunk_count() == 0,
               "CompressOnly{}: plain zero_any, 7 and 9 fold");

        // assign(state): a plain array's image, its chunks at 7 and 9, into a list {9}.
        Arr c(n, sa::CompressOnly<T>{T{9}});
        c.assign(b.image().state);
        std::snprintf(line, sizeof line, "assign(state) into {9}: the chunks at 7 materialised (%llu, %lld expected)",
                      c.written_chunk_count(), static_cast<long long>(nc - odd));
        expect(wrong(c, mb) == 0 && c.written_chunk_count() == static_cast<unsigned long long>(nc - odd), line);
    }

    // A DynArray: the list kept across a re-chunk (rechunk_copy folds the whole windows).
    {
        constexpr unsigned int S2 = S == 256 ? 1024 : 256;
        using Dyn                 = sd::DynArray<T, sd::Variant::zero_any, 256, 1024>;
        Dyn            d(n, sa::CompressOnly<T>{T{-1}}, S);
        std::vector<T> md(static_cast<std::size_t>(n));
        d.visit(
            [&](auto& x)
            {
                constexpr auto SX = std::remove_cvref_t<decltype(x)>::chunk_size();
                write_by_chunk<SX><<<256, 256>>>(x.writer(), n, T{-1}, T{6});
                x.finish();
            });
        for (std::int64_t i = 0; i < n; ++i)
        {
            md[static_cast<std::size_t>(i)] = ((i / S) & 1) != 0 ? T{6} : T{-1};
        }
        (void)d.compress();
        const unsigned long long before = d.written_chunk_count();
        const auto               rep    = d.analyze();
        d.rechunk_to(S2);
        (void)d.compress();
        // At S2, a chunk folds only if all of it is -1: at 1024 from 256, none (every 1024
        // window holds a 6); at 256 from 1024, the 256-windows of the even 1024-chunks.
        std::int64_t expect_mat = 0;
        for (std::int64_t c = 0; c < (n + S2 - 1) / S2; ++c)
        {
            bool uni = true;
            for (std::int64_t i = c * S2; i < (c + 1) * S2 && i < n; ++i)
            {
                uni = uni && md[static_cast<std::size_t>(i)] == T{-1};
            }
            expect_mat += uni ? 0 : 1;
        }
        std::snprintf(line, sizeof line,
                      "DynArray re-chunk %u -> %u: list kept, %llu buffers (%lld expected, %llu before)", S, S2,
                      d.written_chunk_count(), static_cast<long long>(expect_mat), before);
        expect(d.chunk_size() == S2 && d.compress_only_values().size() == 1 && wrong(d, md) == 0 &&
                   d.written_chunk_count() == static_cast<unsigned long long>(expect_mat) && !rep.table.empty(),
               line);
    }
}

} // namespace

int main()
{
    run<double, 256>();
    run<double, 1024>();
    run<int, 256>();
    run<int, 1024>();
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
