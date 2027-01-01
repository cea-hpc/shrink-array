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
 * @file device_api_validation.cu
 * @brief The per-variant names of the GPU arrays (chunk/device/zero_array.h,
 *        zero_any_array.h, zero_or_value_array.h) and the host arrays' API they share:
 *        DeviceArray(n) with its default arena, size(), chunk_size(), stats(),
 *        written_chunk_count(), compress(), and DeviceArray(state) from an image() of
 *        another; DeviceView in a read kernel, DeviceWriter in a write kernel.
 * @details For zero, zero_any and zero_or_value, double and int, S = 256 and 1024 (the
 *          default): a fresh array holds no buffer; a ramp over the first half materialises
 *          its chunks; the constant written over it folds them back at compress(); a value 3
 *          over the whole array (the chunk-aligned loop, then a DeviceWriter kernel) folds
 *          back in zero_any, in zero_or_value once 3 is its second value, never in zero; the
 *          image of the array
 *          built again reads the same and holds the same buffers. Each step compares every
 *          element with a host mirror, and the chunks holding a buffer with the count the
 *          variant's rule gives. A small arena whose append-buffer overflows: finish() throws
 *          the count of writes lost and leaves the array usable; Writer::write spans finish()
 *          could not write without f wait for finish(f), and writer() and resize() refuse
 *          meanwhile. Built with -DCHUNK_DEVICE_CORE_CHECK=ON, CUDA or HIP.
 */

#include <algorithm> // std::fill
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <cstdlib>   // std::strtoull
#include <cstring>   // std::strstr
#include <exception> // std::exception
#include <stdexcept> // std::logic_error
#include <vector>    // std::vector

#include "chunk/device/backend.h"             // allocate, copy, release, synchronize
#include "chunk/device/zero_any_array.h"      // zero_any::DeviceArray, DeviceView, DeviceWriter
#include "chunk/device/zero_array.h"          // zero::DeviceArray, DeviceView, DeviceWriter
#include "chunk/device/zero_or_value_array.h" // zero_or_value::DeviceArray, DeviceView, DeviceWriter

namespace sa = shrink_array;
namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief f(i) = 1 + i % 7, never 0 nor 3.
template <typename T>
struct Ramp
{
    __host__ __device__ T operator()(std::int64_t i) const noexcept
    {
        return static_cast<T>(1 + i % 7);
    }
};

/// @brief f(i) = c.
template <typename T>
struct Const
{
    T c;

    __host__ __device__ T operator()(std::int64_t) const noexcept
    {
        return c;
    }
};

/// @brief A read kernel through the per-variant view: out[i] = v(i).
template <typename ViewT, typename T>
__global__ void read_all(ViewT v, T* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        out[i] = v(i);
    }
}

/// @brief A write kernel through the per-variant writer: w(i) = c on every odd element of [lo, hi).
template <typename WriterT, typename T>
__global__ void write_odd(WriterT w, std::int64_t lo, std::int64_t hi, T c)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = lo + 1 + 2 * (blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x); i < hi;
         i += 2 * stride)
    {
        w.assign(i, c);
    }
}

/// @brief A write kernel through the per-variant writer: w(i) = c on every element.
template <typename WriterT, typename T>
__global__ void write_all(WriterT w, std::int64_t n, T c)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n; i += stride)
    {
        w.assign(i, c);
    }
}

/// @brief Writer::write over [0, n): one block per chunk, grid-stride (kernels::for_each_chunk).
template <int B, unsigned int S, typename WriterT, typename F>
__global__ void write_chunks(WriterT w, std::int64_t n, F f)
{
    const std::int64_t chunks = (n + S - 1) / S;
    for (std::int64_t c = blockIdx.x; c < chunks; c += gridDim.x)
    {
        const std::int64_t hi = (c + 1) * S < n ? (c + 1) * S : n;
        w.template write<B>(c, c * S, hi, f);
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

/// @brief One variant's names: Arr = <variant>::DeviceArray<T, S>, ViewT and WriterT its
///        DeviceView and DeviceWriter.
template <typename Arr, typename ViewT, typename WriterT>
void run(const char* name)
{
    using T              = typename Arr::value_type;
    constexpr auto     S = Arr::chunk_size();
    constexpr auto     V = Arr::variant;
    const std::int64_t n = 37 * static_cast<std::int64_t>(S) + 5; // a tail chunk
    const std::int64_t h = n / 2;                                 // not a multiple of S
    std::printf("[%s, %s, S=%u] n=%lld\n", name, sizeof(T) == 8 ? "double" : "int", S, static_cast<long long>(n));
    char line[160];

    Arr               a(n);
    std::vector<T>    mirror(static_cast<std::size_t>(n), T{});
    const std::int64_t chunks = (n + S - 1) / S;
    expect(a.size() == n && a.n_chunks() == chunks && Arr::chunk_size() == S, "DeviceArray(n): size, n_chunks, chunk_size");
    expect(a.written_chunk_count() == 0 && a.stats() == 0.0 && Arr::default_arena(n) >= 1,
           "a fresh array holds no buffer (written_chunk_count, stats)");

    // A fresh DeviceArray(n), every element written by assign(): the default arena holds every
    // chunk, so no write goes to the append-buffer and none is lost (a buffer per 64 chunks
    // lost 254029 of 262221 writes of a zero array on the GH200).
    {
        Arr            c(n);
        std::vector<T> all(static_cast<std::size_t>(n), T{3});
        write_all<WriterT, T><<<256, 256>>>(c.writer(), n, T{3});
        bool threw = false;
        try
        {
            c.finish();
        }
        catch (const std::exception&)
        {
            threw = true;
        }
        std::snprintf(line, sizeof line, "DeviceArray(n), assign() of every element: %s, %llu appended",
                      threw ? "writes lost" : "nothing lost", c.appended());
        expect(!threw && wrong(c, all) == 0 && c.appended() == 0, line);
    }

    // A buffer's arena and an append-buffer of 64 entries: assign() of every element overflows
    // it. finish() throws the count of writes lost and finishes the phase all the same: those
    // elements, and those only, read the old value, the next finish() reports nothing, and the
    // writes done again (the arena grown by each finish()) all land. The count used to stay
    // past the capacity, and every later finish() threw again.
    {
        Arr                c(n, 1, T{}, 64);
        std::vector<T>     all(static_cast<std::size_t>(n), T{3});
        unsigned long long lost  = 0;
        bool               threw = false;
        write_all<WriterT, T><<<256, 256>>>(c.writer(), n, T{3});
        try
        {
            c.finish();
        }
        catch (const std::exception& e)
        {
            threw               = true;
            const char* const p = std::strstr(e.what(), "finish: ");
            lost                = p != nullptr ? std::strtoull(p + 8, nullptr, 10) : 0;
        }
        std::snprintf(line, sizeof line, "append-buffer overflow: finish() throws, %llu writes lost", lost);
        expect(threw && lost > 0, line);
        expect(wrong(c, all) == static_cast<long>(lost), "the writes lost, and those only, read the old value");
        bool again = false;
        try
        {
            c.finish();
        }
        catch (const std::exception&)
        {
            again = true;
        }
        expect(!again, "the next finish() reports nothing");
        bool lossy  = true;
        int  rounds = 0;
        for (; lossy && rounds < 64; ++rounds)
        {
            write_all<WriterT, T><<<256, 256>>>(c.writer(), n, T{3});
            try
            {
                c.finish();
                lossy = false;
            }
            catch (const std::exception&)
            {
                // Lost again: the arena grew, the next round writes more of them.
            }
        }
        std::snprintf(line, sizeof line, "written again until nothing is lost (%d rounds): every element right", rounds);
        expect(!lossy && wrong(c, all) == 0, line);
    }

    // Writer::write spans the arena could not serve, then finish() without f: the phase is
    // finished all the same (the array reads every chunk it wrote, the others still at T{}),
    // the spans wait for finish(f), and nothing may start a phase or change the array's
    // layout before it: a new phase's finish(f2) would write them with f2.
    {
        constexpr int      B = Arr::default_block;
        Arr                c(n, 1, T{}, 0);
        std::vector<T>     ramp(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i)
        {
            ramp[static_cast<std::size_t>(i)] = Ramp<T>{}(i);
        }
        write_chunks<B, S><<<64, B>>>(c.writer(), n, Ramp<T>{});
        bool spans_msg = false;
        try
        {
            c.finish();
        }
        catch (const std::exception& e)
        {
            spans_msg = std::strstr(e.what(), "spans to write again") != nullptr;
        }
        const unsigned long long pending = c.spans_pending();
        std::snprintf(line, sizeof line, "finish() without f: throws, %llu spans pending", pending);
        expect(spans_msg && pending > 0, line);
        const std::vector<T> got     = c.to_host();
        long                 neither = 0;
        long                 written = 0;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            written += got[i] == ramp[i] ? 1 : 0;
            neither += got[i] == ramp[i] || got[i] == T{} ? 0 : 1;
        }
        expect(neither == 0 && written > 0, "  the array reads its written chunks, T{} elsewhere");
        bool refused_writer = false;
        bool refused_resize = false;
        try
        {
            (void)c.writer();
        }
        catch (const std::logic_error&)
        {
            refused_writer = true;
        }
        try
        {
            c.resize(n + 1);
        }
        catch (const std::logic_error&)
        {
            refused_resize = true;
        }
        expect(refused_writer && refused_resize && c.size() == n, "  writer() and resize() refused meanwhile");
        bool threw = false;
        try
        {
            c.template finish<B>(Ramp<T>{});
        }
        catch (const std::exception&)
        {
            threw = true;
        }
        expect(!threw && c.spans_pending() == 0 && wrong(c, ramp) == 0, "  finish(f) writes them: every element right");
        bool writer_ok = true;
        try
        {
            (void)c.writer();
        }
        catch (const std::exception&)
        {
            writer_ok = false;
        }
        expect(writer_ok, "  writer() again after finish(f)");
    }

    // compress() right after a write kernel, no finish(): the fresh buffers it published are
    // settled first (from the fresh list), so a chunk written on its odd elements only reads
    // the constant on the even ones and does not fold.
    {
        Arr            c(n);
        std::vector<T> odd(static_cast<std::size_t>(n), T{});
        for (std::int64_t i = 1; i < n; i += 2)
        {
            odd[static_cast<std::size_t>(i)] = T{3};
        }
        write_odd<WriterT, T><<<256, 256>>>(c.writer(), 0, n, T{3});
        const auto folded = c.compress();
        std::snprintf(line, sizeof line, "compress() with no finish() after the kernel: %llu folded, %llu hold a buffer",
                      folded, c.written_chunk_count());
        expect(wrong(c, odd) == 0 && folded == 0 && c.written_chunk_count() == static_cast<unsigned long long>(chunks),
               line);
    }

    // compress_all() over two arrays: x uniform at 3 (folds in zero_any only: zero folds to
    // T{} alone, zero_or_value has no second value here), y at 3 on its odd elements (folds in
    // none); the count is the two arrays' and both read as before.
    {
        Arr            x(n);
        Arr            y(n);
        std::vector<T> all3(static_cast<std::size_t>(n), T{3});
        std::vector<T> odd3(static_cast<std::size_t>(n), T{});
        for (std::int64_t i = 1; i < n; i += 2)
        {
            odd3[static_cast<std::size_t>(i)] = T{3};
        }
        write_all<WriterT, T><<<256, 256>>>(x.writer(), n, T{3});
        x.finish();
        write_odd<WriterT, T><<<256, 256>>>(y.writer(), 0, n, T{3});
        y.finish();
        const auto folded = sd::compress_all(x, y);
        const auto want   = V == sd::Variant::zero_any ? static_cast<unsigned long long>(chunks) : 0ULL;
        std::snprintf(line, sizeof line, "compress_all(x, y): %llu folded (expected %llu), x %llu and y %llu hold a buffer",
                      folded, want, x.written_chunk_count(), y.written_chunk_count());
        expect(folded == want && wrong(x, all3) == 0 && wrong(y, odd3) == 0 &&
                   y.written_chunk_count() == static_cast<unsigned long long>(chunks),
               line);
    }

    // A ramp over the first half: its chunks materialise.
    a.parallel_for_chunks(0, h, Ramp<T>{});
    for (std::int64_t i = 0; i < h; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = Ramp<T>{}(i);
    }
    const auto ramp_chunks = static_cast<unsigned long long>((h + S - 1) / S);
    std::snprintf(line, sizeof line, "ramp over the first half: %llu/%llu chunks hold a buffer, %.1f%%",
                  a.written_chunk_count(), ramp_chunks, a.stats());
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == ramp_chunks &&
               a.stats() > 100.0 * static_cast<double>(ramp_chunks - 1) / static_cast<double>(chunks),
           line);

    // The constant over it, by the chunk-aligned loop: compress() folds every chunk back,
    // the one the half ends in too (its elements past the half were never written).
    a.parallel_for_chunks(0, h, Const<T>{T{}});
    std::fill(mirror.begin(), mirror.begin() + h, T{});
    const auto folded = a.compress();
    std::snprintf(line, sizeof line, "the constant back over it, compress(): %llu folded, %llu hold a buffer",
                  folded, a.written_chunk_count());
    expect(wrong(a, mirror) == 0 && folded == ramp_chunks && a.written_chunk_count() == 0, line);

    // 3 over the whole array, by the chunk-aligned loop and then by a write kernel through
    // the writer (the odd elements again): zero_any folds to it; zero_or_value once it is the
    // second value; zero never.
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(T{3});
    }
    a.parallel_for_chunks(0, n, Const<T>{T{3}});
    write_odd<WriterT, T><<<256, 256>>>(a.writer(), 0, n, T{3});
    a.finish();
    std::fill(mirror.begin(), mirror.end(), T{3});
    (void)a.compress();
    const auto expected = V == sd::Variant::zero ? static_cast<unsigned long long>(chunks) : 0ULL;
    std::snprintf(line, sizeof line, "3 everywhere (loop, then DeviceWriter), compress(): %llu/%lld hold a buffer",
                  a.written_chunk_count(), static_cast<long long>(chunks));
    expect(wrong(a, mirror) == 0 && a.written_chunk_count() == expected, line);

    // A ramp again on a third, then the image built again: the same elements, the same buffers.
    a.parallel_for_chunks(n / 3, 2 * n / 3, Ramp<T>{});
    for (std::int64_t i = n / 3; i < 2 * n / 3; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = Ramp<T>{}(i);
    }
    const auto image = a.image();
    Arr        b(image.state);
    std::snprintf(line, sizeof line, "DeviceArray(image().state): %llu chunks hold a buffer, as the source (%llu)",
                  b.written_chunk_count(), a.written_chunk_count());
    expect(wrong(b, mirror) == 0 && b.written_chunk_count() == a.written_chunk_count(), line);

    // A read kernel through the view.
    T* d_out = sd::allocate<T>(static_cast<std::size_t>(n));
    read_all<ViewT, T><<<256, 256>>>(b.view(), d_out);
    sd::synchronize();
    std::vector<T> out(static_cast<std::size_t>(n));
    sd::copy(out.data(), d_out, out.size());
    sd::release(d_out);
    long bad = 0;
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        bad += out[i] == mirror[i] ? 0 : 1;
    }
    expect(bad == 0, "a read kernel through DeviceView");
}

template <typename T, unsigned int S>
void run_all()
{
    run<sa::zero::DeviceArray<T, S>, sa::zero::DeviceView<T, S>, sa::zero::DeviceWriter<T, S>>("zero");
    run<sa::zero_any::DeviceArray<T, S>, sa::zero_any::DeviceView<T, S>, sa::zero_any::DeviceWriter<T, S>>("zero_any");
    run<sa::zero_or_value::DeviceArray<T, S>, sa::zero_or_value::DeviceView<T, S>,
        sa::zero_or_value::DeviceWriter<T, S>>("zero_or_value");
}

} // namespace

int main()
{
    std::printf("device_api_validation: zero / zero_any / zero_or_value::DeviceArray\n");
    try
    {
        static_assert(sa::zero_any::DeviceArray<double>::chunk_size() == 1024, "S defaults to 1024");
        run_all<double, 256>();
        run_all<double, 1024>();
        run_all<int, 256>();
        run_all<int, 1024>();
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
