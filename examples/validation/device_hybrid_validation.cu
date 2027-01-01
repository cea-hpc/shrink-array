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
 * @file device_hybrid_validation.cu
 * @brief The hybrid mode (docs/gpu_design.md 11, stage 6): one array in shared memory, read and
 *        written by the GPU and by host threads in turn, no copy -- against a host mirror.
 * @details For zero, zero_or_value, zero_any (int and double) and pattern (int), S = 256 and
 *          1024, Array(n, Memory::shared):
 *          - a GPU phase (parallel_for_chunks over a part, compress()), read on the host
 *            through host_view();
 *          - a host phase of four threads through host_writer(), entering each chunk together
 *            (a std::barrier): four first writes into each compressed chunk at once (one
 *            publication wins, the others give their buffer back and store into it), values
 *            equal to what a chunk reads (no buffer) and not; read back on the GPU by a kernel
 *            and by to_host();
 *          - a GPU assign() phase after it, read on the host; compress(); the arena's buffers
 *            in use equal the chunks holding one;
 *          - a host phase on an arena of one buffer: it grows; over 60000 chunks, within
 *            max_arenas and a buffer per chunk;
 *          - pattern: a host write into a motif chunk pre-fills it from its motif;
 *          - host_view() / host_writer() on an array in device memory: logic_error;
 *          - a DynArray in shared memory keeps it across rechunk_to().
 *          Built with -DCHUNK_DEVICE_CORE_CHECK=ON, CUDA or HIP.
 */

#include <barrier>   // std::barrier
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <stdexcept> // std::logic_error
#include <thread>    // std::thread
#include <vector>    // std::vector

#include "chunk/device/backend.h"   // allocate, copy, release, synchronize, Memory
#include "chunk/device/dyn_array.h" // DynArray, device::Array, the per-variant names

namespace sa = shrink_array;
namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-80s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief f(i) = 1 + i % 7.
template <typename T>
struct Ramp
{
    __host__ __device__ T operator()(std::int64_t i) const noexcept
    {
        return static_cast<T>(1 + i % 7);
    }
};

/// @brief out[i] = v(i).
template <typename ViewT, typename T>
__global__ void read_all(ViewT v, T* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        out[i] = v(i);
    }
}

/// @brief w.assign(i, 9) for every i % 5 == 1 of [lo, hi).
template <typename WriterT, typename T>
__global__ void assign_fifth(WriterT w, std::int64_t lo, std::int64_t hi)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = lo + blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < hi; i += stride)
    {
        if (i % 5 == 1)
        {
            w.assign(i, T{9});
        }
    }
}

/// @brief Elements read on the host through @p v that differ from @p m.
template <typename ViewT, typename T>
long wrong_host(const ViewT& v, const std::vector<T>& m)
{
    long bad = v.size() == static_cast<std::int64_t>(m.size()) ? 0 : 1;
    for (std::int64_t i = 0; i < v.size() && i < static_cast<std::int64_t>(m.size()); ++i)
    {
        bad += v(i) == m[static_cast<std::size_t>(i)] ? 0 : 1;
    }
    return bad;
}

/// @brief Elements read by a kernel that differ from @p m.
template <typename A, typename T>
long wrong_device(const A& a, const std::vector<T>& m)
{
    T* const d = sd::allocate<T>(m.size());
    read_all<<<256, 256>>>(a.view(), d);
    sd::synchronize();
    std::vector<T> got(m.size());
    sd::copy(got.data(), d, got.size());
    sd::release(d);
    long bad = 0;
    for (std::size_t i = 0; i < m.size(); ++i)
    {
        bad += got[i] == m[i] ? 0 : 1;
    }
    return bad;
}

template <typename T, unsigned int S, sd::Variant V>
void run(const char* name)
{
    using A              = sd::Array<T, S, V>;
    constexpr auto     s = static_cast<std::int64_t>(S);
    const std::int64_t n = 40 * s + 11;
    std::printf("[%s, %s, S=%u] n=%lld\n", name, sizeof(T) == 8 ? "double" : "int", S, static_cast<long long>(n));
    char line[200];

    A              a(n, sd::Memory::shared);
    std::vector<T> m(static_cast<std::size_t>(n), T{});
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(T{4});
    }

    // A GPU phase, read on the host.
    a.parallel_for_chunks(3 * s + 5, 20 * s, Ramp<T>{});
    for (std::int64_t i = 3 * s + 5; i < 20 * s; ++i)
    {
        m[static_cast<std::size_t>(i)] = Ramp<T>{}(i);
    }
    (void)a.compress();
    expect(a.memory() == sd::Memory::shared && wrong_host(a.host_view(), m) == 0,
           "a GPU phase, compress(), read on the host through host_view()");

    // A host phase of four threads: interleaved elements, the same compressed chunks at once.
    {
        const auto w     = a.host_writer();
        const auto value = [](std::int64_t i) { return i % 3 == 0 ? T{} : static_cast<T>(10 + i % 4); };
        std::vector<std::thread> team;
        std::barrier             step(4); // the threads enter each chunk together: four first writes at once
        for (int t = 0; t < 4; ++t)
        {
            team.emplace_back(
                [&w, &value, &step, t, s]
                {
                    for (std::int64_t c = 18; c < 30; ++c) // materialised and compressed chunks
                    {
                        step.arrive_and_wait();
                        for (std::int64_t i = c * s + t; i < (c + 1) * s; i += 4)
                        {
                            w.assign(i, value(i));
                        }
                    }
                });
        }
        for (std::thread& th : team)
        {
            th.join();
        }
        a.end_host_write();
        for (std::int64_t i = 18 * s; i < 30 * s; ++i)
        {
            m[static_cast<std::size_t>(i)] = value(i);
        }
        const long dev = wrong_device(a, m);
        std::snprintf(line, sizeof line, "4 host threads over 12 chunks: %ld wrong on the GPU, to_host() %s", dev,
                      a.to_host() == m ? "equal" : "differs");
        expect(dev == 0 && a.to_host() == m, line);
        // A write of what the chunk reads: no buffer.
        const unsigned long long before = a.materialised();
        a.host_writer().assign(35 * s + 2, T{});
        a.end_host_write();
        expect(a.materialised() == before && wrong_host(a.host_view(), m) == 0,
               "a host write of what a compressed chunk reads: no buffer taken");
    }

    // A GPU assign() phase after it, read on the host; compress(); the arena's count.
    {
        assign_fifth<decltype(a.writer()), T><<<256, 256>>>(a.writer(), 25 * s, 38 * s);
        a.finish();
        for (std::int64_t i = 25 * s; i < 38 * s; ++i)
        {
            if (i % 5 == 1)
            {
                m[static_cast<std::size_t>(i)] = T{9};
            }
        }
        (void)a.compress();
        const unsigned long long mats = a.materialised();
        const unsigned long long used = a.arena().in_use();
        std::snprintf(line, sizeof line,
                      "a GPU assign() phase, compress(), host read: %llu chunks hold a buffer, %llu in use",
                      mats, used);
        expect(wrong_host(a.host_view(), m) == 0 && mats == used, line);
    }

    // A host phase on an arena of one buffer: it grows.
    {
        A              b(n, 1, T{}, 0, sd::Memory::shared);
        std::vector<T> bm(static_cast<std::size_t>(n), T{});
        const auto     w = b.host_writer();
        for (std::int64_t i = 7; i < n; i += s / 2)
        {
            w.assign(i, T{3});
            bm[static_cast<std::size_t>(i)] = T{3};
        }
        b.end_host_write();
        std::snprintf(line, sizeof line, "host writes into %lld chunks from an arena of 1 buffer: %llu buffers now",
                      static_cast<long long>(b.n_chunks()), b.arena().buffers());
        expect(wrong_device(b, bm) == 0 && b.arena().buffers() >= static_cast<unsigned long long>(b.n_chunks()), line);
    }

    // pattern: a host write into a motif chunk is pre-filled from the motif.
    if constexpr (V == sd::Variant::pattern)
    {
        A                  p(n, sd::Memory::shared);
        std::vector<T>     pm(static_cast<std::size_t>(n));
        const std::int64_t whole = n / s * s;
        for (std::int64_t i = 0; i < n; ++i)
        {
            pm[static_cast<std::size_t>(i)] = static_cast<T>((i % s) * 3 + (i / s) * 1000);
        }
        T* const d = sd::allocate<T>(pm.size());
        sd::copy(d, pm.data(), pm.size());
        sd::copy_range(p, 0, n, d);
        sd::release(d);
        (void)p.compress();
        const unsigned long long before = p.materialised();
        p.host_writer().assign(5 * s + 17, T{-1});
        p.end_host_write();
        pm[static_cast<std::size_t>(5 * s + 17)] = T{-1};
        std::snprintf(line, sizeof line, "pattern: %d motif(s), %llu -> %llu chunks with a buffer, reads back",
                      p.motif_count(), before, p.materialised());
        expect(p.motif_count() >= 1 && before <= 1 + static_cast<unsigned long long>(n - whole > 0) &&
                   p.materialised() == before + 1 && wrong_host(p.host_view(), pm) == 0 && wrong_device(p, pm) == 0,
               line);
    }

    // An array in device memory refuses the host accesses.
    {
        A   dev(n);
        int thrown = 0;
        try
        {
            (void)dev.host_view();
        }
        catch (const std::logic_error&)
        {
            ++thrown;
        }
        try
        {
            (void)dev.host_writer();
        }
        catch (const std::logic_error&)
        {
            ++thrown;
        }
        expect(thrown == 2, "host_view(), host_writer() on device memory: logic_error");
    }
}

/// @brief DynArray in shared memory: rechunk_to() keeps it, the host reads through visit().
template <typename T, sd::Variant V>
void run_dyn(const char* name)
{
    using D              = sd::DynArray<T, V, 256, 1024>;
    const std::int64_t n = 30 * 1024 + 3;
    std::printf("[DynArray, %s, %s]\n", name, sizeof(T) == 8 ? "double" : "int");
    D              a(n, 256, sd::Memory::shared);
    std::vector<T> m(static_cast<std::size_t>(n), T{});
    a.visit([](auto& x) { x.parallel_for_chunks(100, 9000, Ramp<T>{}); });
    for (std::int64_t i = 100; i < 9000; ++i)
    {
        m[static_cast<std::size_t>(i)] = Ramp<T>{}(i);
    }
    a.rechunk_to(1024);
    const long bad = a.visit([&m](auto& x) { return wrong_host(x.host_view(), m); });
    a.visit(
        [&m](auto& x)
        {
            x.host_writer().assign(20000, T{6});
            x.end_host_write();
            m[20000] = T{6};
        });
    expect(a.memory() == sd::Memory::shared && a.chunk_size() == 1024 && bad == 0 && a.to_host() == m,
           "rechunk_to(1024) keeps the shared memory; host reads and writes through visit()");
}

/// @brief Every chunk of a long array written by four host threads, from an arena of @p buffers.
void run_long_host_phase(unsigned long long buffers)
{
    constexpr unsigned int S      = 32;
    constexpr std::int64_t chunks = 60000;
    constexpr int          n_thr  = 4;
    std::printf("[a host phase over %lld chunks, arena of %llu]\n", static_cast<long long>(chunks), buffers);
    sd::Array<float, S>      a(chunks * S, buffers, 0.0F, 0, sd::Memory::shared);
    const auto               w = a.host_writer();
    std::vector<int>         threw(n_thr, 0);
    std::vector<std::thread> threads;
    for (int t = 0; t < n_thr; ++t)
    {
        threads.emplace_back(
            [&, t]
            {
                try
                {
                    for (std::int64_t c = t; c < chunks; c += n_thr)
                    {
                        w.assign(c * S, static_cast<float>(1 + c));
                    }
                }
                catch (const std::exception& e)
                {
                    std::printf("  thread %d: %s\n", t, e.what());
                    threw[static_cast<std::size_t>(t)] = 1;
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    a.end_host_write();
    long threads_threw = 0;
    for (const int t : threw)
    {
        threads_threw += t;
    }
    std::vector<float> m(static_cast<std::size_t>(chunks) * S, 0.0F);
    for (std::int64_t c = 0; c < chunks; ++c)
    {
        m[static_cast<std::size_t>(c * S)] = static_cast<float>(1 + c);
    }
    std::printf("  %d arenas, %llu buffers\n", a.arena().arenas(), a.arena().buffers());
    expect(threads_threw == 0, "no thread runs out of arenas");
    expect(wrong_host(a.host_view(), m) == 0 && wrong_device(a, m) == 0, "every element, read on the host and the GPU");
    expect(a.arena().buffers() <= static_cast<unsigned long long>(chunks) + chunks / 8, "about a buffer per chunk at most");
}

template <unsigned int S>
void run_sizes()
{
    run<int, S, sd::Variant::zero>("zero");
    run<double, S, sd::Variant::zero>("zero");
    run<int, S, sd::Variant::zero_or_value>("zero_or_value");
    run<double, S, sd::Variant::zero_or_value>("zero_or_value");
    run<int, S, sd::Variant::zero_any>("zero_any");
    run<double, S, sd::Variant::zero_any>("zero_any");
    run<int, S, sd::Variant::pattern>("pattern");
}

} // namespace

int main()
{
    try
    {
        run_sizes<256>();
        run_sizes<1024>();
        run_dyn<double, sd::Variant::zero_any>("zero_any");
        run_dyn<int, sd::Variant::pattern>("pattern");
        run_long_host_phase(1);
        run_long_host_phase(16);
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
