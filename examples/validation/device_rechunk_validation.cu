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
 * @file device_rechunk_validation.cu
 * @brief The dynamic chunk size of the GPU arrays (docs/gpu_design.md 9.3, stage 5):
 *        ChunkSizeAdvisor::analyze() and device::DynArray (chunk/device/rechunk.h,
 *        dyn_array.h) against a host model of the same data.
 * @details For zero, zero_or_value, zero_any (int and double) and pattern (int), DynArray over
 *          256, 512, 1024 and 2048, starting at 256 and at 1024, on data whose regions are
 *          uniform at every size (zeros, a run of 5), per 64 elements, per 512, or not at all:
 *          - analyze(): every row's materialised windows equal the host model's (the windows
 *            that do not read one value the variant folds to); pattern, where compress() may
 *            find motifs, at most the model at the current size and at least elsewhere;
 *          - rechunk_to() each size: the elements kept, materialised() the model's at that
 *            size (pattern: at most);
 *          - adapt(0, 0) picks the size of least model memory; a deadband it does not clear
 *            leaves the size alone;
 *          - set_chunk_size(): refused with elements, done on an empty array; a size not
 *            instantiated: invalid_argument;
 *          - DynArray(image().state) and assign(state) take the state's chunk size;
 *          - zero_or_value keeps its second value across re-chunks;
 *          - the range operations through the DynArray overloads, and a kernel through visit().
 *          Built with -DCHUNK_DEVICE_CORE_CHECK=ON, CUDA or HIP.
 */

#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <stdexcept> // std::invalid_argument
#include <vector>    // std::vector

#include "chunk/device/backend.h"   // allocate, copy, release, synchronize
#include "chunk/device/dyn_array.h" // DynArray, the per-variant DeviceDynArray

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

/// @brief The data: zeros, a run of 5, values uniform per 64 then per 512, a ramp, zeros.
template <typename T>
T datum(std::int64_t i)
{
    if (i < 8192)
    {
        return T{};
    }
    if (i < 12288)
    {
        return T{5};
    }
    if (i < 16384)
    {
        return static_cast<T>(1 + (i / 64) % 3);
    }
    if (i < 20480)
    {
        return static_cast<T>(7 + (i / 512) % 2);
    }
    if (i < 24576)
    {
        return static_cast<T>(i % 7);
    }
    return T{};
}

/// @brief The host model: windows of @p s over @p m that do not read one value @p V folds to.
template <sd::Variant V, typename T>
long long model(const std::vector<T>& m, unsigned int s, T second)
{
    long long mat = 0;
    for (std::size_t lo = 0; lo < m.size(); lo += s)
    {
        const std::size_t hi   = lo + s < m.size() ? lo + s : m.size();
        bool              flat = sd::folds_to<V>(m[lo], second);
        for (std::size_t i = lo + 1; flat && i < hi; ++i)
        {
            flat = m[i] == m[lo];
        }
        mat += flat ? 0 : 1;
    }
    return mat;
}

/// @brief out[i] = 2 v(i), a caller's kernel through visit().
template <typename ViewT, typename T>
__global__ void twice(ViewT v, T* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        out[i] = T{2} * v(i);
    }
}

template <typename A>
void run(const char* name, unsigned int start)
{
    using T              = typename A::value_type;
    constexpr auto     V = A::variant;
    const std::int64_t n = 40000 + 37;
    std::printf("[%s, %s, from S=%u] n=%lld\n", name, sizeof(T) == 8 ? "double" : "int", start,
                static_cast<long long>(n));
    char line[200];

    std::vector<T> m(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = datum<T>(i);
    }
    T* const d = sd::allocate<T>(m.size());
    sd::copy(d, m.data(), m.size());

    A a(n, start);
    T second{};
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(T{5});
        second = T{5};
    }
    sd::copy_range(a, 0, n, d);
    (void)a.compress();
    expect(a.chunk_size() == start && a.to_host() == m, "DynArray(n, S), copy_range, compress(): reads back");

    // analyze() against the model.
    {
        const sd::ChunkSizeReport rep = a.analyze();
        long                      bad = rep.table.size() == 5 ? 0 : 1;
        for (std::size_t i = 0; i < rep.table.size(); ++i)
        {
            const auto&     row  = rep.table[i];
            const long long want = model<V>(m, row.size, second);
            const bool      cur  = static_cast<int>(i) == rep.cur;
            if constexpr (V == sd::Variant::pattern)
            {
                bad += (cur ? row.mat <= want : row.mat >= want) ? 0 : 1;
            }
            else
            {
                bad += row.mat == want ? 0 : 1;
            }
            bad += row.n_chunks == (n + row.size - 1) / row.size ? 0 : 1;
        }
        bad += rep.table[static_cast<std::size_t>(rep.cur)].size == start ? 0 : 1;
        std::snprintf(line, sizeof line, "analyze(): %zu rows (S/4 .. 4S) against the host model, %ld wrong",
                      rep.table.size(), bad);
        expect(bad == 0, line);
    }

    // rechunk_to() every size.
    for (const unsigned int s : A::sizes)
    {
        a.rechunk_to(s);
        const long long want = model<V>(m, s, second);
        const auto      mats = static_cast<long long>(a.materialised());
        const bool      ok   = V == sd::Variant::pattern ? mats <= want : mats == want;
        std::snprintf(line, sizeof line, "rechunk_to(%u): reads back, %lld chunks hold a buffer (model %lld)", s, mats,
                      want);
        expect(a.chunk_size() == s && a.size() == n && a.to_host() == m && ok, line);
    }
    if constexpr (V == sd::Variant::zero_or_value)
    {
        expect(a.second_value() == T{5}, "zero_or_value: the second value kept across re-chunks");
    }

    // adapt(): the least model memory among the sizes, or nothing under a deadband.
    {
        a.rechunk_to(1024);
        const sd::ChunkSizeReport rep  = a.analyze();
        int                       best = rep.cur;
        for (std::size_t i = 0; i < rep.table.size(); ++i)
        {
            if (A::supports(rep.table[i].size) && rep.table[i].bytes < rep.table[static_cast<std::size_t>(best)].bytes)
            {
                best = static_cast<int>(i);
            }
        }
        const unsigned int want = rep.table[static_cast<std::size_t>(best)].size;
        const unsigned int kept = a.adapt(0.0, 1e18);
        const unsigned int got  = a.adapt(0.0, 0.0);
        std::snprintf(line, sizeof line, "adapt(): %u under a deadband it does not clear, then %u (least memory: %u)",
                      kept, got, want);
        expect(kept == 1024 && got == want && a.to_host() == m, line);
    }

    // set_chunk_size(), a size not instantiated.
    {
        const bool refused = !a.set_chunk_size(a.chunk_size() == 512 ? 256 : 512);
        bool       threw   = false;
        try
        {
            a.rechunk_to(300);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        A e(0, 256);
        const bool done = e.set_chunk_size(2048) && e.chunk_size() == 2048;
        expect(refused && threw && done && a.to_host() == m,
               "set_chunk_size(): refused with elements, done when empty; rechunk_to(300) throws");
    }

    // The conversion keeps the chunk size.
    {
        a.rechunk_to(2048);
        A b(a.image().state);
        A c(n, 256);
        c.assign(a.image().state);
        expect(b.chunk_size() == 2048 && b.to_host() == m && c.chunk_size() == 2048 && c.to_host() == m,
               "DynArray(image().state), assign(state): the state's chunk size and elements");
    }

    // The range operations, and a kernel through visit().
    {
        a.rechunk_to(512);
        std::vector<T> mm = m;
        sd::fill_range(a, 100, 3000, T{4});
        for (std::int64_t i = 100; i < 3000; ++i)
        {
            mm[static_cast<std::size_t>(i)] = T{4};
        }
        A b(n, 1024);
        sd::copy_range(b, 0, n, a, 0);
        T* const out = sd::allocate<T>(m.size());
        b.visit([&](auto& x) { twice<<<256, 256>>>(x.view(), out); });
        sd::synchronize();
        std::vector<T> got(m.size());
        sd::copy(got.data(), out, got.size());
        sd::release(out);
        long bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            bad += got[i] == T{2} * mm[i] ? 0 : 1;
        }
        std::snprintf(line, sizeof line, "fill_range, copy_range between DynArrays (512 into 1024), visit(): %ld wrong",
                      bad);
        expect(a.to_host() == mm && b.to_host() == mm && bad == 0, line);
    }
    sd::release(d);
}

} // namespace

int main()
{
    try
    {
        for (const unsigned int start : {256U, 1024U})
        {
            run<sa::zero::DeviceDynArray<int>>("zero", start);
            run<sa::zero::DeviceDynArray<double>>("zero", start);
            run<sa::zero_or_value::DeviceDynArray<int>>("zero_or_value", start);
            run<sa::zero_or_value::DeviceDynArray<double>>("zero_or_value", start);
            run<sa::zero_any::DeviceDynArray<int>>("zero_any", start);
            run<sa::zero_any::DeviceDynArray<double>>("zero_any", start);
            run<sa::pattern::DeviceDynArray<int>>("pattern", start);
        }
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
