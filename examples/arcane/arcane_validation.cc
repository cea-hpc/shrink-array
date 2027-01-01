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
 * @file arcane_validation.cc
 * @brief The Arcane facade (chunk/device/arcane_adaptor.h) against a host mirror: every phase
 *        written by RUNCOMMAND_LOOP1 commands through the facade only, read back by another
 *        into a NumArray, compared element by element. kokkos_validation's checks.
 *
 * @details Built with -DCHUNK_DEVICE_ARCANE=ON, run with -A,AcceleratorRuntime=cuda (or hip).
 *          For S = 256 and 1024, the zero_any and the zero variants, a partial last chunk:
 *          scattered `w(i) = v` in two commands before one end_write(); `w(i) += 1.5` twice by
 *          the owner thread; parallel_for_chunks over a range; a write of zeros over half the
 *          array, then compress() (its folds against the host model); a sum over read(); one
 *          phase over two arrays ended by one end_write(queue, a, b), then one
 *          compress(queue, a, b). Then the facade under the variants' names
 *          (zero::ArcaneArray, ...): Array(n), a write phase, compress() by each variant's
 *          rule, set_second_value(), written_chunk_count() and stats(); Array(image().state),
 *          assign(state), to_host(); pattern::ArcaneArray<int>: a connectivity written in a
 *          command, compressed to motif chunks of one motif, Array(image().state) keeping them.
 *          The range operations (fill_range, copy_range, transform_range(s), read_range) with
 *          NumArray spans and two facade arrays; the sizing (resize, reserve, shrink_to_fit,
 *          clear); ArcaneDynArray (analyze, rechunk_to, adapt, a write phase through visit());
 *          the hybrid mode (an Array in shared memory, host_view and host_writer);
 *          ArcaneBitArray and ArcaneBitDynArray (bools packed 32 to a word).
 *          Last, a Sequential queue refused by write().
 */

#include <algorithm>   // std::fill
#include <cstdint>     // std::int64_t
#include <cstdio>      // std::printf, std::snprintf
#include <cstring>     // std::memcmp
#include <stdexcept>   // std::runtime_error
#include <type_traits> // std::is_same_v
#include <vector>      // std::vector

#include <arcane/launcher/ArcaneLauncher.h>          // ArcaneLauncher, StandaloneAcceleratorMng
#include <arcane/utils/Exception.h>                  // arcaneCallFunctionAndCatchException
#include <arcane/utils/NumArray.h>                   // NumArray
#include <arcane/accelerator/core/IAcceleratorMng.h> // IAcceleratorMng::defaultQueue
#include <arcane/accelerator/core/Runner.h>          // Runner (the Sequential queue)
#include <arcane/accelerator/NumArrayViews.h>        // viewOut
#include <arcane/accelerator/RunCommandLoop.h>       // RUNCOMMAND_LOOP1
#include <arcane/accelerator/RunQueue.h>             // makeCommand, makeQueue

#include "chunk/device/arcane_adaptor.h" // device::arcane::Array

namespace sd = shrink_array::device;
namespace sc = shrink_array::device::arcane;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

bool same_bits(double a, double b)
{
    return std::memcmp(&a, &b, sizeof a) == 0;
}

/// @brief Element k of a permutation of [0, n): k * p mod n, p a prime not dividing n.
ARCCORE_HOST_DEVICE inline std::int64_t permuted(std::int64_t k, std::int64_t n)
{
    return static_cast<std::int64_t>((static_cast<unsigned long long>(k) * 2654435761ULL) %
                                     static_cast<unsigned long long>(n));
}

/// @brief The value written to element i in round r: repeats of 0.0, -0.0 and 2.5, or varied.
ARCCORE_HOST_DEVICE inline double value_of(std::int64_t i, int r)
{
    switch ((i * 7 + r) % 6)
    {
        case 0:
            return 0.0;
        case 1:
            return -0.0;
        case 2:
            return 2.5;
        default:
            return 0.25 * static_cast<double>(i % 1000) + r;
    }
}

/// @brief f(i) for i in [lo, hi) by one RUNCOMMAND_LOOP1 on @p queue. f: a
///        `[=] ARCCORE_HOST_DEVICE (std::int64_t)` lambda.
template <typename Q, typename F>
void loop(Q queue, std::int64_t lo, std::int64_t hi, F f)
{
    using namespace Arcane::Accelerator;
    auto command = makeCommand(queue);
    command << RUNCOMMAND_LOOP1(iter, hi - lo)
    {
        auto [k] = iter();
        f(lo + static_cast<std::int64_t>(k));
    };
}

/// @brief Every element against the mirror, read by a command through read() into a NumArray.
template <typename Q, typename A>
void check(Q queue, const A& a, const std::vector<double>& mirror, const char* what)
{
    using namespace Arcane::Accelerator;
    const std::int64_t                      n = a.size();
    Arcane::NumArray<double, Arcane::MDDim1> out(n);
    {
        auto       command = makeCommand(queue);
        const auto r       = a.read(queue);
        auto       o       = viewOut(command, out);
        command << RUNCOMMAND_LOOP1(iter, n)
        {
            auto [i] = iter();
            o(i)     = r(i);
        };
    }
    sc::barrier(queue);
    long wrong = 0;
    for (std::int64_t i = 0; i < n; ++i)
    {
        wrong += same_bits(out(static_cast<Arcane::Int32>(i)), mirror[static_cast<std::size_t>(i)]) ? 0 : 1;
    }
    char line[160];
    std::snprintf(line, sizeof line, "%s: %ld wrong", what, wrong);
    expect(wrong == 0, line);
}

/// @brief Chunks of [0, half) that hold only +0.0 in @p mirror: what compress() folds there.
unsigned long long zero_chunks(const std::vector<double>& mirror, std::int64_t S, std::int64_t half)
{
    const auto         n     = static_cast<std::int64_t>(mirror.size());
    unsigned long long folds = 0;
    for (std::int64_t c = 0; c * S < half; ++c)
    {
        const std::int64_t e   = (c + 1) * S < n ? (c + 1) * S : n;
        bool               all = true;
        for (std::int64_t i = c * S; i < e && all; ++i)
        {
            all = same_bits(mirror[static_cast<std::size_t>(i)], 0.0);
        }
        folds += all ? 1 : 0;
    }
    return folds;
}

template <unsigned int S, sd::Variant V, typename Q>
void run(Q queue, std::int64_t n, unsigned long long arena_buffers, const char* label)
{
    constexpr bool zero = V == sd::Variant::zero;
    std::printf("[%s%s] S=%u n=%lld arena=%llu\n", zero ? "zero, " : "", label, S, static_cast<long long>(n),
                arena_buffers);
    // An append-buffer of n entries: the small arenas send most writes there.
    sc::Array<double, S, V> a(n, arena_buffers, 0.0, static_cast<unsigned long long>(n));
    std::vector<double>     mirror(static_cast<std::size_t>(n), 0.0);

    // 1. Scattered writes, a permutation of a third of the elements, in two commands.
    {
        const std::int64_t m = n / 3;
        const auto         w = a.write(queue);
        loop(queue, 0, m / 2, [=] ARCCORE_HOST_DEVICE(std::int64_t k) {
            const std::int64_t i = permuted(k, n);
            w(i)                 = value_of(i, 1);
        });
        loop(queue, m / 2, m, [=] ARCCORE_HOST_DEVICE(std::int64_t k) {
            const std::int64_t i = permuted(k, n);
            w(i)                 = value_of(i, 1);
        });
        a.end_write(queue);
        for (std::int64_t k = 0; k < m; ++k)
        {
            const std::int64_t i                = permuted(k, n);
            mirror[static_cast<std::size_t>(i)] = value_of(i, 1);
        }
        check(queue, a, mirror, "scattered w(i) = v, two commands, one end_write()");
    }

    // 2. w(i) += 1.5, twice, by the thread that owns i.
    {
        const auto w = a.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) {
            w(i) += 1.5;
            w(i) += 1.5;
        });
        a.end_write(queue);
        for (auto& x : mirror)
        {
            x = x + 1.5 + 1.5;
        }
        check(queue, a, mirror, "w(i) += 1.5 twice");
    }

    // 3. The chunk-aligned path over a range.
    {
        const std::int64_t lo = n / 5, hi = n - n / 7;
        a.parallel_for_chunks(queue, lo, hi, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { return value_of(i, 3); });
        for (std::int64_t i = lo; i < hi; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = value_of(i, 3);
        }
        check(queue, a, mirror, "parallel_for_chunks over a range");
    }

    // 4. Zeros over the first half by w(i) = 0.0, then compress(): the chunks of the first
    //    half that hold only zeros fold back (in both variants).
    {
        const std::int64_t half = n / 2;
        const auto         w    = a.write(queue);
        loop(queue, 0, half, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { w(i) = 0.0; });
        a.end_write(queue);
        for (std::int64_t i = 0; i < half; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = 0.0;
        }
        const unsigned long long before = a.materialised();
        const unsigned long long folds  = zero_chunks(mirror, S, half);
        const unsigned long long got    = a.compress(queue);
        char                     line[160];
        std::snprintf(line, sizeof line, "compress(): %llu folded of %llu materialised, %llu expected", got, before,
                      folds);
        expect(got == folds, line);
        check(queue, a, mirror, "after compress()");
    }

    // 5. A sum over read(), through a NumArray (the host adds what a command read).
    {
        Arcane::NumArray<double, Arcane::MDDim1> out(n);
        {
            auto       command = makeCommand(queue);
            const auto r       = a.read(queue);
            auto       o       = Arcane::Accelerator::viewOut(command, out);
            command << RUNCOMMAND_LOOP1(iter, n)
            {
                auto [i] = iter();
                o(i)     = r(i) * 2.0;
            };
        }
        sc::barrier(queue);
        double sum = 0, want = 0;
        for (std::int64_t i = 0; i < n; ++i)
        {
            sum += out(static_cast<Arcane::Int32>(i));
            want += 2.0 * mirror[static_cast<std::size_t>(i)];
        }
        char line[160];
        std::snprintf(line, sizeof line, "a sum over read(): %.6g, %.6g expected", sum, want);
        expect(sum == want, line);
        std::printf("  %zu bytes held (%llu materialised chunks), %zu bytes of arena\n", a.bytes(), a.materialised(),
                    a.arena_bytes());
    }

    // 6. One phase over a and a second array, ended by one end_write(queue, a, b), then zeros
    //    over both first halves and one compress(queue, a, b).
    {
        sc::Array<double, S, V> b(n, arena_buffers, 0.0, static_cast<unsigned long long>(n));
        std::vector<double>     mirror_b(static_cast<std::size_t>(n), 0.0);
        const std::int64_t      m  = n / 4;
        const auto              wa = a.write(queue);
        const auto              wb = b.write(queue);
        loop(queue, 0, m, [=] ARCCORE_HOST_DEVICE(std::int64_t k) {
            const std::int64_t i = permuted(k, n);
            wa(i)                = value_of(i, 6);
            wb(n - 1 - i)        = value_of(i, 7);
        });
        sc::end_write(queue, a, b);
        for (std::int64_t k = 0; k < m; ++k)
        {
            const std::int64_t i                          = permuted(k, n);
            mirror[static_cast<std::size_t>(i)]           = value_of(i, 6);
            mirror_b[static_cast<std::size_t>(n - 1 - i)] = value_of(i, 7);
        }
        check(queue, a, mirror, "end_write(queue, a, b): a");
        check(queue, b, mirror_b, "end_write(queue, a, b): b");

        const std::int64_t half = n / 2;
        const auto         za   = a.write(queue); // a new phase: new accesses
        const auto         zb   = b.write(queue);
        loop(queue, 0, half, [=] ARCCORE_HOST_DEVICE(std::int64_t i) {
            za(i) = 0.0;
            zb(i) = 0.0;
        });
        sc::end_write(queue, a, b);
        for (std::int64_t i = 0; i < half; ++i)
        {
            mirror[static_cast<std::size_t>(i)]   = 0.0;
            mirror_b[static_cast<std::size_t>(i)] = 0.0;
        }
        const unsigned long long folds = zero_chunks(mirror, S, half) + zero_chunks(mirror_b, S, half);
        const unsigned long long got   = sc::compress(queue, a, b);
        char                     line[160];
        std::snprintf(line, sizeof line, "compress(queue, a, b): %llu folded, %llu expected", got, folds);
        expect(got == folds, line);
        check(queue, a, mirror, "compress(queue, a, b): a");
        check(queue, b, mirror_b, "compress(queue, a, b): b");
    }
}

/// @brief Chunks @p mirror keeps materialised once compressed: not one value, or (zero) one
///        value other than +0.0.
template <unsigned int S, sd::Variant V>
unsigned long long kept_chunks(const std::vector<double>& mirror)
{
    const auto         n    = static_cast<std::int64_t>(mirror.size());
    unsigned long long kept = 0;
    for (std::int64_t c = 0; c * S < n; ++c)
    {
        const std::int64_t e    = (c + 1) * S < n ? (c + 1) * S : n;
        const double       head = mirror[static_cast<std::size_t>(c * S)];
        bool               one  = V != sd::Variant::zero || same_bits(head, 0.0);
        for (std::int64_t i = c * S; i < e && one; ++i)
        {
            one = same_bits(mirror[static_cast<std::size_t>(i)], head);
        }
        kept += one ? 0 : 1;
    }
    return kept;
}

/// @brief parallel_for_in_steps and compress_range, as kokkos_validation's run_steps: the
///        values, each slice's compression folding its own chunks, the edge cases, and the
///        arena a whole-array write in 16 steps holds.
template <unsigned int S, sd::Variant V, typename Q>
void run_steps(Q queue, const char* label)
{
    using W                 = sc::WriteAccess<double, S, V>;
    const std::int64_t n    = (1L << 20) + 77;
    const double       fold = V == sd::Variant::zero ? 0.0 : 2.5; // a value the variant folds to
    std::printf("[steps, %s] S=%u n=%lld\n", label, S, static_cast<long long>(n));
    sc::Array<double, S, V> a(n, 64, 0.0, static_cast<unsigned long long>(n));
    std::vector<double>     mirror(static_cast<std::size_t>(n), 0.0);
    char                    line[160];

    // 1. Every element varied, in 8 steps.
    a.parallel_for_in_steps(queue, 0, n, 8, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) = value_of(i, 1); });
    for (std::int64_t i = 0; i < n; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = value_of(i, 1);
    }
    check(queue, a, mirror, "parallel_for_in_steps, 8 steps, varied values");

    // 2. The fold value over an unaligned range in 16 steps: the chunks inside it fold, each by
    //    its own slice's compression.
    const std::int64_t lo = n / 9 + 3, hi = n - n / 11;
    a.parallel_for_in_steps(queue, lo, hi, 16, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) = fold; });
    for (std::int64_t i = lo; i < hi; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = fold;
    }
    check(queue, a, mirror, "parallel_for_in_steps, 16 steps, unaligned range");
    {
        const unsigned long long want = kept_chunks<S, V>(mirror);
        std::snprintf(line, sizeof line, "after the steps: %llu materialised, %llu expected", a.materialised(), want);
        expect(a.materialised() == want, line);
    }

    // 3. Read-modify-write through w, more steps than chunks (a chunk per step), unaligned.
    a.parallel_for_in_steps(queue, 5, 7 * S + 9, 1L << 30, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) += 1.0; });
    for (std::int64_t i = 5; i < 7 * S + 9; ++i)
    {
        mirror[static_cast<std::size_t>(i)] += 1.0;
    }
    check(queue, a, mirror, "w(i) += 1.0, a chunk per step");

    // 4. Nothing to do: an empty range, a reversed one; steps = 0 is one step, hi past size().
    a.parallel_for_in_steps(queue, 100, 100, 4, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) = -1.0; });
    a.parallel_for_in_steps(queue, 200, 100, 4, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) = -1.0; });
    a.parallel_for_in_steps(queue, n - 3, n + 50, 0, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) = 7.0; });
    for (std::int64_t i = n - 3; i < n; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = 7.0;
    }
    check(queue, a, mirror, "empty and reversed ranges, steps = 0, hi past size()");

    // 5. compress_range folds its own chunks only: the fold value everywhere by one ordinary
    //    phase, then compress_range over [S + 1, 4 S + 1) (chunks 1 to 4), then compress().
    {
        const auto w = a.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { w(i) = fold; });
        a.end_write(queue);
        std::fill(mirror.begin(), mirror.end(), fold);
        const unsigned long long before = a.materialised();
        const unsigned long long got    = a.compress_range(queue, S + 1, 4 * S + 1);
        const unsigned long long rest   = a.compress(queue);
        std::snprintf(line, sizeof line, "compress_range: %llu folded (4 expected), then compress() %llu of %llu",
                      got, rest, before);
        expect(got == 4 && got + rest == before && a.materialised() == 0, line);
        check(queue, a, mirror, "after compress_range and compress()");
    }

    // 6. The arena a whole-array write in 16 steps holds, from 64 buffers: about 1.25/16 of the
    //    flat bytes, and no transient chunk.
    {
        sc::Array<double, S, V> b(n, 64, 0.0, static_cast<unsigned long long>(n));
        const double            other = V == sd::Variant::zero ? 0.0 : 1.5; // zero: T{}, nothing to hold
        b.parallel_for_in_steps(queue, 0, n, 16, [=] ARCCORE_HOST_DEVICE(const W& w, std::int64_t i) { w(i) = other; });
        const double flat  = static_cast<double>(n) * sizeof(double);
        const double share = static_cast<double>(b.arena_bytes()) / flat;
        std::snprintf(line, sizeof line, "16 steps from 64 buffers: arena %.1f %% of the flat bytes (<= 11 %%), %llu kept",
                      100.0 * share, b.materialised());
        expect(share <= 0.11 && b.materialised() == 0, line);
        std::snprintf(line, sizeof line, "16 steps: %llu transient chunks (0 expected)", b.transient_chunks());
        expect(b.transient_chunks() == 0, line);
    }
}

/// @brief The facade under a variant's name (zero::ArcaneArray, ...): Array(n) and its
///        default arena, a write phase, compress() by the variant's rule (a value 3 everywhere
///        folds in zero_any, in zero_or_value once 3 is the second value, never in zero),
///        read back; then the conversion.
template <typename A, typename Q>
void run_alias(Q queue, const char* name)
{
    constexpr auto     V = A::variant;
    const std::int64_t n = (1L << 18) + 77;
    std::printf("[%s::ArcaneArray, S=%u] n=%lld\n", name, A::chunk_size(), static_cast<long long>(n));
    A                   a(n);
    std::vector<double> mirror(static_cast<std::size_t>(n), 3.0);
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(3.0);
        expect(a.second_value() == 3.0, "set_second_value(3.0), second_value()");
    }
    {
        const auto w = a.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { w(i) = 3.0; });
        a.end_write(queue);
    }
    (void)a.compress(queue);
    const auto chunks   = static_cast<unsigned long long>((n + A::chunk_size() - 1) / A::chunk_size());
    const auto expected = V == sd::Variant::zero ? chunks : 0ULL;
    char       line[160];
    std::snprintf(line, sizeof line, "3 everywhere, compress(): %llu/%llu chunks hold a buffer (expected %llu)",
                  a.materialised(), chunks, expected);
    expect(a.materialised() == expected, line);
    expect(a.written_chunk_count() == a.materialised(), "written_chunk_count() == materialised()");
    expect(a.stats() == 100.0 * static_cast<double>(expected) / static_cast<double>(chunks), "stats()");
    check(queue, a, mirror, "read back");

    // The conversion: a ramp on every eighth chunk, compress(), image(), A(image().state),
    // assign(state) onto a third array, to_host() of each against the mirror.
    {
        const std::int64_t S = A::chunk_size();
        const auto         w = a.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) {
            if ((i / S) % 8 == 0)
            {
                w(i) = 0.5 * static_cast<double>(i % 97);
            }
        });
        a.end_write(queue);
        for (std::int64_t i = 0; i < n; ++i)
        {
            if ((i / S) % 8 == 0)
            {
                mirror[static_cast<std::size_t>(i)] = 0.5 * static_cast<double>(i % 97);
            }
        }
    }
    (void)a.compress(queue);
    const auto image = a.image(queue);
    A          b(image.state);
    std::snprintf(line, sizeof line, "A(image().state): %llu chunks hold a buffer, as the source (%llu)",
                  b.materialised(), a.materialised());
    expect(b.materialised() == a.materialised(), line);
    check(queue, b, mirror, "A(image().state) read back");
    A c(n);
    c.assign(queue, image.state);
    check(queue, c, mirror, "assign(image().state) read back");
    expect(a.to_host(queue) == mirror && b.to_host(queue) == mirror, "to_host() of the source and the copy");
}

/// @brief Entry @p e of a hexahedral connectivity, rows of 32 cells (a chunk of 256 entries):
///        every whole chunk is the first one plus an offset (past the mesh: more planes).
ARCCORE_HOST_DEVICE inline int hex_entry(std::int64_t e)
{
    constexpr std::int64_t nx = 32;
    constexpr std::int64_t ny = 16;
    const std::int64_t     c  = e / 8;
    const int              q  = static_cast<int>(e % 8);
    const std::int64_t     di = (q == 1 || q == 2 || q == 5 || q == 6) ? 1 : 0;
    const std::int64_t     dj = (q == 2 || q == 3 || q == 6 || q == 7) ? 1 : 0;
    const std::int64_t     dk = q >= 4 ? 1 : 0;
    return static_cast<int>((c % nx + di) + ((nx + 1) * ((c / nx % ny + dj) + ((ny + 1) * (c / (nx * ny) + dk)))));
}

/// @brief pattern::ArcaneArray<int>: a connectivity written in a command; compress() makes
///        every whole chunk a motif chunk of one motif (the partial last one keeps its
///        buffer); A(image().state) keeps the motif chunks.
template <typename Q>
void run_pattern(Q queue)
{
    using A              = shrink_array::pattern::ArcaneArray<int, 256>;
    const std::int64_t n = (8 * 32 * 16 * 8) + 100;
    std::printf("[pattern::ArcaneArray<int>, S=%u] n=%lld\n", A::chunk_size(), static_cast<long long>(n));
    static_assert(std::is_same_v<A, sc::Array<int, 256, sd::Variant::pattern>>, "the per-variant name is the facade");
    A                a(n);
    std::vector<int> mirror(static_cast<std::size_t>(n));
    for (std::int64_t e = 0; e < n; ++e)
    {
        mirror[static_cast<std::size_t>(e)] = hex_entry(e);
    }
    {
        const auto w = a.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t e) { w(e) = hex_entry(e); });
        a.end_write(queue);
    }
    (void)a.compress(queue);
    char line[160];
    std::snprintf(line, sizeof line, "compress(): %llu chunk(s) hold a buffer (1), %d motif(s) (1)", a.materialised(),
                  a.motif_count());
    expect(a.materialised() == 1 && a.motif_count() == 1, line);
    expect(a.to_host(queue) == mirror, "to_host(): the connectivity");
    // The buffers and descriptors: the tables (a fixed part, the spare slots, the append-buffer)
    // outweigh an array this small, they are printed apart (as in kokkos_validation).
    const std::size_t held = a.bytes() - a.table_bytes();
    std::snprintf(line, sizeof line, "bytes() - table_bytes(): %zu, under a tenth of the flat array's %zu (tables %zu)",
                  held, static_cast<std::size_t>(n) * sizeof(int), a.table_bytes());
    expect(held * 10 < static_cast<std::size_t>(n) * sizeof(int), line);
    A b(a.image(queue).state);
    std::snprintf(line, sizeof line, "A(image().state): %llu chunk(s) hold a buffer, %d motif(s)", b.materialised(),
                  b.motif_count());
    expect(b.materialised() == 1 && b.motif_count() == 1 && b.to_host(queue) == mirror, line);
}

/// @brief The range operations of the facade (chunk/device/range_ops.h through
///        arcane_adaptor.h): fill_range, copy_range from a NumArray's span and from another
///        facade array of another variant and chunk size, transform_range with an
///        ARCCORE_HOST_DEVICE lambda, transform_ranges in place over the array, another one and
///        a span, read_range into a NumArray's span; each against the mirror.
template <typename Q>
void run_ranges(Q queue)
{
    namespace sa         = shrink_array;
    using A              = sa::zero_any::ArcaneArray<double, 256>;
    using B              = sa::zero::ArcaneArray<double, 1024>;
    const std::int64_t n = 300 * 256 + 19;
    std::printf("[range operations: zero_any::ArcaneArray<double, 256>, zero::ArcaneArray<double, 1024>] n=%lld\n",
                static_cast<long long>(n));
    char                                     line[160];
    A                                        a(n);
    B                                        b(n);
    std::vector<double>                      am(static_cast<std::size_t>(n), 0.0);
    std::vector<double>                      bm(static_cast<std::size_t>(n), 0.0);
    std::vector<double>                      ramp(static_cast<std::size_t>(n));
    Arcane::NumArray<double, Arcane::MDDim1> src(static_cast<Arcane::Int32>(n)); // host and device
    for (std::int64_t i = 0; i < n; ++i)
    {
        ramp[static_cast<std::size_t>(i)]  = static_cast<double>(1 + i % 11);
        src(static_cast<Arcane::Int32>(i)) = ramp[static_cast<std::size_t>(i)];
    }

    sc::fill_range(queue, a, 256 + 3, 200 * 256 + 1, 5.0); // whole chunks 2 .. 199
    std::fill(am.begin() + 256 + 3, am.begin() + 200 * 256 + 1, 5.0);
    std::snprintf(line, sizeof line, "fill_range(5.0): %llu chunk(s) hold a buffer (2: the partial ones)",
                  a.materialised());
    expect(a.to_host(queue) == am && a.materialised() == 2, line);

    sc::copy_range(queue, a, 1000, 9000, src.to1DSpan());
    for (std::int64_t i = 1000; i < 9000; ++i)
    {
        am[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i - 1000)];
    }
    sc::transform_range(queue, a, 20000, 30000, src.to1DSpan(),
                        [=] ARCCORE_HOST_DEVICE(double x) { return 2.0 * x + 1.0; });
    for (std::int64_t i = 20000; i < 30000; ++i)
    {
        am[static_cast<std::size_t>(i)] = 2.0 * ramp[static_cast<std::size_t>(i - 20000)] + 1.0;
    }
    expect(a.to_host(queue) == am, "copy_range from a NumArray's span, transform_range with a lambda");

    sc::copy_range(queue, b, 500, n - 500, a, 300);
    for (std::int64_t i = 500; i < n - 500; ++i)
    {
        bm[static_cast<std::size_t>(i)] = am[static_cast<std::size_t>(i - 200)];
    }
    expect(b.to_host(queue) == bm, "copy_range from another facade array (zero_any, S=256 into zero, S=1024)");

    sc::transform_ranges(queue, a, 0, n, [=] ARCCORE_HOST_DEVICE(double x, double y, double z) { return x + y - z; }, a,
                         b, src.to1DSpan());
    for (std::size_t i = 0; i < am.size(); ++i)
    {
        am[i] = am[i] + bm[i] - ramp[i];
    }
    expect(a.to_host(queue) == am, "transform_ranges in place: the array, another facade array, a span");

    Arcane::NumArray<double, Arcane::MDDim1> out(4000);
    sc::read_range(queue, a, 7000, 11000, out.to1DSpan());
    long wrong = 0;
    for (std::int64_t i = 0; i < 4000; ++i)
    {
        wrong += out(static_cast<Arcane::Int32>(i)) == am[static_cast<std::size_t>(7000 + i)] ? 0 : 1;
    }
    std::snprintf(line, sizeof line, "read_range into a NumArray's span: %ld wrong", wrong);
    expect(wrong == 0, line);
}

/// @brief The sizing of the facade: resize(queue, n, v), reserve, shrink_to_fit, clear,
///        capacity, empty, against a mirror resized as a std::vector.
template <typename Q>
void run_resize(Q queue)
{
    namespace sa = shrink_array;
    using A      = sa::zero_any::ArcaneArray<double, 256>;
    std::printf("[sizing: zero_any::ArcaneArray<double, 256>]\n");
    char                line[160];
    A                   a(0);
    std::vector<double> m;
    a.resize(queue, 3 * 256 + 5, 2.0);
    m.resize(3 * 256 + 5, 2.0);
    std::snprintf(line, sizeof line, "resize(3S + 5, 2.0): %llu chunk(s) hold a buffer (0)", a.materialised());
    expect(a.to_host(queue) == m && a.materialised() == 0 && !a.empty() && a.capacity() >= 4 * 256, line);
    sa::device::arcane::fill_range(queue, a, 100, 700, 5.0);
    std::fill(m.begin() + 100, m.begin() + 700, 5.0);
    a.resize(queue, 10 * 256 + 1, 1.0);
    m.resize(10 * 256 + 1, 1.0);
    expect(a.to_host(queue) == m, "fill_range, resize(10S + 1, 1.0): the old elements kept, the new ones 1.0");
    a.resize(queue, 650);
    m.resize(650);
    a.resize(queue, 2000);
    m.resize(2000, 0.0);
    expect(a.to_host(queue) == m, "resize(650) then resize(2000): the cut chunk's tail reads 0.0");
    a.reserve(queue, 100 * 256);
    expect(a.capacity() >= 100 * 256 && a.size() == 2000 && a.to_host(queue) == m,
           "reserve(100S): size, elements kept");
    a.shrink_to_fit(queue);
    std::snprintf(line, sizeof line, "shrink_to_fit(): capacity %lld (8S)", static_cast<long long>(a.capacity()));
    expect(a.capacity() == 8 * 256 && a.to_host(queue) == m, line);
    a.clear(queue);
    expect(a.empty() && a.materialised() == 0 && a.capacity() == 8 * 256, "clear(): empty, no buffer, capacity kept");
}

/// @brief A write phase over the facade Array of a DynArray's moment: w(i) = 1 + (i / 64) % 3.
///        A named functor: nvcc refuses an extended lambda written inside another lambda.
template <typename Q>
struct WriteBlocks
{
    Q            queue;
    std::int64_t n;

    template <typename A>
    void operator()(A& x) const
    {
        const auto w = x.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { w(i) = static_cast<double>(1 + (i / 64) % 3); });
        x.end_write(queue);
    }
};

/// @brief set_chunk_size() and assign() at another chunk size build a new array: the second
///        value (zero_or_value) and the CompressOnly list (zero_any) go with it, as in
///        device::DynArray (device_rechunk_validation, "settings kept"). Each is checked by its
///        value and by what a compression then folds: a whole array at 2.5 folds to a second
///        value of 2.5; one at 7.0, outside the list {2.5}, stays materialised.
template <typename Q>
void run_settings_kept(Q queue)
{
    namespace sa = shrink_array;
    std::printf("[settings kept: set_chunk_size, assign at another size]\n");
    constexpr std::int64_t n = 8 * 2048;
    char                   line[200];
    sa::ArrayState<double> zeros;
    zeros.size       = static_cast<std::size_t>(n);
    zeros.chunk_size = 1024;
    zeros.chunks.resize(static_cast<std::size_t>(n / 1024));
    {
        using D = sa::zero_or_value::ArcaneDynArray<double>;
        D e(0, 256);
        e.set_second_value(2.5);
        const bool moved = e.set_chunk_size(1024);
        e.resize(queue, n);
        sc::fill_range(queue, e, 0, n, 2.5);
        (void)e.compress(queue);
        std::snprintf(line, sizeof line, "zero_or_value, set_chunk_size(): second value %g, %llu materialised (0)",
                      e.second_value(), e.materialised());
        expect(moved && e.chunk_size() == 1024 && e.second_value() == 2.5 && e.materialised() == 0, line);

        D a(n, 256);
        a.set_second_value(2.5);
        a.assign(queue, zeros);
        sc::fill_range(queue, a, 0, n, 2.5);
        (void)a.compress(queue);
        std::snprintf(line, sizeof line,
                      "zero_or_value, assign() at 1024 from 256: second value %g, %llu materialised (0)",
                      a.second_value(), a.materialised());
        expect(a.chunk_size() == 1024 && a.second_value() == 2.5 && a.materialised() == 0, line);
    }
    {
        using D           = sa::zero_any::ArcaneDynArray<double>;
        const auto listed = [](const D& x)
        { return x.compress_only_values().size() == 1 && x.compress_only_values()[0] == 2.5; };
        constexpr unsigned long long chunks = n / 1024;
        D                            e(0, sa::CompressOnly{2.5}, 256);
        const bool                   moved = e.set_chunk_size(1024);
        e.resize(queue, n);
        sc::fill_range(queue, e, 0, n, 7.0);
        (void)e.compress(queue);
        std::snprintf(line, sizeof line, "zero_any, set_chunk_size(): the list {2.5} kept, %llu materialised (%llu)",
                      e.materialised(), chunks);
        expect(moved && e.chunk_size() == 1024 && listed(e) && e.materialised() == chunks, line);

        D a(n, sa::CompressOnly{2.5}, 256);
        a.assign(queue, zeros);
        sc::fill_range(queue, a, 0, n, 7.0);
        (void)a.compress(queue);
        std::snprintf(line, sizeof line, "zero_any, assign() at 1024 from 256: the list kept, %llu materialised (%llu)",
                      a.materialised(), chunks);
        expect(a.chunk_size() == 1024 && listed(a) && a.materialised() == chunks, line);
    }
}

/// @brief The dynamic chunk size of the facade (ArcaneDynArray): a write phase through visit(),
///        analyze(), rechunk_to() every size, adapt(), the range operations.
template <typename Q>
void run_dyn(Q queue)
{
    namespace sa         = shrink_array;
    using A              = sa::zero_any::ArcaneDynArray<double>;
    const std::int64_t n = 64 * 1024 + 5;
    std::printf("[dynamic chunk size: zero_any::ArcaneDynArray<double>] n=%lld\n", static_cast<long long>(n));
    char                line[160];
    A                   a(n, 256);
    std::vector<double> m(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = static_cast<double>(1 + (i / 64) % 3);
    }
    a.visit(WriteBlocks<Q>{queue, n});
    (void)a.compress(queue);
    expect(a.chunk_size() == 256 && a.to_host(queue) == m, "a write phase through visit(), compress()");
    const auto rep = a.analyze(queue);
    std::snprintf(line, sizeof line, "analyze(): %zu rows, at 256 %lld materialised (the %lld whole chunks)",
                  rep.table.size(), static_cast<long long>(rep.table[static_cast<std::size_t>(rep.cur)].mat),
                  static_cast<long long>(n / 256));
    expect(rep.table.size() == 5 && rep.table[static_cast<std::size_t>(rep.cur)].mat == n / 256 &&
               rep.table[0].size == 64 && rep.table[0].mat == 0,
           line);
    bool kept = true;
    for (const unsigned int s : A::sizes)
    {
        a.rechunk_to(queue, s);
        kept = kept && a.chunk_size() == s && a.to_host(queue) == m;
    }
    expect(kept, "rechunk_to() 256, 512, 1024, 2048: the elements kept");
    const unsigned int s = a.adapt(queue, 0.0, 0.0);
    std::snprintf(line, sizeof line, "adapt(0, 0): chunk size %u (the analysis's least memory)", s);
    const auto again = a.analyze(queue);
    expect(s == again.table[static_cast<std::size_t>(again.best)].size && a.to_host(queue) == m, line);
    A b(n, 512);
    sc::copy_range(queue, b, 0, n, a, 0);
    sc::fill_range(queue, b, 10, 20, 9.0);
    std::fill(m.begin() + 10, m.begin() + 20, 9.0);
    Arcane::NumArray<double, Arcane::MDDim1> out(static_cast<Arcane::Int32>(n));
    sc::read_range(queue, b, 0, n, out.to1DSpan());
    long bad = 0;
    for (std::int64_t i = 0; i < n; ++i)
    {
        bad += out(static_cast<Arcane::Int32>(i)) == m[static_cast<std::size_t>(i)] ? 0 : 1;
    }
    std::snprintf(line, sizeof line, "copy_range between DynArrays, fill_range, read_range: %ld wrong", bad);
    expect(bad == 0 && b.chunk_size() == 512, line);
}

/// @brief Elements of @p bits that differ from @p m.
long bits_wrong(const std::vector<shrink_array::Bit>& bits, const std::vector<char>& m)
{
    long bad = bits.size() == m.size() ? 0 : 1;
    for (std::size_t i = 0; i < bits.size() && i < m.size(); ++i)
    {
        bad += static_cast<bool>(bits[i]) == (m[i] != 0) ? 0 : 1;
    }
    return bad;
}

template <typename Q>
struct WriteBitBlocks
{
    Q            queue;
    std::int64_t n;

    template <typename A>
    void operator()(A& x) const
    {
        const auto w = x.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { w(i) = shrink_array::Bit((i / 64) % 3 == 0); });
        x.end_write(queue);
    }
};

/// @brief ArcaneBitArray (DeviceBitArray under the facade): scattered `w(i) = b` by consecutive
///        threads (32 on one word), `w(i) ^= true` on every third element, parallel_for_chunks of
///        whole chunks of one value (no buffer), compress(), Array(image().state); then
///        ArcaneBitDynArray: a write phase through visit(), rechunk_to() every size.
template <typename Q>
void run_bits(Q queue)
{
    namespace sa         = shrink_array;
    using A              = sa::ArcaneBitArray<1024>;
    const std::int64_t n = (1L << 18) + 45; // the last chunk ends inside a word
    const std::int64_t S = A::chunk_size();
    std::printf("[ArcaneBitArray<1024>] n=%lld\n", static_cast<long long>(n));
    char              line[160];
    A                 a(n);
    std::vector<char> m(static_cast<std::size_t>(n), 0);
    {
        const auto w = a.write(queue);
        loop(queue, 0, n,
             [=] ARCCORE_HOST_DEVICE(std::int64_t i)
             {
                 if ((i / S) % 4 != 3) // a quarter of the chunks stay compressed
                 {
                     w(i) = sa::Bit((i * 7 + i / 5) % 3 == 0);
                 }
             });
        a.end_write(queue);
        for (std::int64_t i = 0; i < n; ++i)
        {
            if ((i / S) % 4 != 3)
            {
                m[static_cast<std::size_t>(i)] = static_cast<char>((i * 7 + i / 5) % 3 == 0);
            }
        }
    }
    std::snprintf(line, sizeof line, "w(i) = b by consecutive threads: %ld wrong", bits_wrong(a.to_host(queue), m));
    expect(bits_wrong(a.to_host(queue), m) == 0, line);
    {
        const auto w = a.write(queue);
        loop(queue, 0, (n + 2) / 3, [=] ARCCORE_HOST_DEVICE(std::int64_t k) { w(3 * k) ^= true; });
        a.end_write(queue);
        for (std::int64_t i = 0; i < n; i += 3)
        {
            m[static_cast<std::size_t>(i)] = static_cast<char>(m[static_cast<std::size_t>(i)] == 0);
        }
    }
    std::snprintf(line, sizeof line, "w(i) ^= true on every third element: %ld wrong",
                  bits_wrong(a.to_host(queue), m));
    expect(bits_wrong(a.to_host(queue), m) == 0, line);
    a.parallel_for_chunks(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { return sa::Bit((i / S) % 8 < 4); });
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = static_cast<char>((i / S) % 8 < 4);
    }
    (void)a.compress(queue);
    std::snprintf(line, sizeof line, "whole chunks of true / false, compress(): %llu chunks hold a buffer, %ld wrong",
                  a.materialised(), bits_wrong(a.to_host(queue), m));
    expect(a.materialised() == 0 && bits_wrong(a.to_host(queue), m) == 0, line);
    {
        const auto w = a.write(queue);
        loop(queue, 0, n / S, [=] ARCCORE_HOST_DEVICE(std::int64_t c) { w(c * S + 17) ^= true; });
        a.end_write(queue);
        for (std::int64_t c = 0; c < n / S; ++c)
        {
            const auto i = static_cast<std::size_t>(c * S + 17);
            m[i]         = static_cast<char>(m[i] == 0);
        }
    }
    (void)a.compress(queue);
    const auto image = a.image(queue);
    A          b(image.state);
    std::snprintf(line, sizeof line, "one stray bit per chunk, A(image().state): %llu/%llu chunks, %ld wrong",
                  b.materialised(), a.materialised(), bits_wrong(b.to_host(queue), m));
    expect(b.materialised() == a.materialised() && a.materialised() == static_cast<unsigned long long>(n / S) &&
               bits_wrong(b.to_host(queue), m) == 0,
           line);

    using D               = sa::ArcaneBitDynArray;
    const std::int64_t nd = 64 * 1024 + 5;
    D                  d(nd, 256);
    std::vector<char>  md(static_cast<std::size_t>(nd));
    for (std::int64_t i = 0; i < nd; ++i)
    {
        md[static_cast<std::size_t>(i)] = static_cast<char>((i / 64) % 3 == 0);
    }
    d.visit(WriteBitBlocks<Q>{queue, nd});
    (void)d.compress(queue);
    bool kept = bits_wrong(d.to_host(queue), md) == 0;
    for (const unsigned int sz : D::sizes)
    {
        d.rechunk_to(queue, sz);
        kept = kept && d.chunk_size() == sz && bits_wrong(d.to_host(queue), md) == 0;
    }
    expect(kept, "ArcaneBitDynArray: visit(), rechunk_to() 256 to 2048, the elements kept");
}

/// @brief The hybrid mode through the facade: an Array in shared memory, written by a command,
///        read and written on the host (host_view, host_writer), read back.
template <typename Q>
void run_hybrid(Q queue)
{
    namespace sa         = shrink_array;
    using A              = sa::zero_any::ArcaneArray<double, 256>;
    const std::int64_t n = 40 * 256 + 3;
    std::printf("[hybrid: zero_any::ArcaneArray<double, 256> in shared memory] n=%lld\n", static_cast<long long>(n));
    A                   a(n, sd::Memory::shared);
    std::vector<double> m(static_cast<std::size_t>(n), 0.0);
    {
        const auto w = a.write(queue);
        loop(queue, 0, n, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { if (i % 3 == 0) { w(i) = 2.0; } });
        a.end_write(queue);
    }
    for (std::int64_t i = 0; i < n; i += 3)
    {
        m[static_cast<std::size_t>(i)] = 2.0;
    }
    const auto r   = a.host_view(queue);
    long       bad = 0;
    for (std::int64_t i = 0; i < n; ++i)
    {
        bad += r(i) == m[static_cast<std::size_t>(i)] ? 0 : 1;
    }
    const auto w = a.host_writer(queue);
    for (std::int64_t i = 1; i < n; i += 7)
    {
        w.assign(i, 5.0);
        m[static_cast<std::size_t>(i)] = 5.0;
    }
    a.end_host_write();
    (void)a.compress(queue);
    expect(a.memory() == sd::Memory::shared && bad == 0 && a.to_host(queue) == m,
           "an Arcane write phase read on the host, host writes read back by the device");
}

void run_all()
{
    using namespace Arcane;
    using namespace Arcane::Accelerator;
    StandaloneAcceleratorMng launcher(ArcaneLauncher::createStandaloneAcceleratorMng());
    IAcceleratorMng*         acc_mng = launcher.acceleratorMng();
    auto                     queue   = acc_mng->defaultQueue();

    run<256, sd::Variant::zero_any>(queue, (1L << 20) + 77, 1L << 10, "small arena, tail chunk");
    run<1024, sd::Variant::zero_any>(queue, (1L << 20) + 77, (1L << 10) + 1, "roomy arena, tail chunk");
    run<256, sd::Variant::zero>(queue, (1L << 20) + 77, 1L << 10, "small arena, tail chunk");
    run<1024, sd::Variant::zero>(queue, (1L << 20) + 77, (1L << 10) + 1, "roomy arena, tail chunk");
    namespace sa = shrink_array;
    static_assert(std::is_same_v<sa::zero_any::ArcaneArray<double, 256>, sc::Array<double, 256, sd::Variant::zero_any>>,
                  "the per-variant names are the facade");
    run_steps<256, sd::Variant::zero_any>(queue, "zero_any");
    run_steps<1024, sd::Variant::zero>(queue, "zero");
    run_alias<sa::zero::ArcaneArray<double>>(queue, "zero");
    run_alias<sa::zero_any::ArcaneArray<double>>(queue, "zero_any");
    run_alias<sa::zero_or_value::ArcaneArray<double>>(queue, "zero_or_value");
    run_alias<sa::zero_any::ArcaneArray<double, 256>>(queue, "zero_any");
    run_pattern(queue);
    run_ranges(queue);
    run_resize(queue);
    run_settings_kept(queue);
    run_dyn(queue);
    run_hybrid(queue);
    run_bits(queue);

    // A host queue: write() refuses it before any command touches device memory.
    std::printf("[a Sequential queue]\n");
    {
        Runner                       runner(eExecutionPolicy::Sequential);
        RunQueue                     host_queue = makeQueue(runner);
        sa::zero_any::ArcaneArray<double> a(1 << 12);
        bool                         refused = false;
        try
        {
            (void)a.write(host_queue);
        }
        catch (const std::runtime_error&)
        {
            refused = true;
        }
        expect(refused, "write() on a Sequential queue throws");
    }
}

} // namespace

int main(int argc, char* argv[])
{
    std::printf("arcane_validation: the Arcane facade against a host mirror\n");
    auto func = [&] {
        Arcane::ArcaneLauncher::init(Arcane::CommandLineArguments(&argc, &argv));
        run_all();
    };
    const int caught = Arcane::arcaneCallFunctionAndCatchException(func);
    if (caught != 0)
    {
        std::printf("arcane_validation: an exception was caught\n");
        return caught;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
