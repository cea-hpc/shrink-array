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
 * @file kokkos_validation.cu
 * @brief The Kokkos facade (chunk/device/kokkos_adaptor.h) against a host mirror: every
 *        phase written by Kokkos kernels through the facade only, read back by a Kokkos
 *        kernel, compared element by element.
 *
 * @details Built with -DCHUNK_DEVICE_KOKKOS=ON (Kokkos fetched, compiled for CUDA or HIP as a
 *          CMake language). For S = 256 and 1024, the zero_any and the zero variants, a
 *          partial last chunk: scattered `w(i) = v` in two kernels before one end_write();
 *          `w(i) += 1.5` twice by the owner thread; parallel_for_chunks over a range; a write
 *          of zeros over half the array, then compress() (its folds against the host model);
 *          a parallel_reduce over read(); one phase over two arrays ended by one
 *          end_write(a, b) (one wait for both, device::finish_all). Then the facade under the
 *          variants' names (zero::KokkosArray, zero_any::KokkosArray, zero_or_value::KokkosArray):
 *          Array(n), a write phase, compress() by each variant's rule, set_second_value(),
 *          written_chunk_count() and stats(); then Array(image().state), assign(state) and
 *          to_host() against the mirror. Last, pattern::KokkosArray<int>: a connectivity
 *          written in a Kokkos kernel, compressed to motif chunks of one motif, read back,
 *          Array(image().state) keeping them. Then the range operations (fill_range,
 *          copy_range, transform_range(s), read_range) with Kokkos::Views and two facade arrays,
 *          and the sizing (resize, reserve, shrink_to_fit, clear); CompressOnly through the
 *          zero_any facades (an unlisted constant stays materialised); KokkosDynArray (analyze,
 *          rechunk_to, adapt, a write phase through visit(), one end_write() and one
 *          compress() over three DynArrays); the hybrid mode (an Array in
 *          shared memory, host_view and host_writer); KokkosBitArray and KokkosBitDynArray (bools
 *          packed 32 to a word: scattered writes, `^=`, folds to false and true, the conversion,
 *          rechunk_to()).
 */

#include <algorithm>   // std::fill
#include <cstdint>     // std::int64_t
#include <cstdio>      // std::printf, std::snprintf
#include <cstring>     // std::memcmp
#include <exception>   // std::exception
#include <type_traits> // std::is_same_v
#include <vector>      // std::vector

#include <Kokkos_Core.hpp> // Kokkos::View, parallel_for, parallel_reduce, deep_copy

#include "chunk/device/bit_array.h"      // DeviceBitArray (buffer_bytes)
#include "chunk/device/kokkos_adaptor.h" // device::kokkos::Array, KokkosBitArray

namespace sd = shrink_array::device;
namespace sk = shrink_array::device::kokkos;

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
KOKKOS_INLINE_FUNCTION std::int64_t permuted(std::int64_t k, std::int64_t n)
{
    return static_cast<std::int64_t>((static_cast<unsigned long long>(k) * 2654435761ULL) %
                                     static_cast<unsigned long long>(n));
}

/// @brief The value written to element i in round r: repeats of 0.0, -0.0 and 2.5, or varied.
KOKKOS_INLINE_FUNCTION double value_of(std::int64_t i, int r)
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

/// @brief Every element against the mirror, read by a Kokkos kernel through read().
template <typename A>
void check(const A& a, const std::vector<double>& mirror, const char* what)
{
    const std::int64_t    n = a.size();
    Kokkos::View<double*> out("out", n);
    const auto            r = a.read();
    Kokkos::parallel_for("read back", n, KOKKOS_LAMBDA(std::int64_t i) { out(i) = r(i); });
    const auto h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    long       wrong = 0;
    for (std::int64_t i = 0; i < n; ++i)
    {
        wrong += same_bits(h(i), mirror[static_cast<std::size_t>(i)]) ? 0 : 1;
    }
    char line[160];
    std::snprintf(line, sizeof line, "%s: %ld wrong", what, wrong);
    expect(wrong == 0, line);
}

template <unsigned int S, sd::Variant V>
void run(std::int64_t n, unsigned long long arena_buffers, const char* label)
{
    constexpr bool zero = V == sd::Variant::zero;
    std::printf("[%s%s] S=%u n=%lld arena=%llu\n", zero ? "zero, " : "", label, S, static_cast<long long>(n),
                arena_buffers);
    // An append-buffer of n entries: the small arenas send most writes there.
    sk::Array<double, S, V> a(n, arena_buffers, 0.0, static_cast<unsigned long long>(n));
    std::vector<double>     mirror(static_cast<std::size_t>(n), 0.0);

    // 1. Scattered writes, a permutation of a third of the elements, in two kernels.
    {
        const std::int64_t m = n / 3;
        const auto         w = a.write();
        Kokkos::parallel_for(
            "scatter 1", m / 2, KOKKOS_LAMBDA(std::int64_t k) {
                const std::int64_t i = permuted(k, n);
                w(i)                 = value_of(i, 1);
            });
        Kokkos::parallel_for(
            "scatter 2", Kokkos::RangePolicy<>(m / 2, m), KOKKOS_LAMBDA(std::int64_t k) {
                const std::int64_t i = permuted(k, n);
                w(i)                 = value_of(i, 1);
            });
        a.end_write();
        for (std::int64_t k = 0; k < m; ++k)
        {
            const std::int64_t i                = permuted(k, n);
            mirror[static_cast<std::size_t>(i)] = value_of(i, 1);
        }
        check(a, mirror, "scattered w(i) = v, two kernels, one end_write()");
    }

    // 2. w(i) += 1.5, twice, by the thread that owns i.
    {
        const auto w = a.write();
        Kokkos::parallel_for(
            "add", n, KOKKOS_LAMBDA(std::int64_t i) {
                w(i) += 1.5;
                w(i) += 1.5;
            });
        a.end_write();
        for (auto& x : mirror)
        {
            x = x + 1.5 + 1.5;
        }
        check(a, mirror, "w(i) += 1.5 twice");
    }

    // 3. The chunk-aligned path over a range.
    {
        const std::int64_t lo = n / 5, hi = n - n / 7;
        a.parallel_for_chunks(lo, hi, KOKKOS_LAMBDA(std::int64_t i) { return value_of(i, 3); });
        for (std::int64_t i = lo; i < hi; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = value_of(i, 3);
        }
        check(a, mirror, "parallel_for_chunks over a range");
    }

    // 4. Zeros over the first half by w(i) = 0.0, then compress(): the chunks of the first
    //    half that hold only zeros fold back (in both variants; 2.5 chunks do not exist here).
    {
        const std::int64_t half = n / 2;
        const auto         w    = a.write();
        Kokkos::parallel_for("zeros", half, KOKKOS_LAMBDA(std::int64_t i) { w(i) = 0.0; });
        a.end_write();
        for (std::int64_t i = 0; i < half; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = 0.0;
        }
        const unsigned long long before = a.materialised();
        unsigned long long       folds  = 0;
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
        const unsigned long long got = a.compress();
        char                     line[160];
        std::snprintf(line, sizeof line, "compress(): %llu folded of %llu materialised, %llu expected", got, before,
                      folds);
        expect(got == folds, line);
        check(a, mirror, "after compress()");
    }

    // 5. A reduction over read().
    {
        const auto r   = a.read();
        double     sum = 0;
        Kokkos::parallel_reduce("sum", n, KOKKOS_LAMBDA(std::int64_t i, double& s) { s += r(i); }, sum);
        double want = 0;
        for (const double x : mirror)
        {
            want += x;
        }
        char line[160];
        std::snprintf(line, sizeof line, "parallel_reduce over read(): %.6g, %.6g expected", sum, want);
        expect(sum == want || (sum - want) * (sum - want) <= 1e-18 * want * want, line);
        std::printf("  %zu bytes held (%llu materialised chunks; %zu of them tables), %zu bytes of arena\n", a.bytes(),
                    a.materialised(), a.table_bytes(), a.arena_bytes());
    }

    // 6. One phase over a and a second array, ended by one end_write(a, b).
    {
        sk::Array<double, S, V> b(n, arena_buffers, 0.0, static_cast<unsigned long long>(n));
        std::vector<double>     mirror_b(static_cast<std::size_t>(n), 0.0);
        const std::int64_t      m  = n / 4;
        const auto              wa = a.write();
        const auto              wb = b.write();
        Kokkos::parallel_for(
            "two arrays", m, KOKKOS_LAMBDA(std::int64_t k) {
                const std::int64_t i = permuted(k, n);
                wa(i)                = value_of(i, 6);
                wb(n - 1 - i)        = value_of(i, 7);
            });
        sk::end_write(a, b);
        for (std::int64_t k = 0; k < m; ++k)
        {
            const std::int64_t i                          = permuted(k, n);
            mirror[static_cast<std::size_t>(i)]           = value_of(i, 6);
            mirror_b[static_cast<std::size_t>(n - 1 - i)] = value_of(i, 7);
        }
        check(a, mirror, "end_write(a, b): a");
        check(b, mirror_b, "end_write(a, b): b");
    }
}

/// @brief Chunks of @p mirror that compress() leaves materialised: not one value it folds to.
template <unsigned int S, sd::Variant V>
unsigned long long kept_chunks(const std::vector<double>& mirror, double second)
{
    const auto         n    = static_cast<std::int64_t>(mirror.size());
    unsigned long long kept = 0;
    for (std::int64_t c = 0; c * S < n; ++c)
    {
        const std::int64_t e    = (c + 1) * S < n ? (c + 1) * S : n;
        const double       head = mirror[static_cast<std::size_t>(c * S)];
        bool               all  = V == sd::Variant::zero            ? same_bits(head, 0.0)
                                  : V == sd::Variant::zero_or_value ? same_bits(head, 0.0) || same_bits(head, second)
                                                                    : true;
        for (std::int64_t i = c * S; i < e && all; ++i)
        {
            all = same_bits(mirror[static_cast<std::size_t>(i)], head);
        }
        kept += all ? 0 : 1;
    }
    return kept;
}

/// @brief parallel_for_in_steps and compress_range: the values, the chunks each slice's
///        compression folds (its own only), the edge cases of the steps, and the arena a
///        whole-array write in steps holds against the array's flat bytes.
template <unsigned int S, sd::Variant V>
void run_steps(const char* label)
{
    const std::int64_t n    = (1L << 20) + 77;
    const double       fold = V == sd::Variant::zero ? 0.0 : 2.5; // a value the variant folds to
    std::printf("[steps, %s] S=%u n=%lld\n", label, S, static_cast<long long>(n));
    sk::Array<double, S, V> a(n, 64, 0.0, static_cast<unsigned long long>(n));
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(fold);
    }
    std::vector<double> mirror(static_cast<std::size_t>(n), 0.0);
    char                line[160];

    // 1. Every element varied, in 8 steps.
    a.parallel_for_in_steps(
        0, n, 8, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) = value_of(i, 1); });
    for (std::int64_t i = 0; i < n; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = value_of(i, 1);
    }
    check(a, mirror, "parallel_for_in_steps, 8 steps, varied values");

    // 2. The fold value over an unaligned range in 16 steps: the chunks inside it fold, each
    //    by its own slice's compression; materialised() = the chunks the mirror keeps.
    const std::int64_t lo = n / 9 + 3, hi = n - n / 11;
    a.parallel_for_in_steps(
        lo, hi, 16, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) = fold; });
    for (std::int64_t i = lo; i < hi; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = fold;
    }
    check(a, mirror, "parallel_for_in_steps, 16 steps, unaligned range");
    {
        const unsigned long long want = kept_chunks<S, V>(mirror, fold);
        std::snprintf(line, sizeof line, "after the steps: %llu materialised, %llu expected", a.materialised(), want);
        expect(a.materialised() == want, line);
    }

    // 3. Read-modify-write through w, more steps than chunks (a chunk per step), unaligned.
    a.parallel_for_in_steps(
        5, 7 * S + 9, 1L << 30, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) += 1.0; });
    for (std::int64_t i = 5; i < 7 * S + 9; ++i)
    {
        mirror[static_cast<std::size_t>(i)] += 1.0;
    }
    check(a, mirror, "w(i) += 1.0, a chunk per step");

    // 4. Nothing to do: an empty range, a reversed one; steps = 0 is one step.
    a.parallel_for_in_steps(
        100, 100, 4, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) = -1.0; });
    a.parallel_for_in_steps(
        200, 100, 4, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) = -1.0; });
    a.parallel_for_in_steps(
        n - 3, n + 50, 0, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) = 7.0; });
    for (std::int64_t i = n - 3; i < n; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = 7.0;
    }
    check(a, mirror, "empty and reversed ranges, steps = 0, hi past size()");

    // 5. compress_range folds its own chunks only: the fold value everywhere by one ordinary
    //    phase, then compress_range over [S + 1, 4 S + 1) (chunks 1 to 4), then compress().
    {
        const auto w = a.write();
        Kokkos::parallel_for("fold everywhere", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = fold; });
        a.end_write();
        std::fill(mirror.begin(), mirror.end(), fold);
        const unsigned long long before = a.materialised();
        const unsigned long long got    = a.compress_range(S + 1, 4 * S + 1);
        const unsigned long long rest   = a.compress();
        std::snprintf(line, sizeof line, "compress_range: %llu folded (4 expected), then compress() %llu of %llu", got,
                      rest, before);
        expect(got == 4 && got + rest == before && a.materialised() == 0, line);
        check(a, mirror, "after compress_range and compress()");
    }

    // 6. The arena a whole-array write in 16 steps holds, from 64 buffers: about 1.25/16 of
    //    the flat bytes (a slice's demand and a quarter more), well under 2.25/16 (the
    //    headroom grown at end_write(), before the slice's compression gave its buffers back).
    {
        sk::Array<double, S, V> b(n, 64, 0.0, static_cast<unsigned long long>(n));
        if constexpr (V == sd::Variant::zero_or_value)
        {
            b.set_second_value(1.5);
        }
        const double other = V == sd::Variant::zero ? 0.0 : 1.5; // zero: the steps write T{}, nothing to hold
        b.parallel_for_in_steps(
            0, n, 16, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) { w(i) = other; });
        const double flat  = static_cast<double>(n) * sizeof(double);
        const double share = static_cast<double>(b.arena_bytes()) / flat;
        std::snprintf(line, sizeof line,
                      "16 steps from 64 buffers: arena %.1f %% of the flat bytes (<= 11 %%), %llu kept", 100.0 * share,
                      b.materialised());
        expect(share <= 0.11 && b.materialised() == 0, line);
        std::snprintf(line, sizeof line, "16 steps: %llu transient chunks (0 expected)", b.transient_chunks());
        expect(b.transient_chunks() == 0, line);
    }

    // 7. The trap transient_chunks() shows: one ordinary kernel writes every element, the next
    //    compress() folds every chunk back. zero: 1.0 in a first phase, then 0.0 (both before
    //    one compress()); the others: the fold value at once.
    {
        sk::Array<double, S, V> c(n, (static_cast<unsigned long long>(n) + S - 1) / S + 64, 0.0, 1ULL << 20);
        if constexpr (V == sd::Variant::zero_or_value)
        {
            c.set_second_value(fold);
        }
        if constexpr (V == sd::Variant::zero)
        {
            const auto w1 = c.write();
            Kokkos::parallel_for("ones", n, KOKKOS_LAMBDA(std::int64_t i) { w1(i) = 1.0; });
            c.end_write();
        }
        const auto w = c.write();
        Kokkos::parallel_for("whole", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = fold; });
        c.end_write();
        const unsigned long long folded = c.compress();
        const unsigned long long chunks = (static_cast<unsigned long long>(n) + S - 1) / S;
        std::snprintf(line, sizeof line, "one kernel: %llu transient of %llu folded (%llu chunks)",
                      c.transient_chunks(), folded, chunks);
        expect(folded == chunks && c.transient_chunks() == chunks, line);
        // A second pass finds nothing transient: the counts are per compression.
        (void)c.compress();
        expect(c.transient_chunks() == chunks, "a second compress() adds nothing");
    }
}

/// @brief The facade under the variants' names (zero::KokkosArray, ...): Array(n) with the
///        default arena, a Kokkos write phase, compress() by the variant's rule (a value 3
///        everywhere folds in zero_any, in zero_or_value once 3 is the second value, never in
///        zero), read back.
/// @brief parallel_for_in_steps past index 2^31 - 1: a slice is launched with its absolute
///        bounds, which a RangePolicy of the device's 32-bit index type refused
///        (Kokkos::abort, "RangePolicy bound type error"). An array of 2^31 + 2 S + 5 zeros
///        stays compressed (chunk metadata only); the steps write the chunks around 2^31.
void run_steps_past_int32()
{
    constexpr unsigned int S  = 1024;
    constexpr auto         V  = sd::Variant::zero;
    const std::int64_t     n  = (std::int64_t{1} << 31) + 2 * S + 5;
    const std::int64_t     lo = (std::int64_t{1} << 31) - S - 3; // the slices straddle 2^31
    std::printf("[steps past 2^31] S=%u n=%lld\n", S, static_cast<long long>(n));
    sk::Array<double, S, V> a(n, 8, 0.0, 4 * S);
    a.parallel_for_in_steps(
        lo, n, 4, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, std::int64_t i) {
            w(i) = 1.0 + static_cast<double>(i % 7);
        });
    // Read back from a chunk before lo, with a 64-bit index (the read kernel's own bounds
    // are past 2^31 too).
    const std::int64_t                                   first = lo - lo % S - S;
    Kokkos::View<double*>                                out("out", n - first);
    const auto                                           r = a.read();
    Kokkos::RangePolicy<Kokkos::IndexType<std::int64_t>> policy(first, n);
    Kokkos::parallel_for("read back past 2^31", policy, KOKKOS_LAMBDA(std::int64_t i) { out(i - first) = r(i); });
    const auto h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    long       wrong = 0;
    for (std::int64_t i = first; i < n; ++i)
    {
        const double want = i < lo ? 0.0 : 1.0 + static_cast<double>(i % 7);
        wrong += same_bits(h(i - first), want) ? 0 : 1;
    }
    char line[160];
    std::snprintf(line, sizeof line, "steps over [2^31 - S - 3, n): %ld wrong", wrong);
    expect(wrong == 0, line);
    const auto want_chunks = static_cast<unsigned long long>((n - 1) / S - lo / S + 1);
    std::snprintf(line, sizeof line, "%llu materialised, %llu expected (the written chunks)", a.materialised(),
                  want_chunks);
    expect(a.materialised() == want_chunks, line);
}

template <typename A>
void run_alias(const char* name)
{
    constexpr auto     V = A::variant;
    const std::int64_t n = (1L << 18) + 77;
    std::printf("[%s::KokkosArray, S=%u] n=%lld\n", name, A::chunk_size(), static_cast<long long>(n));
    A                   a(n);
    std::vector<double> mirror(static_cast<std::size_t>(n), 3.0);
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(3.0);
        expect(a.second_value() == 3.0, "set_second_value(3.0), second_value()");
    }
    {
        const auto w = a.write();
        Kokkos::parallel_for("alias: 3 everywhere", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = 3.0; });
        a.end_write();
    }
    (void)a.compress();
    const auto chunks   = static_cast<unsigned long long>((n + A::chunk_size() - 1) / A::chunk_size());
    const auto expected = V == sd::Variant::zero ? chunks : 0ULL;
    char       line[160];
    std::snprintf(line, sizeof line, "3 everywhere, compress(): %llu/%llu chunks hold a buffer (expected %llu)",
                  a.materialised(), chunks, expected);
    expect(a.materialised() == expected, line);
    expect(a.written_chunk_count() == a.materialised(), "written_chunk_count() == materialised()");
    expect(a.stats() == 100.0 * static_cast<double>(expected) / static_cast<double>(chunks), "stats()");
    check(a, mirror, "read back");

    // The conversion: a ramp on every eighth chunk, compress(), image(), A(image().state),
    // assign(state) onto a third array, to_host() of each against the mirror.
    {
        const std::int64_t S = A::chunk_size();
        const auto         w = a.write();
        Kokkos::parallel_for(
            "alias: a ramp every eighth chunk", n, KOKKOS_LAMBDA(std::int64_t i) {
                if ((i / S) % 8 == 0)
                {
                    w(i) = 0.5 * static_cast<double>(i % 97);
                }
            });
        a.end_write();
        for (std::int64_t i = 0; i < n; ++i)
        {
            if ((i / S) % 8 == 0)
            {
                mirror[static_cast<std::size_t>(i)] = 0.5 * static_cast<double>(i % 97);
            }
        }
    }
    (void)a.compress();
    const auto image = a.image();
    A          b(image.state);
    std::snprintf(line, sizeof line, "A(image().state): %llu chunks hold a buffer, as the source (%llu)",
                  b.materialised(), a.materialised());
    expect(b.materialised() == a.materialised(), line);
    check(b, mirror, "A(image().state) read back");
    A c(n);
    c.assign(image.state);
    check(c, mirror, "assign(image().state) read back");
    expect(a.to_host() == mirror && b.to_host() == mirror, "to_host() of the source and the copy");
}

/// @brief Entry @p e of a hexahedral connectivity, rows of 32 cells (a chunk of 256 entries):
///        every whole chunk is the first one plus an offset (past the mesh: more planes).
KOKKOS_INLINE_FUNCTION int hex_entry(std::int64_t e)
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

/// @brief pattern::KokkosArray<int>: a connectivity written in a Kokkos kernel; compress()
///        makes every whole chunk a motif chunk of one motif (the partial last one keeps its
///        buffer); read back by a Kokkos kernel; A(image().state) keeps the motif chunks.
void run_pattern()
{
    using A              = shrink_array::pattern::KokkosArray<int, 256>;
    const std::int64_t n = (8 * 32 * 16 * 8) + 100;
    std::printf("[pattern::KokkosArray<int>, S=%u] n=%lld\n", A::chunk_size(), static_cast<long long>(n));
    static_assert(std::is_same_v<A, sk::Array<int, 256, sd::Variant::pattern>>, "the per-variant name is the facade");
    A                a(n);
    std::vector<int> mirror(static_cast<std::size_t>(n));
    for (std::int64_t e = 0; e < n; ++e)
    {
        mirror[static_cast<std::size_t>(e)] = hex_entry(e);
    }
    {
        const auto w = a.write();
        Kokkos::parallel_for("pattern: connectivity", n, KOKKOS_LAMBDA(std::int64_t e) { w(e) = hex_entry(e); });
        a.end_write();
    }
    (void)a.compress();
    char line[160];
    std::snprintf(line, sizeof line, "compress(): %llu chunk(s) hold a buffer (1), %d motif(s) (1)", a.materialised(),
                  a.motif_count());
    expect(a.materialised() == 1 && a.motif_count() == 1, line);
    {
        Kokkos::View<int*> out("out", n);
        const auto         r = a.read();
        Kokkos::parallel_for("pattern: read back", n, KOKKOS_LAMBDA(std::int64_t i) { out(i) = r(i); });
        const auto h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
        long       wrong = 0;
        for (std::int64_t i = 0; i < n; ++i)
        {
            wrong += h(i) == mirror[static_cast<std::size_t>(i)] ? 0 : 1;
        }
        std::snprintf(line, sizeof line, "read back in a Kokkos kernel: %ld wrong", wrong);
        expect(wrong == 0, line);
    }
    // The buffers and descriptors: the tables (a fixed part, the spare slots, the append-buffer)
    // outweigh an array this small, they are printed apart.
    const std::size_t held = a.bytes() - a.table_bytes();
    std::snprintf(line, sizeof line, "bytes() - table_bytes(): %zu, under a tenth of the flat array's %zu (tables %zu)",
                  held, static_cast<std::size_t>(n) * sizeof(int), a.table_bytes());
    expect(held * 10 < static_cast<std::size_t>(n) * sizeof(int), line);
    A b(a.image().state);
    std::snprintf(line, sizeof line, "A(image().state): %llu chunk(s) hold a buffer, %d motif(s)", b.materialised(),
                  b.motif_count());
    expect(b.materialised() == 1 && b.motif_count() == 1 && b.to_host() == mirror, line);
}

/// @brief The range operations of the facade (chunk/device/range_ops.h through
///        kokkos_adaptor.h): fill_range, copy_range from a Kokkos::View and from another
///        facade array of another variant and chunk size, transform_range with a
///        KOKKOS_LAMBDA, transform_ranges in place over the array, another one and a View,
///        read_range into a View; each against the mirror.
void run_ranges()
{
    namespace sa         = shrink_array;
    using A              = sa::zero_any::KokkosArray<double, 256>;
    using B              = sa::zero::KokkosArray<double, 1024>;
    const std::int64_t n = 300 * 256 + 19;
    std::printf("[range operations: zero_any::KokkosArray<double, 256>, zero::KokkosArray<double, 1024>] n=%lld\n",
                static_cast<long long>(n));
    char                  line[160];
    A                     a(n);
    B                     b(n);
    std::vector<double>   am(static_cast<std::size_t>(n), 0.0);
    std::vector<double>   bm(static_cast<std::size_t>(n), 0.0);
    std::vector<double>   ramp(static_cast<std::size_t>(n));
    Kokkos::View<double*> src("src", n);
    Kokkos::parallel_for(
        "ranges: ramp", n, KOKKOS_LAMBDA(std::int64_t i) { src(i) = static_cast<double>(1 + i % 11); });
    for (std::int64_t i = 0; i < n; ++i)
    {
        ramp[static_cast<std::size_t>(i)] = static_cast<double>(1 + i % 11);
    }

    sk::fill_range(a, 256 + 3, 200 * 256 + 1, 5.0); // whole chunks 2 .. 199
    std::fill(am.begin() + 256 + 3, am.begin() + 200 * 256 + 1, 5.0);
    std::snprintf(line, sizeof line, "fill_range(5.0): %llu chunk(s) hold a buffer (2: the partial ones)",
                  a.materialised());
    expect(a.to_host() == am && a.materialised() == 2, line);

    sk::copy_range(a, 1000, 9000, src);
    for (std::int64_t i = 1000; i < 9000; ++i)
    {
        am[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i - 1000)];
    }
    sk::transform_range(a, 20000, 30000, src, KOKKOS_LAMBDA(double x) { return 2.0 * x + 1.0; });
    for (std::int64_t i = 20000; i < 30000; ++i)
    {
        am[static_cast<std::size_t>(i)] = 2.0 * ramp[static_cast<std::size_t>(i - 20000)] + 1.0;
    }
    expect(a.to_host() == am, "copy_range from a Kokkos::View, transform_range with a KOKKOS_LAMBDA");

    sk::copy_range(b, 500, n - 500, a, 300);
    for (std::int64_t i = 500; i < n - 500; ++i)
    {
        bm[static_cast<std::size_t>(i)] = am[static_cast<std::size_t>(i - 200)];
    }
    expect(b.to_host() == bm, "copy_range from another facade array (zero_any, S=256 into zero, S=1024)");

    sk::transform_ranges(a, 0, n, KOKKOS_LAMBDA(double x, double y, double z) { return x + y - z; }, a, b, src);
    for (std::size_t i = 0; i < am.size(); ++i)
    {
        am[i] = am[i] + bm[i] - ramp[i];
    }
    expect(a.to_host() == am, "transform_ranges in place: the array, another facade array, a Kokkos::View");

    Kokkos::View<double*> out("out", 4000);
    sk::read_range(a, 7000, 11000, out);
    const auto h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    long       wrong = 0;
    for (std::int64_t i = 0; i < 4000; ++i)
    {
        wrong += h(i) == am[static_cast<std::size_t>(7000 + i)] ? 0 : 1;
    }
    std::snprintf(line, sizeof line, "read_range into a Kokkos::View: %ld wrong", wrong);
    expect(wrong == 0, line);
}

/// @brief The sizing of the facade: resize(n, v), reserve, shrink_to_fit, clear, capacity,
///        empty, against a mirror resized as a std::vector.
/// @brief zero_any::KokkosArray(n, CompressOnly{...}) and KokkosDynArray's: the list through
///        the facades (device::Array(n, CompressOnly), set_compress_only, compress_only_values).
void run_compress_only()
{
    namespace sa              = shrink_array;
    using A                   = sa::zero_any::KokkosArray<double, 256>;
    using D                   = sa::zero_any::KokkosDynArray<double>;
    const std::int64_t n      = 40 * 256 + 7;
    const auto         chunks = static_cast<unsigned long long>((n + 255) / 256);
    std::printf("[CompressOnly: zero_any::KokkosArray<double, 256>, KokkosDynArray<double>] n=%lld\n",
                static_cast<long long>(n));
    A a(n, sa::CompressOnly{5.0, -2.0});
    expect(a.compress_only_values().size() == 2, "KokkosArray(n, CompressOnly{5.0, -2.0}): the list");
    sk::fill_range(a, 0, n, 7.0);
    (void)a.compress();
    expect(a.materialised() == chunks, "fill_range(7.0): unlisted, every chunk holds a buffer");
    sk::fill_range(a, 0, n, 5.0);
    (void)a.compress();
    expect(a.materialised() == 0, "fill_range(5.0): listed, every chunk folds");
    a.set_compress_only(std::vector<double>{});
    expect(a.compress_only_values().empty(), "set_compress_only({}): plain zero_any");
    D d(n, sa::CompressOnly{3.0}, 256);
    d.rechunk_to(1024);
    expect(d.compress_only_values().size() == 1 && d.compress_only_values()[0] == 3.0,
           "KokkosDynArray(n, CompressOnly{3.0}, 256): the list kept by rechunk_to(1024)");
}

/// @brief set_chunk_size() and assign() at another chunk size build a new array: the second
///        value (zero_or_value) and the CompressOnly list (zero_any) go with it, as in
///        device::DynArray (device_rechunk_validation, "settings kept"). Each is checked by its
///        value and by what a compression then folds: a whole array at 2.5 folds to a second
///        value of 2.5; one at 7.0, outside the list {2.5}, stays materialised.
void run_settings_kept()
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
        using D = sa::zero_or_value::KokkosDynArray<double>;
        D e(0, 256);
        e.set_second_value(2.5);
        const bool moved = e.set_chunk_size(1024);
        e.resize(n);
        sk::fill_range(e, 0, n, 2.5);
        (void)e.compress();
        std::snprintf(line, sizeof line, "zero_or_value, set_chunk_size(): second value %g, %llu materialised (0)",
                      e.second_value(), e.materialised());
        expect(moved && e.chunk_size() == 1024 && e.second_value() == 2.5 && e.materialised() == 0, line);

        D a(n, 256);
        a.set_second_value(2.5);
        a.assign(zeros);
        sk::fill_range(a, 0, n, 2.5);
        (void)a.compress();
        std::snprintf(line, sizeof line,
                      "zero_or_value, assign() at 1024 from 256: second value %g, %llu materialised (0)",
                      a.second_value(), a.materialised());
        expect(a.chunk_size() == 1024 && a.second_value() == 2.5 && a.materialised() == 0, line);
    }
    {
        using D           = sa::zero_any::KokkosDynArray<double>;
        const auto listed = [](const D& x)
        { return x.compress_only_values().size() == 1 && x.compress_only_values()[0] == 2.5; };
        constexpr unsigned long long chunks = n / 1024;
        D                            e(0, sa::CompressOnly{2.5}, 256);
        const bool                   moved = e.set_chunk_size(1024);
        e.resize(n);
        sk::fill_range(e, 0, n, 7.0);
        (void)e.compress();
        std::snprintf(line, sizeof line, "zero_any, set_chunk_size(): the list {2.5} kept, %llu materialised (%llu)",
                      e.materialised(), chunks);
        expect(moved && e.chunk_size() == 1024 && listed(e) && e.materialised() == chunks, line);

        D a(n, sa::CompressOnly{2.5}, 256);
        a.assign(zeros);
        sk::fill_range(a, 0, n, 7.0);
        (void)a.compress();
        std::snprintf(line, sizeof line, "zero_any, assign() at 1024 from 256: the list kept, %llu materialised (%llu)",
                      a.materialised(), chunks);
        expect(a.chunk_size() == 1024 && listed(a) && a.materialised() == chunks, line);
    }
}

/// @brief `w(i) = v(i)` between the accesses of two arrays in one phase: the element is read
///        and assigned (facade::Ref's copy assignment; the statement did not compile).
void run_ref_copy()
{
    namespace sa = shrink_array;
    using A      = sa::zero_any::KokkosArray<double, 256>;
    std::printf("[w(i) = v(i): an element assigned from another access]\n");
    const std::int64_t n = 12 * 256 + 9;
    A                  a(n);
    A                  b(n);
    {
        const auto wb = b.write();
        Kokkos::parallel_for("b", n, KOKKOS_LAMBDA(std::int64_t i) { wb(i) = static_cast<double>(1 + i % 11); });
        b.end_write();
    }
    {
        const auto wa = a.write();
        const auto wb = b.write();
        Kokkos::parallel_for("a = b", n, KOKKOS_LAMBDA(std::int64_t i) { wa(i) = wb(i); });
        sk::end_write(a, b);
    }
    expect(a.to_host() == b.to_host() && a.to_host()[5] == 6.0, "wa(i) = wb(i): a reads b");
}

void run_resize()
{
    namespace sa = shrink_array;
    using A      = sa::zero_any::KokkosArray<double, 256>;
    std::printf("[sizing: zero_any::KokkosArray<double, 256>]\n");
    char                line[160];
    A                   a(0);
    std::vector<double> m;
    a.resize(3 * 256 + 5, 2.0);
    m.resize(3 * 256 + 5, 2.0);
    std::snprintf(line, sizeof line, "resize(3S + 5, 2.0): %llu chunk(s) hold a buffer (0)", a.materialised());
    expect(a.to_host() == m && a.materialised() == 0 && !a.empty() && a.capacity() >= 4 * 256, line);
    sa::device::kokkos::fill_range(a, 100, 700, 5.0);
    std::fill(m.begin() + 100, m.begin() + 700, 5.0);
    a.resize(10 * 256 + 1, 1.0);
    m.resize(10 * 256 + 1, 1.0);
    expect(a.to_host() == m, "fill_range, resize(10S + 1, 1.0): the old elements kept, the new ones 1.0");
    a.resize(650);
    m.resize(650);
    a.resize(2000);
    m.resize(2000, 0.0);
    expect(a.to_host() == m, "resize(650) then resize(2000): the cut chunk's tail reads 0.0");
    a.reserve(100 * 256);
    expect(a.capacity() >= 100 * 256 && a.size() == 2000 && a.to_host() == m, "reserve(100S): size, elements kept");
    a.shrink_to_fit();
    std::snprintf(line, sizeof line, "shrink_to_fit(): capacity %lld (8S)", static_cast<long long>(a.capacity()));
    expect(a.capacity() == 8 * 256 && a.to_host() == m, line);
    a.clear();
    expect(a.empty() && a.materialised() == 0 && a.capacity() == 8 * 256, "clear(): empty, no buffer, capacity kept");
}

/// @brief A write phase over the facade Array of a DynArray's moment: w(i) = 1 + (i / 64) % 3
///        (uniform per 64 elements). A named functor: nvcc refuses a KOKKOS_LAMBDA written
///        inside another lambda.
struct WriteBlocks
{
    std::int64_t n;

    template <typename A>
    void operator()(A& x) const
    {
        const auto w = x.write();
        Kokkos::parallel_for(
            "dyn: blocks", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = static_cast<double>(1 + (i / 64) % 3); });
        x.end_write();
    }
};

/// @brief WriteBlocks from @p base, its end_write() left to the caller: one phase over several
///        arrays.
struct WriteBlocksFrom
{
    std::int64_t n;
    double       base;

    template <typename A>
    void operator()(A& x) const
    {
        const auto   w  = x.write();
        const double b0 = base; // not the member: the lambda would capture this
        Kokkos::parallel_for(
            "dyn: blocks from", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = b0 + static_cast<double>((i / 64) % 3); });
    }
};

/// @brief w(i) = 0 below @p m, its end_write() left to the caller.
struct WriteZerosBelow
{
    std::int64_t m;

    template <typename A>
    void operator()(A& x) const
    {
        const auto w = x.write();
        Kokkos::parallel_for("dyn: zeros below", m, KOKKOS_LAMBDA(std::int64_t i) { w(i) = 0.0; });
    }
};

/// @brief The dynamic chunk size of the facade (KokkosDynArray): a write phase through visit(),
///        analyze(), rechunk_to() every size, adapt(), the range operations, between two
///        DynArrays of other chunk sizes.
void run_dyn()
{
    namespace sa         = shrink_array;
    using A              = sa::zero_any::KokkosDynArray<double>;
    const std::int64_t n = 64 * 1024 + 5;
    std::printf("[dynamic chunk size: zero_any::KokkosDynArray<double>] n=%lld\n", static_cast<long long>(n));
    char                line[160];
    A                   a(n, 256);
    std::vector<double> m(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = static_cast<double>(1 + (i / 64) % 3);
    }
    a.visit(WriteBlocks{n});
    (void)a.compress();
    expect(a.chunk_size() == 256 && a.to_host() == m, "a write phase through visit(), compress()");
    const auto rep = a.analyze();
    // Every whole chunk of 256 holds four values; the last one, 5 elements, one.
    std::snprintf(line, sizeof line, "analyze(): %zu rows, at 256 %lld materialised (the %lld whole chunks)",
                  rep.table.size(), static_cast<long long>(rep.table[static_cast<std::size_t>(rep.cur)].mat),
                  static_cast<long long>(n / 256));
    expect(rep.table.size() == 5 && rep.table[static_cast<std::size_t>(rep.cur)].mat == n / 256 &&
               rep.table[0].size == 64 && rep.table[0].mat == 0,
           line);
    bool kept = true;
    for (const unsigned int s : A::sizes)
    {
        a.rechunk_to(s);
        kept = kept && a.chunk_size() == s && a.to_host() == m;
    }
    expect(kept, "rechunk_to() 256, 512, 1024, 2048: the elements kept");
    a.rechunk_to(1024);
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = (i / 64) % 3 == 0 ? 1.0 : 0.0; // a chunk of 64 in 3 non-zero
    }
    Kokkos::View<double*> src("src", n);
    Kokkos::parallel_for("dyn: src", n, KOKKOS_LAMBDA(std::int64_t i) { src(i) = (i / 64) % 3 == 0 ? 1.0 : 0.0; });
    sk::copy_range(a, 0, n, src);
    (void)a.compress();
    const unsigned int s = a.adapt(0.0, 0.0);
    std::snprintf(line, sizeof line, "adapt(0, 0): chunk size %u (the analysis's least memory)", s);
    expect(s == a.analyze().table[static_cast<std::size_t>(a.analyze().best)].size && a.to_host() == m, line);
    A b(n, 512);
    sk::copy_range(b, 0, n, a, 0);
    sk::fill_range(b, 10, 20, 9.0);
    std::fill(m.begin() + 10, m.begin() + 20, 9.0);
    Kokkos::View<double*> out("out", n);
    sk::read_range(b, 0, n, out);
    const auto h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    long       bad = 0;
    for (std::int64_t i = 0; i < n; ++i)
    {
        bad += h(i) == m[static_cast<std::size_t>(i)] ? 0 : 1;
    }
    std::snprintf(line, sizeof line, "copy_range between DynArrays, fill_range, read_range: %ld wrong", bad);
    expect(bad == 0 && b.chunk_size() == 512, line);
    // One phase over two DynArrays of other chunk sizes and b, not written: the kernels first,
    // then one end_write(c, d, b) (facade::finish_all: one wait for the counters, then each
    // array's finish_end()).
    A c(n, 256);
    A d(n, 2048);
    c.visit(WriteBlocksFrom{n, 1.0});
    d.visit(WriteBlocksFrom{n, 4.0});
    sk::end_write(c, d, b);
    std::vector<double> mc(static_cast<std::size_t>(n));
    std::vector<double> md(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        mc[static_cast<std::size_t>(i)] = 1.0 + static_cast<double>((i / 64) % 3);
        md[static_cast<std::size_t>(i)] = 4.0 + static_cast<double>((i / 64) % 3);
    }
    expect(c.to_host() == mc && d.to_host() == md && b.to_host() == m,
           "one end_write(c, d, b) over DynArrays of 256, 2048, 512 (b not written): the elements");
    // One compress(c, d, b) (facade::compress_all, b with nothing to fold): the folds of c2 and
    // d2, the same arrays compressed one by one.
    A c2(n, 256);
    A d2(n, 2048);
    c2.visit(WriteBlocksFrom{n, 1.0});
    d2.visit(WriteBlocksFrom{n, 4.0});
    sk::end_write(c2, d2);
    (void)b.compress();
    for (A* x : {&c, &d, &c2, &d2})
    {
        x->visit(WriteZerosBelow{n / 2});
    }
    sk::end_write(c, d, c2, d2);
    const unsigned long long together = sk::compress(c, d, b);
    const unsigned long long apart    = c2.compress() + d2.compress();
    std::fill(mc.begin(), mc.begin() + n / 2, 0.0);
    std::fill(md.begin(), md.begin() + n / 2, 0.0);
    std::snprintf(line, sizeof line, "one compress(c, d, b) over DynArrays: %llu folded, %llu one by one", together,
                  apart);
    expect(together == apart && together > 0 && c.to_host() == mc && d.to_host() == md && c2.to_host() == mc &&
               d2.to_host() == md && b.to_host() == m,
           line);
}

/// @brief The hybrid mode through the facade: an Array in shared memory, written by a Kokkos
///        kernel, read and written on the host (host_view, host_writer), read back.
void run_hybrid()
{
    namespace sa         = shrink_array;
    using A              = sa::zero_any::KokkosArray<double, 256>;
    const std::int64_t n = 40 * 256 + 3;
    std::printf("[hybrid: zero_any::KokkosArray<double, 256> in shared memory] n=%lld\n", static_cast<long long>(n));
    A                   a(n, sd::Memory::shared);
    std::vector<double> m(static_cast<std::size_t>(n), 0.0);
    {
        const auto w = a.write();
        Kokkos::parallel_for(
            "hybrid: gpu", n, KOKKOS_LAMBDA(std::int64_t i) {
                if (i % 3 == 0)
                {
                    w(i) = 2.0;
                }
            });
        a.end_write();
    }
    for (std::int64_t i = 0; i < n; i += 3)
    {
        m[static_cast<std::size_t>(i)] = 2.0;
    }
    const auto r   = a.host_view();
    long       bad = 0;
    for (std::int64_t i = 0; i < n; ++i)
    {
        bad += r(i) == m[static_cast<std::size_t>(i)] ? 0 : 1;
    }
    const auto w = a.host_writer();
    for (std::int64_t i = 1; i < n; i += 7)
    {
        w.assign(i, 5.0);
        m[static_cast<std::size_t>(i)] = 5.0;
    }
    a.end_host_write();
    (void)a.compress();
    expect(a.memory() == sd::Memory::shared && bad == 0 && a.to_host() == m,
           "a Kokkos write phase read on the host, host writes read back by the device");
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

/// @brief A write phase over the bit array of a DynArray's moment: w(i) = (i / 64) % 3 == 0.
struct WriteBitBlocks
{
    std::int64_t n;

    template <typename A>
    void operator()(A& x) const
    {
        const auto w = x.write();
        Kokkos::parallel_for(
            "bits: blocks", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = shrink_array::Bit((i / 64) % 3 == 0); });
        x.end_write();
    }
};

/// @brief KokkosBitArray (DeviceBitArray under the facade): scattered `w(i) = b` by consecutive
///        threads (32 on one word), `w(i) ^= true` on every third element, parallel_for_chunks
///        of whole chunks of one value (no buffer), compress() (chunks fold to false and true), a
///        parallel_reduce counting the true elements, Array(image().state); then
///        KokkosBitDynArray: a write phase through visit(), rechunk_to() every size.
void run_bits()
{
    namespace sa         = shrink_array;
    using A              = sa::KokkosBitArray<1024>;
    const std::int64_t n = (1L << 18) + 45; // the last chunk ends inside a word
    const std::int64_t S = A::chunk_size();
    std::printf("[KokkosBitArray<1024>] n=%lld\n", static_cast<long long>(n));
    char              line[160];
    A                 a(n);
    std::vector<char> m(static_cast<std::size_t>(n), 0);
    expect(sa::DeviceBitArray<1024>::buffer_bytes == 128, "a buffer is S / 8 bytes");
    {
        const auto w = a.write();
        Kokkos::parallel_for(
            "bits: scattered", n, KOKKOS_LAMBDA(std::int64_t i) {
                if ((i / S) % 4 != 3) // a quarter of the chunks stay compressed
                {
                    w(i) = sa::Bit((i * 7 + i / 5) % 3 == 0);
                }
            });
        a.end_write();
        for (std::int64_t i = 0; i < n; ++i)
        {
            if ((i / S) % 4 != 3)
            {
                m[static_cast<std::size_t>(i)] = static_cast<char>((i * 7 + i / 5) % 3 == 0);
            }
        }
    }
    std::snprintf(line, sizeof line, "w(i) = b by consecutive threads: %ld wrong", bits_wrong(a.to_host(), m));
    expect(bits_wrong(a.to_host(), m) == 0, line);
    {
        const auto w = a.write();
        Kokkos::parallel_for("bits: flip", (n + 2) / 3, KOKKOS_LAMBDA(std::int64_t k) { w(3 * k) ^= true; });
        a.end_write();
        for (std::int64_t i = 0; i < n; i += 3)
        {
            m[static_cast<std::size_t>(i)] = static_cast<char>(m[static_cast<std::size_t>(i)] == 0);
        }
    }
    std::snprintf(line, sizeof line, "w(i) ^= true on every third element: %ld wrong", bits_wrong(a.to_host(), m));
    expect(bits_wrong(a.to_host(), m) == 0, line);
    // Whole chunks of one value: chunks 8k..8k+3 true, the others false (fold_whole, no buffer).
    a.parallel_for_chunks(0, n, KOKKOS_LAMBDA(std::int64_t i) { return sa::Bit((i / S) % 8 < 4); });
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = static_cast<char>((i / S) % 8 < 4);
    }
    (void)a.compress();
    std::snprintf(line, sizeof line, "whole chunks of true / false, compress(): %llu chunks hold a buffer, %ld wrong",
                  a.materialised(), bits_wrong(a.to_host(), m));
    expect(a.materialised() == 0 && bits_wrong(a.to_host(), m) == 0, line);
    {
        const auto r     = a.read();
        long long  count = 0;
        Kokkos::parallel_reduce(
            "bits: count", n, KOKKOS_LAMBDA(std::int64_t i, long long& c) { c += static_cast<bool>(r(i)) ? 1 : 0; },
            count);
        long long want = 0;
        for (const char c : m)
        {
            want += c;
        }
        std::snprintf(line, sizeof line, "parallel_reduce over read(): %lld true (expected %lld)", count, want);
        expect(count == want, line);
    }
    {
        const auto w = a.write();
        Kokkos::parallel_for("bits: stray", n / S, KOKKOS_LAMBDA(std::int64_t c) { w(c * S + 17) ^= true; });
        a.end_write();
        for (std::int64_t c = 0; c < n / S; ++c)
        {
            const auto i = static_cast<std::size_t>(c * S + 17);
            m[i]         = static_cast<char>(m[i] == 0);
        }
    }
    (void)a.compress();
    const auto image = a.image();
    A          b(image.state);
    std::snprintf(line, sizeof line, "one stray bit per chunk, A(image().state): %llu/%llu chunks, %ld wrong",
                  b.materialised(), a.materialised(), bits_wrong(b.to_host(), m));
    expect(b.materialised() == a.materialised() && a.materialised() == static_cast<unsigned long long>(n / S) &&
               bits_wrong(b.to_host(), m) == 0,
           line);

    using D               = sa::KokkosBitDynArray;
    const std::int64_t nd = 64 * 1024 + 5;
    D                  d(nd, 256);
    std::vector<char>  md(static_cast<std::size_t>(nd));
    for (std::int64_t i = 0; i < nd; ++i)
    {
        md[static_cast<std::size_t>(i)] = static_cast<char>((i / 64) % 3 == 0);
    }
    d.visit(WriteBitBlocks{nd});
    (void)d.compress();
    bool kept = bits_wrong(d.to_host(), md) == 0;
    for (const unsigned int s : D::sizes)
    {
        d.rechunk_to(s);
        kept = kept && d.chunk_size() == s && bits_wrong(d.to_host(), md) == 0;
    }
    expect(kept, "KokkosBitDynArray: visit(), rechunk_to() 256 to 2048, the elements kept");
}

} // namespace

int main(int argc, char** argv)
{
    Kokkos::ScopeGuard guard(argc, argv);
    std::printf("kokkos_validation: the Kokkos facade against a host mirror (%s)\n",
                Kokkos::DefaultExecutionSpace::name());
    try
    {
        run<256, sd::Variant::zero_any>((1L << 20) + 77, 1L << 10, "small arena, tail chunk");
        run<1024, sd::Variant::zero_any>((1L << 20) + 77, (1L << 10) + 1, "roomy arena, tail chunk");
        run<256, sd::Variant::zero>((1L << 20) + 77, 1L << 10, "small arena, tail chunk");
        run<1024, sd::Variant::zero>((1L << 20) + 77, (1L << 10) + 1, "roomy arena, tail chunk");
        namespace sa = shrink_array;
        static_assert(
            std::is_same_v<sa::zero_any::KokkosArray<double, 256>, sk::Array<double, 256, sd::Variant::zero_any>>,
            "the per-variant names are the facade");
        run_steps<256, sd::Variant::zero_any>("zero_any");
        run_steps<1024, sd::Variant::zero_or_value>("zero_or_value");
        run_steps<256, sd::Variant::zero>("zero");
        run_steps_past_int32();
        run_alias<sa::zero::KokkosArray<double>>("zero");
        run_alias<sa::zero_any::KokkosArray<double>>("zero_any");
        run_alias<sa::zero_or_value::KokkosArray<double>>("zero_or_value");
        run_alias<sa::zero_any::KokkosArray<double, 256>>("zero_any");
        run_pattern();
        run_ranges();
        run_resize();
        run_compress_only();
        run_settings_kept();
        run_ref_copy();
        run_dyn();
        run_hybrid();
        run_bits();
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
