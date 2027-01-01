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
 * @file kokkos_shrink_bench.cu
 * @brief shrink_bench's access pattern (examples/shrink_bench) for a Kokkos code: the same
 *        kernels on five Kokkos::View<double*> and on five device::kokkos::Array (the facade,
 *        chunk/device/kokkos_adaptor.h), timed phase by phase, memory and checksums compared.
 *
 * @details docs/gpu_design.md section 13, stage 2 on stage 3's facade. From the CPU bench, the
 *          five double arrays arr1..arr5 and their phases, with the same bands and constants:
 *          - init (once): the bands of bench_phase_fill.cpp -- [0, 256) alternating on i % 3,
 *            [256, sz/2) arr1 = arr2 = 1, [sz/2, 2sz/3) (1, 0, 1, 2, 100), [2sz/3, 3sz/4)
 *            (3.5, 3.5, 3.5, 7, 10.5), an interval of read-modify-writes (their results), an
 *            interval of (1, 2, 2, 2, 100), zeros -- by the chunk-aligned loop
 *            (parallel_for_chunks; a flat parallel_for for the views), then compress();
 *          - every iteration k, a random window [start0, end0) of at most `interval` elements
 *            and two thresholds in it (bench_phase_compute.cpp): the 512 elements before the
 *            window in five sub-bands shifted by k % 16, the 256 after it alternating on i % 3,
 *            the window rewritten (sqrt / cos / sin with the thresholds if k % 4 != 0, constants
 *            otherwise), 20 read passes reduced (cos, sin, atan), 2 read-modify-write passes
 *            (the last tenth of the window written); every freq_reset iterations instead, the
 *            window and 256 past it put back to zero (the reset phase's constant ranges);
 *            compress() every `compress_every` iterations.
 *          With the ten other arrays of bench_phase_fill.cpp / bench_phase_compute.cpp
 *          (array_int, _complex, _float, _short, _char, _long, _ulong, _quant, _bool,
 *          _bool_bits; --no_others leaves them out and gives the five-array bench back), the
 *          phases are the CPU's loop bodies over the fifteen arrays, fused in one kernel per
 *          loop as on the CPU: the bands of the fill, the writes around the window, the window
 *          rewritten (the int / long / ulong / complex operator chains past t2), the 20 read
 *          passes (the flag from array_bool; val_sum, long_val_sum, v_real, v_im), the 2
 *          read-modify-write passes (the last tenth, the band [4/10, 5/10)). The chains of
 *          operators on one element run in registers, one store per element and array.
 *          array_bool_bits is a BitArray in zero_or_value; array_complex a Kokkos::complex.
 *          And shrink_bench's other arrays (bench_phase_struct.cpp, bench_phase_mask.cpp,
 *          bench_phase_conn.cpp), with the CPU bench's types, sizes and values:
 *          - array_point (Point3, three doubles) and array_cell (Cell: int32, float) of sz
 *            elements: the fill's bands (nulls, second values, a constant, an interval of
 *            varied elements); every iteration the window's nulls up to t1, second values up to
 *            t2, the rest updated from itself, then a read sweep; reset with the others;
 *          - array_mask, mask_scale x sz bools (1/32): segments of 4096 all false, all true,
 *            random, scattered; every iteration a constant segment in 32 turned whole, ~1 element
 *            in 61 of a mixed block in 16 flipped, then the written blocks counted. A BitArray
 *            in zero_or_value (KokkosBitArray), the variant's Array<bool> otherwise; flat: 32
 *            bools per word, set and cleared atomically (std::vector<bool>'s layout);
 *          - array_conn, about conn_scale x sz ints (1/32), whole rows of 256 hexahedra: band
 *            k % 16 gathered, then renumbered. A pattern array in zero_or_value and zero_any,
 *            the zero variant's otherwise (bench_array.h, BenchConnArray).
 *          These three are DynArrays (256 to 2048, from 1024), re-chunked each on its own as in
 *          shrink_bench's dyn builds: every advisor_period iterations (max(10, iters / 20)),
 *          RechunkDecider::consider() (chunk/device/rechunk_decider.h: the host decider's
 *          stability, deadbands, cooldown, anti-reversal, back-off), timed with the loop. The
 *          fifteen main arrays stay at S = 1024: written in fused kernels, they would need a
 *          kernel per combination of their chunk sizes.
 *          One thread per element (the CPU loops go by 64-bool block and by row for
 *          std::vector<bool>'s sake). Timed, measured and checked apart from the main arrays
 *          (the five doubles, and the ten others); a total of all the arrays after them.
 *          A write phase is one or more Kokkos kernels through write() (Writer::assign), then
 *          end_write(); a read phase reads through read(). Not ported: the CPU's
 *          teams, stress phases, the reset sweep's range operations (a reset here zeroes the
 *          window and 256 past it), deferred writes, rechunking and oracle files. Indices are 64-bit
 *          (shrink_bench's int64 declination).
 *
 *          Usage: kokkos_shrink_bench [log2(sz) in [1, 40], default 27] [iterations, default 2000]
 *                                     [interval in [1, sz - 2], default max(sz / 10^4, 1000)]
 *                                     [compress every, default 10] [variants: zero_any, zero,
 *                                     zero_or_value, both (zero_any and zero) or all, default
 *                                     both] [arenas from 1/N of the chunks, default 64]
 *                                     [--no_others] [--no_struct] [--no_mask] [--no_conn]
 *                                     [--advisor_period n] [--rechunk_dry_run] [--advise_main]
 *                                     [--split_kernels] [--expect_demand]
 *                                     [--mask_scale x] [--conn_scale x] (shrink_bench's)
 *                                     [--compress_only | --compress_only_short]
 *                                     [--temp | --temp_only]
 *          --compress_only (zero_any): the five double arrays built with a CompressOnly list of
 *          every constant the phases write (1, 2, 3.5, 7, 10.5, 100): the compression as zero_any's,
 *          the list's lookup on top. --compress_only_short: the list {1.0} alone; chunks uniform at
 *          the other constants stay materialised (the memory rises, the checksums are unchanged).
 *          --temp: array_temp (shrink_bench's, bench_array.h) run apart after the zero_any run,
 *          --temp_only: it alone -- the flat view, device zero_any and device zero_any with
 *          CompressOnly{ambient, preheat, melt}, same data: sweep and compress() times, buffers
 *          held, memory, checksums (see the section on array_temp).
 *          zero_or_value declares the CPU bench's second values (bench_array.h): 1 for arr1 to
 *          arr3, 2 for arr4, 100 for arr5.
 *          The flat run comes first; each run frees its arrays before the next.
 *          --advise_main: at each advisor tick, the fifteen main arrays analysed, not re-chunked
 *          (MainAdvice): the memory at S, at the best common size, each at its own best.
 *          --split_kernels: after each variant's run, the same with the fifteen as DynArrays,
 *          one kernel per array, each re-chunked on its own as in shrink_bench (SplitStore).
 *          --expect_demand: before each window, the fifteen main arrays told the chunks it may
 *          materialise (expect_phase_demand), as a code that knows its phases would; without
 *          it they learn their demand from the phases (finish() and the arena's headroom).
 */

#include <algorithm>   // std::clamp, std::max, std::min
#include <chrono>      // std::chrono::steady_clock (MainAdvice)
#include <cmath>       // std::llround
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <cstdio>      // std::printf, std::setvbuf
#include <cstdlib>     // std::atoi, std::atoll
#include <cstring>     // std::strcmp
#include <exception>   // std::exception
#include <memory>      // std::unique_ptr
#include <optional>    // std::optional
#include <random>      // std::mt19937_64
#include <string>      // std::string
#include <type_traits> // std::type_identity, std::conditional_t
#include <utility>     // std::integer_sequence (split_for_fields)
#include <vector>      // std::vector

#include <Kokkos_Core.hpp> // Kokkos::View, parallel_for, parallel_reduce, Timer, sin, cos, ...

#include "chunk/bit.h"                   // Bit: array_mask in zero_or_value
#include "chunk/device/kokkos_adaptor.h"   // device::kokkos::Array, DynArray
#include "chunk/device/rechunk_decider.h" // RechunkDecider: the extras' re-chunks

#include "kokkos_shrink_bench_shared.h" // ksb: Result, Window, the options, run_split_*

namespace sd = shrink_array::device;
namespace sk = shrink_array::device::kokkos;

namespace
{

using namespace ksb; // NOLINT(google-build-using-namespace): the bench's shared types

constexpr double second_value_d  = 1.;
constexpr double second_value_d0 = 3.5;
constexpr double second_value_d1 = 2;
constexpr double second_value_d2 = 100;

/// @brief The five arrays' accesses of one phase, captured by value by the kernels.
template <typename A>
struct Five
{
    A a1, a2, a3, a4, a5;
};

/// @brief The flat baseline: five Kokkos::View<double*>.
struct FlatStore
{
    using W = Kokkos::View<double*>;
    using R = Kokkos::View<double*>;

    Kokkos::View<double*> v[5];

    explicit FlatStore(Int n)
    {
        for (auto& x : v)
        {
            x = Kokkos::View<double*>("flat", n); // zeros
        }
    }
    [[nodiscard]] Five<W> write() const
    {
        return {v[0], v[1], v[2], v[3], v[4]};
    }
    void end_write() const
    {
        Kokkos::fence();
    }
    [[nodiscard]] Five<R> read() const
    {
        return {v[0], v[1], v[2], v[3], v[4]};
    }
    unsigned long long compress() const
    {
        return 0;
    }
    [[nodiscard]] double bytes() const
    {
        return 5.0 * static_cast<double>(v[0].extent(0)) * sizeof(double);
    }
    [[nodiscard]] static double tables()
    {
        return 0;
    }
    [[nodiscard]] static double reserved()
    {
        return 0;
    }
    [[nodiscard]] static sd::WriteCounters counters()
    {
        return {};
    }
    [[nodiscard]] static const char* name()
    {
        return "Kokkos::View<double*>";
    }
};

/// @brief Five device::kokkos::Array of one chunk size and variant.
/// @brief The append-buffer of an array a phase assigns at most 2 x interval + 768 times: two
///        windows and 1024 entries (no more: a table the device holds whatever the phases do,
///        16 MB for a double array of 2^20 entries).
unsigned long long phase_append()
{
    return (2 * static_cast<unsigned long long>(g_interval)) + 1024;
}

template <unsigned int S, sd::Variant V>
struct ShrinkStore
{
    using W = sk::WriteAccess<double, S, V>;
    using R = sd::View<double, S, V>;

    std::vector<sk::Array<double, S, V>*> a;

    /// @details A small arena to start, 1/64 of the chunks: it grows as the phases need, by an
    ///          eighth at least, and what it reserves counts in the memory reported. An
    ///          append-buffer of phase_append() entries: a phase assigns an array at most
    ///          2 x interval + 768 times (the constant rewrite and the read-modify-write assign
    ///          some elements twice), so it never overflows even when every write is given up to
    ///          it (claim waits past claim_spin_max: large windows).
    explicit ShrinkStore(Int n)
    {
        const auto chunks = static_cast<unsigned long long>((n + S - 1) / S);
        for (int k = 0; k < 5; ++k)
        {
            a.push_back(new sk::Array<double, S, V>(
                n, chunks / static_cast<unsigned long long>(g_arena_div) + 64, 0.0,
                phase_append()));
        }
        if constexpr (V == sd::Variant::zero_any)
        {
            // --compress_only: the five double arrays take CompressOnly lists (device::Array::set_compress_only).
            // 1: every constant the phases write (zero_any's behaviour, plus the list lookup);
            // 2: {1.0} alone (chunks at the other constants stay materialised: more memory).
            if (g_compress_only != 0)
            {
                const std::vector<double> list =
                    g_compress_only == 1
                        ? std::vector<double>{second_value_d, second_value_d1, second_value_d0, 2 * second_value_d0,
                                              3 * second_value_d0, second_value_d2}
                        : std::vector<double>{second_value_d};
                for (auto* x : a)
                {
                    x->set_compress_only(list);
                }
            }
        }
        if constexpr (V == sd::Variant::zero_or_value)
        {
            // shrink_bench.cpp's maybe_set_second_value: second_value_d, _d1, _d2.
            constexpr double second[5] = {1.0, 1.0, 1.0, 2.0, 100.0};
            for (int k = 0; k < 5; ++k)
            {
                a[static_cast<std::size_t>(k)]->native().set_second_value(second[k]);
            }
        }
    }
    ~ShrinkStore()
    {
        for (auto* x : a)
        {
            delete x;
        }
    }
    ShrinkStore(const ShrinkStore&)            = delete;
    ShrinkStore& operator=(const ShrinkStore&) = delete;

    [[nodiscard]] Five<W> write() const
    {
        return {a[0]->write(), a[1]->write(), a[2]->write(), a[3]->write(), a[4]->write()};
    }
    void end_write() const
    {
        sk::end_write(*a[0], *a[1], *a[2], *a[3], *a[4]); // one fence and one wait for the five
    }
    [[nodiscard]] Five<R> read() const
    {
        return {a[0]->read(), a[1]->read(), a[2]->read(), a[3]->read(), a[4]->read()};
    }
    unsigned long long compress() const
    {
        return sk::compress(*a[0], *a[1], *a[2], *a[3], *a[4]); // one fence and two waits for the five
    }
    [[nodiscard]] double bytes() const
    {
        double b = 0;
        for (auto* x : a)
        {
            b += static_cast<double>(x->bytes());
        }
        return b;
    }
    /// @brief The part of bytes() in the arrays' tables (written bits, failed spans, ...).
    [[nodiscard]] double tables() const
    {
        double b = 0;
        for (auto* x : a)
        {
            b += static_cast<double>(x->table_bytes());
        }
        return b;
    }
    /// @brief The write path's counters, summed over the five arrays (claim_wait, claim_spin,
    ///        cas_lost are cumulative; n_append is appended(), every entry ever appended).
    [[nodiscard]] sd::WriteCounters counters() const
    {
        sd::WriteCounters t{};
        for (auto* x : a)
        {
            const sd::WriteCounters c = x->native().write_counters();
            t.claim_wait += c.claim_wait;
            t.claim_spin += c.claim_spin;
            t.cas_lost += c.cas_lost;
            t.n_append += x->native().appended(); // cumulative here (appended())
        }
        return t;
    }

    /// @brief Bytes of the arenas' free buffers: reserved, not held by a chunk.
    [[nodiscard]] double reserved() const
    {
        double b = 0;
        for (auto* x : a)
        {
            b += static_cast<double>(x->arena_bytes()) -
                 static_cast<double>(x->materialised()) * static_cast<double>(sd::Array<double, S, V>::slot_bytes);
        }
        return b;
    }
    [[nodiscard]] static const char* name()
    {
        return V == sd::Variant::zero            ? "device::kokkos::Array, zero"
               : V == sd::Variant::zero_or_value ? "device::kokkos::Array, zero_or_value"
                                                 : "device::kokkos::Array, zero_any";
    }
};

std::vector<Window> make_windows(Int sz, Int interval, Int iters)
{
    std::mt19937_64     rng(2026);
    std::vector<Window> w;
    for (Int k = 0; k < iters; ++k)
    {
        const Int size   = 1 + static_cast<Int>(rng() % static_cast<unsigned long long>(interval));
        const Int start0 = 1 + static_cast<Int>(rng() % static_cast<unsigned long long>(sz - size - 1));
        const Int t1     = start0 + static_cast<Int>(rng() % static_cast<unsigned long long>(size));
        const Int t2     = start0 + static_cast<Int>(rng() % static_cast<unsigned long long>(size));
        w.push_back({start0, start0 + size, t1, t2});
    }
    return w;
}

/**
 * @brief The value of array @p a (0 to 4) at @p i after the init bands (bench_phase_fill.cpp):
 *        its band's constant, sin(i) in [0, 256), the read-modify-write interval's results.
 */
KOKKOS_INLINE_FUNCTION double fill_value(int a, Int i, Int sz, Int interval)
{
    const Int b1 = sz / 2, b2 = sz - (sz / 3), b3 = sz - (sz / 4);
    const Int b4 = b3 + interval < sz ? b3 + interval : sz;
    const Int b5 = b4 + interval < sz ? b4 + interval : sz;
    if (i < 256)
    {
        const bool   third = i % 3 == 0;
        const double s     = Kokkos::sin(static_cast<double>(i));
        const double v[5]  = {third ? second_value_d : 0.0, third ? s : 0.0, third ? 0.0 : s, 0.0, 0.0};
        return v[a];
    }
    const double band[6][5] = {
        {second_value_d, second_value_d, 0.0, 0.0, 0.0},
        {second_value_d, 0.0, second_value_d, second_value_d1, second_value_d2},
        {second_value_d0, second_value_d0, second_value_d0, 2 * second_value_d0, 3 * second_value_d0},
        {2.0 * 2.0, 2.0 / 2.0, 1.0 + 1.0, 1.0 - 1.0, second_value_d2 + 10 - 10}, // the read-modify-writes
        {1.0, 2.0, 2.0, second_value_d1, second_value_d2},
        {0.0, 0.0, 0.0, 0.0, 0.0},
    };
    const int b = i < b1 ? 0 : i < b2 ? 1 : i < b3 ? 2 : i < b4 ? 3 : i < b5 ? 4 : 5;
    return band[b][a];
}

/// @brief The init bands, array by array, by each store's loop over the whole array: a flat
///        parallel_for, or the facade's chunk-aligned parallel_for_chunks -- a regular loop's
///        path, whose spans the arena cannot serve are written again after it grows (through
///        Writer::assign the whole array would need an arena of every chunk it materialises,
///        or an append-buffer as large: a phase cannot grow the arena).
void fill(const FlatStore& st, Int sz, Int interval)
{
    for (int a = 0; a < 5; ++a)
    {
        const auto v = st.v[a];
        Kokkos::parallel_for("fill", sz, KOKKOS_LAMBDA(Int i) { v(i) = fill_value(a, i, sz, interval); });
    }
    Kokkos::fence();
}

template <unsigned int S, sd::Variant V>
void fill(const ShrinkStore<S, V>& st, Int sz, Int interval)
{
    for (int a = 0; a < 5; ++a)
    {
        st.a[static_cast<std::size_t>(a)]->parallel_for_chunks(
            0, sz, KOKKOS_LAMBDA(Int i) { return fill_value(a, i, sz, interval); });
    }
}

/// @brief The writes around the window (bench_phase_compute.cpp, its first two loops).
template <typename Store>
void around(const Store& st, Int sz, Int k, const Window& win)
{
    const auto w     = st.write();
    const Int  dec   = k % 16;
    const Int  begin = std::max<Int>(win.start0 - 512, 0);
    const Int  s0    = win.start0;
    const Int  e0    = win.end0;
    const Int  after = std::min(e0 + 256, sz);
    const auto kd    = static_cast<double>(k);
    Kokkos::parallel_for(
        "before window", Kokkos::RangePolicy<>(begin, s0), KOKKOS_LAMBDA(Int i) {
            const Int    offset = i - begin;
            const double x      = static_cast<double>(i) + kd;
            if (offset < 60 + dec)
            {
                w.a1(i) = 0.0;
                w.a2(i) = second_value_d;
                w.a3(i) = Kokkos::tan(x);
                w.a4(i) = 0.0;
                w.a5(i) = Kokkos::sin(x);
            }
            else if (offset < 120 + dec)
            {
                w.a1(i) = second_value_d;
                w.a2(i) = 0.0;
                w.a3(i) = 0.0;
                w.a4(i) = second_value_d1;
                w.a5(i) = 0.0;
            }
            else if (offset < 240 + dec)
            {
                w.a1(i) = 0.0;
                w.a2(i) = Kokkos::sin(x);
                w.a3(i) = second_value_d;
                w.a4(i) = 0.0;
                w.a5(i) = second_value_d2;
            }
            else if (offset < 360 + dec)
            {
                w.a1(i) = Kokkos::cos(x);
                w.a2(i) = 0.0;
                w.a3(i) = 0.0;
                w.a4(i) = 0.0;
                w.a5(i) = 0.0;
            }
            else
            {
                w.a1(i) = 0.0;
                w.a2(i) = second_value_d;
                w.a3(i) = second_value_d;
                w.a4(i) = second_value_d1;
                w.a5(i) = second_value_d2;
            }
        });
    Kokkos::parallel_for(
        "after window", Kokkos::RangePolicy<>(e0, after), KOKKOS_LAMBDA(Int i) {
            const double x = static_cast<double>(i);
            if (i % 3 == 0)
            {
                w.a1(i) = second_value_d;
                w.a2(i) = Kokkos::sin(x + kd);
                w.a3(i) = 0.0;
                w.a4(i) = second_value_d1;
                w.a5(i) = Kokkos::cos(x - kd);
            }
            else
            {
                w.a1(i) = 0.0;
                w.a2(i) = 0.0;
                w.a3(i) = Kokkos::sin(x + kd);
                w.a4(i) = 0.0;
                w.a5(i) = Kokkos::cos(x + 2 * kd);
            }
        });
    st.end_write();
}

/// @brief The window rewritten (heavy math, or constants one iteration in four).
template <typename Store>
void rewrite(const Store& st, Int k, const Window& win)
{
    const auto w  = st.write();
    const Int  t1 = win.t1, t2 = win.t2;
    if (k % 4 != 0)
    {
        Kokkos::parallel_for(
            "rewrite", Kokkos::RangePolicy<>(win.start0, win.end0), KOKKOS_LAMBDA(Int i) {
                const double x = static_cast<double>(i);
                w.a1(i)        = Kokkos::sqrt(x);
                if (i > t1)
                {
                    w.a2(i) = Kokkos::cos(2 * x);
                }
                if (i > t2)
                {
                    const double a1 = w.a1(i);
                    const double a2 = w.a2(i);
                    w.a3(i)         = Kokkos::sin(a1 + a2);
                    w.a4(i) *= static_cast<double>(w.a5(i)) + 1;
                }
            });
    }
    else
    {
        Kokkos::parallel_for(
            "rewrite constants", Kokkos::RangePolicy<>(win.start0, win.end0), KOKKOS_LAMBDA(Int i) {
                w.a2(i) = .5;
                w.a3(i) = 2;
                w.a1(i) = static_cast<double>(w.a2(i)) * static_cast<double>(w.a3(i));
                w.a2(i) = second_value_d;
                w.a3(i) = second_value_d;
                w.a4(i) = second_value_d1;
                w.a5(i) = second_value_d2;
                w.a1(i) *= second_value_d;
            });
    }
    st.end_write();
}

/// @brief 20 read passes over the window, reduced (a read phase: read()).
template <typename Store>
double reads(const Store& st, const Window& win)
{
    const auto r   = st.read();
    double     sum = 0;
    for (int p = 0; p < 20; ++p)
    {
        const double val  = static_cast<double>(p);
        const bool   flag = p % 2 == 0;
        double       part = 0;
        Kokkos::parallel_reduce(
            "reads", Kokkos::RangePolicy<>(win.start0, win.end0),
            KOKKOS_LAMBDA(Int i, double& s) {
                const double t1     = r.a1(i);
                const double t2     = r.a2(i);
                const double t3     = r.a3(i);
                const double t5     = r.a5(i);
                const double common = Kokkos::cos(t1) + Kokkos::sin(t2) + Kokkos::atan(t3) + Kokkos::cos(val);
                const double arm    = flag ? common - (Kokkos::tan(t3) + Kokkos::cos(t5))
                                           : (Kokkos::sin(t1) + Kokkos::atan(t2) + Kokkos::cos(t3) + Kokkos::sin(val)) -
                                                 (Kokkos::sin(t3) + Kokkos::atan(t5));
                s += common + arm;
            },
            part);
        sum += part;
    }
    return sum;
}

/// @brief 2 read-modify-write passes over the window, reduced; the last tenth rewritten.
template <typename Store>
double rmw(const Store& st, const Window& win)
{
    double    sum   = 0;
    const Int e0    = win.end0;
    const Int tenth = (win.end0 - win.start0) / 10;
    for (int p = 0; p < 2; ++p)
    {
        const auto   w    = st.write();
        const double val  = static_cast<double>(p);
        double       part = 0;
        Kokkos::parallel_reduce(
            "rmw", Kokkos::RangePolicy<>(win.start0, win.end0),
            KOKKOS_LAMBDA(Int i, double& s) {
                const double a1 = w.a1(i);
                const double a2 = w.a2(i);
                const double a3 = w.a3(i);
                s += Kokkos::cos(a1) + Kokkos::sin(a2) + Kokkos::atan(a3) + Kokkos::cos(val);
                s += Kokkos::sin(static_cast<double>(w.a4(i))) * Kokkos::cos(static_cast<double>(w.a5(i)));
                if (i > e0 - tenth)
                {
                    w.a1(i) = (a2 * a3 * Kokkos::sin(a1)) + Kokkos::cos(val);
                    w.a1(i) += a2 - Kokkos::exp(Kokkos::fmod(a3, 700.0));
                }
            },
            part);
        st.end_write();
        sum += part;
    }
    return sum;
}

/// @brief The window and 256 past it back to zero (the reset phase's constant ranges).
template <typename Store>
void reset(const Store& st, Int sz, const Window& win)
{
    const auto w   = st.write();
    const Int  end = std::min(win.end0 + 256, sz);
    Kokkos::parallel_for(
        "reset", Kokkos::RangePolicy<>(win.start0, end), KOKKOS_LAMBDA(Int i) {
            w.a1(i) = 0.0;
            w.a2(i) = 0.0;
            w.a3(i) = 0.0;
            w.a4(i) = 0.0;
            w.a5(i) = 0.0;
        });
    st.end_write();
}

// ─── The other arrays of shrink_bench: struct, mask, conn ───────────────────
// bench_struct.h, bench_array.h and bench_phase_{struct,mask,conn}.cpp on the device, one
// thread per element: the same values as the CPU bench, not its thread layout (its mask and
// conn loops go by 64-element block and by row so that std::vector<bool> has one writer per
// word; on the device the bit arrays write each bit atomically).

/// @brief bench_struct.h's Point3: three doubles.
struct Point3
{
    double                             x, y, z;
    KOKKOS_INLINE_FUNCTION friend bool operator==(const Point3& a, const Point3& b)
    {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
};

/// @brief bench_struct.h's Cell: a material index and a volume fraction.
struct Cell
{
    std::int32_t                       material;
    float                              fraction;
    KOKKOS_INLINE_FUNCTION friend bool operator==(const Cell& a, const Cell& b)
    {
        return a.material == b.material && a.fraction == b.fraction;
    }
};

/// @brief The second values of the struct arrays (bench_struct.h).
KOKKOS_INLINE_FUNCTION Point3 second_value_p()
{
    return {1., 2., 3.};
}
KOKKOS_INLINE_FUNCTION Cell second_value_cell()
{
    return {1, 0.5f};
}

/// @name array_conn's mesh (bench_array.h)
/// @{
constexpr Int conn_nx    = 256;
constexpr Int conn_row   = 8 * conn_nx;
constexpr Int conn_bands = 16;

KOKKOS_INLINE_FUNCTION int conn_value(Int index, Int layer, Int rotation)
{
    const Int cell   = index / 8;
    const Int corner = (index % 8 + rotation) % 8;
    const Int i      = cell % conn_nx;
    const Int j      = cell / conn_nx;
    return static_cast<int>((i + (corner & 1)) + ((conn_nx + 1) * (j + ((corner >> 1) & 1))) + (layer * (corner >> 2)));
}

KOKKOS_INLINE_FUNCTION Int conn_rotation(Int row, Int iter)
{
    const Int band = row % conn_bands;
    return iter < band ? 0 : ((iter - band) / conn_bands + 1) % 2;
}
/// @}

/// @name array_mask's content (bench_array.h, bench_phase_mask.cpp)
/// @{
constexpr Int mask_segment = 4096;
constexpr Int mask_block   = 64;

KOKKOS_INLINE_FUNCTION std::uint64_t mask_hash(std::uint64_t value)
{
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/// @brief 0 all false (30 %), 1 all true (30 %), 2 random (25 %), 3 scattered (15 %).
KOKKOS_INLINE_FUNCTION int mask_kind(Int seg)
{
    const auto hash = mask_hash(static_cast<std::uint64_t>(seg) * 0x51ED27ull) % 100;
    return hash < 30 ? 0 : hash < 60 ? 1 : hash < 85 ? 2 : 3;
}

KOKKOS_INLINE_FUNCTION bool mask_initial(Int index)
{
    const auto hash = mask_hash(static_cast<std::uint64_t>(index));
    switch (mask_kind(index / mask_segment))
    {
        case 0:
            return false;
        case 1:
            return true;
        case 2:
            return (hash & 1u) != 0;
        default:
            return hash % 32 == 0;
    }
}

KOKKOS_INLINE_FUNCTION bool mask_flips(Int index, Int iter)
{
    return mask_hash((static_cast<std::uint64_t>(index) * 131u) + (static_cast<std::uint64_t>(iter) * 0x9E37u)) % 61 ==
           0;
}

/// @brief Does iteration @p iter write element @p i's block? A constant segment in 32,
///        whole; one block in 16 of the mixed segments.
KOKKOS_INLINE_FUNCTION bool mask_written(Int i, Int iter)
{
    const Int block = i / mask_block;
    const Int seg   = i / mask_segment;
    return mask_kind(seg) < 2 ? (seg + iter) % 32 == 0 : block % 16 == iter % 16;
}
/// @}

/// @brief One flat array of the extras: a Kokkos::View.
template <typename T>
struct FlatOne
{
    Kokkos::View<T*> v;

    explicit FlatOne(Int n) : v("flat extra", n > 0 ? n : 1) {}
    [[nodiscard]] Kokkos::View<T*> write() const
    {
        return v;
    }
    [[nodiscard]] Kokkos::View<T*> read() const
    {
        return v;
    }
    /// @brief f(access) for a write phase / a read phase: the view itself.
    template <typename F>
    void with_write(F&& f) const
    {
        f(v);
    }
    template <typename F>
    void with_read(F&& f) const
    {
        f(v);
    }
    static void end_write()
    {
        Kokkos::fence();
    }
    template <typename F>
    void fill(Int n, const F& f) const
    {
        const auto x = v;
        Kokkos::parallel_for("flat fill", n, KOKKOS_LAMBDA(Int i) { x(i) = f(i); });
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(v.extent(0)) * sizeof(T);
    }
};

/// @brief The flat mask: bools packed 32 to a word, as std::vector<bool> in the CPU bench.
struct FlatBits
{
    /// @brief Element access: a write sets or clears its bit atomically.
    struct Ref
    {
        unsigned int*                     w;
        unsigned int                      bit;
        KOKKOS_INLINE_FUNCTION const Ref& operator=(bool b) const
        {
            if (b)
            {
                Kokkos::atomic_or(w, bit);
            }
            else
            {
                Kokkos::atomic_and(w, ~bit);
            }
            return *this;
        }
        KOKKOS_INLINE_FUNCTION operator bool() const
        {
            return (Kokkos::atomic_load(w) & bit) != 0;
        }
    };
    struct Access
    {
        Kokkos::View<unsigned int*> words;
        KOKKOS_INLINE_FUNCTION Ref  operator()(Int i) const
        {
            return Ref{&words(i >> 5), 1u << (i & 31)};
        }
    };
    Kokkos::View<unsigned int*> words;

    explicit FlatBits(Int n) : words("flat mask", n > 0 ? (n + 31) / 32 : 1) {}
    template <typename F>
    void with_write(F&& f) const
    {
        f(Access{words});
    }
    template <typename F>
    void with_read(F&& f) const
    {
        f(Access{words});
    }
    static void end_write()
    {
        Kokkos::fence();
    }
    /// @brief A word per thread: no atomics needed.
    template <typename F>
    void fill(Int n, const F& f) const
    {
        const auto w = words;
        Kokkos::parallel_for(
            "flat mask fill", (n + 31) / 32, KOKKOS_LAMBDA(Int u) {
                unsigned int word = 0;
                for (Int b = 0; b < 32 && (u * 32) + b < n; ++b)
                {
                    word |= f((u * 32) + b) ? 1u << b : 0u;
                }
                w(u) = word;
            });
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(words.extent(0)) * sizeof(unsigned int);
    }
};

/// @brief The flat extras: Kokkos::View of Point3, Cell, int, and the packed mask.
struct FlatExtras
{
    using MaskElem = bool;

    FlatOne<Point3> point;
    FlatOne<Cell>   cell;
    FlatBits        mask;
    FlatOne<int>    conn;

    explicit FlatExtras(const ExtraSizes& n) : point(n.point), cell(n.point), mask(n.mask), conn(n.conn) {}
    static void end_write_struct()
    {
        Kokkos::fence();
    }
    static unsigned long long compress()
    {
        return 0;
    }
    [[nodiscard]] double bytes() const
    {
        return point.bytes() + cell.bytes() + mask.bytes() + conn.bytes();
    }
    static double tables()
    {
        return 0;
    }
    static double reserved()
    {
        return 0;
    }
    static sd::WriteCounters counters()
    {
        return {};
    }
    /// @brief The advisor's tick: nothing to re-chunk in the views.
    static void advise(sd::RechunkDecider& /*d*/, int /*tick*/, const ExtraSizes& /*n*/) {}
    [[nodiscard]] static std::string sizes()
    {
        return "";
    }
};

/// @brief The chunk sizes the extras may take (shrink_bench's dyn builds re-chunk theirs).
template <typename T, sd::Variant V>
using ExtraDyn = sk::DynArray<T, V, 256, 512, 1024, 2048>;

/// @brief One extra array of dynamic chunk size (sk::DynArray): its accesses through visit().
template <typename T, sd::Variant V>
struct ShrinkDynOne
{
    using value_type = T;

    std::unique_ptr<ExtraDyn<T, V>> a;

    /// @details At 1024 to start, the arena from 1/g_arena_div of its chunks, as the five
    ///          arrays; an append-buffer of @p append entries (a re-chunk sizes its own).
    ShrinkDynOne(Int n, unsigned long long append)
    {
        const Int  len    = n > 0 ? n : 1;
        const auto chunks = static_cast<unsigned long long>((len + 1023) / 1024);
        a = std::make_unique<ExtraDyn<T, V>>(len, 1024, chunks / static_cast<unsigned long long>(g_arena_div) + 64,
                                             T{}, append);
    }
    /// @brief f(write access) / f(read access) of the array of the moment.
    template <typename F>
    void with_write(F&& f) const
    {
        a->visit([&](auto& x) { f(x.write()); });
    }
    template <typename F>
    void with_read(F&& f) const
    {
        a->visit([&](const auto& x) { f(x.read()); });
    }
    void end_write() const
    {
        a->end_write();
    }
    template <typename F>
    void fill(Int n, const F& f) const
    {
        a->parallel_for_chunks(0, n, KOKKOS_LAMBDA(Int i) { return T(f(i)); });
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(a->bytes());
    }
    [[nodiscard]] double tables() const
    {
        return static_cast<double>(a->table_bytes());
    }
    [[nodiscard]] double reserved() const
    {
        return a->visit(
            [](auto& x)
            {
                using N = std::remove_reference_t<decltype(x.native())>;
                return static_cast<double>(x.arena_bytes()) -
                       static_cast<double>(x.materialised()) * static_cast<double>(N::slot_bytes);
            });
    }
    void add_counters(sd::WriteCounters& t) const
    {
        a->visit(
            [&](auto& x)
            {
                const sd::WriteCounters c = x.native().write_counters();
                t.claim_wait += c.claim_wait;
                t.claim_spin += c.claim_spin;
                t.cas_lost += c.cas_lost;
                t.n_append += x.native().appended();
            });
    }
};

/// @brief The extras as device::kokkos::DynArray, by bench_array.h's choice of types: the mask a
///        BitArray in zero_or_value (bools packed), the variant's Array<bool> otherwise; conn a
///        pattern array in zero_or_value and zero_any, the zero variant's otherwise. Each
///        re-chunked on its own by the advisor's ticks (advise()), as in shrink_bench's dyn
///        builds; the fifteen main arrays stay at S, written in fused kernels (one kernel per
///        combination of their sizes otherwise).
template <unsigned int S, sd::Variant V>
struct ShrinkExtras
{
    static constexpr bool        packed   = V == sd::Variant::zero_or_value;
    static constexpr sd::Variant conn_var = V == sd::Variant::zero ? sd::Variant::zero : sd::Variant::pattern;
    using MaskElem                        = std::conditional_t<packed, shrink_array::Bit, bool>;

    ShrinkDynOne<Point3, V>     point;
    ShrinkDynOne<Cell, V>       cell;
    ShrinkDynOne<MaskElem, V>   mask;
    ShrinkDynOne<int, conn_var> conn;

    /// @details Append-buffers: a struct phase writes at most the window; a mask iteration a
    ///          constant segment in 32 whole; a conn iteration a band, a sixteenth.
    explicit ShrinkExtras(const ExtraSizes& n)
        : point(n.point, phase_append())
        , cell(n.point, phase_append())
        , mask(n.mask, std::max<unsigned long long>(1024, static_cast<unsigned long long>(n.mask / 16)))
        , conn(n.conn, std::max<unsigned long long>(1024, static_cast<unsigned long long>(n.conn / 8)))
    {
        if constexpr (V == sd::Variant::zero_or_value)
        {
            // shrink_bench.cpp's maybe_set_second_value (kept across re-chunks); the mask's is
            // true, implied.
            point.a->visit([](auto& x) { x.native().set_second_value(second_value_p()); });
            cell.a->visit([](auto& x) { x.native().set_second_value(second_value_cell()); });
        }
    }
    /// @brief The struct phase's end: one end_write() for array_point and array_cell.
    void end_write_struct() const
    {
        point.a->visit([&](auto& p) { cell.a->visit([&](auto& c) { sk::end_write(p, c); }); });
    }
    unsigned long long compress() const
    {
        unsigned long long folded = 0;
        point.a->visit(
            [&](auto& p)
            {
                cell.a->visit([&](auto& c) { mask.a->visit([&](auto& m) { folded = sk::compress(p, c, m); }); });
            });
        return folded + conn.a->compress();
    }
    [[nodiscard]] double bytes() const
    {
        return point.bytes() + cell.bytes() + mask.bytes() + conn.bytes();
    }
    [[nodiscard]] double tables() const
    {
        return point.tables() + cell.tables() + mask.tables() + conn.tables();
    }
    [[nodiscard]] double reserved() const
    {
        return point.reserved() + cell.reserved() + mask.reserved() + conn.reserved();
    }
    [[nodiscard]] sd::WriteCounters counters() const
    {
        sd::WriteCounters t{};
        point.add_counters(t);
        cell.add_counters(t);
        mask.add_counters(t);
        conn.add_counters(t);
        return t;
    }
    /// @brief shrink_bench's advisor_tick for these arrays: RechunkDecider::consider() of each.
    void advise(sd::RechunkDecider& d, int tick, const ExtraSizes& n) const
    {
        if (n.point > 0)
        {
            (void)d.consider(*point.a, tick, "array_point");
            (void)d.consider(*cell.a, tick, "array_cell");
        }
        if (n.mask > 0)
        {
            (void)d.consider(*mask.a, tick, "array_mask");
        }
        if (n.conn > 0)
        {
            (void)d.consider(*conn.a, tick, "array_conn");
        }
    }
    /// @brief The chunk sizes of the moment.
    [[nodiscard]] std::string sizes() const
    {
        return "point " + std::to_string(point.a->chunk_size()) + ", cell " + std::to_string(cell.a->chunk_size()) +
               ", mask " + std::to_string(mask.a->chunk_size()) + ", conn " + std::to_string(conn.a->chunk_size());
    }
};

/// @brief bench_phase_struct_fill, bench_phase_mask_fill, bench_phase_conn_fill.
template <typename X>
void fill_extras(const X& x, const ExtraSizes& n, Int interval)
{
    if (n.point > 0)
    {
        const Int sz = n.point;
        const Int b1 = sz / 2, b2 = sz - (sz / 3), b3 = sz - (sz / 4);
        const Int b4 = std::min(b3 + interval, sz);
        x.point.fill(
            sz, KOKKOS_LAMBDA(Int i) {
                return i < b1   ? Point3{}
                       : i < b2 ? second_value_p()
                       : i < b3 ? Point3{2., 0., 0.}
                       : i < b4 ? Point3{static_cast<double>(i), 0.5, static_cast<double>(i % 7)}
                                : Point3{};
            });
        x.cell.fill(
            sz, KOKKOS_LAMBDA(Int i) {
                return i < b1   ? Cell{}
                       : i < b2 ? second_value_cell()
                       : i < b3 ? Cell{2, 1.f}
                       : i < b4 ? Cell{static_cast<std::int32_t>(i % 5), static_cast<float>(i % 3) * 0.25f}
                                : Cell{};
            });
    }
    if (n.mask > 0)
    {
        x.mask.fill(n.mask, KOKKOS_LAMBDA(Int i) { return mask_initial(i); });
    }
    if (n.conn > 0)
    {
        const Int layer = (conn_nx + 1) * ((n.conn / conn_row) + 1);
        x.conn.fill(n.conn, KOKKOS_LAMBDA(Int i) { return conn_value(i, layer, 0); });
    }
    Kokkos::fence();
}

// The extras' kernels, templates on the accesses: a DynArray's come from inside visit(),
// and a kernel's lambda may not be written in another lambda (nvcc), so the phases below
// call these from their visit() lambdas.

/// @brief The struct window's writes (bench_phase_struct_compute).
template <typename PW, typename CW>
void struct_write_kernel(const PW& pw, const CW& cw, const Window& win, double dk)
{
    const Int t1 = win.t1, t2 = win.t2;
    Kokkos::parallel_for(
        "struct compute", Kokkos::RangePolicy<>(win.start0, win.end0), KOKKOS_LAMBDA(Int i) {
            if (i < t1)
            {
                pw(i) = Point3{};
                cw(i) = Cell{};
            }
            else if (i < t2)
            {
                pw(i) = second_value_p();
                cw(i) = second_value_cell();
            }
            else
            {
                const Point3 p = pw(i);
                const Cell   c = cw(i);
                pw(i)          = Point3{p.x + (0.5 * dk), (0.5 * p.y) + 1., p.z + p.x};
                cw(i)          = Cell{(c.material + 1) & 7, (0.5f * c.fraction) + 0.25f};
            }
        });
}

/// @brief The struct window's read sweep.
template <typename PR, typename CR>
double struct_read_kernel(const PR& pr, const CR& cr, Int lo, Int hi)
{
    double sum = 0;
    Kokkos::parallel_reduce(
        "struct read", Kokkos::RangePolicy<>(lo, hi),
        KOKKOS_LAMBDA(Int i, double& s) {
            const Point3 p = pr(i);
            const Cell   c = cr(i);
            s += p.x + (p.y * static_cast<double>(c.fraction)) + p.z + static_cast<double>(c.material);
        },
        sum);
    return sum;
}

/// @brief The struct window back to the null element.
template <typename PW, typename CW>
void struct_reset_kernel(const PW& pw, const CW& cw, Int lo, Int hi)
{
    Kokkos::parallel_for(
        "struct reset", Kokkos::RangePolicy<>(lo, hi), KOKKOS_LAMBDA(Int i) {
            pw(i) = Point3{};
            cw(i) = Cell{};
        });
}

/// @brief The struct checksum: every member of every element.
template <typename PR, typename CR>
double struct_sum_kernel(const PR& pr, const CR& cr, Int n)
{
    double part = 0;
    Kokkos::parallel_reduce(
        "struct checksum", n,
        KOKKOS_LAMBDA(Int i, double& s) {
            const Point3 p = pr(i);
            const Cell   c = cr(i);
            s += p.x + p.y + p.z + static_cast<double>(c.material) + static_cast<double>(c.fraction);
        },
        part);
    return part;
}

/// @brief The mask's flips (bench_phase_mask_compute).
template <typename M, typename W>
void mask_write_kernel(const W& w, Int n, Int k)
{
    Kokkos::parallel_for(
        "mask compute", n, KOKKOS_LAMBDA(Int i) {
            if (!mask_written(i, k))
            {
                return;
            }
            // A constant segment: every element turns (all equal, so each its own); a mixed
            // one: the elements mask_flips picks.
            if (mask_kind(i / mask_segment) < 2 || mask_flips(i, k))
            {
                const bool now = static_cast<bool>(static_cast<M>(w(i)));
                w(i)           = M(!now);
            }
        });
}

/// @brief The true elements of the blocks written at iteration @p k (k < 0: of all).
template <typename M, typename R>
long long mask_count_kernel(const R& r, Int n, Int k)
{
    long long count = 0;
    Kokkos::parallel_reduce(
        "mask read", n,
        KOKKOS_LAMBDA(Int i, long long& c) {
            if ((k < 0 || mask_written(i, k)) && static_cast<bool>(static_cast<M>(r(i))))
            {
                ++c;
            }
        },
        count);
    return count;
}

/// @brief Element t % conn_row of band @p band's (t / conn_row)-th row.
KOKKOS_INLINE_FUNCTION Int conn_at(Int t, Int band)
{
    return ((band + (conn_bands * (t / conn_row))) * conn_row) + (t % conn_row);
}

/// @brief The band's gather.
template <typename R>
long long conn_gather_kernel(const R& r, Int m, Int band)
{
    long long sum = 0;
    Kokkos::parallel_reduce(
        "conn gather", m, KOKKOS_LAMBDA(Int t, long long& s) { s += static_cast<int>(r(conn_at(t, band))); }, sum);
    return sum;
}

/// @brief The band renumbered.
template <typename W>
void conn_write_kernel(const W& w, Int m, Int band, Int layer, Int k)
{
    Kokkos::parallel_for(
        "conn renumber", m, KOKKOS_LAMBDA(Int t) {
            const Int i = conn_at(t, band);
            w(i)        = conn_value(i, layer, conn_rotation(i / conn_row, k));
        });
}

/// @brief The node numbers' sum.
template <typename R>
long long conn_sum_kernel(const R& r, Int n)
{
    long long part = 0;
    Kokkos::parallel_reduce(
        "conn checksum", n, KOKKOS_LAMBDA(Int i, long long& s) { s += static_cast<int>(r(i)); }, part);
    return part;
}

/// @brief bench_phase_struct_compute: the window's nulls, second values and updates, then a
///        read sweep of it into the returned sum.
template <typename X>
double struct_compute(const X& x, Int k, const Window& win)
{
    const auto dk = static_cast<double>(k % 3);
    x.point.with_write([&](const auto& pw) { x.cell.with_write([&](const auto& cw) { struct_write_kernel(pw, cw, win, dk); }); });
    x.end_write_struct();
    double sum = 0;
    x.point.with_read(
        [&](const auto& pr) { x.cell.with_read([&](const auto& cr) { sum = struct_read_kernel(pr, cr, win.start0, win.end0); }); });
    return sum;
}

/// @brief bench_phase_struct_reset: the window back to the null element.
template <typename X>
void struct_reset(const X& x, const Window& win)
{
    x.point.with_write([&](const auto& pw)
                       { x.cell.with_write([&](const auto& cw) { struct_reset_kernel(pw, cw, win.start0, win.end0); }); });
    x.end_write_struct();
}

/// @brief bench_phase_mask_compute: a constant segment in 32 turned to the other constant, ~1
///        element in 61 of a mixed block in 16 flipped; then the written blocks counted.
template <typename X>
long long mask_compute(const X& x, Int n, Int k)
{
    using M = typename X::MaskElem;
    x.mask.with_write([&](const auto& w) { mask_write_kernel<M>(w, n, k); });
    x.mask.end_write();
    long long count = 0;
    x.mask.with_read([&](const auto& r) { count = mask_count_kernel<M>(r, n, k); });
    return count;
}

/// @brief bench_phase_conn_compute: band k % 16 read (the gather), then renumbered.
template <typename X>
long long conn_compute(const X& x, Int n, Int k)
{
    const Int rows      = n / conn_row;
    const Int band      = k % conn_bands;
    const Int band_rows = rows > band ? ((rows - band - 1) / conn_bands) + 1 : 0;
    const Int layer     = (conn_nx + 1) * (rows + 1);
    const Int m         = band_rows * conn_row;
    long long sum       = 0;
    x.conn.with_read([&](const auto& r) { sum = conn_gather_kernel(r, m, band); });
    x.conn.with_write([&](const auto& w) { conn_write_kernel(w, m, band, layer, k); });
    x.conn.end_write();
    return sum;
}

/// @brief The extras' checksum: every member of every element, the mask's true elements, the
///        node numbers (as a double: the sum of the integers is exact below 2^53).
template <typename X>
double extras_checksum(const X& x, const ExtraSizes& n)
{
    using M    = typename X::MaskElem;
    double sum = 0;
    if (n.point > 0)
    {
        x.point.with_read([&](const auto& pr)
                          { x.cell.with_read([&](const auto& cr) { sum += struct_sum_kernel(pr, cr, n.point); }); });
    }
    if (n.mask > 0)
    {
        x.mask.with_read([&](const auto& r) { sum += static_cast<double>(mask_count_kernel<M>(r, n.mask, -1)); });
    }
    if (n.conn > 0)
    {
        x.conn.with_read([&](const auto& r) { sum += static_cast<double>(conn_sum_kernel(r, n.conn)); });
    }
    return sum;
}

/// @brief One device::kokkos::Array of fixed chunk size S (the ten other arrays).
template <typename T, unsigned int S, sd::Variant V>
struct ShrinkOne
{
    std::unique_ptr<sk::Array<T, S, V>> a;

    /// @details The arena from 1/g_arena_div of the chunks, as the five arrays; an
    ///          append-buffer of @p append entries.
    ShrinkOne(Int n, unsigned long long append)
    {
        const Int  len    = n > 0 ? n : 1;
        const auto chunks = static_cast<unsigned long long>((len + S - 1) / S);
        a = std::make_unique<sk::Array<T, S, V>>(len, chunks / static_cast<unsigned long long>(g_arena_div) + 64, T{},
                                                 append);
    }
    [[nodiscard]] auto write() const
    {
        return a->write();
    }
    [[nodiscard]] auto read() const
    {
        return a->read();
    }
    template <typename F>
    void fill(Int n, const F& f) const
    {
        a->parallel_for_chunks(0, n, KOKKOS_LAMBDA(Int i) { return T(f(i)); });
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(a->bytes());
    }
    [[nodiscard]] double tables() const
    {
        return static_cast<double>(a->table_bytes());
    }
    [[nodiscard]] double reserved() const
    {
        return static_cast<double>(a->arena_bytes()) -
               static_cast<double>(a->materialised()) * static_cast<double>(sd::Array<T, S, V>::slot_bytes);
    }
    void add_counters(sd::WriteCounters& t) const
    {
        const sd::WriteCounters c = a->native().write_counters();
        t.claim_wait += c.claim_wait;
        t.claim_spin += c.claim_spin;
        t.cas_lost += c.cas_lost;
        t.n_append += a->native().appended();
    }
};

// ─── The ten other arrays of bench_phase_fill / bench_phase_compute ─────────
// array_int, array_complex, array_float, array_short, array_char, array_long, array_ulong,
// array_quant, array_bool, array_bool_bits: written in the same loops as the five doubles,
// so with them the phases run the CPU's loop bodies whole (the fused kernels below,
// *_all), the five's parts the bench had left out included (the read-modify-write's
// updates of arr2 to arr5, the band [4/10, 5/10) of the window, the reads' flag from
// array_bool). The CPU resizes array_float, array_short and array_char to sz after the fill:
// here they are of sz from the start, filled as they stand after that resize.

using Cplx = Kokkos::complex<double>;

/// @name bench_array.h's constants of the ten
/// @{
constexpr float         second_value_f0 = 1;
constexpr float         second_value_f1 = 12;
constexpr short         second_value_s0 = 5;
constexpr short         second_value_s1 = 7;
constexpr short         second_value_s2 = 4;
constexpr unsigned char second_value_c0 = 3;
constexpr unsigned char second_value_c1 = 4;
constexpr int           second_value_i  = 1;
constexpr int           other_second_i  = 10;
constexpr double        double_bands    = 200000;
/// bench_phase_compute.cpp's bench_ulong_mask at its default (CHUNK_BENCH_ULONG_BANDS 4096).
constexpr unsigned long ulong_mask = (1UL << 20) - 1UL;
/// @}

/// @name bench_utils.cpp's correlations
/// @{
KOKKOS_INLINE_FUNCTION Int linear_correlation(Int index, Int sz, Int sz1)
{
    return static_cast<Int>((static_cast<double>(sz1) / static_cast<double>(sz)) * static_cast<double>(index));
}
KOKKOS_INLINE_FUNCTION Int exponential_correlation(Int index, Int sz, Int sz1, double rate)
{
    return static_cast<Int>(static_cast<double>(sz1) *
                            Kokkos::pow(static_cast<double>(index) / static_cast<double>(sz), rate));
}
KOKKOS_INLINE_FUNCTION Int interpolation(Int index, Int sz, Int sz1)
{
    return static_cast<Int>(static_cast<double>(sz1) *
                            Kokkos::sqrt(static_cast<double>(index) / static_cast<double>(sz)));
}
/// @}

/// @brief The ten arrays' accesses of one phase (array_quant aside), captured by value.
template <typename AI,
          typename AC,
          typename AF,
          typename AS,
          typename ACH,
          typename AL,
          typename AUL,
          typename AB,
          typename ABB>
struct TenAcc
{
    AI  i;
    AC  c;
    AF  f;
    AS  s;
    ACH ch;
    AL  l;
    AUL ul;
    AB  b;
    ABB bb;
};

template <typename... A>
TenAcc<A...> ten_acc(const A&... a)
{
    return {a...};
}

/// @brief The ten as Kokkos::View (array_bool and array_bool_bits a byte per bool).
struct FlatTen
{
    using BitsElem = bool;

    FlatOne<int>           i;
    FlatOne<Cplx>          c;
    FlatOne<float>         f;
    FlatOne<short>         s;
    FlatOne<unsigned char> ch;
    FlatOne<long>          l;
    FlatOne<unsigned long> ul;
    FlatOne<double>        q;
    FlatOne<bool>          b;
    FlatOne<bool>          bb;

    explicit FlatTen(Int n) : i(n), c(n), f(n), s(n), ch(n), l(n), ul(n), q(n), b(n), bb(n) {}
    [[nodiscard]] auto write() const
    {
        return ten_acc(i.write(), c.write(), f.write(), s.write(), ch.write(), l.write(), ul.write(), b.write(),
                       bb.write());
    }
    [[nodiscard]] auto read() const
    {
        return write();
    }
    [[nodiscard]] double bytes() const
    {
        return i.bytes() + c.bytes() + f.bytes() + s.bytes() + ch.bytes() + l.bytes() + ul.bytes() + q.bytes() +
               b.bytes() + bb.bytes();
    }
    static double tables()
    {
        return 0;
    }
    static double reserved()
    {
        return 0;
    }
    static void add_counters(sd::WriteCounters& /*t*/) {}
};

/// @brief The ten as device::kokkos::Array of the variant; array_bool_bits a BitArray in
///        zero_or_value (bench_array.h, BenchBoolBitsArray), the second values of
///        shrink_bench.cpp's maybe_set_second_value.
template <unsigned int S, sd::Variant V>
struct ShrinkTen
{
    static constexpr bool packed = V == sd::Variant::zero_or_value;
    using BitsElem               = std::conditional_t<packed, shrink_array::Bit, bool>;

    ShrinkOne<int, S, V>           i;
    ShrinkOne<Cplx, S, V>          c;
    ShrinkOne<float, S, V>         f;
    ShrinkOne<short, S, V>         s;
    ShrinkOne<unsigned char, S, V> ch;
    ShrinkOne<long, S, V>          l;
    ShrinkOne<unsigned long, S, V> ul;
    ShrinkOne<double, S, V>        q;
    ShrinkOne<bool, S, V>          b;
    ShrinkOne<BitsElem, S, V>      bb;

    /// @details The append-buffers of the five arrays (ShrinkStore).
    explicit ShrinkTen(Int n)
        : i(n, append())
        , c(n, append())
        , f(n, append())
        , s(n, append())
        , ch(n, append())
        , l(n, append())
        , ul(n, append())
        , q(n, append())
        , b(n, append())
        , bb(n, append())
    {
        if constexpr (packed)
        {
            i.a->native().set_second_value(second_value_i);
            c.a->native().set_second_value(Cplx(1., 0.));
            f.a->native().set_second_value(second_value_f0);
            s.a->native().set_second_value(second_value_s0);
            ch.a->native().set_second_value(second_value_c0);
            l.a->native().set_second_value(1L);
            ul.a->native().set_second_value(1UL);
        }
    }
    static unsigned long long append()
    {
        return phase_append();
    }
    [[nodiscard]] auto write() const
    {
        return ten_acc(i.write(), c.write(), f.write(), s.write(), ch.write(), l.write(), ul.write(), b.write(),
                       bb.write());
    }
    [[nodiscard]] auto read() const
    {
        return ten_acc(i.read(), c.read(), f.read(), s.read(), ch.read(), l.read(), ul.read(), b.read(), bb.read());
    }
    [[nodiscard]] double bytes() const
    {
        return i.bytes() + c.bytes() + f.bytes() + s.bytes() + ch.bytes() + l.bytes() + ul.bytes() + q.bytes() +
               b.bytes() + bb.bytes();
    }
    [[nodiscard]] double tables() const
    {
        return i.tables() + c.tables() + f.tables() + s.tables() + ch.tables() + l.tables() + ul.tables() + q.tables() +
               b.tables() + bb.tables();
    }
    [[nodiscard]] double reserved() const
    {
        return i.reserved() + c.reserved() + f.reserved() + s.reserved() + ch.reserved() + l.reserved() +
               ul.reserved() + q.reserved() + b.reserved() + bb.reserved();
    }
    void add_counters(sd::WriteCounters& t) const
    {
        i.add_counters(t);
        c.add_counters(t);
        f.add_counters(t);
        s.add_counters(t);
        ch.add_counters(t);
        l.add_counters(t);
        ul.add_counters(t);
        q.add_counters(t);
        b.add_counters(t);
        bb.add_counters(t);
    }
};

/// @brief The end of a write phase over the fifteen arrays: one end_write() for all of them
///        (one fence, one wait, one settle kernel), as a code writing them in one kernel would.
inline void end_write_all(const FlatStore& /*st*/, const FlatTen& /*ten*/)
{
    Kokkos::fence();
}
template <unsigned int S, sd::Variant V>
void end_write_all(const ShrinkStore<S, V>& st, const ShrinkTen<S, V>& t)
{
    const auto& a = st.a;
    sk::end_write(*a[0], *a[1], *a[2], *a[3], *a[4], *t.i.a, *t.c.a, *t.f.a, *t.s.a, *t.ch.a, *t.l.a, *t.ul.a, *t.b.a,
                  *t.bb.a);
}

/// @brief compress() of the fifteen arrays: one call for all of them.
inline unsigned long long compress_all15(const FlatStore& /*st*/, const FlatTen& /*ten*/)
{
    return 0;
}
template <unsigned int S, sd::Variant V>
unsigned long long compress_all15(const ShrinkStore<S, V>& st, const ShrinkTen<S, V>& t)
{
    const auto& a = st.a;
    return sk::compress(*a[0], *a[1], *a[2], *a[3], *a[4], *t.i.a, *t.c.a, *t.f.a, *t.s.a, *t.ch.a, *t.l.a, *t.ul.a,
                        *t.q.a, *t.b.a, *t.bb.a);
}

/// @brief bench_phase_fill's bands for the ten, as they stand after the resize of
///        array_float, array_short, array_char to sz.
template <typename T>
void fill_ten(const T& t, Int sz, Int interval)
{
    const Int b1 = sz / 2, b2 = sz - (sz / 3), b3 = sz - (sz / 4);
    const Int b4 = std::min(b3 + interval, sz);
    const Int b5 = std::min(b4 + interval, sz);
    // The band of i: 0 below sz/2, 1 the second values, 2 the other constants, 3 the
    // read-modify-writes, 4 the interval after them, 5 the rest.
    const auto band = KOKKOS_LAMBDA(Int i)
    {
        return i < b1 ? 0 : i < b2 ? 1 : i < b3 ? 2 : i < b4 ? 3 : i < b5 ? 4 : 5;
    };
    t.i.fill(
        sz, KOKKOS_LAMBDA(Int i) {
            const int b = band(i);
            return b == 1 ? second_value_i : b == 2 ? other_second_i : 0;
        });
    t.c.fill(
        sz, KOKKOS_LAMBDA(Int i) {
            const int b = band(i);
            return b == 1 ? Cplx(1., 0.) : b == 2 ? Cplx(10., 20.) : b == 3 ? Cplx(1., 2.) : Cplx(0., 0.);
        });
    t.f.fill(
        sz, KOKKOS_LAMBDA(Int i) {
            const int b = band(i);
            return b == 2 ? 3 * second_value_f0 : b == 3 ? second_value_f0 + 1 : b == 4 ? second_value_f1 : 0.f;
        });
    t.s.fill(sz, KOKKOS_LAMBDA(Int i) { return static_cast<short>(i >= sz / 4 && i < sz / 2 ? second_value_s0 : 0); });
    t.ch.fill(
        sz, KOKKOS_LAMBDA(Int i) {
            const int b = band(i);
            return static_cast<unsigned char>(b == 2 ? 2 * second_value_c0 : b == 3 ? 1 : b == 4 ? second_value_c1 : 0);
        });
    t.l.fill(sz, KOKKOS_LAMBDA(Int i) { return band(i) == 1 ? 1L : 0L; });
    t.ul.fill(sz, KOKKOS_LAMBDA(Int i) { return band(i) == 1 ? 1UL : 0UL; });
    // One level per band of 1024 elements, up to 2 x 200000 + 1 distinct values.
    t.q.fill(
        sz, KOKKOS_LAMBDA(Int i) {
            return band(i) == 1
                       ? Kokkos::round(Kokkos::sin(static_cast<double>(i / 1024)) * double_bands) / double_bands
                       : 0.0;
        });
    t.b.fill(sz, KOKKOS_LAMBDA(Int i) { return band(i) == 1 || band(i) == 2; });
    t.bb.fill(sz, KOKKOS_LAMBDA(Int i) { return band(i) == 1 || band(i) == 2; });
}

/// @brief bench_phase_compute's two loops around the window, the fifteen arrays.
template <typename Store, typename Ten>
void around_all(const Store& st, const Ten& ten, Int sz, Int k, const Window& win)
{
    const auto w     = st.write();
    const auto t     = ten.write();
    const Int  dec   = k % 16;
    const Int  begin = std::max<Int>(win.start0 - 512, 0);
    const Int  e0    = win.end0;
    const Int  after = std::min(e0 + 256, sz);
    const auto kd    = static_cast<double>(k);
    Kokkos::parallel_for(
        "before window", Kokkos::RangePolicy<>(begin, win.start0), KOKKOS_LAMBDA(Int i) {
            const Int    offset = i - begin;
            const double x      = static_cast<double>(i) + kd;
            if (offset < 60 + dec)
            {
                t.c(i)      = Cplx(Kokkos::sin(x), Kokkos::cos(x));
                w.a1(i)     = 0.0;
                w.a2(i)     = second_value_d;
                w.a3(i)     = Kokkos::tan(x);
                w.a4(i)     = 0.0;
                w.a5(i)     = Kokkos::sin(x);
                t.i(i)      = 0;
                t.f(offset) = static_cast<float>(Kokkos::cos(static_cast<double>(i) - kd));
                t.s(offset) = 0;
                t.ch(i)     = 0;
            }
            else if (offset < 120 + dec)
            {
                t.c(i)      = Cplx(0., 0.);
                w.a1(i)     = second_value_d;
                w.a2(i)     = 0.0;
                w.a3(i)     = 0.0;
                w.a4(i)     = second_value_d1;
                w.a5(i)     = 0.0;
                t.i(i)      = 1;
                t.f(offset) = 0.f;
                t.s(offset) = 1;
                t.ch(i)     = 0;
            }
            else if (offset < 240 + dec)
            {
                t.c(i)      = Cplx(1., 0.);
                w.a1(i)     = 0.0;
                w.a2(i)     = Kokkos::sin(x);
                w.a3(i)     = second_value_d;
                w.a4(i)     = 0.0;
                w.a5(i)     = second_value_d2;
                t.i(i)      = static_cast<int>(offset);
                t.f(offset) = second_value_f0;
                t.s(offset) = second_value_s0;
                t.ch(i)     = second_value_c0;
            }
            else if (offset < 360 + dec)
            {
                t.c(i)      = Cplx(0., 0.);
                w.a1(i)     = Kokkos::cos(x);
                w.a2(i)     = 0.0;
                w.a3(i)     = 0.0;
                w.a4(i)     = 0.0;
                w.a5(i)     = 0.0;
                t.i(i)      = static_cast<int>(offset + 1);
                t.f(offset) = 0.f;
                t.s(offset) = 0;
                t.ch(i)     = 0;
            }
            else
            {
                t.c(i)      = Cplx(1., 0.);
                w.a1(i)     = 0.0;
                w.a2(i)     = second_value_d;
                w.a3(i)     = second_value_d;
                w.a4(i)     = second_value_d1;
                w.a5(i)     = second_value_d2;
                t.f(offset) = second_value_f1;
                t.s(offset) = second_value_s2;
                t.ch(i)     = 0;
                t.i(i)      = 0;
            }
        });
    Kokkos::parallel_for(
        "after window", Kokkos::RangePolicy<>(e0, after), KOKKOS_LAMBDA(Int i) {
            const double x = static_cast<double>(i);
            if (i % 3 == 0)
            {
                w.a1(i) = second_value_d;
                w.a2(i) = Kokkos::sin(x + kd);
                w.a3(i) = 0.0;
                w.a4(i) = second_value_d1;
                w.a5(i) = Kokkos::cos(x - kd);
                t.c(i)  = Cplx(0., 0.);
                t.i(i)  = 0;
                t.f(i)  = static_cast<float>(Kokkos::tan(x));
                t.s(i)  = 0;
                t.ch(i) = static_cast<unsigned char>(interpolation(i, sz, 128));
            }
            else
            {
                w.a1(i) = 0.0;
                w.a2(i) = 0.0;
                w.a3(i) = Kokkos::sin(x + kd);
                w.a4(i) = 0.0;
                w.a5(i) = Kokkos::cos(x + 2 * kd);
                t.c(i)  = Cplx(Kokkos::tan(x + (2 * kd)), Kokkos::cos(x - kd));
                t.i(i)  = static_cast<int>(i - k);
                t.f(i)  = 0.f;
                t.s(i)  = static_cast<short>(interpolation(i, sz, 32767));
                t.ch(i) = 0;
            }
        });
    end_write_all(st, ten);
}

/// @brief bench_phase_compute's window loop, the fifteen arrays (the operators chained on
///        one element computed in registers, one store per element and array).
template <typename Store, typename Ten>
void rewrite_all(const Store& st, const Ten& ten, Int sz, Int k, const Window& win)
{
    using BB      = typename Ten::BitsElem;
    const auto w  = st.write();
    const auto t  = ten.write();
    const Int  t1 = win.t1, t2 = win.t2;
    if (k % 4 != 0)
    {
        Kokkos::parallel_for(
            "rewrite", Kokkos::RangePolicy<>(win.start0, win.end0), KOKKOS_LAMBDA(Int i) {
                const double x  = static_cast<double>(i);
                const double a1 = Kokkos::sqrt(x);
                w.a1(i)         = a1;
                float f         = static_cast<float>(t.f(i)) + 1;
                Cplx  c(Kokkos::sqrt(static_cast<double>(i + 1)), Kokkos::sqrt(static_cast<double>(i - 1)));
                if (i > t1)
                {
                    w.a2(i) = Kokkos::cos(2 * x);
                    t.ch(i) = static_cast<unsigned char>(exponential_correlation(i, sz, 127, 2));
                    t.s(i)  = static_cast<short>(exponential_correlation(i, sz, 32767, 2));
                }
                if (i > t2)
                {
                    const double a2 = w.a2(i);
                    w.a3(i)         = Kokkos::sin(a1 + a2);
                    w.a4(i) *= static_cast<double>(w.a5(i)) + 1;
                    t.b(i)  = true;
                    t.bb(i) = BB(true);
                    int n   = static_cast<int>(i + 1);
                    n       = static_cast<int>(Kokkos::floor(Kokkos::log10(static_cast<double>(n))));
                    n *= n;
                    n       = -(n - 1) + 1;
                    t.i(i)  = n < 0 ? -n : n;
                    t.l(i)  = (2 * (static_cast<long>(i) + 1L)) - 1;
                    t.ul(i) = ((static_cast<unsigned long>(i) & ulong_mask) | 0xFFUL) & ~0x0FUL;
                    f -= 1.5f;
                    t.ch(i) = static_cast<unsigned char>(linear_correlation(i, sz, 127));
                    t.s(i)  = static_cast<short>(linear_correlation(i, sz, 32767));
                    c       = Cplx(a1, a2);
                    c       = 3. * c;
                    c       = c + Cplx(1., 3.);
                    c *= 2.;
                    c = Cplx(2., 3.) * c;
                    c = 2. / c;
                    c = 2. - c;
                    c = c - Cplx(4., 3.);
                    c = -c;
                }
                t.f(i) = f;
                t.c(i) = c;
            });
    }
    else
    {
        Kokkos::parallel_for(
            "rewrite constants", Kokkos::RangePolicy<>(win.start0, win.end0), KOKKOS_LAMBDA(Int i) {
                t.i(i)  = second_value_i;
                t.b(i)  = true;
                t.bb(i) = BB(true);
                w.a2(i) = .5;
                w.a3(i) = 2;
                w.a1(i) = static_cast<double>(w.a2(i)) * static_cast<double>(w.a3(i));
                w.a2(i) = second_value_d;
                w.a3(i) = second_value_d;
                w.a4(i) = second_value_d1;
                w.a5(i) = second_value_d2;
                w.a1(i) *= second_value_d;
                t.f(i)  = second_value_f1;
                t.ch(i) = second_value_c1;
                t.s(i)  = second_value_s1;
                t.c(i)  = Cplx(1., 0.);
            });
    }
    end_write_all(st, ten);
}

/// @brief bench_phase_compute's 20 read passes, the fifteen arrays: the flag from array_bool.
template <typename Store, typename Ten>
void reads_all(const Store& st, const Ten& ten, const Window& win, ReadSums& out)
{
    const auto r = st.read();
    const auto t = ten.read();
    for (int p = 0; p < 20; ++p)
    {
        const double val = static_cast<double>(p);
        double       s = 0, vr = 0, vi = 0;
        long long    lv = 0;
        Kokkos::parallel_reduce(
            "reads", Kokkos::RangePolicy<>(win.start0, win.end0),
            KOKKOS_LAMBDA(Int i, double& sp, long long& lp, double& rp, double& ip) {
                const double t1     = r.a1(i);
                const double t2     = r.a2(i);
                const double t3     = r.a3(i);
                const double t5     = r.a5(i);
                const Cplx   valc   = t.c(i);
                const bool   flag   = t.b(i);
                const int    ti     = t.i(i);
                const double common = Kokkos::cos(t1) + Kokkos::sin(t2) + Kokkos::atan(t3) + Kokkos::cos(val);
                const double arm    = flag ? common - (Kokkos::tan(t3) + Kokkos::cos(t5))
                                           : (Kokkos::sin(t1) + Kokkos::atan(t2) + Kokkos::cos(t3) + Kokkos::sin(val)) -
                                                 (Kokkos::sin(t3) + Kokkos::atan(t5));
                sp += common + arm;
                rp += Kokkos::cos(valc.real()) - static_cast<float>(t.f(i));
                ip += Kokkos::sin(valc.imag()) - static_cast<short>(t.s(i)) - static_cast<unsigned char>(t.ch(i));
                lp += ti > 0 ? ti : 0;
            },
            s, lv, vr, vi);
        out.val += s;
        out.long_val += lv;
        out.v_real += vr;
        out.v_im += vi;
    }
}

/// @brief bench_phase_compute's 2 read-modify-write passes, the fifteen arrays: the last
///        tenth of the window rewritten, the band [4/10, 5/10) put to constants.
template <typename Store, typename Ten>
double rmw_all(const Store& st, const Ten& ten, const Window& win)
{
    using BB            = typename Ten::BitsElem;
    double     sum      = 0;
    const Int  s0       = win.start0;
    const Int  e0       = win.end0;
    const Int  tenth    = (e0 - s0) / 10;
    const Int  beg_loc  = s0 + (4 * tenth);
    const Int  end_loc  = s0 + (5 * tenth);
    const auto beg_loc0 = static_cast<Int>(static_cast<double>(s0) + (4.8 * static_cast<double>(tenth)));
    for (int p = 0; p < 2; ++p)
    {
        const auto   w    = st.write();
        const auto   t    = ten.write();
        const double val  = static_cast<double>(p);
        double       part = 0;
        Kokkos::parallel_reduce(
            "rmw", Kokkos::RangePolicy<>(s0, e0),
            KOKKOS_LAMBDA(Int i, double& s) {
                double a1 = w.a1(i);
                double a2 = w.a2(i);
                double a3 = w.a3(i);
                double a4 = w.a4(i);
                double a5 = w.a5(i);
                float  f  = t.f(i);
                s += Kokkos::cos(a1) + Kokkos::sin(a2) + Kokkos::atan(a3) + Kokkos::cos(val);
                s += Kokkos::sin(a4) * Kokkos::cos(a5);
                s -= f + static_cast<short>(t.s(i)) - static_cast<unsigned char>(t.ch(i));
                if (i > e0 - tenth)
                {
                    a1 = (a2 * a3 * Kokkos::sin(a1)) + Kokkos::cos(val);
                    a1 += a2 - Kokkos::exp(Kokkos::fmod(a3, 700.0));
                    a1 -= a3 + Kokkos::tan(a2);
                    a1 += 1;
                    a2 = -(a2 - 1) + 1;
                    a2 *= a3;
                    a2 /= a1;
                    a4 += 1;
                    a5 *= 2;
                    f /= 1.01f;
                    f -= .5f;
                    Cplx c = t.c(i);
                    c /= Cplx(2., 3.);
                    c -= a1;
                    c *= a1;
                    c = Cplx(3., 2.) * a1 + a2 / Cplx(2., 2.);
                    c = a1 - Cplx(1., 2.) + a3 + Cplx(3., 1.);
                    c *= a1;
                    a1 = Kokkos::fmod(a1, 1e6);
                    a2 = Kokkos::fmod(a2, 1e6);
                    a3 = Kokkos::fmod(a3, 1e6);
                    a5 = Kokkos::fmod(a5, 1e6);
                    c  = Cplx(Kokkos::fmod(c.real(), 1e6), Kokkos::fmod(c.imag(), 1e6));
                    if (a2 >= 0)
                    {
                        a2 = Kokkos::sqrt(a2);
                    }
                    w.a1(i) = a1;
                    w.a2(i) = a2;
                    w.a3(i) = a3;
                    w.a4(i) = a4;
                    w.a5(i) = a5;
                    t.f(i)  = f;
                    t.c(i)  = c;
                    t.b(i)  = true;
                    t.bb(i) = BB(true);
                    t.i(i)  = static_cast<int>(i);
                }
                if (i > beg_loc && i < end_loc)
                {
                    w.a2(i) = 0.0;
                    w.a3(i) = 1.0;
                    w.a4(i) = 0.0;
                    w.a5(i) = 1.0;
                    // The CPU's chain of integer operators ((i & 0xF), |, ^, <<, >>, &, |, %, ~)
                    // ends on array_int[i] = 1: its intermediate values are never read.
                    int n = 1;
                    if (i > beg_loc0)
                    {
                        bool b = t.b(i);
                        n      = b ? 1 : 0;
                        f      = static_cast<float>(n) + 0.5f;
                        n      = static_cast<int>(f * 2);
                        // The four tests of the CPU: n < 10 always holds (n is 1 or 3).
                        b = b || n == 0 || n != 1 || n < 10 || n <= 100;
                        if (!b)
                        {
                            n++;
                        }
                        if (b && n > 0)
                        {
                            --n;
                        }
                        if (b || n < 0)
                        {
                            n--;
                        }
                        f       = -f;
                        n       = n + 1;
                        f       = f - 0.5f;
                        n       = n * 2;
                        n       = n / 3;
                        n       = b ? (f > 0 ? 1 : 2) : 0;
                        f       = static_cast<float>(n) + 0.5f;
                        n       = static_cast<int>(f * static_cast<double>(w.a1(i)));
                        t.b(i)  = b;
                        t.bb(i) = BB(b);
                        t.f(i)  = f;
                    }
                    else
                    {
                        t.c(i)  = Cplx(0., 0.);
                        t.f(i)  = 0.f;
                        t.ch(i) = 0;
                        t.s(i)  = 0;
                    }
                    t.i(i) = n;
                }
            },
            part);
        end_write_all(st, ten);
        sum += part;
    }
    return sum;
}

/// @brief The window and 256 past it back to zero, the fifteen arrays (array_quant aside).
template <typename Store, typename Ten>
void reset_all(const Store& st, const Ten& ten, Int sz, const Window& win)
{
    using BB       = typename Ten::BitsElem;
    const auto w   = st.write();
    const auto t   = ten.write();
    const Int  end = std::min(win.end0 + 256, sz);
    Kokkos::parallel_for(
        "reset", Kokkos::RangePolicy<>(win.start0, end), KOKKOS_LAMBDA(Int i) {
            w.a1(i) = 0.0;
            w.a2(i) = 0.0;
            w.a3(i) = 0.0;
            w.a4(i) = 0.0;
            w.a5(i) = 0.0;
            t.i(i)  = 0;
            t.c(i)  = Cplx(0., 0.);
            t.f(i)  = 0.f;
            t.s(i)  = 0;
            t.ch(i) = 0;
            t.l(i)  = 0L;
            t.ul(i) = 0UL;
            t.b(i)  = false;
            t.bb(i) = BB(false);
        });
    end_write_all(st, ten);
}

/// @brief The ten's checksum: every element as a double (a complex its two parts).
template <typename Ten>
double ten_checksum(const Ten& ten, Int sz)
{
    using BB     = typename Ten::BitsElem;
    const auto t = ten.read();
    const auto q = ten.q.read();
    double     s = 0;
    Kokkos::parallel_reduce(
        "ten checksum", sz,
        KOKKOS_LAMBDA(Int i, double& x) {
            const Cplx c = t.c(i);
            x += static_cast<double>(static_cast<int>(t.i(i))) + c.real() + c.imag() +
                 static_cast<double>(static_cast<float>(t.f(i))) + static_cast<double>(static_cast<short>(t.s(i))) +
                 static_cast<double>(static_cast<unsigned char>(t.ch(i))) +
                 static_cast<double>(static_cast<long>(t.l(i))) +
                 static_cast<double>(static_cast<unsigned long>(t.ul(i))) + static_cast<double>(q(i)) +
                 (static_cast<bool>(t.b(i)) ? 1.0 : 0.0) + (static_cast<bool>(static_cast<BB>(t.bb(i))) ? 1.0 : 0.0);
        },
        s);
    return s;
}

#if defined(CHUNK_EXP_ARENA_STATS)
/// Diagnostic only: arena.h's take() counters, summed per phase of the loop.
struct ArenaPhaseStats
{
    std::string        name;
    unsigned long long c[32];
    long long          h[13]; ///< sd::g_range_h over the phase
};
inline long long g_range_h_last[13] = {};
inline std::vector<ArenaPhaseStats> g_arena_phase;
inline void arena_snap(const char* name)
{
    Kokkos::fence();
    unsigned long long now[32];
    sd::take_stats(now);
    ArenaPhaseStats* row = nullptr;
    for (auto& r : g_arena_phase)
    {
        if (r.name == name)
        {
            row = &r;
        }
    }
    if (row == nullptr)
    {
        g_arena_phase.push_back(ArenaPhaseStats{name, {}, {}});
        row = &g_arena_phase.back();
    }
    for (int i = 0; i < 32; ++i)
    {
        row->c[i] += now[i];
    }
    for (int i = 0; i < 13; ++i)
    {
        row->h[i] += sd::g_range_h[i] - g_range_h_last[i];
        g_range_h_last[i] = sd::g_range_h[i];
    }
}
inline void arena_print()
{
    std::printf("  arena stats: arenas grown %lld, freed %lld, most alive at once %lld (every array)\n",
                sd::g_arenas_grown, sd::g_arenas_freed, sd::g_arenas_live_max);
    std::printf("  arena stats: ranges grown in place %lld, pieces given back %lld (every array)\n",
                sd::g_range_grown, sd::g_range_pieces_freed);
    std::printf("  arena stats: phase takes | arenas visited/take | shards tried/take | pops, failed | bumps, "
                "failed | none | empty masks | visited 1,2,3-4,5-8,9-16,17-32,33+ | present 1,2,3-4,5-8,9-16,17-32,33+\n");
    for (const auto& r : g_arena_phase)
    {
        const unsigned long long* c = r.c;
        if (c[0] == 0)
        {
            continue;
        }
        const double t = static_cast<double>(c[0]);
        std::printf("  arena stats: %-8s %llu | %.2f | %.2f | %llu, %llu | %llu, %llu | %llu | %llu |", r.name.c_str(),
                    c[0], static_cast<double>(c[1]) / t, static_cast<double>(c[2]) / t, c[3], c[4], c[5], c[6],
                    c[7], c[8]);
        for (int b = 0; b < 7; ++b)
        {
            std::printf(" %llu", c[16 + b]);
        }
        std::printf(" |");
        for (int b = 0; b < 7; ++b)
        {
            std::printf(" %llu", c[24 + b]);
        }
        std::printf("\n");
    }
    std::printf("  range stats: phase | growths, ms, MB mapped | again: growths, MB | release_free calls, ms | "
                "gave back: calls, MB | ms: to host, host loops, back, unmap\n");
    for (const auto& r : g_arena_phase)
    {
        const long long* h = r.h;
        if (h[0] == 0 && h[5] == 0)
        {
            continue;
        }
        std::printf("  range stats: %-8s %lld, %.1f, %.0f | %lld, %.0f | %lld, %.1f | %lld, %.0f | %.1f, %.1f, %.1f, %.1f\n",
                    r.name.c_str(), h[0],
                    static_cast<double>(h[1]) * 1e-6, static_cast<double>(h[2]) / 1048576.0, h[3],
                    static_cast<double>(h[4]) / 1048576.0, h[5], static_cast<double>(h[6]) * 1e-6, h[7],
                    static_cast<double>(h[8]) / 1048576.0, static_cast<double>(h[9]) * 1e-6,
                    static_cast<double>(h[10]) * 1e-6, static_cast<double>(h[11]) * 1e-6,
                    static_cast<double>(h[12]) * 1e-6);
    }
    g_arena_phase.clear();
}
    #define ARENA_SNAP(n) arena_snap(n)
#else
    #define ARENA_SNAP(n) ((void)0)
#endif

/// @brief Seconds of @p f, fenced on both sides.
template <typename F>
double timed(F&& f)
{
    Kokkos::fence();
    Kokkos::Timer t;
    f();
    Kokkos::fence();
    return t.seconds();
}

/// @brief The checksum of a whole array set: the sum of every element of the five arrays.
template <typename Store>
double checksum(const Store& st, Int sz)
{
    const auto r   = st.read();
    double     sum = 0;
    Kokkos::parallel_reduce(
        "checksum", sz, KOKKOS_LAMBDA(Int i, double& s) { s += r.a1(i) + r.a2(i) + r.a3(i) + r.a4(i) + r.a5(i); }, sum);
    return sum;
}

// ─── --split_kernels: the fifteen as DynArrays, one kernel per array ──────────────────────
//
// shrink_bench's dyn builds re-chunk each array on its own (RechunkDecider::consider() of
// every array). The fused kernels above cannot: a kernel is compiled for the chunk size of
// every array it touches, 4^15 combinations for the fifteen. Here each of the fifteen is a
// DynArray (256 to 2048) and every kernel touches one array only, so 4 instantiations each:
// - a phase first copies the range it works on of every array it reads into a flat scratch
//   view (one gather kernel per array read: a window, interval + 1024 elements at most);
// - then one kernel per array it writes: each element's program of the fused kernel run on
//   the scratch values in registers (SplitEl), the array's own value stored if the program
//   wrote it (the compiler drops what the array does not need);
// - the kernels of a phase launched one after the other, then one end_write() for all (one
//   fence, one wait: sk::end_write over DynArrays), one compress() for all (sk::compress). The
//   read passes reduce over the scratch.
// An element's program reads every value at its start or after the program wrote it, never
// another element's: the scratch is the fused kernel's input, so the results are the same.
// The checksums sum the arrays one by one: compared to the flat run's at 1e-10, as val_sum.

enum SplitField : int
{
    F_A1,
    F_A2,
    F_A3,
    F_A4,
    F_A5,
    F_I,
    F_C,
    F_F,
    F_S,
    F_CH,
    F_L,
    F_UL,
    F_B,
    F_BB,
    F_N
};

KOKKOS_INLINE_FUNCTION constexpr unsigned fbit(int f)
{
    return 1U << static_cast<unsigned>(f);
}

[[maybe_unused]] constexpr const char* split_names[F_N] = {"array_1",    "array_2",     "array_3",     "array_4",    "array_5",
                                          "array_int",  "array_complex", "array_float", "array_short", "array_char",
                                          "array_long", "array_ulong", "array_bool",  "array_bool_bits"};

/// @brief One element of the fifteen (array_quant aside), in registers: the values, which were
///        written (w), where array_float and array_short go (the before-window loop writes them
///        at the offset).
struct SplitEl
{
    double        a[5];
    int           in;
    Cplx          c;
    float         f;
    short         s;
    unsigned char ch;
    long          l;
    unsigned long ul;
    bool          b;
    bool          bb;
    unsigned      w;
    Int           fidx;
    Int           sidx;
};

[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_a(SplitEl& e, int k, double v)
{
    e.a[k] = v;
    e.w |= 1U << static_cast<unsigned>(k);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_i(SplitEl& e, int v)
{
    e.in = v;
    e.w |= fbit(F_I);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_c(SplitEl& e, const Cplx& v)
{
    e.c = v;
    e.w |= fbit(F_C);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_f(SplitEl& e, float v)
{
    e.f = v;
    e.w |= fbit(F_F);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_s(SplitEl& e, short v)
{
    e.s = v;
    e.w |= fbit(F_S);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_ch(SplitEl& e, unsigned char v)
{
    e.ch = v;
    e.w |= fbit(F_CH);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_l(SplitEl& e, long v)
{
    e.l = v;
    e.w |= fbit(F_L);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_ul(SplitEl& e, unsigned long v)
{
    e.ul = v;
    e.w |= fbit(F_UL);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_b(SplitEl& e, bool v)
{
    e.b = v;
    e.w |= fbit(F_B);
}
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void set_bb(SplitEl& e, bool v)
{
    e.bb = v;
    e.w |= fbit(F_BB);
}

/// @brief The scratch views: a phase's range of each array it reads.
struct SplitFlats
{
    Kokkos::View<double*>        a[5];
    Kokkos::View<int*>           in;
    Kokkos::View<Cplx*>          c;
    Kokkos::View<float*>         f;
    Kokkos::View<short*>         s;
    Kokkos::View<unsigned char*> ch;
    Kokkos::View<long*>          l;
    Kokkos::View<unsigned long*> ul;
    Kokkos::View<bool*>          b;
    Kokkos::View<bool*>          bb;

    explicit SplitFlats(Int n)
        : a{Kokkos::View<double*>("split a1", n), Kokkos::View<double*>("split a2", n),
            Kokkos::View<double*>("split a3", n), Kokkos::View<double*>("split a4", n),
            Kokkos::View<double*>("split a5", n)}
        , in("split int", n)
        , c("split complex", n)
        , f("split float", n)
        , s("split short", n)
        , ch("split char", n)
        , l("split long", n)
        , ul("split ulong", n)
        , b("split bool", n)
        , bb("split bool_bits", n)
    {
    }
    template <int F>
    [[nodiscard]] auto view() const
    {
        if constexpr (F < 5)
        {
            return a[F];
        }
        else if constexpr (F == F_I)
        {
            return in;
        }
        else if constexpr (F == F_C)
        {
            return c;
        }
        else if constexpr (F == F_F)
        {
            return f;
        }
        else if constexpr (F == F_S)
        {
            return s;
        }
        else if constexpr (F == F_CH)
        {
            return ch;
        }
        else if constexpr (F == F_L)
        {
            return l;
        }
        else if constexpr (F == F_UL)
        {
            return ul;
        }
        else if constexpr (F == F_B)
        {
            return b;
        }
        else
        {
            return bb;
        }
    }
};

/// @brief e's values of the arrays in @p need, from the scratch at @p j.
[[maybe_unused]] KOKKOS_INLINE_FUNCTION void split_load(SplitEl& e, const SplitFlats& fl, Int j, unsigned need)
{
    for (int k = 0; k < 5; ++k)
    {
        if ((need & (1U << static_cast<unsigned>(k))) != 0)
        {
            e.a[k] = fl.a[k](j);
        }
    }
    e.in = (need & fbit(F_I)) != 0 ? fl.in(j) : e.in;
    e.c  = (need & fbit(F_C)) != 0 ? fl.c(j) : e.c;
    e.f  = (need & fbit(F_F)) != 0 ? fl.f(j) : e.f;
    e.s  = (need & fbit(F_S)) != 0 ? fl.s(j) : e.s;
    e.ch = (need & fbit(F_CH)) != 0 ? fl.ch(j) : e.ch;
    e.l  = (need & fbit(F_L)) != 0 ? fl.l(j) : e.l;
    e.ul = (need & fbit(F_UL)) != 0 ? fl.ul(j) : e.ul;
    e.b  = (need & fbit(F_B)) != 0 ? fl.b(j) : e.b;
    e.bb = (need & fbit(F_BB)) != 0 ? fl.bb(j) : e.bb;
}

/// @brief Array F's value of @p e stored through @p w.
template <int F, typename BB, typename W>
KOKKOS_INLINE_FUNCTION void split_store(const W& w, const SplitEl& e, Int i)
{
    if constexpr (F < 5)
    {
        w(i) = e.a[F];
    }
    else if constexpr (F == F_I)
    {
        w(i) = e.in;
    }
    else if constexpr (F == F_C)
    {
        w(i) = e.c;
    }
    else if constexpr (F == F_F)
    {
        w(e.fidx) = e.f;
    }
    else if constexpr (F == F_S)
    {
        w(e.sidx) = e.s;
    }
    else if constexpr (F == F_CH)
    {
        w(i) = e.ch;
    }
    else if constexpr (F == F_L)
    {
        w(i) = e.l;
    }
    else if constexpr (F == F_UL)
    {
        w(i) = e.ul;
    }
    else if constexpr (F == F_B)
    {
        w(i) = e.b;
    }
    else
    {
        w(i) = BB(e.bb);
    }
}

/// @brief The range [first, last) of one array into its scratch view.
template <typename T, typename R, typename E>
void split_gather_kernel(const R& r, const Kokkos::View<E*>& out, Int first, Int last)
{
    Kokkos::parallel_for(
        "split gather", Kokkos::RangePolicy<>(first, last),
        KOKKOS_LAMBDA(Int i) { out(i - first) = static_cast<E>(static_cast<T>(r(i))); });
}

/// @brief Array F written over [first, last): each element's program @p body on the scratch.
template <int F, typename BB, typename W, typename Body>
void split_write_kernel(const W& w, const SplitFlats& fl, unsigned need, Int first, Int last, const Body& body)
{
    Kokkos::parallel_for(
        "split write", Kokkos::RangePolicy<>(first, last), KOKKOS_LAMBDA(Int i) {
            SplitEl e{};
            e.fidx = i;
            e.sidx = i;
            split_load(e, fl, i - first, need);
            body(e, i);
            if ((e.w & fbit(F)) != 0)
            {
                split_store<F, BB>(w, e, i);
            }
        });
}

/// @brief The five doubles as DynArrays, and the scratch of the split phases.
template <sd::Variant V>
struct SplitStore
{
    ShrinkDynOne<double, V> a1, a2, a3, a4, a5;
    SplitFlats              fl;

    static unsigned long long append()
    {
        return phase_append();
    }
    explicit SplitStore(Int n)
        : a1(n, append()), a2(n, append()), a3(n, append()), a4(n, append()), a5(n, append()), fl(g_interval + 1024)
    {
        if constexpr (V == sd::Variant::zero_or_value)
        {
            constexpr double second[5] = {1.0, 1.0, 1.0, 2.0, 100.0};
            const ShrinkDynOne<double, V>* five[5] = {&a1, &a2, &a3, &a4, &a5};
            for (int k = 0; k < 5; ++k)
            {
                const double v = second[k];
                five[k]->a->visit([v](auto& x) { x.native().set_second_value(v); });
            }
        }
    }
    [[nodiscard]] double bytes() const
    {
        // The scratch views (SplitFlats), here rather than in SplitFlats: this template is only
        // instantiated by the split units, so the main unit has no unreferenced member (#177).
        const auto n = static_cast<double>(fl.in.extent(0));
        const auto scratch =
            n * static_cast<double>(5 * sizeof(double) + sizeof(int) + sizeof(Cplx) + sizeof(float) + sizeof(short) +
                                    sizeof(unsigned char) + sizeof(long) + sizeof(unsigned long) + 2 * sizeof(bool));
        return a1.bytes() + a2.bytes() + a3.bytes() + a4.bytes() + a5.bytes() + scratch;
    }
    [[nodiscard]] double tables() const
    {
        return a1.tables() + a2.tables() + a3.tables() + a4.tables() + a5.tables();
    }
    [[nodiscard]] double reserved() const
    {
        return a1.reserved() + a2.reserved() + a3.reserved() + a4.reserved() + a5.reserved();
    }
    [[nodiscard]] sd::WriteCounters counters() const
    {
        sd::WriteCounters t{};
        a1.add_counters(t);
        a2.add_counters(t);
        a3.add_counters(t);
        a4.add_counters(t);
        a5.add_counters(t);
        return t;
    }
    [[nodiscard]] static const char* name()
    {
        return V == sd::Variant::zero            ? "device::kokkos::DynArray, zero, split kernels"
               : V == sd::Variant::zero_or_value ? "device::kokkos::DynArray, zero_or_value, split kernels"
                                                 : "device::kokkos::DynArray, zero_any, split kernels";
    }
};

/// @brief The ten as DynArrays (the members of ShrinkTen, so fill_ten serves both).
template <sd::Variant V>
struct SplitTen
{
    static constexpr bool packed = V == sd::Variant::zero_or_value;
    using BitsElem               = std::conditional_t<packed, shrink_array::Bit, bool>;

    ShrinkDynOne<int, V>           i;
    ShrinkDynOne<Cplx, V>          c;
    ShrinkDynOne<float, V>         f;
    ShrinkDynOne<short, V>         s;
    ShrinkDynOne<unsigned char, V> ch;
    ShrinkDynOne<long, V>          l;
    ShrinkDynOne<unsigned long, V> ul;
    ShrinkDynOne<double, V>        q;
    ShrinkDynOne<bool, V>          b;
    ShrinkDynOne<BitsElem, V>      bb;

    explicit SplitTen(Int n)
        : i(n, SplitStore<V>::append())
        , c(n, SplitStore<V>::append())
        , f(n, SplitStore<V>::append())
        , s(n, SplitStore<V>::append())
        , ch(n, SplitStore<V>::append())
        , l(n, SplitStore<V>::append())
        , ul(n, SplitStore<V>::append())
        , q(n, SplitStore<V>::append())
        , b(n, SplitStore<V>::append())
        , bb(n, SplitStore<V>::append())
    {
        if constexpr (packed)
        {
            i.a->visit([](auto& x) { x.native().set_second_value(second_value_i); });
            c.a->visit([](auto& x) { x.native().set_second_value(Cplx(1., 0.)); });
            f.a->visit([](auto& x) { x.native().set_second_value(second_value_f0); });
            s.a->visit([](auto& x) { x.native().set_second_value(second_value_s0); });
            ch.a->visit([](auto& x) { x.native().set_second_value(second_value_c0); });
            l.a->visit([](auto& x) { x.native().set_second_value(1L); });
            ul.a->visit([](auto& x) { x.native().set_second_value(1UL); });
        }
    }
    [[nodiscard]] double bytes() const
    {
        return i.bytes() + c.bytes() + f.bytes() + s.bytes() + ch.bytes() + l.bytes() + ul.bytes() + q.bytes() +
               b.bytes() + bb.bytes();
    }
    [[nodiscard]] double tables() const
    {
        return i.tables() + c.tables() + f.tables() + s.tables() + ch.tables() + l.tables() + ul.tables() + q.tables() +
               b.tables() + bb.tables();
    }
    [[nodiscard]] double reserved() const
    {
        return i.reserved() + c.reserved() + f.reserved() + s.reserved() + ch.reserved() + l.reserved() +
               ul.reserved() + q.reserved() + b.reserved() + bb.reserved();
    }
    void add_counters(sd::WriteCounters& t) const
    {
        i.add_counters(t);
        c.add_counters(t);
        f.add_counters(t);
        s.add_counters(t);
        ch.add_counters(t);
        l.add_counters(t);
        ul.add_counters(t);
        q.add_counters(t);
        b.add_counters(t);
        bb.add_counters(t);
    }
};

/// @brief Array F of the fifteen.
template <int F, sd::Variant V>
const auto& split_field(const SplitStore<V>& st, const SplitTen<V>& t)
{
    if constexpr (F == F_A1)
    {
        return st.a1;
    }
    else if constexpr (F == F_A2)
    {
        return st.a2;
    }
    else if constexpr (F == F_A3)
    {
        return st.a3;
    }
    else if constexpr (F == F_A4)
    {
        return st.a4;
    }
    else if constexpr (F == F_A5)
    {
        return st.a5;
    }
    else if constexpr (F == F_I)
    {
        return t.i;
    }
    else if constexpr (F == F_C)
    {
        return t.c;
    }
    else if constexpr (F == F_F)
    {
        return t.f;
    }
    else if constexpr (F == F_S)
    {
        return t.s;
    }
    else if constexpr (F == F_CH)
    {
        return t.ch;
    }
    else if constexpr (F == F_L)
    {
        return t.l;
    }
    else if constexpr (F == F_UL)
    {
        return t.ul;
    }
    else if constexpr (F == F_B)
    {
        return t.b;
    }
    else
    {
        return t.bb;
    }
}

template <typename Fn, int... F>
void split_for_fields_impl(Fn&& fn, std::integer_sequence<int, F...> /*seq*/)
{
    (fn(std::integral_constant<int, F>{}), ...);
}

/// @brief fn(integral_constant<int, F>) for each of the fourteen fields (array_quant aside).
template <typename Fn>
void split_for_fields(Fn&& fn)
{
    split_for_fields_impl(fn, std::make_integer_sequence<int, F_N>{});
}

template <sd::Variant V, int... F>
void end_write_fields(const SplitStore<V>& st, const SplitTen<V>& t, std::integer_sequence<int, F...> /*seq*/)
{
    sk::end_write(*split_field<F>(st, t).a...);
}

/// @brief end_write() of the fourteen fields: one fence and one wait for all, as the Array run's
///        end_write_all (a field the phase did not write finishes at once, its counters clear).
///        Ended one by one, after each kernel, the phases cost about 2 ms more an iteration.
template <sd::Variant V>
void end_write_all(const SplitStore<V>& st, const SplitTen<V>& t)
{
    end_write_fields(st, t, std::make_integer_sequence<int, F_N>{});
}

/// @brief One split phase over [first, last): the arrays of @p need gathered, then each array
///        of @p writes written by its own kernel running @p body, then one end_write_all().
template <sd::Variant V, typename Body>
void split_phase(const SplitStore<V>& st,
                 const SplitTen<V>&   t,
                 unsigned             need,
                 unsigned             writes,
                 Int                  first,
                 Int                  last,
                 const Body&          body)
{
    if (last <= first)
    {
        return;
    }
    using BB = typename SplitTen<V>::BitsElem;
    split_for_fields(
        [&](auto fc)
        {
            constexpr int F = decltype(fc)::value;
            if ((need & fbit(F)) != 0)
            {
                const auto& one = split_field<F>(st, t);
                using T         = typename std::remove_cv_t<std::remove_reference_t<decltype(one)>>::value_type;
                const auto out  = st.fl.template view<F>();
                one.with_read([&](const auto& r) { split_gather_kernel<T>(r, out, first, last); });
            }
        });
    split_for_fields(
        [&](auto fc)
        {
            constexpr int F = decltype(fc)::value;
            if ((writes & fbit(F)) != 0)
            {
                const auto& one = split_field<F>(st, t);
                one.with_write([&](const auto& w) { split_write_kernel<F, BB>(w, st.fl, need, first, last, body); });
            }
        });
    end_write_all(st, t);
}

[[maybe_unused]] constexpr unsigned split_five = fbit(F_A1) | fbit(F_A2) | fbit(F_A3) | fbit(F_A4) | fbit(F_A5);

/// @brief The init bands of the five.
template <sd::Variant V>
void fill(const SplitStore<V>& st, Int sz, Int interval)
{
    const ShrinkDynOne<double, V>* five[5] = {&st.a1, &st.a2, &st.a3, &st.a4, &st.a5};
    for (int a = 0; a < 5; ++a)
    {
        five[a]->fill(sz, KOKKOS_LAMBDA(Int i) { return fill_value(a, i, sz, interval); });
    }
}

template <sd::Variant V, int... F>
unsigned long long
compress_fields(const SplitStore<V>& st, const SplitTen<V>& t, std::integer_sequence<int, F...> /*seq*/)
{
    return sk::compress(*split_field<F>(st, t).a..., *t.q.a);
}

/// @brief compress() of the fifteen: one fence and two waits for all, as the Array run's
///        compress_all15 (one by one, two waits each, they took 1.3x to 1.5x its time).
template <sd::Variant V>
unsigned long long compress_all15(const SplitStore<V>& st, const SplitTen<V>& t)
{
    return compress_fields(st, t, std::make_integer_sequence<int, F_N>{});
}

/// @brief around_all's two loops, one kernel per array.
template <sd::Variant V>
void around_all(const SplitStore<V>& st, const SplitTen<V>& ten, Int sz, Int k, const Window& win)
{
    const Int      dec    = k % 16;
    const Int      begin  = std::max<Int>(win.start0 - 512, 0);
    const Int      e0     = win.end0;
    const Int      after  = std::min(e0 + 256, sz);
    const auto     kd     = static_cast<double>(k);
    const unsigned writes = split_five | fbit(F_I) | fbit(F_C) | fbit(F_F) | fbit(F_S) | fbit(F_CH);
    split_phase(st, ten, 0U, writes, begin, win.start0,
                KOKKOS_LAMBDA(SplitEl & e, Int i) {
                    const Int    offset = i - begin;
                    const double x      = static_cast<double>(i) + kd;
                    e.fidx              = offset;
                    e.sidx              = offset;
                    if (offset < 60 + dec)
                    {
                        set_c(e, Cplx(Kokkos::sin(x), Kokkos::cos(x)));
                        set_a(e, 0, 0.0);
                        set_a(e, 1, second_value_d);
                        set_a(e, 2, Kokkos::tan(x));
                        set_a(e, 3, 0.0);
                        set_a(e, 4, Kokkos::sin(x));
                        set_i(e, 0);
                        set_f(e, static_cast<float>(Kokkos::cos(static_cast<double>(i) - kd)));
                        set_s(e, 0);
                        set_ch(e, 0);
                    }
                    else if (offset < 120 + dec)
                    {
                        set_c(e, Cplx(0., 0.));
                        set_a(e, 0, second_value_d);
                        set_a(e, 1, 0.0);
                        set_a(e, 2, 0.0);
                        set_a(e, 3, second_value_d1);
                        set_a(e, 4, 0.0);
                        set_i(e, 1);
                        set_f(e, 0.f);
                        set_s(e, 1);
                        set_ch(e, 0);
                    }
                    else if (offset < 240 + dec)
                    {
                        set_c(e, Cplx(1., 0.));
                        set_a(e, 0, 0.0);
                        set_a(e, 1, Kokkos::sin(x));
                        set_a(e, 2, second_value_d);
                        set_a(e, 3, 0.0);
                        set_a(e, 4, second_value_d2);
                        set_i(e, static_cast<int>(offset));
                        set_f(e, second_value_f0);
                        set_s(e, second_value_s0);
                        set_ch(e, second_value_c0);
                    }
                    else if (offset < 360 + dec)
                    {
                        set_c(e, Cplx(0., 0.));
                        set_a(e, 0, Kokkos::cos(x));
                        set_a(e, 1, 0.0);
                        set_a(e, 2, 0.0);
                        set_a(e, 3, 0.0);
                        set_a(e, 4, 0.0);
                        set_i(e, static_cast<int>(offset + 1));
                        set_f(e, 0.f);
                        set_s(e, 0);
                        set_ch(e, 0);
                    }
                    else
                    {
                        set_c(e, Cplx(1., 0.));
                        set_a(e, 0, 0.0);
                        set_a(e, 1, second_value_d);
                        set_a(e, 2, second_value_d);
                        set_a(e, 3, second_value_d1);
                        set_a(e, 4, second_value_d2);
                        set_f(e, second_value_f1);
                        set_s(e, second_value_s2);
                        set_ch(e, 0);
                        set_i(e, 0);
                    }
                });
    split_phase(st, ten, 0U, writes, e0, after,
                KOKKOS_LAMBDA(SplitEl & e, Int i) {
                    const double x = static_cast<double>(i);
                    if (i % 3 == 0)
                    {
                        set_a(e, 0, second_value_d);
                        set_a(e, 1, Kokkos::sin(x + kd));
                        set_a(e, 2, 0.0);
                        set_a(e, 3, second_value_d1);
                        set_a(e, 4, Kokkos::cos(x - kd));
                        set_c(e, Cplx(0., 0.));
                        set_i(e, 0);
                        set_f(e, static_cast<float>(Kokkos::tan(x)));
                        set_s(e, 0);
                        set_ch(e, static_cast<unsigned char>(interpolation(i, sz, 128)));
                    }
                    else
                    {
                        set_a(e, 0, 0.0);
                        set_a(e, 1, 0.0);
                        set_a(e, 2, Kokkos::sin(x + kd));
                        set_a(e, 3, 0.0);
                        set_a(e, 4, Kokkos::cos(x + 2 * kd));
                        set_c(e, Cplx(Kokkos::tan(x + (2 * kd)), Kokkos::cos(x - kd)));
                        set_i(e, static_cast<int>(i - k));
                        set_f(e, 0.f);
                        set_s(e, static_cast<short>(interpolation(i, sz, 32767)));
                        set_ch(e, 0);
                    }
                });
}

/// @brief rewrite_all, one kernel per array.
template <sd::Variant V>
void rewrite_all(const SplitStore<V>& st, const SplitTen<V>& ten, Int sz, Int k, const Window& win)
{
    const Int t1 = win.t1, t2 = win.t2;
    if (k % 4 != 0)
    {
        const unsigned need   = fbit(F_A2) | fbit(F_A4) | fbit(F_A5) | fbit(F_F);
        const unsigned writes = fbit(F_A1) | fbit(F_A2) | fbit(F_A3) | fbit(F_A4) | fbit(F_I) | fbit(F_C) |
                                fbit(F_F) | fbit(F_S) | fbit(F_CH) | fbit(F_L) | fbit(F_UL) | fbit(F_B) | fbit(F_BB);
        split_phase(st, ten, need, writes, win.start0, win.end0,
                    KOKKOS_LAMBDA(SplitEl & e, Int i) {
                        const double x  = static_cast<double>(i);
                        const double a1 = Kokkos::sqrt(x);
                        set_a(e, 0, a1);
                        float f = static_cast<float>(e.f) + 1;
                        Cplx  c(Kokkos::sqrt(static_cast<double>(i + 1)), Kokkos::sqrt(static_cast<double>(i - 1)));
                        if (i > t1)
                        {
                            set_a(e, 1, Kokkos::cos(2 * x));
                            set_ch(e, static_cast<unsigned char>(exponential_correlation(i, sz, 127, 2)));
                            set_s(e, static_cast<short>(exponential_correlation(i, sz, 32767, 2)));
                        }
                        if (i > t2)
                        {
                            const double a2 = e.a[1];
                            set_a(e, 2, Kokkos::sin(a1 + a2));
                            set_a(e, 3, e.a[3] * (static_cast<double>(e.a[4]) + 1));
                            set_b(e, true);
                            set_bb(e, true);
                            int n = static_cast<int>(i + 1);
                            n     = static_cast<int>(Kokkos::floor(Kokkos::log10(static_cast<double>(n))));
                            n *= n;
                            n = -(n - 1) + 1;
                            set_i(e, n < 0 ? -n : n);
                            set_l(e, (2 * (static_cast<long>(i) + 1L)) - 1);
                            set_ul(e, ((static_cast<unsigned long>(i) & ulong_mask) | 0xFFUL) & ~0x0FUL);
                            f -= 1.5f;
                            set_ch(e, static_cast<unsigned char>(linear_correlation(i, sz, 127)));
                            set_s(e, static_cast<short>(linear_correlation(i, sz, 32767)));
                            c = Cplx(a1, a2);
                            c = 3. * c;
                            c = c + Cplx(1., 3.);
                            c *= 2.;
                            c = Cplx(2., 3.) * c;
                            c = 2. / c;
                            c = 2. - c;
                            c = c - Cplx(4., 3.);
                            c = -c;
                        }
                        set_f(e, f);
                        set_c(e, c);
                    });
    }
    else
    {
        const unsigned writes = split_five | fbit(F_I) | fbit(F_C) | fbit(F_F) | fbit(F_S) | fbit(F_CH) |
                                fbit(F_B) | fbit(F_BB);
        split_phase(st, ten, 0U, writes, win.start0, win.end0,
                    KOKKOS_LAMBDA(SplitEl & e, Int /*i*/) {
                        set_i(e, second_value_i);
                        set_b(e, true);
                        set_bb(e, true);
                        set_a(e, 1, .5);
                        set_a(e, 2, 2);
                        set_a(e, 0, static_cast<double>(e.a[1]) * static_cast<double>(e.a[2]));
                        set_a(e, 1, second_value_d);
                        set_a(e, 2, second_value_d);
                        set_a(e, 3, second_value_d1);
                        set_a(e, 4, second_value_d2);
                        set_a(e, 0, e.a[0] * second_value_d);
                        set_f(e, second_value_f1);
                        set_ch(e, second_value_c1);
                        set_s(e, second_value_s1);
                        set_c(e, Cplx(1., 0.));
                    });
    }
}

/// @brief reads_all: the arrays read gathered, then the 20 passes reduce over the scratch.
template <sd::Variant V>
void reads_all(const SplitStore<V>& st, const SplitTen<V>& ten, const Window& win, ReadSums& out)
{
    const unsigned need = fbit(F_A1) | fbit(F_A2) | fbit(F_A3) | fbit(F_A5) | fbit(F_C) | fbit(F_B) | fbit(F_I) |
                          fbit(F_F) | fbit(F_S) | fbit(F_CH);
    split_phase(st, ten, need, 0U, win.start0, win.end0, KOKKOS_LAMBDA(SplitEl&, Int) {});
    const SplitFlats fl    = st.fl;
    const Int        first = win.start0;
    for (int p = 0; p < 20; ++p)
    {
        const double val = static_cast<double>(p);
        double       s = 0, vr = 0, vi = 0;
        long long    lv = 0;
        Kokkos::parallel_reduce(
            "split reads", Kokkos::RangePolicy<>(win.start0, win.end0),
            KOKKOS_LAMBDA(Int i, double& sp, long long& lp, double& rp, double& ip) {
                const Int    j      = i - first;
                const double t1     = fl.a[0](j);
                const double t2     = fl.a[1](j);
                const double t3     = fl.a[2](j);
                const double t5     = fl.a[4](j);
                const Cplx   valc   = fl.c(j);
                const bool   flag   = fl.b(j);
                const int    ti     = fl.in(j);
                const double common = Kokkos::cos(t1) + Kokkos::sin(t2) + Kokkos::atan(t3) + Kokkos::cos(val);
                const double arm    = flag ? common - (Kokkos::tan(t3) + Kokkos::cos(t5))
                                           : (Kokkos::sin(t1) + Kokkos::atan(t2) + Kokkos::cos(t3) + Kokkos::sin(val)) -
                                                 (Kokkos::sin(t3) + Kokkos::atan(t5));
                sp += common + arm;
                rp += Kokkos::cos(valc.real()) - static_cast<float>(fl.f(j));
                ip += Kokkos::sin(valc.imag()) - static_cast<short>(fl.s(j)) - static_cast<unsigned char>(fl.ch(j));
                lp += ti > 0 ? ti : 0;
            },
            s, lv, vr, vi);
        out.val += s;
        out.long_val += lv;
        out.v_real += vr;
        out.v_im += vi;
    }
}

/// @brief rmw_all: per pass, the arrays read gathered, the sum reduced over the scratch, then
///        one kernel per array written.
template <sd::Variant V>
double rmw_all(const SplitStore<V>& st, const SplitTen<V>& ten, const Window& win)
{
    double         sum      = 0;
    const Int      s0       = win.start0;
    const Int      e0       = win.end0;
    const Int      tenth    = (e0 - s0) / 10;
    const Int      beg_loc  = s0 + (4 * tenth);
    const Int      end_loc  = s0 + (5 * tenth);
    const auto     beg_loc0 = static_cast<Int>(static_cast<double>(s0) + (4.8 * static_cast<double>(tenth)));
    const unsigned need     = split_five | fbit(F_F) | fbit(F_S) | fbit(F_CH) | fbit(F_C) | fbit(F_B);
    const unsigned writes =
        split_five | fbit(F_F) | fbit(F_C) | fbit(F_B) | fbit(F_BB) | fbit(F_I) | fbit(F_CH) | fbit(F_S);
    const SplitFlats fl = st.fl;
    for (int p = 0; p < 2; ++p)
    {
        const double val  = static_cast<double>(p);
        double       part = 0;
        // The gather, then the sum (of the values read at the element's start only).
        split_phase(st, ten, need, 0U, s0, e0, KOKKOS_LAMBDA(SplitEl&, Int) {});
        Kokkos::parallel_reduce(
            "split rmw sum", Kokkos::RangePolicy<>(s0, e0),
            KOKKOS_LAMBDA(Int i, double& s) {
                const Int    j  = i - s0;
                const double a1 = fl.a[0](j);
                const double a2 = fl.a[1](j);
                const double a3 = fl.a[2](j);
                const double a4 = fl.a[3](j);
                const double a5 = fl.a[4](j);
                const float  f  = fl.f(j);
                s += Kokkos::cos(a1) + Kokkos::sin(a2) + Kokkos::atan(a3) + Kokkos::cos(val);
                s += Kokkos::sin(a4) * Kokkos::cos(a5);
                s -= f + static_cast<short>(fl.s(j)) - static_cast<unsigned char>(fl.ch(j));
            },
            part);
        // The writes, from the same scratch (no gather again: split_phase with need, as gathered).
        const auto body = KOKKOS_LAMBDA(SplitEl & e, Int i)
        {
            double a1 = e.a[0];
            double a2 = e.a[1];
            double a3 = e.a[2];
            double a4 = e.a[3];
            double a5 = e.a[4];
            float  f  = e.f;
            if (i > e0 - tenth)
            {
                a1 = (a2 * a3 * Kokkos::sin(a1)) + Kokkos::cos(val);
                a1 += a2 - Kokkos::exp(Kokkos::fmod(a3, 700.0));
                a1 -= a3 + Kokkos::tan(a2);
                a1 += 1;
                a2 = -(a2 - 1) + 1;
                a2 *= a3;
                a2 /= a1;
                a4 += 1;
                a5 *= 2;
                f /= 1.01f;
                f -= .5f;
                Cplx c = e.c;
                c /= Cplx(2., 3.);
                c -= a1;
                c *= a1;
                c = Cplx(3., 2.) * a1 + a2 / Cplx(2., 2.);
                c = a1 - Cplx(1., 2.) + a3 + Cplx(3., 1.);
                c *= a1;
                a1 = Kokkos::fmod(a1, 1e6);
                a2 = Kokkos::fmod(a2, 1e6);
                a3 = Kokkos::fmod(a3, 1e6);
                a5 = Kokkos::fmod(a5, 1e6);
                c  = Cplx(Kokkos::fmod(c.real(), 1e6), Kokkos::fmod(c.imag(), 1e6));
                if (a2 >= 0)
                {
                    a2 = Kokkos::sqrt(a2);
                }
                set_a(e, 0, a1);
                set_a(e, 1, a2);
                set_a(e, 2, a3);
                set_a(e, 3, a4);
                set_a(e, 4, a5);
                set_f(e, f);
                set_c(e, c);
                set_b(e, true);
                set_bb(e, true);
                set_i(e, static_cast<int>(i));
            }
            if (i > beg_loc && i < end_loc)
            {
                set_a(e, 1, 0.0);
                set_a(e, 2, 1.0);
                set_a(e, 3, 0.0);
                set_a(e, 4, 1.0);
                int n = 1;
                if (i > beg_loc0)
                {
                    bool b = e.b;
                    n      = b ? 1 : 0;
                    f      = static_cast<float>(n) + 0.5f;
                    n      = static_cast<int>(f * 2);
                    b      = b || n == 0 || n != 1 || n < 10 || n <= 100;
                    if (!b)
                    {
                        n++;
                    }
                    if (b && n > 0)
                    {
                        --n;
                    }
                    if (b || n < 0)
                    {
                        n--;
                    }
                    f = -f;
                    n = n + 1;
                    f = f - 0.5f;
                    n = n * 2;
                    n = n / 3;
                    n = b ? (f > 0 ? 1 : 2) : 0;
                    f = static_cast<float>(n) + 0.5f;
                    n = static_cast<int>(f * static_cast<double>(e.a[0]));
                    set_b(e, b);
                    set_bb(e, b);
                    set_f(e, f);
                }
                else
                {
                    set_c(e, Cplx(0., 0.));
                    set_f(e, 0.f);
                    set_ch(e, 0);
                    set_s(e, 0);
                }
                set_i(e, n);
            }
        };
        using BB = typename SplitTen<V>::BitsElem;
        split_for_fields(
            [&](auto fc)
            {
                constexpr int F = decltype(fc)::value;
                if ((writes & fbit(F)) != 0)
                {
                    const auto& one = split_field<F>(st, ten);
                    one.with_write([&](const auto& w) { split_write_kernel<F, BB>(w, fl, need, s0, e0, body); });
                }
            });
        end_write_all(st, ten);
        sum += part;
    }
    return sum;
}

/// @brief reset_all, one kernel per array.
template <sd::Variant V>
void reset_all(const SplitStore<V>& st, const SplitTen<V>& ten, Int sz, const Window& win)
{
    const unsigned all = (1U << static_cast<unsigned>(F_N)) - 1U;
    split_phase(st, ten, 0U, all, win.start0, std::min(win.end0 + 256, sz),
                KOKKOS_LAMBDA(SplitEl & e, Int /*i*/) {
                    for (int a = 0; a < 5; ++a)
                    {
                        set_a(e, a, 0.0);
                    }
                    set_i(e, 0);
                    set_c(e, Cplx(0., 0.));
                    set_f(e, 0.f);
                    set_s(e, 0);
                    set_ch(e, 0);
                    set_l(e, 0L);
                    set_ul(e, 0UL);
                    set_b(e, false);
                    set_bb(e, false);
                });
}

/// @brief The sum of every element of one array, as a double (a complex its two parts).
template <typename T, typename R>
double split_sum_kernel(const R& r, Int n)
{
    double s = 0;
    Kokkos::parallel_reduce(
        "split checksum", n,
        KOKKOS_LAMBDA(Int i, double& x) {
            const T v = static_cast<T>(r(i));
            if constexpr (std::is_same_v<T, Cplx>)
            {
                x += v.real() + v.imag();
            }
            else if constexpr (std::is_same_v<T, shrink_array::Bit> || std::is_same_v<T, bool>)
            {
                x += static_cast<bool>(v) ? 1.0 : 0.0;
            }
            else
            {
                x += static_cast<double>(v);
            }
        },
        s);
    return s;
}

template <typename T, sd::Variant V>
double split_sum(const ShrinkDynOne<T, V>& one, Int n)
{
    double s = 0;
    one.with_read([&](const auto& r) { s = split_sum_kernel<T>(r, n); });
    return s;
}

/// @brief The five's checksum, array by array.
template <sd::Variant V>
double checksum(const SplitStore<V>& st, Int sz)
{
    return split_sum(st.a1, sz) + split_sum(st.a2, sz) + split_sum(st.a3, sz) + split_sum(st.a4, sz) +
           split_sum(st.a5, sz);
}

/// @brief The ten's checksum, array by array.
template <sd::Variant V>
double ten_checksum(const SplitTen<V>& t, Int sz)
{
    return split_sum(t.i, sz) + split_sum(t.c, sz) + split_sum(t.f, sz) + split_sum(t.s, sz) + split_sum(t.ch, sz) +
           split_sum(t.l, sz) + split_sum(t.ul, sz) + split_sum(t.q, sz) + split_sum(t.b, sz) + split_sum(t.bb, sz);
}

/// @brief shrink_bench's advisor_tick for the fifteen: RechunkDecider::consider() of each
///        (nothing for the fused stores, whose fifteen stay at S).
template <typename Store, typename Ten>
void advise_fifteen(sd::RechunkDecider& /*d*/, int /*tick*/, const Store& /*st*/, const Ten* /*t*/)
{
}
template <sd::Variant V>
void advise_fifteen(sd::RechunkDecider& d, int tick, const SplitStore<V>& st, const SplitTen<V>* t)
{
    split_for_fields(
        [&](auto fc)
        {
            constexpr int F = decltype(fc)::value;
            (void)d.consider(*split_field<F>(st, *t).a, tick, split_names[F]);
        });
    (void)d.consider(*t->q.a, tick, "array_quant");
}

/// @brief The fifteen's chunk sizes ("" for the fused stores).
template <typename Store, typename Ten>
std::string fifteen_sizes(const Store& /*st*/, const Ten* /*t*/)
{
    return "";
}
template <sd::Variant V>
std::string fifteen_sizes(const SplitStore<V>& st, const SplitTen<V>* t)
{
    std::string s;
    split_for_fields(
        [&](auto fc)
        {
            constexpr int F = decltype(fc)::value;
            s += std::string(F == 0 ? "" : ", ") + split_names[F] + " " +
                 std::to_string(split_field<F>(st, *t).a->chunk_size());
        });
    return s + ", array_quant " + std::to_string(t->q.a->chunk_size());
}

template <typename Store>
constexpr bool is_split = false;
template <sd::Variant V>
constexpr bool is_split<SplitStore<V>> = true;

// ─── The fifteen main arrays' advisor, analysis only (--advise_main) ─────────────────────
//
// The fifteen are written by one fused kernel: they can only move together (one common size,
// the kernels instantiated once per size) or with a kernel each. Before choosing, this measures
// what each would bring: at every advisor tick, the ChunkSizeAdvisor's report of each of the
// fifteen, then the memory at S, at the best common size, and with each at its own best; and a
// dry-run RechunkDecider on the summed report, for when a common move would be decided.

/// @brief The fifteen's reports over the advisor's ticks (analysis only, nothing re-chunked).
class MainAdvice
{
  public:
    static constexpr int      n_sizes         = 4;
    static constexpr unsigned sizes[n_sizes] = {256, 512, 1024, 2048};

    /// @brief One array's model memory at each size (-1: not a candidate of its report).
    struct Row
    {
        const char* name;
        unsigned    cur;
        double      at[n_sizes];
    };

    MainAdvice() : common_(dry_policy()) {}

    /// @brief Analyses the fifteen (or the five) of @p st and @p ten at @p tick.
    template <unsigned int S, sd::Variant V>
    void tick(int tick, const ShrinkStore<S, V>& st, const ShrinkTen<S, V>* ten)
    {
        const auto t0 = std::chrono::steady_clock::now();
        rows_.clear();
        static const char* const five[5] = {"array_1", "array_2", "array_3", "array_4", "array_5"};
        for (int k = 0; k < 5; ++k)
        {
            add(*st.a[static_cast<std::size_t>(k)], five[k]);
        }
        if (ten != nullptr)
        {
            add(*ten->i.a, "array_int");
            add(*ten->c.a, "array_complex");
            add(*ten->f.a, "array_float");
            add(*ten->s.a, "array_short");
            add(*ten->ch.a, "array_char");
            add(*ten->l.a, "array_long");
            add(*ten->ul.a, "array_ulong");
            add(*ten->q.a, "array_quant");
            add(*ten->b.a, "array_bool");
            add(*ten->bb.a, "array_bool_bits");
        }
        seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++ticks_;

        // The summed report: a size is a common candidate if every array has a row for it.
        sd::ChunkSizeReport sum;
        sum.current_size = S;
        double each      = 0; // each array at its own best
        for (int j = 0; j < n_sizes; ++j)
        {
            double tot = 0;
            bool   all = true;
            for (const Row& r : rows_)
            {
                all = all && r.at[j] >= 0;
                tot += r.at[j];
            }
            if (all)
            {
                sum.table.push_back(sd::ChunkSizeEstimate{sizes[j], 0, 0, 0, tot});
            }
        }
        for (const Row& r : rows_)
        {
            double m = -1;
            for (int j = 0; j < n_sizes; ++j)
            {
                m = r.at[j] >= 0 && (m < 0 || r.at[j] < m) ? r.at[j] : m;
            }
            each += m;
        }
        for (std::size_t i = 0; i < sum.table.size(); ++i)
        {
            sum.cur  = sum.table[i].size == S ? static_cast<int>(i) : sum.cur;
            sum.best = sum.best < 0 || sum.table[i].bytes < sum.table[static_cast<std::size_t>(sum.best)].bytes
                           ? static_cast<int>(i)
                           : sum.best;
        }
        if (sum.cur < 0)
        {
            return;
        }
        const double at_s = sum.table[static_cast<std::size_t>(sum.cur)].bytes;
        const double best = sum.table[static_cast<std::size_t>(sum.best)].bytes;
        char         line[256];
        std::snprintf(line, sizeof line,
                      "  tick %3d: at S=%u %8.2f MB; common best %4u %8.2f MB (%+6.1f %%); each its own best %8.2f MB "
                      "(%+6.1f %%)",
                      tick, S, at_s / 1048576.0, sum.table[static_cast<std::size_t>(sum.best)].size, best / 1048576.0,
                      100.0 * (best - at_s) / at_s, each / 1048576.0, 100.0 * (each - at_s) / at_s);
        lines_.emplace_back(line);
        const sd::RechunkDecider::Verdict v = common_.observe(this, tick, sum);
        if (v.act)
        {
            std::snprintf(line, sizeof line, "           common decider (dry run): S=%u -> %u", v.from, v.target);
            lines_.emplace_back(line);
        }
    }

    /// @brief The ticks, then each array at the last tick.
    void print() const
    {
        if (ticks_ == 0)
        {
            return;
        }
        std::printf("  main arrays' advisor (analysis only, not in the loop's times): %d ticks, %.3f ms\n", ticks_,
                    seconds_ * 1e3);
        for (const std::string& l : lines_)
        {
            std::printf("%s\n", l.c_str());
        }
        std::printf("  last tick, MB at   256      512     1024     2048   best\n");
        for (const Row& r : rows_)
        {
            int b = -1;
            for (int j = 0; j < n_sizes; ++j)
            {
                b = r.at[j] >= 0 && (b < 0 || r.at[j] < r.at[b]) ? j : b;
            }
            std::printf("  %-16s", r.name);
            for (int j = 0; j < n_sizes; ++j)
            {
                if (r.at[j] >= 0)
                {
                    std::printf(" %8.2f", r.at[j] / 1048576.0);
                }
                else
                {
                    std::printf("        -");
                }
            }
            std::printf("   %u\n", b >= 0 ? sizes[b] : 0U);
        }
    }

  private:
    static sd::RechunkPolicy dry_policy()
    {
        sd::RechunkPolicy p;
        p.dry_run = true;
        return p;
    }

    template <typename A>
    void add(const A& a, const char* name)
    {
        const sd::ChunkSizeReport rep = sd::ChunkSizeAdvisor::analyze(a.native());
        Row                       r{name, rep.current_size, {-1, -1, -1, -1}};
        for (const sd::ChunkSizeEstimate& e : rep.table)
        {
            for (int j = 0; j < n_sizes; ++j)
            {
                r.at[j] = e.size == sizes[j] ? e.bytes : r.at[j];
            }
        }
        rows_.push_back(r);
    }

    std::vector<Row>         rows_;
    std::vector<std::string> lines_;
    sd::RechunkDecider       common_;
    int                      ticks_   = 0;
    double                   seconds_ = 0;
};

/// @brief The flat views: nothing to analyse.
template <typename Store, typename Ten>
void advise_main(MainAdvice& /*m*/, int /*tick*/, const Store& /*st*/, const Ten* /*ten*/)
{
}

template <unsigned int S, sd::Variant V>
void advise_main(MainAdvice& m, int tick, const ShrinkStore<S, V>& st, const ShrinkTen<S, V>* ten)
{
    m.tick(tick, st, ten);
}

/// @brief --expect_demand: the flat views (and the split arrays) need nothing.
template <typename Store, typename Ten>
void expect_window(const Store& /*st*/, const Ten* /*ten*/, const Window& /*win*/)
{
}

/// @brief --expect_demand: each of the fifteen main arrays may materialise, in one phase, the
///        chunks of the window, of the 512 elements before it and the 256 after it (around),
///        and two for the alignment. Kept by expect_phase_demand() as the largest seen.
template <unsigned int S, sd::Variant V>
void expect_window(const ShrinkStore<S, V>& st, const ShrinkTen<S, V>* t, const Window& win)
{
    const auto n = static_cast<unsigned long long>((win.end0 - win.start0 + 768) / static_cast<Int>(S) + 2);
    for (auto* x : st.a)
    {
        x->native().expect_phase_demand(n);
    }
    if (t != nullptr)
    {
        const auto one = [n](const auto& o) { o.a->native().expect_phase_demand(n); };
        one(t->i);
        one(t->c);
        one(t->f);
        one(t->s);
        one(t->ch);
        one(t->l);
        one(t->ul);
        one(t->q);
        one(t->b);
        one(t->bb);
    }
}

template <typename Store, typename Extras, typename Ten>
Result run(Int                        sz,
           Int                        interval,
           Int                        iters,
           Int                        compress_every,
           const std::vector<Window>& windows,
           const ExtraSizes&          xn,
           bool                       with_ten)
{
    std::printf("\n== %s ==\n", Store::name());
    Result                r{};
    std::optional<Store>  held;
    std::optional<Extras> xheld;
    std::optional<Ten>    theld;
    r.ten   = with_ten;
    r.split = is_split<Store>;
    // The allocation timed too: the views' (and their zero-initialisation) against the arenas'
    // first buffers, while the growth of the arenas falls in the fill.
    r.t.alloc = timed(
        [&]
        {
            held.emplace(sz);
            if (with_ten)
            {
                theld.emplace(sz);
            }
        });
    r.x.alloc         = timed([&] { xheld.emplace(xn); });
    Store&        st  = *held;
    const Extras& xs  = *xheld;
    const auto    ten = [&]() -> const Ten& { return *theld; };
    r.t.fill          = timed(
        [&]
        {
            fill(st, sz, interval);
            if (with_ten)
            {
                fill_ten(ten(), sz, interval);
            }
        });
    r.x.fill = timed([&] { fill_extras(xs, xn, interval); });
    // compress() of the five, and of the ten when they are in.
    const auto squeeze = [&]
    {
        if (with_ten)
        {
            (void)compress_all15(st, ten());
        }
        else if constexpr (!is_split<Store>) // --split_kernels needs the ten (main)
        {
            (void)st.compress();
        }
    };
    r.t.init_compress      = timed(squeeze);
    ARENA_SNAP("init");
    r.x.init_compress      = timed([&] { (void)xs.compress(); });
    const auto main_bytes  = [&] { return st.bytes() + (with_ten ? ten().bytes() : 0.0); };
    r.gb_after_init        = main_bytes() / 1e9;
    r.extras_gb_after_init = xs.bytes() / 1e9;
    std::printf("  after init: %.3f GB held (%s arrays), %.3f GB (struct, mask, conn)\n", r.gb_after_init,
                with_ten ? "fifteen" : "five", r.extras_gb_after_init);
    const Int freq_reset = std::max<Int>(iters / 10, 1);
    double    val_sum    = 0;
    // shrink_bench's advisor_tick: every advisor_period iterations from the period on, the
    // extras' RechunkDecider::consider() (the fifteen main arrays stay at S, see ShrinkExtras).
    const Int period = g_advisor_period >= 0 ? g_advisor_period : std::max<Int>(10, iters / 20);
    sd::RechunkPolicy policy;
    policy.dry_run = g_rechunk_dry;
    sd::RechunkDecider decider(policy);
    int                tick = 0;
    MainAdvice         main_advice;
    for (Int k = 0; k < iters; ++k)
    {
        const Window& win = windows[static_cast<std::size_t>(k)];
        if (g_expect_demand)
        {
            expect_window(st, with_ten ? &ten() : static_cast<const Ten*>(nullptr), win);
        }
        if (k > 0 && period > 0 && k % period == 0)
        {
            if (g_advise_main)
            {
                advise_main(main_advice, tick, st, with_ten ? &ten() : static_cast<const Ten*>(nullptr));
            }
            if (with_ten)
            {
                r.t.advise += timed([&] { advise_fifteen(decider, tick, st, &ten()); });
            }
            r.x.advise += timed([&] { xs.advise(decider, tick++, xn); });
        }
        if (k % freq_reset == 0)
        {
            r.t.reset += timed(
                [&]
                {
                    if (with_ten)
                    {
                        reset_all(st, ten(), sz, win);
                    }
                    else if constexpr (!is_split<Store>)
                    {
                        reset(st, sz, win);
                    }
                });
            if (xn.point > 0)
            {
                r.x.reset += timed([&] { struct_reset(xs, win); });
            }
        }
        else
        {
            if (with_ten)
            {
                r.t.around += timed([&] { around_all(st, ten(), sz, k, win); });
                ARENA_SNAP("around");
                r.t.rewrite += timed([&] { rewrite_all(st, ten(), sz, k, win); });
                ARENA_SNAP("rewrite");
                r.t.reads += timed([&] { reads_all(st, ten(), win, r.reads); });
                ARENA_SNAP("reads");
                r.t.rmw += timed([&] { val_sum += rmw_all(st, ten(), win); });
                ARENA_SNAP("rmw");
            }
            else if constexpr (!is_split<Store>)
            {
                r.t.around += timed([&] { around(st, sz, k, win); });
                r.t.rewrite += timed([&] { rewrite(st, k, win); });
                r.t.reads += timed([&] { val_sum += reads(st, win); });
                r.t.rmw += timed([&] { val_sum += rmw(st, win); });
            }
            if (xn.point > 0)
            {
                r.x.structs += timed([&] { r.point_sum += struct_compute(xs, k, win); });
            }
            if (xn.mask > 0)
            {
                r.x.mask += timed([&] { r.mask_count += mask_compute(xs, xn.mask, k); });
            }
            if (xn.conn > 0)
            {
                r.x.conn += timed([&] { r.conn_sum += conn_compute(xs, xn.conn, k); });
            }
        }
        ARENA_SNAP("other");
        if ((k + 1) % compress_every == 0)
        {
            r.t.compress += timed(squeeze);
            ARENA_SNAP("compress");
            if (xn.point + xn.mask + xn.conn > 0)
            {
                r.x.compress += timed([&] { (void)xs.compress(); });
            }
        }
    }
    r.val_sum             = val_sum + r.reads.val;
    r.check               = checksum(st, sz) + (with_ten ? ten_checksum(ten(), sz) : 0.0);
    r.extras_check        = extras_checksum(xs, xn);
    r.gb_end              = main_bytes() / 1e9;
    r.tables_end          = (st.tables() + (with_ten ? ten().tables() : 0.0)) / 1e9;
    r.extras_tables_end   = xs.tables() / 1e9;
    r.reserved_end        = (st.reserved() + (with_ten ? ten().reserved() : 0.0)) / 1e9;
    r.extras_gb_end       = xs.bytes() / 1e9;
    r.extras_reserved_end = xs.reserved() / 1e9;
    if (!decider.events().empty() || decider.analyses() > 0)
    {
        std::printf("  advisor: %d ticks, %ld analyses (%.3f ms), %zu re-chunk(s) (%.3f ms)%s; sizes now: %s\n", tick,
                    decider.analyses(), decider.analysis_seconds() * 1e3, decider.events().size(),
                    decider.rechunk_seconds() * 1e3, g_rechunk_dry ? ", dry run" : "", xs.sizes().c_str());
        const std::string fifteen = with_ten ? fifteen_sizes(st, &ten()) : std::string();
        if (!fifteen.empty())
        {
            std::printf("  the fifteen now: %s\n", fifteen.c_str());
        }
        decider.print_log(stdout);
    }
    main_advice.print();
    sd::WriteCounters wc  = st.counters();
    if (with_ten)
    {
        ten().add_counters(wc);
    }
    std::printf("  write path: %llu claim waits, %llu given up (appended), %llu appended in all, %llu lost CAS\n",
                wc.claim_wait, wc.claim_spin, wc.n_append, wc.cas_lost);
    const sd::WriteCounters xc = xs.counters();
#if defined(CHUNK_EXP_ARENA_STATS)
    arena_print();
#endif
    std::printf("  write path (struct, mask, conn): %llu claim waits, %llu given up, %llu appended in all, "
                "%llu lost CAS\n",
                xc.claim_wait, xc.claim_spin, xc.n_append, xc.cas_lost);
    std::printf("  end: %.3f GB held (%.3f GB of it tables), %.3f GB of free arena buffers; val_sum %.12g, "
                "checksum %.12g\n",
                r.gb_end, r.tables_end, r.reserved_end, r.val_sum, r.check);
    if (with_ten)
    {
        std::printf("  read passes: long_val_sum %lld, v_real %.12g, v_im %.12g\n", r.reads.long_val, r.reads.v_real,
                    r.reads.v_im);
    }
    std::printf("  end (struct, mask, conn): %.3f GB held (%.3f GB of it tables), %.3f GB of free arena buffers; "
                "point_sum %.12g, mask_count %lld, conn_sum %lld, checksum %.12g\n",
                r.extras_gb_end, r.extras_tables_end, r.extras_reserved_end, r.point_sum, r.mask_count, r.conn_sum,
                r.extras_check);
    return r;
}

void line(const char* what, double t, double flat)
{
    std::printf("  %-34s %10.3f ms %9.2fx flat\n", what, t * 1e3, flat > 0 ? t / flat : 0.0);
}

void report(const Result& s, const Result& f)
{
    std::printf("  -- the %s arrays --\n", s.ten ? "fifteen (five doubles and the ten others)" : "five double");
    line("init: allocation", s.t.alloc, f.t.alloc);
    line("init: fill (chunk-aligned)", s.t.fill, f.t.fill);
    line("init: allocation + fill", s.t.alloc + s.t.fill, f.t.alloc + f.t.fill);
    line("init: compress()", s.t.init_compress, f.t.init_compress);
    line("loop: writes around the window", s.t.around, f.t.around);
    line("loop: window rewritten", s.t.rewrite, f.t.rewrite);
    line("loop: 20 read passes", s.t.reads, f.t.reads);
    line("loop: 2 read-modify-write passes", s.t.rmw, f.t.rmw);
    line("loop: resets", s.t.reset, f.t.reset);
    line("loop: compress()", s.t.compress, f.t.compress);
    if (s.split)
    {
        std::printf("  %-34s %10.3f ms\n", "loop: advisor and re-chunks", s.t.advise * 1e3);
    }
    const double ls = s.t.around + s.t.rewrite + s.t.reads + s.t.rmw + s.t.reset + s.t.compress + s.t.advise;
    const double lf = f.t.around + f.t.rewrite + f.t.reads + f.t.rmw + f.t.reset + f.t.compress + f.t.advise;
    line("loop: total", ls, lf);
    std::printf("  memory at the end: %.3f GB against %.3f GB flat (%.1f%%)\n", s.gb_end, f.gb_end,
                100.0 * s.gb_end / f.gb_end);
    const auto close = [](double a, double b) { return a == b || (a - b) * (a - b) <= 1e-20 * b * b; };
    // Split kernels: the checksum summed array by array, another order of the additions.
    const bool same = (s.split ? close(s.check, f.check) : s.check == f.check) && close(s.val_sum, f.val_sum) && s.reads.long_val == f.reads.long_val &&
                       close(s.reads.v_real, f.reads.v_real) && close(s.reads.v_im, f.reads.v_im);
    std::printf("  checksums %s the flat run's\n", same ? "equal to" : "DIFFERENT from");

    std::printf("  -- struct (Point3, Cell), mask, conn --\n");
    line("init: allocation", s.x.alloc, f.x.alloc);
    line("init: fill (chunk-aligned)", s.x.fill, f.x.fill);
    line("init: compress()", s.x.init_compress, f.x.init_compress);
    line("loop: struct window", s.x.structs, f.x.structs);
    line("loop: mask update", s.x.mask, f.x.mask);
    line("loop: conn renumbering", s.x.conn, f.x.conn);
    line("loop: struct resets", s.x.reset, f.x.reset);
    // The flat run has no advisor: its time only, no ratio.
    std::printf("  %-34s %10.3f ms\n", "loop: advisor and re-chunks", s.x.advise * 1e3);
    line("loop: compress()", s.x.compress, f.x.compress);
    const double xs = s.x.structs + s.x.mask + s.x.conn + s.x.reset + s.x.compress + s.x.advise;
    const double xf = f.x.structs + f.x.mask + f.x.conn + f.x.reset + f.x.compress + f.x.advise;
    line("loop: total", xs, xf);
    line("loop: total, all arrays", ls + xs, lf + xf);
    if (f.extras_gb_end > 0)
    {
        std::printf("  memory at the end: %.3f GB against %.3f GB flat (%.1f%%); all arrays %.3f GB against %.3f GB "
                    "(%.1f%%)\n",
                    s.extras_gb_end, f.extras_gb_end, 100.0 * s.extras_gb_end / f.extras_gb_end,
                    s.gb_end + s.extras_gb_end, f.gb_end + f.extras_gb_end,
                    100.0 * (s.gb_end + s.extras_gb_end) / (f.gb_end + f.extras_gb_end));
    }
    const bool xsame = s.mask_count == f.mask_count && s.conn_sum == f.conn_sum && close(s.point_sum, f.point_sum) &&
                       close(s.extras_check, f.extras_check);
    std::printf("  checksums %s the flat run's\n", xsame ? "equal to" : "DIFFERENT from");
}

// ─── array_temp: what CompressOnly is for ─────────────────────────────────────────────────
//
// shrink_bench's array_temp (bench_array.h) on its own: a temperature field of known constants,
// mostly the ambient, a sixteenth of it preheated, a sixteenth at 0 (no material); every
// iteration a sweep of temp_sweep elements from the window's start (aligned to 1024) writes a
// front at a value of its own (transient), the melt zone, the preheated zone and a non-uniform
// patch, and one iteration in four brings the sweep back to the ambient. Three runs of the
// same data: the flat view, device zero_any (every uniform chunk folds, the front's too) and
// device zero_any with CompressOnly{ambient, preheat, melt} (a chunk at a front value stays
// materialised). On the host the list spares the second-value registry one entry per iteration;
// the device has no registry (the descriptor carries the constant), so what the list changes
// here is what it keeps from folding: the buffers a front chunk takes back at the next sweep
// (the time of the sweep and of compress()), against the memory it holds meanwhile.

constexpr double temp_ambient    = 293.15;
constexpr double temp_preheat    = 773.15;
constexpr double temp_melt       = 1673.15;
constexpr double temp_front_step = 0.001;
constexpr Int    temp_sweep      = 8192;

KOKKOS_INLINE_FUNCTION double temp_fill_value(Int i)
{
    const Int band = (i / temp_sweep) % 16;
    return band == 7 ? temp_preheat : (band != 15 ? temp_ambient : 0.0);
}

/// @brief One iteration's sweep through the write access @p w (a view, or an array's).
template <typename W>
void temp_sweep_kernel(const W& w, Int sz, Int k, const Window& win)
{
    const Int    beg     = (win.start0 / 1024) * 1024;
    const Int    end     = std::min(beg + temp_sweep, sz);
    const double front   = temp_ambient + (temp_front_step * static_cast<double>(k + 1));
    const bool   ambient = k % 4 == 0;
    Kokkos::parallel_for(
        "temp sweep", Kokkos::RangePolicy<>(beg, end), KOKKOS_LAMBDA(Int i) {
            const Int offset = i - beg;
            if (ambient)
            {
                w(i) = temp_ambient;
            }
            else if (offset < temp_sweep / 2)
            {
                w(i) = front;
            }
            else if (offset < 5 * temp_sweep / 8)
            {
                w(i) = temp_melt;
            }
            else if (offset < 3 * temp_sweep / 4)
            {
                w(i) = temp_preheat;
            }
            else if (offset < (3 * temp_sweep / 4) + 256)
            {
                w(i) = temp_ambient + (0.01 * static_cast<double>(offset % 7));
            }
        });
}

struct TempFlat
{
    Kokkos::View<double*> v;
    explicit TempFlat(Int n) : v("array_temp", n) {}
    void fill(Int sz) const
    {
        const auto x = v;
        Kokkos::parallel_for("temp fill", sz, KOKKOS_LAMBDA(Int i) { x(i) = temp_fill_value(i); });
        Kokkos::fence();
    }
    [[nodiscard]] Kokkos::View<double*> write() const
    {
        return v;
    }
    [[nodiscard]] Kokkos::View<double*> read() const
    {
        return v;
    }
    void end_write() const
    {
        Kokkos::fence();
    }
    [[nodiscard]] static unsigned long long compress()
    {
        return 0;
    }
    [[nodiscard]] static unsigned long long materialised()
    {
        return 0;
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(v.extent(0)) * sizeof(double);
    }
    [[nodiscard]] static const char* name()
    {
        return "Kokkos::View<double*>";
    }
};

/// @tparam List true: the array is built with CompressOnly{ambient, preheat, melt}.
template <bool List>
struct TempDev
{
    using Arr = sk::Array<double, 1024, sd::Variant::zero_any>;
    std::unique_ptr<Arr> a;
    explicit TempDev(Int n)
    {
        const auto chunks = static_cast<unsigned long long>((n + 1023) / 1024);
        a                 = std::make_unique<Arr>(n, chunks / static_cast<unsigned long long>(g_arena_div) + 64, 0.0,
                                  static_cast<unsigned long long>(2 * temp_sweep) + 1024);
        if constexpr (List)
        {
            a->set_compress_only(std::vector<double>{temp_ambient, temp_preheat, temp_melt});
        }
    }
    void fill(Int sz) const
    {
        a->parallel_for_chunks(0, sz, KOKKOS_LAMBDA(Int i) { return temp_fill_value(i); });
    }
    [[nodiscard]] auto write() const
    {
        return a->write();
    }
    [[nodiscard]] auto read() const
    {
        return a->read();
    }
    void end_write() const
    {
        a->end_write();
    }
    [[nodiscard]] unsigned long long compress() const
    {
        return a->compress();
    }
    [[nodiscard]] unsigned long long materialised() const
    {
        return a->materialised();
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(a->bytes());
    }
    [[nodiscard]] static const char* name()
    {
        return List ? "device zero_any, CompressOnly{ambient, preheat, melt}" : "device zero_any (plain)";
    }
};

struct TempResult
{
    double             fill = 0, init_compress = 0, sweep = 0, compress = 0, check = 0, gb_end = 0;
    double             mat_mean = 0; ///< chunks holding a buffer after a compress(), averaged
    unsigned long long mat_end = 0;
};

template <typename Store>
TempResult run_temp(Int sz, Int iters, Int compress_every, const std::vector<Window>& windows)
{
    std::printf("\n== array_temp: %s ==\n", Store::name());
    TempResult r;
    Store      st(sz);
    r.fill          = timed([&] { st.fill(sz); });
    r.init_compress = timed([&] { (void)st.compress(); });
    double mat_sum  = 0;
    long   n_mat    = 0;
    for (Int k = 0; k < iters; ++k)
    {
        const Window& win = windows[static_cast<std::size_t>(k)];
        r.sweep += timed(
            [&]
            {
                const auto w = st.write();
                temp_sweep_kernel(w, sz, k, win);
                st.end_write();
            });
        if ((k + 1) % compress_every == 0)
        {
            r.compress += timed([&] { (void)st.compress(); });
            mat_sum += static_cast<double>(st.materialised());
            ++n_mat;
        }
    }
    const auto rd = st.read();
    double sum    = 0;
    Kokkos::parallel_reduce(
        "temp checksum", sz, KOKKOS_LAMBDA(Int i, double& s) { s += rd(i); }, sum);
    r.check    = sum;
    r.mat_mean = n_mat > 0 ? mat_sum / static_cast<double>(n_mat) : 0.0;
    r.mat_end  = st.materialised();
    r.gb_end   = st.bytes() / 1e9;
    std::printf("  chunks holding a buffer after a compress(): %.1f on average, %llu at the end of %llu; %.3f GB; "
                "checksum %.12g\n",
                r.mat_mean, r.mat_end, static_cast<unsigned long long>((sz + 1023) / 1024), r.gb_end, r.check);
    return r;
}

void run_temp_bench(Int sz, Int iters, Int compress_every, const std::vector<Window>& windows)
{
    std::printf("\n== array_temp (CompressOnly's workload): sweep of %lld elements, %lld iterations ==\n",
                static_cast<long long>(temp_sweep), static_cast<long long>(iters));
    const TempResult f = run_temp<TempFlat>(sz, iters, compress_every, windows);
    const TempResult p = run_temp<TempDev<false>>(sz, iters, compress_every, windows);
    const TempResult l = run_temp<TempDev<true>>(sz, iters, compress_every, windows);
    const auto       row = [&](const char* what, const TempResult& x)
    {
        std::printf("  %-28s fill %9.3f ms  sweeps %10.3f ms (%5.2fx flat)  compress() %10.3f ms  %.3f GB  buffers %.1f\n",
                    what, x.fill * 1e3, x.sweep * 1e3, f.sweep > 0 ? x.sweep / f.sweep : 0.0, x.compress * 1e3, x.gb_end,
                    x.mat_mean);
    };
    std::printf("\n-- array_temp, the three runs --\n");
    row("flat view", f);
    row("zero_any, plain", p);
    row("zero_any, CompressOnly", l);
    std::printf("  CompressOnly against plain: sweeps %.2fx, compress() %.2fx, memory %.1f%%\n",
                p.sweep > 0 ? l.sweep / p.sweep : 0.0, p.compress > 0 ? l.compress / p.compress : 0.0,
                p.gb_end > 0 ? 100.0 * l.gb_end / p.gb_end : 0.0);
    const bool same = p.check == f.check && l.check == f.check;
    std::printf("  checksums %s the flat run's\n", same ? "equal to" : "DIFFERENT from");
}

/// @brief The three stores of one chunk size and variant.
template <unsigned int S, sd::Variant V>
struct Stores
{
    using Store  = ShrinkStore<S, V>;
    using Extras = ShrinkExtras<S, V>;
    using Ten    = ShrinkTen<S, V>;
};

/// @brief --split_kernels: the fifteen as DynArrays, one kernel per array; the extras as above.
template <sd::Variant V>
struct SplitStores
{
    using Store  = SplitStore<V>;
    using Extras = ShrinkExtras<1024, V>;
    using Ten    = SplitTen<V>;
};

} // namespace

#ifdef KSB_SPLIT_VARIANT

// kokkos_shrink_bench_split_<variant>.cu: this variant's --split_kernels run, nothing else.
ksb::Result ksb::KSB_SPLIT_FN(Int sz, Int interval, Int iters, Int compress_every, const std::vector<Window>& windows,
                              const ExtraSizes& xn, bool with_ten)
{
    using S = SplitStores<sd::Variant::KSB_SPLIT_VARIANT>;
    return run<S::Store, S::Extras, S::Ten>(sz, interval, iters, compress_every, windows, xn, with_ten);
}

#else

int main(int argc, char** argv)
{
    (void)std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Kokkos::ScopeGuard guard(argc, argv);
    // shrink_bench's options for the extra arrays, anywhere on the line; the rest positional.
    bool   no_struct = false, no_mask = false, no_conn = false, no_others = false;
    double mask_scale = 1.0 / 32.0, conn_scale = 1.0 / 32.0;
    {
        int out = 1;
        for (int k = 1; k < argc; ++k)
        {
            const std::string a = argv[k];
            if (a == "--no_struct")
            {
                no_struct = true;
            }
            else if (a == "--no_mask")
            {
                no_mask = true;
            }
            else if (a == "--no_conn")
            {
                no_conn = true;
            }
            else if (a == "--advisor_period" && k + 1 < argc)
            {
                g_advisor_period = std::max<Int>(std::atoll(argv[++k]), 0);
            }
            else if (a == "--split_kernels")
            {
                g_split = true;
            }
            else if (a == "--advise_main")
            {
                g_advise_main = true;
            }
            else if (a == "--rechunk_dry_run")
            {
                g_rechunk_dry = true;
            }
            else if (a == "--expect_demand")
            {
                g_expect_demand = true;
            }
            else if (a == "--compress_only" || a == "--compress_only_short")
            {
                g_compress_only = a == "--compress_only" ? 1 : 2;
            }
            else if (a == "--temp" || a == "--temp_only")
            {
                g_temp = a == "--temp" ? 1 : 2;
            }
            else if (a == "--no_others")
            {
                no_others = true;
            }
            else if ((a == "--mask_scale" || a == "--conn_scale") && k + 1 < argc)
            {
                (a == "--mask_scale" ? mask_scale : conn_scale) = std::atof(argv[++k]);
            }
            else if (a.rfind("--", 0) == 0)
            {
                std::printf("kokkos_shrink_bench: unknown option '%s'\n", a.c_str());
                return 1;
            }
            else
            {
                argv[out++] = argv[k];
            }
        }
        argc = out;
    }
    const int log2sz                 = argc > 1 ? std::atoi(argv[1]) : 27;
    const Int sz                     = Int{1} << std::clamp(log2sz, 0, 62); // checked below
    const Int iters                  = argc > 2 ? std::atoll(argv[2]) : 2000;
    const Int interval               = argc > 3 ? std::atoll(argv[3]) : std::max<Int>(sz / 10000, 1000);
    g_interval                       = interval;
    const Int         compress_every = argc > 4 ? std::max<Int>(std::atoll(argv[4]), 1) : 10;
    const char* const variants       = argc > 5 ? argv[5] : "both";
    g_arena_div                      = argc > 6 ? std::max<Int>(std::atoll(argv[6]), 1) : 64;
    const auto is                    = [&](const char* v) { return std::strcmp(variants, v) == 0; };
    const bool any                   = is("zero_any") || is("both") || is("all");
    const bool zero                  = is("zero") || is("both") || is("all");
    const bool zov                   = is("zero_or_value") || is("all");
    if (!any && !zero && !zov)
    {
        std::printf("kokkos_shrink_bench: variants zero_any, zero, zero_or_value, both or all, not '%s'\n", variants);
        return 1;
    }
    // A window holds 1 to interval elements from 1 to sz - 1 (make_windows): interval 0 divides
    // by zero, one past sz - 2 leaves no start. A small log2(sz) fails here too (interval 1000).
    if (log2sz < 1 || log2sz > 40 || interval < 1 || interval > sz - 2)
    {
        std::printf("kokkos_shrink_bench: log2(sz) in [1, 40] and interval in [1, sz - 2], not %d and %lld\n", log2sz,
                    static_cast<long long>(interval));
        return 1;
    }
    std::printf("kokkos_shrink_bench (%s): sz = %lld, 5 double arrays%s, %lld iterations, interval %lld, "
                "compress() every %lld, arenas from 1/%lld of the chunks\n",
                Kokkos::DefaultExecutionSpace::name(), static_cast<long long>(sz),
                no_others ? "" : " and the ten others (int, complex, float, short, char, long, ulong, quant, bool x 2)",
                static_cast<long long>(iters), static_cast<long long>(interval), static_cast<long long>(compress_every),
                static_cast<long long>(g_arena_div));
    // shrink_bench.cpp's sizes: array_point / array_cell sz, array_mask mask_scale * sz,
    // array_conn whole rows of about conn_scale * sz.
    ExtraSizes xn;
    xn.point = no_struct ? 0 : sz;
    xn.mask  = no_mask ? 0 : std::max<Int>(std::llround(mask_scale * static_cast<double>(sz)), 1);
    xn.conn  = no_conn ? 0 : (std::llround(conn_scale * static_cast<double>(sz)) / conn_row) * conn_row;
    std::printf("  struct: %s; array_mask: %lld elements; array_conn: %lld elements (%lld rows of %lld cells)\n",
                xn.point > 0 ? "array_point, array_cell of sz" : "none", static_cast<long long>(xn.mask),
                static_cast<long long>(xn.conn), static_cast<long long>(xn.conn / conn_row),
                static_cast<long long>(conn_nx));
    try
    {
        const std::vector<Window> windows  = make_windows(sz, interval, iters);
        if (g_temp == 2)
        {
            run_temp_bench(sz, iters, compress_every, windows);
            return 0;
        }
        const bool                with_ten = !no_others;
#ifndef CHUNK_KSB_SPLIT
        if (g_split)
        {
            std::printf("kokkos_shrink_bench: --split_kernels not built (CMake -DCHUNK_KOKKOS_SPLIT_KERNELS=ON)\n");
            return 1;
        }
#endif
        if (g_split && !with_ten)
        {
            std::printf("kokkos_shrink_bench: --split_kernels runs the fifteen arrays, not with --no_others\n");
            return 1;
        }
        const Result              flat =
            run<FlatStore, FlatExtras, FlatTen>(sz, interval, iters, compress_every, windows, xn, with_ten);
        const auto one = [&](auto tag, const char* title)
        {
            using Store    = typename decltype(tag)::type::Store;
            using Extras   = typename decltype(tag)::type::Extras;
            using Ten      = typename decltype(tag)::type::Ten;
            const Result s = run<Store, Extras, Ten>(sz, interval, iters, compress_every, windows, xn, with_ten);
            std::printf("\n-- %s against the flat views --\n", title);
            report(s, flat);
        };
        // --split_kernels: each variant's run in its own translation unit (run_split_*).
        const auto split_one = [&]([[maybe_unused]] auto fn, [[maybe_unused]] const char* title)
        {
#ifdef CHUNK_KSB_SPLIT
            const Result s = fn(sz, interval, iters, compress_every, windows, xn, with_ten);
            std::printf("\n-- %s against the flat views --\n", title);
            report(s, flat);
#endif
        };
        using sd::Variant;
        // --split_kernels: after each fused run, the same variant with one kernel per array.
        if (any)
        {
            one(std::type_identity<Stores<1024, Variant::zero_any>>{},
                g_compress_only == 0   ? "zero_any, S = 1024"
                : g_compress_only == 1 ? "zero_any, CompressOnly{1, 2, 3.5, 7, 10.5, 100}, S = 1024"
                                       : "zero_any, CompressOnly{1}, S = 1024");
            if (g_split)
            {
                split_one(ksb::run_split_zero_any, "zero_any, split kernels");
            }
        }
        if (g_temp == 1)
        {
            run_temp_bench(sz, iters, compress_every, windows);
        }
        if (zero)
        {
            one(std::type_identity<Stores<1024, Variant::zero>>{}, "zero, S = 1024");
            if (g_split)
            {
                split_one(ksb::run_split_zero, "zero, split kernels");
            }
        }
        if (zov)
        {
            one(std::type_identity<Stores<1024, Variant::zero_or_value>>{}, "zero_or_value, S = 1024");
            if (g_split)
            {
                split_one(ksb::run_split_zero_or_value, "zero_or_value, split kernels");
            }
        }
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    return 0;
}

#endif // KSB_SPLIT_VARIANT
