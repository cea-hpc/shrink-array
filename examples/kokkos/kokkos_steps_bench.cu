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
 * @file kokkos_steps_bench.cu
 * @brief a(i) = v over a whole array through the proxy (Writer::assign), the loop a code
 *        writes as `for (i = 0; i < n; ++i) a[i] = v`: the arena it holds and its time, in one
 *        Kokkos kernel or in K write phases with a compression after each.
 *
 * @details docs/gpu_design.md section 7.3. With no compression in flight, one kernel
 *          materialises every chunk it reaches before compress() folds them back: the arena
 *          holds the whole array. Split into K phases, a phase's buffers come back before the
 *          next takes its own. Per variant (zero_any, zero_or_value with v as second value):
 *          - parallel_for_chunks, the chunk-aligned loop (a whole chunk of one value takes no
 *            buffer): the reference, as fill_range;
 *          - K Kokkos kernels by hand, end_write() and compress() after each, the arena set at
 *            chunks/K + 64 buffers (what the split needs; the peak is the largest arena seen);
 *          - kokkos::Array::parallel_for_in_steps(K), from an arena of 64 buffers (its time
 *            includes the compressions; the peak is the arena at the end).
 *          The arrays' construction (their first arena) is timed apart ("alloc"; "+ alloc" adds
 *          it): by hand the arena is reserved there, in steps it grows inside the call (on the
 *          MI300A a hipMalloc of gigabytes costs hundreds of milliseconds). Every run checks the
 *          sum of the elements read back.
 *          Usage: kokkos_steps_bench [log2 of the elements, 26] [repetitions, best kept, 3]
 */

#include <algorithm> // std::min, std::max
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::setvbuf
#include <cstdlib>   // std::atoi, setenv
#include <optional>  // std::optional (the allocations timed)

#include <Kokkos_Core.hpp> // Kokkos::View, parallel_for, parallel_reduce, Timer

#include "chunk/device/kokkos_adaptor.h" // device::kokkos::Array

namespace sd = shrink_array::device;
namespace sk = shrink_array::device::kokkos;

namespace
{

using Int                = std::int64_t;
constexpr unsigned S     = 1024;
constexpr double   value = 2.5;
constexpr int      steps_list[] = {1, 2, 4, 8, 16, 64, 256};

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

struct Result
{
    double alloc   = 0;    ///< the array's construction (its first arena), best run
    double write   = 1e30; ///< the write phases (and, in steps, their compressions and the arena's growth)
    double comp    = 0;    ///< the compressions by hand, same run
    double peak_mb = 0;
    double held_mb = 0;
    bool   ok      = true;
};

template <sd::Variant V>
sk::Array<double, S, V> make(Int n, unsigned long long arena)
{
    sk::Array<double, S, V> a(n, arena, 0.0, 1ULL << 20);
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(value);
    }
    return a;
}

template <sd::Variant V>
bool sum_ok(const sk::Array<double, S, V>& a, Int n)
{
    double     sum = 0;
    const auto rd  = a.read();
    Kokkos::parallel_reduce("sum", n, KOKKOS_LAMBDA(Int i, double& s) { s += rd(i); }, sum);
    return sum == value * static_cast<double>(n);
}

/// @brief by_hand: K kernels, end_write() and compress() each; otherwise parallel_for_in_steps.
template <sd::Variant V>
Result run(Int n, int k_steps, bool by_hand, int reps)
{
    Result                   best;
    const unsigned long long chunks = static_cast<unsigned long long>((n + S - 1) / S);
    for (int r = 0; r < reps; ++r)
    {
        std::optional<sk::Array<double, S, V>> held;
        const double                            ta =
            timed([&] { held.emplace(make<V>(n, by_hand ? chunks / static_cast<unsigned long long>(k_steps) + 64 : 64)); });
        auto&  a    = *held;
        double peak = static_cast<double>(a.arena_bytes());
        double tw   = 0;
        double tc   = 0;
        if (by_hand)
        {
            for (int k = 0; k < k_steps; ++k)
            {
                const Int lo = n * k / k_steps;
                const Int hi = n * (k + 1) / k_steps;
                tw += timed([&] {
                    const auto w = a.write();
                    Kokkos::parallel_for("set", Kokkos::RangePolicy<>(lo, hi), KOKKOS_LAMBDA(Int i) { w(i) = value; });
                    a.end_write();
                });
                peak = std::max(peak, static_cast<double>(a.arena_bytes()));
                tc += timed([&] { (void)a.compress(); });
            }
        }
        else
        {
            tw = timed([&] {
                a.parallel_for_in_steps(0, n, k_steps, KOKKOS_LAMBDA(const sk::WriteAccess<double, S, V>& w, Int i) {
                    w(i) = value;
                });
            });
            peak = std::max(peak, static_cast<double>(a.arena_bytes()));
        }
        best.ok = best.ok && sum_ok(a, n);
        if (ta + tw + tc < best.alloc + best.write + best.comp)
        {
            best.alloc   = ta;
            best.write   = tw;
            best.comp    = tc;
            best.peak_mb = peak / 1048576.0;
            best.held_mb = static_cast<double>(a.bytes()) / 1048576.0;
        }
    }
    return best;
}

template <sd::Variant V>
void variant(const char* name, Int n, int reps, double flat)
{
    const double flat_mb = static_cast<double>(n) * sizeof(double) / 1048576.0;
    std::printf("%s\n", name);
    double best = 1e30;
    double arena_mb = 0;
    for (int r = 0; r < reps; ++r)
    {
        auto a = make<V>(n, 64);
        best   = std::min(best, timed([&] { a.parallel_for_chunks(0, n, KOKKOS_LAMBDA(Int) { return value; }); }));
        arena_mb = static_cast<double>(a.arena_bytes()) / 1048576.0;
    }
    std::printf("  parallel_for_chunks: %.2f ms (%.2fx flat), arena %.1f MB\n", best * 1e3, best / flat, arena_mb);
    for (const bool by_hand : {true, false})
    {
        std::printf("  %s\n", by_hand ? "K kernels by hand, compress() after each, arena from chunks/K + 64"
                                      : "parallel_for_in_steps(K), arena from 64 buffers (compressions included)");
        std::printf("  %5s %9s %10s %12s %10s %8s %13s %10s %7s %4s\n", "K", "alloc ms", "write ms", "compress ms",
                    "total ms", "x flat", "+ alloc ms", "peak MB", "% flat", "ok");
        for (const int k : steps_list)
        {
            const Result x = run<V>(n, k, by_hand, reps);
            std::printf("  %5d %9.2f %10.2f %12.2f %10.2f %8.2f %13.2f %10.1f %6.1f%% %4s\n", k, x.alloc * 1e3,
                        x.write * 1e3, x.comp * 1e3, (x.write + x.comp) * 1e3, (x.write + x.comp) / flat,
                        (x.alloc + x.write + x.comp) * 1e3, x.peak_mb, 100.0 * x.peak_mb / flat_mb, x.ok ? "yes" : "NO");
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // K = 1 and 2 are the trap of one kernel on purpose: its warning would cut the tables.
    (void)setenv("CHUNK_LOG", "compress=error", 0); // unless CHUNK_LOG says otherwise
    Kokkos::ScopeGuard guard(argc, argv);
    const Int n    = Int{1} << (argc > 1 ? std::atoi(argv[1]) : 26);
    const int reps = argc > 2 ? std::max(std::atoi(argv[2]), 1) : 3;
    double    flat       = 1e30;
    double    flat_alloc = 0;
    {
        std::optional<Kokkos::View<double*>> held;
        flat_alloc = timed([&] { held.emplace("flat", n); }); // allocation and zero-initialisation
        auto& v    = *held;
        for (int r = 0; r < reps; ++r)
        {
            flat = std::min(flat, timed([&] { Kokkos::parallel_for("flat", n, KOKKOS_LAMBDA(Int i) { v(i) = value; }); }));
        }
    }
    std::printf("kokkos_steps_bench: n = %lld doubles (%.0f MB flat), S = %u, %s; flat write %.2f ms, "
                "the View's allocation and zero-initialisation %.2f ms\n",
                static_cast<long long>(n), static_cast<double>(n) * sizeof(double) / 1048576.0, S,
                Kokkos::DefaultExecutionSpace::name(), flat * 1e3, flat_alloc * 1e3);
    variant<sd::Variant::zero_any>("zero_any", n, reps, flat);
    variant<sd::Variant::zero_or_value>("zero_or_value (second value = v)", n, reps, flat);
    return 0;
}
