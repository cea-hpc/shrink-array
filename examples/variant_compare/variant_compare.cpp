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
 * @file variant_compare.cpp
 * @brief zero_or_value against zero_any on the SAME workload, where both can compress
 *        the same chunks (--constants 1) or where zero_any can compress more
 *        (--constants K > 1).
 *
 * @details shrink_bench writes several distinct constants per array (d0, d1,
 *          d2...): zero_any, which takes a second value per chunk, compresses
 *          ~8.5 % more chunks there than zero_or_value, which has one per array, and
 *          then carries 2-2.5x less resident memory. That hides the question
 *          of the per-operation cost of each variant. This program asks it on
 *          its own:
 *
 *            --constants 1   every constant chunk is at 0 or at the array's
 *                            declared second value (9): both variants
 *                            compress the same chunks, the times compare the
 *                            write / read / RMW paths alone;
 *            --constants K   constant chunks take 0 or one of K values
 *                            (9, 11, 13, ...), only the first declared:
 *                            shrink_bench's situation, zero_any's advantage.
 *
 *          One Array<double> of n_elems elements (n_elems rounded up to whole chunks),
 *          all at 0 at the start. Every iteration gives each chunk a role
 *          from a hash of (chunk, iteration), so chunks keep changing state
 *          (materialise, compress, rewrite) from one iteration to the next:
 *
 *            roles 0-1  constant 0 (the first value)       20 %
 *            roles 2-4  constant, second value(s)          30 %
 *            role  5    non-uniform content                10 %
 *            roles 6-9  left alone this iteration          40 %
 *
 *          and four passes, each its own parallel region (so each ends with
 *          the between-region compression pass, which is timed with it):
 *
 *            const   the constant chunks, element by element (operator[])
 *            plain   the non-uniform chunks
 *            read    every element, summed (const operator[])
 *            rmw     the non-uniform chunks, a[i] += 1 (stay non-uniform)
 *
 *          Every value is a multiple of 0.5 well under 2^52, so the sums are
 *          exact in double whatever the reduction order: the checksum is the
 *          same for every variant and thread count, and must be. --verify
 *          also keeps a std::vector mirror and compares every element at the
 *          end (twice the memory: small n_elems only).
 *
 *          Printed: time per pass (summed over the iterations) and in total,
 *          the chunks compressed at the end, the exact resident size
 *          (smaps_rollup: VmRSS trails reality at 64 threads) at the end
 *          and its peak over the iteration ends, the checksum.
 *          Compare two runs at the same n_elems, iterations, K and thread count;
 *          at --constants 1 the compressed fraction must agree (to 0.1 point)
 *          for the times to mean anything.
 *
 *          Usage: variant_compare [--n n_elems] [--iters I] [--constants K] [--verify]
 */

#include <chrono>       // std::chrono::steady_clock
#include <cstdint>      // std::uint64_t
#include <array>        // std::array (rss_kib's line)
#include <charconv>     // std::from_chars (arg_value)
#include <cstdio>       // std::fprintf, std::fopen, std::fgets, std::sscanf, stderr
#include <cstring>      // std::strlen
#include <exception>    // std::exception (main's catch)
#include <iterator>     // std::size
#include <string>       // std::string
#include <system_error> // std::errc (arg_value)
#include <type_traits>  // std::conditional_t
#include <utility>      // std::as_const
#include <vector>       // std::vector

#include "chunk/zero_or_value_array.h" // zero_or_value::Array
#include "chunk/zero_any_array.h"      // zero_any::Array
#include "chunk/runtime.h"             // Runtime::init
#include "chunk/config.h"              // chunk_config::use_zero_any, build_config::use_openmp
#include "chunk/threads.h"             // shrink_array::max_threads
#include "chunk/phases.h"              // shrink_array::begin_parallel_phase, finalize_parallel_phase
#include "chunk/print.h"               // shrink_array::println


using namespace shrink_array;

namespace
{

/// @brief A number of the command line, checked (std::from_chars, not atoi):
///        @p fallback kept, with a warning, when @p text is not a whole number.
template <typename T>
T arg_value(const char* text, T fallback, const char* name)
{
    T           value{};
    const char* end = text + std::strlen(text);
    if (const auto [ptr, ec] = std::from_chars(text, end, value); ec == std::errc{} && ptr == end)
    {
        return value;
    }
    println(stderr, "variant_compare: {} '{}' is not a number, {} kept", name, text, fallback);
    return fallback;
}

/// @brief The resident size in KiB, from /proc/self/smaps_rollup's "Rss:"
///        line (exact, where statm lags at many threads); -1 if unreadable.
long rss_kib()
{
    std::FILE* file = std::fopen("/proc/self/smaps_rollup", "r");
    if (file == nullptr)
    {
        return -1;
    }
    long                  kib = -1;
    std::array<char, 256> line{};
    while (std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr)
    {
        if (std::sscanf(line.data(), "Rss: %ld kB", &kib) == 1)
        {
            break;
        }
    }
    (void)std::fclose(file); // read-only: nothing to flush, nothing to report
    return kib;
}

} // namespace

static_assert(chunk_config::use_second_value,
              "variant_compare compares zero_or_value and zero_any: link chunk_zero_or_value_* or chunk_zero_any_*");

template <typename T>
using Array = std::conditional_t<chunk_config::use_zero_any, zero_any::Array<T>, zero_or_value::Array<T>>;

constexpr const char* variant_name()
{
    return chunk_config::use_zero_any ? "zero_any" : "zero_or_value";
}

/// The first value is 0; the second values, the first of them declared.
constexpr double second_value[] = {9., 11., 13., 17., 19., 23., 29., 31.};
constexpr int    max_constants  = static_cast<int>(std::size(second_value));

// ── Phase brackets: no-ops where the library makes the calls (OMPT, CHUNK_PHASES=auto) ──
static void begin_phase()
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::begin_parallel_phase();
    }
}
static void end_phase(Array<double>& arr)
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    // Without OpenMP, an explicit pass: finalize_parallel_phase() has already drained the
    // lists, but in aggressive mode.
    if constexpr (chunk_config::use_zero_any && !build_config::use_openmp)
    {
        arr.make_block_compression();
    }
    else
    {
        (void)arr;
    }
}

/// zero_or_value declares its one second value; zero_any finds one per chunk (no
/// such member). A template, so the discarded call is not checked.
template <typename Arr>
static void maybe_declare_second_value(Arr& arr, double value)
{
    if constexpr (requires { arr.set_second_value(value, false); })
    {
        arr.set_second_value(value, false);
    }
}

// ── The workload ─────────────────────────────────────────────────────────────
struct Role
{
    int    kind;  ///< 0: constant, 1: non-uniform, 2: untouched
    double value; ///< the constant, for kind 0
};

static Role role(long chunk, int iter, int nconst)
{
    std::uint64_t hash = (static_cast<std::uint64_t>(chunk) + 1) * 0x9E3779B97F4A7C15ULL;
    hash ^= static_cast<std::uint64_t>(iter + 1) * 0xBF58476D1CE4E5B9ULL;
    hash ^= hash >> 31;
    hash *= 0x94D049BB133111EBULL;
    hash ^= hash >> 29;
    const auto role_id = static_cast<int>(hash % 10);
    if (role_id <= 1)
    {
        return {0, 0.};
    }
    if (role_id <= 4)
    {
        return {0, second_value[(hash >> 8) % static_cast<std::uint64_t>(nconst)]};
    }
    if (role_id == 5)
    {
        return {1, 0.};
    }
    return {2, 0.};
}

/// Non-uniform within any chunk of 64 elements or more (period 13).
static double plain(long index, int iter)
{
    return static_cast<double>((index * 7 + iter) % 13) * 0.5;
}

int main(int argc, char** argv)
try
{
    Runtime::init(true);

    long n_elems = 1L << 28;
    int  iters   = 20;
    int  nconst  = 1;
    bool verify  = false;
    for (int a = 1; a < argc; ++a)
    {
        const std::string opt = argv[a];
        if (opt == "--n" && a + 1 < argc)
        {
            n_elems = arg_value<long>(argv[++a], n_elems, "--n");
        }
        else if (opt == "--iters" && a + 1 < argc)
        {
            iters = arg_value<int>(argv[++a], iters, "--iters");
        }
        else if (opt == "--constants" && a + 1 < argc)
        {
            nconst = arg_value<int>(argv[++a], nconst, "--constants");
        }
        else if (opt == "--verify")
        {
            verify = true;
        }
        else
        {
            std::fprintf(stderr, "usage: %s [--n N] [--iters I] [--constants K (1..%d)] [--verify]\n", argv[0],
                         max_constants);
            return 2;
        }
    }
    if (nconst < 1 || nconst > max_constants || iters < 1 || n_elems < 1 || n_elems > 0x7fffffffL)
    {
        std::fprintf(stderr, "variant_compare: need 1 <= constants <= %d, iters >= 1, 1 <= n < 2^31\n", max_constants);
        return 2;
    }

    // Read off an EMPTY array: no chunk, no end-of-run stats line of its own.
    const auto chunk_sz = static_cast<long>(Array<double>(0).chunk_size());
    n_elems             = (n_elems + chunk_sz - 1) / chunk_sz * chunk_sz;
    const long nchunks  = n_elems / chunk_sz;

    println("=== variant_compare [{}]  n={}  chunk_size={}  chunks={}  iters={}  constants={}  threads={}{} ===",
            variant_name(), n_elems, chunk_sz, nchunks, iters, nconst, shrink_array::max_threads(),
            verify ? "  (verify)" : "");

    Array<double> arr(static_cast<int>(n_elems));
    maybe_declare_second_value(arr, second_value[0]);
    std::vector<double> ref;
    if (verify)
    {
        ref.assign(static_cast<std::size_t>(n_elems), 0.);
    }

    using Clk       = std::chrono::steady_clock;
    const auto secs = [](Clk::time_point t0) { return std::chrono::duration<double>(Clk::now() - t0).count(); };

    double     t_const  = 0.;
    double     t_plain  = 0.;
    double     t_read   = 0.;
    double     t_rmw    = 0.;
    double     checksum = 0.;
    const auto count    = static_cast<int>(n_elems);

    // Exact RSS at each iteration end, outside the timed passes (a read
    // walks the page tables). A peak inside a pass is not seen.
    long rss_peak_kib = 0;
    for (int it = 0; it < iters; ++it)
    {
        // const: the constant chunks
        auto t0 = Clk::now();
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i)
            {
                const Role cur_role = role(i / chunk_sz, it, nconst);
                if (cur_role.kind == 0)
                {
                    arr[i] = cur_role.value;
                }
            }
        }
        end_phase(arr);
        t_const += secs(t0);

        // plain: the non-uniform chunks
        t0 = Clk::now();
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i)
            {
                if (role(i / chunk_sz, it, nconst).kind == 1)
                {
                    arr[i] = plain(i, it);
                }
            }
        }
        end_phase(arr);
        t_plain += secs(t0);

        // read: everything
        t0              = Clk::now();
        double      sum = 0.;
        const auto& ca  = std::as_const(arr);
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static) reduction(+ : sum)
            for (int i = 0; i < count; ++i)
            {
                sum += ca[i];
            }
        }
        end_phase(arr);
        t_read += secs(t0);
        checksum += sum;

        // rmw: the non-uniform chunks again
        t0 = Clk::now();
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i)
            {
                if (role(i / chunk_sz, it, nconst).kind == 1)
                {
                    arr[i] += 1.;
                }
            }
        }
        end_phase(arr);
        t_rmw += secs(t0);

        const long rss_it = rss_kib();
        rss_peak_kib      = rss_it > rss_peak_kib ? rss_it : rss_peak_kib;

        if (verify)
        {
            for (long i = 0; i < n_elems; ++i)
            {
                const Role cur_role = role(i / chunk_sz, it, nconst);
                if (cur_role.kind == 0)
                {
                    ref[static_cast<std::size_t>(i)] = cur_role.value;
                }
                else if (cur_role.kind == 1)
                {
                    ref[static_cast<std::size_t>(i)] = plain(i, it) + 1.;
                }
            }
        }
    }

    // The chunks holding data: the others are compressed (the array's last
    // chunk, past n_elems, holds none).
    const long compressed = nchunks - arr.written_chunk_count();

    const double total = t_const + t_plain + t_read + t_rmw;
    println("time (s)    const {:8.3f} | plain {:8.3f} | read {:8.3f} | rmw {:8.3f} | total {:8.3f}", t_const, t_plain,
            t_read, t_rmw, total);
    println("compressed  {} / {} chunks ({:.2f} %)", compressed, nchunks,
            100. * static_cast<double>(compressed) / static_cast<double>(nchunks));
    println("memory      RSS {} MiB at the end | peak {} MiB over the iteration ends (exact)", rss_kib() >> 10,
            rss_peak_kib >> 10);
    println("checksum    {:.1f}", checksum);

    int bad = 0;
    if (verify)
    {
        long nbad = 0;
        for (long i = 0; i < n_elems; ++i)
        {
            if (std::as_const(arr)[static_cast<int>(i)] != ref[static_cast<std::size_t>(i)])
            {
                if (nbad < 3)
                {
                    println("  MISMATCH a[{}] = {:g}, expected {:g}", i,
                            static_cast<double>(std::as_const(arr)[static_cast<int>(i)]),
                            ref[static_cast<std::size_t>(i)]);
                }
                ++nbad;
            }
        }
        println("verify      {} ({} mismatch(es))", nbad ? "FAILED" : "OK", nbad);
        bad = nbad ? 1 : 0;
    }
    arr.clear();
    return bad;
}
catch (const std::exception& e)
{
    // A failed allocation, std::format or a bad argument: said, not std::terminate().
    std::fprintf(stderr, "variant_compare: %s\n", e.what());
    return 2;
}
