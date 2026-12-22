/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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

#pragma once

#include <cmath>  // std::floor, std::isfinite
#include <cstdio> // std::snprintf

#include <algorithm> // std::min, std::max
#include <iostream>  // std::cerr
#include <limits>    // std::numeric_limits
#include <string>    // std::string

// Bench-mode configuration: the mode (--mode check / perf, set once at startup)
// and the sizing / frequency values derived from it, as plain inline functions
// read after set_bench_mode().

#include <cstdlib> // std::exit

#include "bench_prelude.h"            // Int, build_config::, chunk_config::
#include "chunk/internal/env_parse.h" // env_number (checked, not atoi)

// Bench-level compile-time flags, exposed as `inline constexpr bool` so
// that `if constexpr (...)` can be used in shrink_bench.cpp instead of
// `#ifdef` around runtime code.

// BENCH_PRINT_MEM: the memory lines of a run ("after init", every freq_mem_report
// iterations, "after compress"; the "end" line is always printed). Set by the CMake
// option SHRINK_BENCH_PRINT_MEM (ON by default) as 1 or 0; 1 when a build sets nothing.
#ifndef BENCH_PRINT_MEM
    #define BENCH_PRINT_MEM 1
#endif
inline constexpr bool print_mem = BENCH_PRINT_MEM != 0;

#ifdef TEST_CAPTUR_BUG
inline constexpr bool test_captur_bug = true;
#else
inline constexpr bool test_captur_bug = false;
#endif

// INPUT_DATA: the io mode is asked for on std::cin at start-up instead of being
// derived from --mode. A hand-edited developer switch, never set by CMake.
#ifdef INPUT_DATA
inline constexpr bool input_data = true;
#else
inline constexpr bool input_data = false;
#endif

// The compression audit: a debug build of a shrink array carries it and runs it,
// whatever the --mode. need_compression (the loop's audit) has the same value as
// check_compression (the one of bench_teardown.cpp), kept apart so that the call
// sites say which one they mean.
inline constexpr bool check_compression = chunk_config::is_shrink_enabled && build_config::is_debug;
inline constexpr bool need_compression  = check_compression;

// BZIP2 (bench_prelude.h: on unless -DNO_BZIP2): the bench's own switch, the
// library has no part in it.
#ifdef BZIP2
inline constexpr bool have_bzip2 = true;
#else
inline constexpr bool have_bzip2 = false;
#endif

// BENCH_ZSTD (CMake, when it finds libzstd; SHRINK_BENCH_ZSTD=OFF to leave it
// out): the reference files are written as .zst rather than .bz2.
#ifdef BENCH_ZSTD
inline constexpr bool have_zstd = true;
#else
inline constexpr bool have_zstd = false;
#endif

// Not mirrored here: chunk/config.h already exposes them.
//   SHRINK_ARRAY    -> chunk_config::is_shrink_enabled
//   CHUNK_VARIANT_ZERO* -> chunk_config::use_zero / use_zero_or_value / use_zero_any
//   CHUNK_OPT_RING_LOG_DEBUG  -> chunk_config::ring_log_debug
//   CHUNK_DYNAMIC             -> build_config::chunk_dynamic
//   CHUNK_OPT_OPENMP          -> build_config::use_openmp (and CHUNK_PMP_MAX_THREADS)
//   CHUNK_OPT_OMPT            -> build_config::has_ompt
//
// `if constexpr` or #ifdef, the rules behind the guards of this directory:
//
// In a non-template, `if constexpr` still type-checks and odr-uses the
// discarded branch. It may replace a directive only when both branches name
// entities that exist and link in every configuration: zero_chunk.h declares
// clear_all_reuse_lists and delete_chunk_allocator unguarded and
// libchunk_vector.a defines them, so bench_teardown.cpp needs no directive;
// fast_allocators' report_all_arenas is not even on the std-alloc include path,
// so type_state_registry.cpp and bench_utils.cpp do.
//
// In a template, a discarded branch whose expressions are dependent on the
// template's parameters is never instantiated. Hence
// `template <typename Vec> read_check_binary_file` guarding chunk-only calls on
// data_check with `if constexpr`, and compress_one(auto&) in
// bench_phase_compress.cpp -- one abbreviated function template whose body is
// genuinely discarded for std::vector.
//
// Two traps inside a template:
//   - a non-dependent name is looked up when the template is defined, discarded
//     branch or not. `if constexpr (build_config::use_fast_alloc)` does not let
//     you write alloc_config::x in a std-alloc build; the fix is a mirror that
//     exists everywhere, in chunk/config.h (build_config::use_fast_alloc itself).
//   - `&&` short-circuits evaluation, never name lookup. `if constexpr (A &&
//     Derived::m)` is ill-formed for a Derived without `m` even when A is false
//     -- nest the two tests instead (rechunk_second_index_v, array_chunk_rechunk_refill.h).
//
// What no `if constexpr` can select, and stays a directive:
//   1. an #include                     (BZIP2 -> <bzlib.h>)
//   2. a type                          (rarely: std::conditional_t covers most, as bench_array.h's BenchBoolArray)
//   3. a data member only some builds have (chunk_base.h's pending_ops_: threaded builds)
//   4. the definition of an object whose type is itself conditional: chunk_std.cpp's
//      g_chunk_stats, whose ChunkStatsThr exists only under CHUNK_STATS
//   5. platform or compiler detection  (__GLIBC__, __GNUC__, __NVCOMPILER, aarch64)

// CONSTEXPR is always empty: the bench mode is a runtime choice (--mode). It marks
// the values fixed for the whole run, decided once at startup:
// `CONSTEXPR const bool stats = have_stats();`.
#define CONSTEXPR

/// @brief The bench mode, fixed at startup by --mode and constant thereafter.
enum class BenchMode
{
    check, ///< small sizes, verification and stats on -- the default
    perf   ///< large sizes, verification off
};

/// @brief Current mode. Written once, by set_bench_mode() during argument
///        parsing, before any accessor below is read.
inline BenchMode g_bench_mode = BenchMode::check;

inline bool mode_check = true;  ///< g_bench_mode == check (mirror, kept for readability)
inline bool mode_perf  = false; ///< g_bench_mode == perf

/**
 * @brief Select the bench mode. Call once, from argument parsing.
 * @param mode the mode --mode asked for.
 * @warning Must run BEFORE the first get_ or have_ accessor call: their callers
 *          treat them as fixed for the whole run.
 */
inline void set_bench_mode(BenchMode mode)
{
    // An int64 build (BENCH_INT64) checks against the same data_arr* files as
    // the 32-bit one: they hold element values and a checksum, nothing sized by
    // Int, and the index type changes no value the bench computes. A mismatch
    // there is a real 32/64-bit divergence -- in the library's index path, or
    // an index expression of the bench that overflows at 32 bits.
    g_bench_mode = mode;
    mode_check   = (mode == BenchMode::check);
    mode_perf    = (mode == BenchMode::perf);
}

/// @brief I/O mode of the run.
/// @return check mode: 2 in a shrink build, 1 otherwise; perf mode: 0. (Here and below, the
///         final -1 is never reached: the mode is check unless --mode says perf.)
inline Int get_io_mode()
{
    // 1: the baseline writes the reference files; 2: a shrink build reads them back
    // and verifies its arrays against them.
    if (mode_check)
    {
        return chunk_config::is_shrink_enabled ? 2 : 1;
    }
    if (mode_perf)
    {
        return 0;
    }
    return -1;
}

/// @brief Per-mode base of the interval size, before --multiply / --divisor.
inline long long get_size_base_interval()
{
    if (mode_check)
    {
        return 20000;
    }
    if (mode_perf)
    {
        return 100000;
    }
    return -1;
}

/// @brief Per-mode base of the array size, before --multiply / --divisor.
inline long long get_size_base_data()
{
    if (mode_check)
    {
        return 5000000;
    }
    if (mode_perf)
    {
        return 1000000000;
    }
    return -1;
}

/// @brief floor(base * multiplier / divisor), in 64-bit: --multiply and --divisor are real.
inline long long scaled_size(long long base, double multiplier, double divisor)
{
    return static_cast<long long>(std::floor(static_cast<double>(base) * multiplier / divisor));
}

/// @brief Interval size: the per-mode base scaled by @p multiplier / @p divisor (scaled_size()).
/// @param multiplier --multiply factor.
/// @param divisor --divisor value.
/// @return The scaled size, converted to Int.
inline Int get_size_interval(double multiplier = 1.0, double divisor = 1.0)
{
    return static_cast<Int>(scaled_size(get_size_base_interval(), multiplier, divisor));
}

/// @brief Array size: the per-mode base scaled by @p multiplier / @p divisor (scaled_size()).
/// @param multiplier --multiply factor.
/// @param divisor --divisor value.
/// @return The scaled size, converted to Int.
inline Int get_size_data(double multiplier = 1.0, double divisor = 1.0)
{
    return static_cast<Int>(scaled_size(get_size_base_data(), multiplier, divisor));
}

/**
 * @brief Refuse factors that push the bench's Int arithmetic past its range.
 * @details The largest Int the bench computes is below
 *          max(2 * sz + 65536, sz + max(interval, 2 * iter_max, 65536)):
 *            - array_float and array_char are created at 2 * sz (shrink_bench.cpp,
 *              resized to sz afterwards): the largest term. Unchecked, --mode perf
 *              --multiply 2 would ask for a float array of 4e9 elements, wrapped
 *              to a negative size;
 *            - end0 = start0 + size, BEFORE its clip to sz (start0 <= sz,
 *              size <= interval);
 *            - i + 2 * k in the compute phase (i < sz, k < iter_max);
 *            - end0 + 256, the tail loop;
 *            - the library's Int indices (IntType = Int): the element count,
 *              and chunk count x chunk size, up to sz + one chunk (65536
 *              covers any geometry the rechunk reaches).
 *          Beyond that the bench and the library need 64-bit indices, which
 *          is what the int64 declination is (bench_int.h): `Int` is `long`
 *          there, so this same bound is computed against LONG_MAX and a
 *          `--multiply` the 32-bit build refuses simply passes.
 *          Also refuses a factor that leaves an empty interval. Exits(1)
 *          with the largest valid --multiply for this --divisor.
 */
inline void check_size_limits(double multiplier, double divisor, Int iter_max)
{
    // %.10g: the default stream precision prints 1.9999999 as "2".
    const auto real = [](double value)
    {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.10g", value);
        return std::string(buf);
    };
    if (!std::isfinite(multiplier) || multiplier <= 0.0 || !std::isfinite(divisor) || divisor <= 0.0)
    {
        std::cerr << "error: --multiply and --divisor must be reals > 0 (got " << real(multiplier) << ", "
                  << real(divisor) << ")\n";
        std::exit(1);
    }
    const long long base_data = get_size_base_data();
    const long long base_itv  = get_size_base_interval();
    if (base_data <= 0 || base_itv <= 0)
    {
        return; // never: both bases are positive in either mode
    }

    if (scaled_size(base_itv, multiplier, divisor) < 1)
    {
        std::cerr << "error: --multiply " << real(multiplier) << " --divisor " << real(divisor)
                  << " leaves an empty interval (the interval base is " << base_itv << ")\n";
        std::exit(1);
    }

    const long long margin = std::max({2LL * iter_max, 65536LL});
    const auto      reach  = [&](double target)
    {
        const long long sz_m = scaled_size(base_data, target, divisor);
        return std::max((2 * sz_m) + 65536LL, sz_m + std::max(scaled_size(base_itv, target, divisor), margin));
    };

    constexpr long long int_max = std::numeric_limits<Int>::max();
    if (reach(multiplier) <= int_max)
    {
        return;
    }

    // Each term of the bound, solved for m (the floors only lower the reach):
    //   2 * sz + 65536   <= int_max  ->  m <= (int_max - 65536) * d / (2 * base_data)
    //   sz + margin      <= int_max  ->  m <= (int_max - margin) * d / base_data
    //   sz + interval    <= int_max  ->  m <= int_max * d / (base_data + base_itv)
    const double div   = divisor;
    const double top   = static_cast<double>(int_max); // 2^63 in the int64 build: the loop below re-checks exactly
    double       m_max = std::min({(top - 65536.0) * div / (2.0 * static_cast<double>(base_data)),
                                   (top - static_cast<double>(margin)) * div / static_cast<double>(base_data),
                                   top * div / static_cast<double>(base_data + base_itv)});
    m_max              = std::floor(m_max * 1e6) / 1e6; // printed to 6 decimals: round DOWN
    while (m_max > 0.0 && reach(m_max) > int_max)
    {
        m_max -= 1e-6;
    }

    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", m_max);
    std::cerr << "error: --multiply " << real(multiplier) << " --divisor " << real(divisor) << " gives "
              << scaled_size(base_data, multiplier, divisor) << " elements; the bench's Int arithmetic would reach "
              << reach(multiplier) << " > the Int range (" << int_max << ").\n";
    if (m_max > 0.0)
    {
        std::cerr << "       Largest valid --multiply for --divisor " << real(divisor) << " (iter_max " << iter_max
                  << "): " << buf << "\n";
    }
    else
    {
        std::cerr << "       No --multiply fits with --divisor " << real(divisor) << ": raise --divisor.\n";
    }
    std::cerr << "       Beyond that the bench and the library (IntType = Int) need 64-bit indices:\n"
                 "       rebuild with -DSHRINK_BENCH_INT64=ON and run the int64 executable\n"
                 "       (shrink_bench_<backend>_<variant>_int64_<1024|dyn>, perf only).\n";
    std::exit(1);
}

/// @brief Iteration index past which the run stops: the loop leaves at the end of the first
///        iteration k > get_iter_stop(), or at iter_max.
/// @param iter_max Iteration count, used in perf mode.
/// @return 33 in check mode (iterations 0 to 34), @p iter_max in perf mode (never reached).
inline Int get_iter_stop(Int iter_max)
{
    if (mode_check)
    {
        return 33;
    }
    if (mode_perf)
    {
        return iter_max;
    }
    return -1;
}

/// @brief Period, in iterations, of the reset step.
/// @param iter_max Iteration count, used in perf mode.
/// @return 4 in check mode, max(iter_max / 10, 1) in perf mode.
inline Int get_freq_reset(Int iter_max)
{
    if (mode_check)
    {
        return 4;
    }
    if (mode_perf)
    {
        Int ret = iter_max / 10;
        if (ret == 0)
        {
            ret = 1;
        }
        return ret;
    }
    return -1;
}

/// @brief Period, in iterations, of the memory line.
/// @return CHUNK_BENCH_MEM_PERIOD when set and positive; otherwise 1 in check mode, 10 in
///         perf mode.
inline Int get_freq_mem_report()
{
    // CHUNK_BENCH_MEM_PERIOD=<n>: print the memory line every n iterations,
    // whatever the mode. =1 turns the ten iterations before an advisor tick
    // from a blind spot into a curve, which is what locating a transient
    // peak needs.
    if (const Int period = shrink_array::env_number<Int>("CHUNK_BENCH_MEM_PERIOD", 0); period > 0)
    {
        return period;
    }
    if (mode_check)
    {
        return 1;
    }
    if (mode_perf)
    {
        return 10;
    }
    return -1;
}

/// @brief Whether statistics are printed: true in check mode only.
inline bool have_stats()
{
    if (mode_check)
    {
        return true;
    }
    if (mode_perf)
    {
        return false;
    }
    return false;
}

/// @brief Whether checksums are computed: same answer as have_stats().
inline bool have_check_sum()
{
    return have_stats();
}