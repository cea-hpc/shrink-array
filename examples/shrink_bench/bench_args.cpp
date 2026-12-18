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

/// @file bench_args.cpp
/// @brief Command-line parsing. See bench_args.h.

#include <algorithm> // std::ranges::find
#include <cmath>     // std::isfinite
#include <cstdlib>   // std::exit, std::strtod
#include <exception> // std::exception (the stoi guard below)
#include <iostream>  // std::cerr
#include <string>    // std::string, std::stoi

#include "bench_args.h"   // the declarations defined here
#include "bench_config.h" // set_bench_mode, BenchMode
#include "bench_utils.h"  // valid_args, suggest_closest, print_help

namespace
{
/// @brief The whole of @p text as a base-10 Int, or exit(1) naming @p opt.
/// @details std::stoi alone reads the leading digits and drops the rest
///          ("1.9999999" gave 1) and throws on garbage or overflow.
Int parse_int_arg(const char* opt, const char* text)
{
    try
    {
        std::size_t used  = 0;
        const Int   value = std::stoi(text, &used, 10);
        if (used == std::string(text).size())
        {
            return value;
        }
    }
    catch (const std::exception&)
    {
        // Nothing to do here on purpose: an unparsable value falls through to
        // the same message as a partially parsed one, just below. Catching is
        // what turns stoi's throw into that message.
    }
    std::cerr << "error: " << opt << " expects an integer (got \"" << text << "\")\n";
    std::exit(1);
}

/// @brief The whole of @p text as a finite real > 0, or exit(1) naming @p opt.
double parse_positive_real_arg(const char* opt, const char* text)
{
    char*        end   = nullptr;
    const double value = std::strtod(text, &end);
    if (end != text && *end == '\0' && std::isfinite(value) && value > 0.0)
    {
        return value;
    }
    std::cerr << "error: " << opt << " expects a real > 0 (got \"" << text << "\")\n";
    std::exit(1);
}

/// @brief The whole of @p text as a finite real >= 0, or exit(1) naming @p opt.
double parse_non_negative_real_arg(const char* opt, const char* text)
{
    char*        end   = nullptr;
    const double value = std::strtod(text, &end);
    if (end != text && *end == '\0' && std::isfinite(value) && value >= 0.0)
    {
        return value;
    }
    std::cerr << "error: " << opt << " expects a real >= 0 (got \"" << text << "\")\n";
    std::exit(1);
}

/// @brief The whole of @p text as an integer >= @p min, or exit(1) naming @p opt.
Int parse_int_at_least_arg(const char* opt, const char* text, Int min)
{
    const Int value = parse_int_arg(opt, text);
    if (value < min)
    {
        std::cerr << "error: " << opt << " expects an integer >= " << min << " (got " << value << ")\n";
        std::exit(1);
    }
    return value;
}
} // namespace

BenchArgs parse_bench_args(int argc, char* argv[])
{
    BenchArgs args;

    // The parse works on locals, copied into `args` on the way out.
    bool   no_io_v       = false;
    bool   compress_v    = false;
    bool   checksum_only = false;
    bool   write_trace   = false;
    bool   read_trace    = false;
    bool   test_stl      = false;                    // --test_stl: run the STL-interface self-checks
    bool   test_prealloc = false;                    // --test_prealloc: alloc_chunk before a partial loop
    bool   no_struct     = false;                    // --no_struct: no Point3 / Cell arrays (bench_args.h)
    bool   no_mask       = false;                    // --no_mask: no array_mask (bench_args.h)
    bool   no_conn       = false;                    // --no_conn: no array_conn (bench_args.h)
    double mask_scale    = bench_mask_default_scale; // --mask_scale: array_mask's size / sz (bench_args.h)
    double conn_scale    = bench_conn_default_scale; // --conn_scale: array_conn's size / sz (bench_args.h)

    // Nouveaux facteurs
    double multiply_factor = 1.0;
    double divisor_factor  = 1.0;

    // Default iter_max (2000), overridable at runtime via --iter_max <N>.
    Int iter_max_arg = 2000;

    for (Int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];

        // The value after a value-taking flag, or exit(1) naming the flag -- a
        // flag given last is an error, not a silent fallback to the default.
        const auto next_value = [&]() -> const char*
        {
            if (i + 1 >= argc)
            {
                std::cerr << "error: " << arg << " expects a value\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (std::ranges::find(valid_args, arg) != valid_args.end())
        {
            if (arg == "--no_io")
            {
                no_io_v = true;
            }
            else if (arg == "--compress")
            {
                compress_v = true;
            }
            else if (arg == "--checksum_only")
            {
                checksum_only = true;
            }
            else if (arg == "--write_trace")
            {
                write_trace = true;
            }
            else if (arg == "--test_stl")
            {
                test_stl = true;
            }
            else if (arg == "--test_prealloc")
            {
                test_prealloc = true;
            }
            else if (arg == "--no_struct")
            {
                no_struct = true;
            }
            else if (arg == "--no_mask")
            {
                no_mask = true;
            }
            else if (arg == "--no_conn")
            {
                no_conn = true;
            }
            else if (arg == "--conn_scale")
            {
                conn_scale = parse_positive_real_arg("--conn_scale", next_value());
            }
            else if (arg == "--mask_scale")
            {
                mask_scale = parse_positive_real_arg("--mask_scale", next_value());
            }
            else if (arg == "--mode")
            {
                // check / perf: one binary, the mode chosen here.
                const std::string mode = next_value();
                if (mode == "perf")
                {
                    set_bench_mode(BenchMode::perf);
                }
                else if (mode == "check")
                {
#ifdef BENCH_FAST_MATH
                    // A fast-math binary (chunk_enable_fast_math: the vector *_perf
                    // targets) writes a reference that differs from the strict
                    // results in the last bits; over the iterations the differences
                    // pass the check's 1e-10 on some element, depending on the seed.
                    std::cerr << "error: --mode check on a fast-math binary (-funsafe-math-optimizations):\n"
                                 "       its reference files would not match the check builds.\n"
                                 "       Write the reference with shrink_bench_<backend>_vector_check, or\n"
                                 "       _vector_int64_check past 2^31 - 1 elements.\n";
                    std::exit(1);
#else
                    set_bench_mode(BenchMode::check);
#endif
                }
                else
                {
                    std::cerr << "error: unknown --mode '" << mode << "' (expected check or perf)\n";
                    // exit, not return: this function returns a BenchArgs,
                    // and the other error paths of this loop already leave
                    // this way.
                    std::exit(1);
                }
            }
            else if (arg == "--read_trace")
            {
                read_trace = true;
            }
            else if (arg == "--multiply")
            {
                multiply_factor = parse_positive_real_arg("--multiply", next_value());
            }
            else if (arg == "--divisor")
            {
                divisor_factor = parse_positive_real_arg("--divisor", next_value());
            }
            else if (arg == "--iter_max")
            {
                iter_max_arg = parse_int_arg("--iter_max", next_value());
                if (iter_max_arg <= 0)
                {
                    std::cerr << "error: --iter_max must be a positive integer (got " << iter_max_arg << ")\n";
                    std::exit(1);
                }
            }
            // The adaptive re-chunk (bench_args.h): written straight into args.
            else if (arg == "--advisor_period")
            {
                args.advisor_period = parse_int_at_least_arg("--advisor_period", next_value(), 0);
            }
            else if (arg == "--advise_five")
            {
                args.advise_five = true;
            }
            else if (arg == "--advise_bool")
            {
                args.advise_bool = true;
            }
            else if (arg == "--rechunk_dry_run")
            {
                args.rechunk_dry_run = true;
            }
            else if (arg == "--rechunk_min_gain_mb")
            {
                args.rechunk_min_gain_mb = parse_non_negative_real_arg("--rechunk_min_gain_mb", next_value());
            }
            else if (arg == "--rechunk_coarsen_min_meta_mb")
            {
                args.rechunk_coarsen_min_meta_mb =
                    parse_non_negative_real_arg("--rechunk_coarsen_min_meta_mb", next_value());
            }
            else if (arg == "--rechunk_coarsen_min_meta_rate")
            {
                args.rechunk_coarsen_min_meta_rate =
                    parse_non_negative_real_arg("--rechunk_coarsen_min_meta_rate", next_value());
            }
            else if (arg == "--rechunk_max_coarsen")
            {
                args.rechunk_max_coarsen = parse_int_at_least_arg("--rechunk_max_coarsen", next_value(), 1);
            }
            else if (arg == "--rechunk_grid_bits")
            {
                args.rechunk_grid_bits = parse_int_at_least_arg("--rechunk_grid_bits", next_value(), 0);
            }
            else if (arg == "--rechunk_backoff_max")
            {
                args.rechunk_backoff_max = parse_int_at_least_arg("--rechunk_backoff_max", next_value(), 0);
            }
            else if (arg == "--rechunk_trace_array")
            {
                args.rechunk_trace_array = next_value();
            }
            else if (arg == "--force_rechunk")
            {
                args.force_rechunk = parse_int_at_least_arg("--force_rechunk", next_value(), 0);
            }
            else if (arg == "--force_rechunk_at")
            {
                args.force_rechunk_at = parse_int_at_least_arg("--force_rechunk_at", next_value(), 0);
            }
            else if (arg == "--force_rechunk_alt")
            {
                args.force_rechunk_alt = parse_int_at_least_arg("--force_rechunk_alt", next_value(), 1);
            }
            else if (arg == "--force_rechunk_toggle")
            {
                args.force_rechunk_toggle = true;
            }
            else if (arg == "--help")
            {
                print_help();
                std::exit(0);
            }
            // No "Recognized argument" echo: one stdout line per flag was noise
            // in the output the scripts parse, and the command line says it.
        }
        else
        {
            // exit(1), not 0: a typo in a CI command line must fail the job,
            // not skip the run and report success.
            const std::string suggestion = suggest_closest(arg);
            std::cerr << "error: unknown argument: " << arg << "\nDid you mean '" << suggestion
                      << "'? (--help lists them)\n";
            std::exit(1);
        }
    }

    args.no_io_v         = no_io_v;
    args.compress_v      = compress_v;
    args.checksum_only   = checksum_only;
    args.write_trace     = write_trace;
    args.read_trace      = read_trace;
    args.test_stl        = test_stl;
    args.test_prealloc   = test_prealloc;
    args.no_struct       = no_struct;
    args.no_mask         = no_mask;
    args.no_conn         = no_conn;
    args.mask_scale      = mask_scale;
    args.conn_scale      = conn_scale;
    args.multiply_factor = multiply_factor;
    args.divisor_factor  = divisor_factor;
    args.iter_max_arg    = iter_max_arg;
    return args;
}
