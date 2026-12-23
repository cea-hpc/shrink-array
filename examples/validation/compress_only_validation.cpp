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
 * @file compress_only_validation.cpp
 * @brief zero_any::Array(n, CompressOnly{...}): a chunk is compressed to a
 *        second value only if the array's list holds it.
 *
 * @details On zero_any::Array<double>, chunk j written whole at value(j), a
 *          cycle of values in and out of the list, then the between-region
 *          pass. Every element reads back, a chunk at T{} or at a listed
 *          value is compressed (not written()), a chunk at another value
 *          stays materialised -- and an array without a list compresses them
 *          all, so the check would see a filter that does nothing:
 *
 *            A  a short list (scanned) and a long one (searched by halves),
 *               duplicates dropped; an empty list is zero_any's behaviour;
 *            B  the list follows a copy, a copy-assignment, a move, and
 *               resize() keeps it; a move-assignment gives the target the
 *               source's list and leaves the source none;
 *            C  import_array() of an unfiltered array's state applies the
 *               target's list: an unlisted constant is imported as elements;
 *            D  (dyn builds) the list survives a re-chunk to 2S, and the
 *               refill and the next pass apply it at the new geometry;
 *            E  fill_range, copy_range and their _mt forms, a whole chunk at
 *               a time over compressed chunks: a chunk takes a constant by
 *               its state alone only if the list holds the value.
 *
 *          zero_any only, default static size and dyn, at 1 and 8 threads.
 *          Usage: compress_only_validation [chunks]. Exit status: 0 when every
 *          check holds, 1 otherwise.
 */

#include <array>   // std::array (the value cycle)
#include <format>  // std::format
#include <string>  // std::string
#include <utility> // std::move
#include <vector>  // std::vector

#include "chunk/internal/chunk_traits.h"      // forward decls (zero_any::Chunk) + default IntType = int
#include "chunk/zero_any_array.h"             // zero_any::Array, CompressOnly
#include "chunk/chunk_exchange.h"             // export_array, import_array (C)
#include "chunk/range_ops.h"                  // fill_range, copy_range, fill_range_mt, copy_range_mt (E)
#include "chunk/runtime.h"                    // Runtime::init
#include "chunk/config.h"                     // chunk_config::use_zero_any, build_config::needs_explicit_phases
#include "chunk/internal/pmp_chunk.h"         // CHUNK_PMP_MAX_THREADS
#include "chunk/phases.h"                     // finalize_parallel_phase
#include "chunk/internal/env_parse.h"         // arg_number
#include "chunk/print.h"                      // shrink_array::println
#include "chunk/internal/chunk_size_policy.h" // active_chunk_size, set_active_chunk_size (D)

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // begin_phase

namespace validation::compress_only_validation
{

using namespace shrink_array;

static_assert(chunk_config::use_zero_any, "compress_only_validation is zero_any's: link chunk_zero_any_<size>");

using Arr = zero_any::Array<double>;

/// @brief The value chunk j is written at: 0 (T{}), 1 and -1 (listed), 2 and 3 (not).
static double value_of(long chunk_index)
{
    static constexpr std::array<double, 5> cycle{0., 1., 2., -1., 3.};
    return cycle[static_cast<std::size_t>(chunk_index % 5)];
}

/// @brief Whether value_of(j) is T{} or in the short list {1, -1}.
static bool listed(long chunk_index)
{
    const double v = value_of(chunk_index);
    return v == 0. || v == 1. || v == -1.;
}

static void end_phase()
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    validation::pass_of_aggressive_mode();
    // Where the library observes the regions (build_config::observes_regions), their ends fold the
    // queued chunks: the range writes of section E made outside any region need the explicit pass,
    // as they do without OpenMP.
    if constexpr (!build_config::use_openmp || build_config::observes_regions)
    {
        Arr::make_block_compression();
    }
}

/// @brief Write chunk j of @p arr whole at value_of(j) + @p shift (0 or 0.5: no constant listed),
///        then the between-region pass.
static void fill(Arr& arr, long nch, long chunk_sz, double shift = 0.)
{
    const auto ni = static_cast<int>(nch * chunk_sz);
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < ni; ++i)
        {
            arr[i] = value_of(i / chunk_sz) + shift;
        }
    }
    end_phase();
}

static int fails = 0;

static void expect_eq(const std::string& where, long got, long want)
{
    println("  {:<56} {} (expect {}){}", where, got, want, got == want ? "" : "  <-- WRONG");
    if (got != want)
    {
        ++fails;
    }
}

/// @brief Every element reads back value_of(its chunk + @p rot) and the compressed chunks are
///        exactly the listed ones (@p filtered) or all of them (not @p filtered).
static void expect_state(const std::string& where, const Arr& arr, long nch, long chunk_sz, bool filtered, long rot = 0)
{
    long bad_values = 0;
    long bad_state  = 0;
    for (long j = 0; j < nch; ++j)
    {
        for (long k = 0; k < chunk_sz; ++k)
        {
            bad_values += arr[static_cast<int>(j * chunk_sz + k)] != value_of(j + rot) ? 1 : 0;
        }
        const bool want_written = filtered && !listed(j + rot);
        bad_state += arr.written(static_cast<int>(j * chunk_sz)) != want_written ? 1 : 0;
    }
    expect_eq(where + ": wrong values", bad_values, 0);
    expect_eq(where + ": chunks in the wrong state", bad_state, 0);
}

int run(int argc, char** argv)
{
    Runtime::init(true);

    const long nch      = argc > 1 ? shrink_array::arg_number<long>(argv[1], 20, "chunks") : 20;
    const auto chunk_sz = static_cast<long>(Arr(0).chunk_size());
    const auto n        = static_cast<int>(nch * chunk_sz);

    println("=== compress_only_validation  chunks={}  chunk_size={}  threads={} ===", nch, chunk_sz,
            CHUNK_PMP_MAX_THREADS);
    {
        // A: the lists.
        println("A  lists");
        Arr plain(n);
        fill(plain, nch, chunk_sz);
        expect_state("no list", plain, nch, chunk_sz, false);
        expect_eq("no list: compress_only_values", static_cast<long>(plain.compress_only_values().size()), 0);

        Arr empty(n, CompressOnly<double>{});
        fill(empty, nch, chunk_sz);
        expect_state("empty list", empty, nch, chunk_sz, false);

        Arr shortl(n, CompressOnly{1.0, -1.0, 1.0});
        expect_eq("short list: duplicates dropped", static_cast<long>(shortl.compress_only_values().size()), 2);
        fill(shortl, nch, chunk_sz);
        expect_state("short list", shortl, nch, chunk_sz, true);

        // Long: 1, -1 and 30 values none of the fill writes (sorted, searched by halves).
        std::vector<double> many{1.0, -1.0};
        for (int k = 0; k < 30; ++k)
        {
            many.push_back(100. + k);
        }
        many.push_back(-1.0);
        Arr longl(n, CompressOnly(many));
        expect_eq("long list: duplicates dropped", static_cast<long>(longl.compress_only_values().size()), 32);
        fill(longl, nch, chunk_sz);
        expect_state("long list", longl, nch, chunk_sz, true);

        // Integer values for a double array: converted.
        Arr ints(n, CompressOnly{1, -1});
        fill(ints, nch, chunk_sz);
        expect_state("list of int", ints, nch, chunk_sz, true);

        // B: copy, copy-assignment, move, resize.
        println("B  copy, move, resize");
        Arr copy(shortl);
        expect_eq("copy: list size", static_cast<long>(copy.compress_only_values().size()), 2);
        fill(copy, nch, chunk_sz);
        expect_state("copy", copy, nch, chunk_sz, true);

        Arr assigned(n);
        assigned = shortl;
        expect_eq("copy-assigned: list size", static_cast<long>(assigned.compress_only_values().size()), 2);
        fill(assigned, nch, chunk_sz, 0.5); // every chunk materialised, then back
        fill(assigned, nch, chunk_sz);
        expect_state("copy-assigned", assigned, nch, chunk_sz, true);

        Arr moved(std::move(copy));
        expect_eq("moved: list size", static_cast<long>(moved.compress_only_values().size()), 2);
        fill(moved, nch, chunk_sz, 0.5);
        fill(moved, nch, chunk_sz);
        expect_state("moved", moved, nch, chunk_sz, true);

        moved.resize(0);
        moved.resize(n);
        expect_eq("resized: list size", static_cast<long>(moved.compress_only_values().size()), 2);
        fill(moved, nch, chunk_sz);
        expect_state("resized", moved, nch, chunk_sz, true);

        // Move-assignment: the target's own list {2, 3} goes, the source's {1, -1}
        // comes, and the source, empty and valid, is left with none.
        Arr target(n, CompressOnly{2.0, 3.0});
        Arr source(n, CompressOnly{1.0, -1.0});
        fill(target, nch, chunk_sz);
        target = std::move(source);
        expect_eq("move-assigned: list size", static_cast<long>(target.compress_only_values().size()), 2);
        target.resize(n);
        fill(target, nch, chunk_sz);
        expect_state("move-assigned", target, nch, chunk_sz, true);
        expect_eq("moved-from: list size", static_cast<long>(source.compress_only_values().size()),
                  0); // NOLINT(bugprone-use-after-move)
        source.resize(n);
        fill(source, nch, chunk_sz);
        expect_state("moved-from", source, nch, chunk_sz, false);

        // C: import of an unfiltered array's state.
        println("C  import");
        Arr        imported(n, CompressOnly{1.0, -1.0});
        const bool ok = import_array(imported, export_array(plain));
        expect_eq("import_array succeeded", ok ? 1 : 0, 1);
        expect_state("imported", imported, nch, chunk_sz, true);

        // D: re-chunk.
        if constexpr (build_config::chunk_dynamic)
        {
            println("D  re-chunk");
            const unsigned ambient = active_chunk_size();
            const long     s2      = 2 * chunk_sz;
            const long     nch2    = nch / 2;
            shortl.rechunk_to(static_cast<unsigned int>(s2));
            expect_eq("chunk size after rechunk_to(2S)", static_cast<long>(shortl.chunk_size()), s2);
            expect_eq("re-chunked: list size", static_cast<long>(shortl.compress_only_values().size()), 2);
            fill(shortl, nch2, s2);
            expect_state("at 2S", shortl, nch2, s2, true);
            shortl.rechunk_to(static_cast<unsigned int>(chunk_sz));
            expect_state("back at S (refill)", shortl, nch2, s2, true);
            fill(shortl, nch, chunk_sz);
            expect_state("back at S", shortl, nch, chunk_sz, true);
            set_active_chunk_size(ambient);
            set_thread_chunk_size(ambient);
        }

        // E: the range writes, chunk j whole at value_of(j + rot) over the state of
        // fill(): a chunk compressed at 1 receives 2, one at T{} receives 1.
        println("E  range writes");
        const auto range_case = [&](const std::string& name, long rot, bool in_region, auto&& write_chunk)
        {
            Arr ranged(n, CompressOnly{1.0, -1.0});
            fill(ranged, nch, chunk_sz);
            if (in_region)
            {
                const auto nc = static_cast<int>(nch);
#pragma omp parallel
                {
                    begin_phase();
#pragma omp for schedule(static)
                    for (int j = 0; j < nc; ++j)
                    {
                        write_chunk(ranged, static_cast<long>(j), value_of(j + rot));
                    }
                }
            }
            else
            {
                for (long j = 0; j < nch; ++j)
                {
                    write_chunk(ranged, j, value_of(j + rot));
                }
            }
            end_phase();
            expect_state(name, ranged, nch, chunk_sz, true, rot);
        };
        const auto lo_of = [chunk_sz](long j) { return static_cast<std::size_t>(j * chunk_sz); };
        const auto hi_of = [chunk_sz](long j) { return static_cast<std::size_t>((j + 1) * chunk_sz); };
        range_case("fill_range", 1, false, [&](Arr& a, long j, double v) { fill_range(a, lo_of(j), hi_of(j), v); });
        range_case("copy_range", 2, false,
                   [&](Arr& a, long j, double v)
                   {
                       const std::vector<double> src(static_cast<std::size_t>(chunk_sz), v);
                       copy_range(a, lo_of(j), hi_of(j), src.begin());
                   });
        range_case("fill_range_mt", 1, true,
                   [&](Arr& a, long j, double v) { fill_range_mt(a, lo_of(j), hi_of(j), v); });
        range_case("copy_range_mt", 2, true,
                   [&](Arr& a, long j, double v)
                   {
                       const std::vector<double> src(static_cast<std::size_t>(chunk_sz), v);
                       copy_range_mt(a, lo_of(j), hi_of(j), src.begin());
                   });
    }

    println("=== {} ===", fails ? "COMPRESS_ONLY FAILED" : "COMPRESS_ONLY OK");
    return fails ? 1 : 0;
}

} // namespace validation::compress_only_validation
