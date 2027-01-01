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
 * @file second_value_reclaim_validation.cpp
 * @brief zero_any::Array::reclaim_second_values() frees exactly the second values
 *        nothing refers to any more, and the registry reuses their identifiers.
 *
 * @details zero_any's registry of second values (GlobalVecHolder) keeps every
 *          value it has seen until the last array of the type is destroyed. A
 *          workload whose constants drift registers a new one at each
 *          compression, until the identifiers run out: a new value is then
 *          refused and its chunk stays materialised.
 *          The reclaim marks what is still referenced and frees the rest.
 *          Its failure mode is a WRONG VALUE: an identifier freed while a
 *          chunk still holds it goes to another value, and the chunk reads
 *          that one. So every phase reads every element back.
 *
 *          On zero_any::Array<double>, every chunk written whole at its own
 *          constant (base + chunk index), so that each compresses to a
 *          registered second value:
 *
 *            A  rounds at new constants: each reclaim frees exactly the
 *               previous round's values, the registry holds one round, and
 *               the identifiers handed out stop growing after round two;
 *               second_value_stats() counts the reclaims and what they
 *               freed, and its identifiers in use are the registered values;
 *            B  half the chunks rewritten: only their old values go;
 *            C  a chunk materialised again (one element changed) keeps its
 *               second value through a reclaim, and folds back to it;
 *            D  a copy keeps its values when the original is destroyed and
 *               the registry reclaimed;
 *            E  (OpenMP) inside an active parallel region the call is
 *               refused (a team of one runs it: nothing else is running),
 *               and second_value_stats() counts the refusal;
 *            F  under a lowered identifier limit (a child process), rounds
 *               that register four times the limit refuse no value when each
 *               round reclaims;
 *            G  (CHUNK_DYNAMIC) a re-chunk to 2S and back: the reclaims around
 *               it keep exactly what the chunks at the new geometry hold, and
 *               one during a re-chunk rebuild is refused and counted;
 *            H  (CHUNK_TEST_HOOKS) each allocation of a reclaim failed in turn:
 *               std::bad_alloc, nothing freed, and the values are right after the
 *               next reclaim and as many new values;
 *            I  (a child process) a global array filled in run() reads its values
 *               during the static destruction.
 *
 *          Usage: second_value_reclaim_validation [chunks]
 */

#include <cstdlib> // std::exit
#include <cstdio>  // std::fprintf
#include <format>  // std::format
#include <new>     // std::bad_alloc
#include <string>  // std::string, std::to_string, std::getline
#include <utility> // std::as_const

#include "chunk/internal/chunk_traits.h"      // forward decls (zero_any::Chunk) + default IntType = int
#include "chunk/zero_any_array.h"             // zero_any::Array, zero_any::Chunk complete (its registry types)
#include "chunk/runtime.h"                    // Runtime::init
#include "chunk/config.h"                     // chunk_config::use_zero_any, build_config::needs_explicit_phases
#include "chunk/internal/pmp_chunk.h"         // CHUNK_PMP_MAX_THREADS, CHUNK_PMP_NUM_THREADS
#include "chunk/phases.h"                     // finalize_parallel_phase
#include "chunk/internal/env_parse.h"         // arg_number (checked, not atoi)
#include "chunk/print.h"                      // shrink_array::println
#include "chunk/internal/test_hooks.h"        // fail_alloc_in (H)
#include "chunk/internal/chunk_size_policy.h" // active_chunk_size, set_active_chunk_size (G)

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, begin_phase

namespace validation::second_value_reclaim_validation
{

using namespace shrink_array;

static_assert(chunk_config::use_zero_any,
              "second_value_reclaim_validation is zero_any's registry: link chunk_zero_any_<size>");

using Arr      = zero_any::Array<double>;
using Registry = zero_any::Chunk<double>::Holder::VecHolder;

static void end_phase()
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    validation::pass_of_aggressive_mode();
    // Without OpenMP, the pass of the type as well: a serial
    // finalize_parallel_phase() leaves the queue alone in aggressive mode.
    if constexpr (!build_config::use_openmp)
    {
        Arr::make_block_compression();
    }
}

/// @brief The constant chunk @p chunk_index holds after a fill at @p base.
static double constant(double base, long chunk_index)
{
    return base + static_cast<double>(chunk_index);
}

/// @brief Write chunk j of @p arr whole at constant(base, j) -- the chunks for which
///        @p only_even is false or j is even -- then the between-region pass.
///        Each thread writes whole chunks: with more threads than chunks a chunk
///        split between ranks is written by several at once, and the pass may miss
///        such a chunk (a candidate marked by one rank while another still writes it).
static void fill(Arr& arr, long nch, long chunk_sz, double base, bool only_even = false)
{
    const auto n_chunks = static_cast<int>(nch);
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int chunk = 0; chunk < n_chunks; ++chunk)
        {
            const long chunk_index = chunk;
            if (!only_even || chunk_index % 2 == 0)
            {
                for (long i = chunk_index * chunk_sz; i < (chunk_index + 1) * chunk_sz; ++i)
                {
                    arr[i] = constant(base, chunk_index);
                }
            }
        }
    }
    end_phase();
    // Every chunk is uniform: the pass must have left none materialised, or what
    // follows checks a registry nothing refers to.
    long       eligible = 0;
    const long kept     = validation::kept_materialised(arr, eligible);
    if (kept != 0 || eligible != nch)
    {
        std::fprintf(stderr, "fill: %ld of %ld chunks still materialised (%ld expected)  <-- WRONG\n", kept, eligible,
                     nch);
        std::exit(1);
    }
}

static int fails = 0;

/// @brief Every element of @p arr against the constant of its chunk:
///        constant(even_base, j) for an even chunk, constant(odd_base, j) for an odd one.
static void expect_values(const char* where, const Arr& arr, long nch, long chunk_sz, double even_base, double odd_base)
{
    long bad = 0;
    for (long i = 0; i < nch * chunk_sz; ++i)
    {
        const long chunk_index = i / chunk_sz;
        bad += (arr[static_cast<int>(i)] != constant(chunk_index % 2 == 0 ? even_base : odd_base, chunk_index)) ? 1 : 0;
    }
    if (bad != 0)
    {
        println("  {:<48} {} element(s) read back wrong  <-- WRONG", where, bad);
        ++fails;
    }
}

/// @brief One count against its expected value, printed either way.
static void expect_eq(const char* where, long got, long want)
{
    println("  {:<48} {} (expect {}){}", where, got, want, got == want ? "" : "  <-- WRONG");
    if (got != want)
    {
        ++fails;
    }
}

/// @brief One count against a bound, printed either way.
static void expect_le(const char* where, long got, long bound)
{
    println("  {:<48} {} (expect <= {}){}", where, got, bound, got <= bound ? "" : "  <-- WRONG");
    if (got > bound)
    {
        ++fails;
    }
}

static long entries()
{
    return static_cast<long>(Registry::count_entries());
}
static long handed_out()
{
    return static_cast<long>(Registry::ids_handed_out());
}
static long reclaim()
{
    return static_cast<long>(Arr::reclaim_second_values());
}
/// @brief Identifiers in use (second_value_stats()): at a sequential point,
///        exactly the registered values.
static long in_use()
{
    return static_cast<long>(Arr::second_value_stats().in_use());
}

/// @brief --rounds (child, run under a lowered CHUNK_SECOND_VALUE_ID_LIMIT):
///        @p rounds rounds of @p nch new constants, a reclaim after each.
///        Returning means it ran to the end.
static int run_rounds_child(long nch, long rounds)
{
    const auto chunk_sz = static_cast<long>(Arr(0).chunk_size());
    Arr        arr(static_cast<int>(nch * chunk_sz));
    for (long r = 0; r < rounds; ++r)
    {
        fill(arr, nch, chunk_sz, 1.0e6 + 1000. * static_cast<double>(r));
        (void)reclaim();
    }
    // second_value_stats() reports the lowered bound (read when the registry
    // was first used).
    expect_eq("child: capacity (CHUNK_SECOND_VALUE_ID_LIMIT)", static_cast<long>(Arr::second_value_stats().capacity),
              3 * nch);
    // Past the limit a new value is refused and its chunk stays materialised, which the run
    // survives: the reclaims kept every value compressible only if none was refused.
    expect_eq("child: values refused (exhausted)", static_cast<long>(Arr::second_value_stats().exhausted), 0L);
    expect_values("child: last round", arr, nch, chunk_sz, 1.0e6 + 1000. * static_cast<double>(rounds - 1),
                  1.0e6 + 1000. * static_cast<double>(rounds - 1));
    println("[rounds] {} distinct second values, reclaimed each round: RAN TO THE END", nch * rounds);
    return fails ? 1 : 0;
}

/// @brief F: re-run this executable with --rounds under a limit of 3 x chunks
///        identifiers, for 12 rounds (four times the limit in distinct
///        values): it must reach the end.
static void check_rounds_under_limit(const char* self, long nch)
{
    const long limit = 3 * nch;
    // The child: this harness again, no shell (validation_process.h).
    validation::ProcessOptions opt;
    opt.env                               = {std::format("CHUNK_SECOND_VALUE_ID_LIMIT={}", limit)};
    const validation::ProcessResult child = validation::run_self(self, {"--rounds", std::to_string(nch), "12"}, opt);
    const bool                      ok    = child.ok();
    const bool                      said  = child.output.contains("RAN TO THE END");
    println("F  limit {} identifiers, {} distinct values        {}{}", limit, 12 * nch,
            (ok && said) ? "ran to the end" : "STOPPED", (ok && said) ? "" : "  <-- WRONG");
    if (!ok || !said)
    {
        ++fails;
    }
}

/// @brief H: each allocation of a reclaim fails in turn.
static void check_reclaim_out_of_memory(long nch, long chunk_sz)
{
    println("H  out of memory");
    const long nch_h = 8 * nch; // past one segment of the registry
    for (unsigned nth = 1;; ++nth)
    {
        Arr        arr(static_cast<int>(nch_h * chunk_sz));
        const auto where = [nth](const char* what) { return std::format("allocation {}: {}", nth, what); };
        fill(arr, nch_h, chunk_sz, 14000.);
        fill(arr, nch_h, chunk_sz, 15000., true); // the even chunks' first values are free
        const long before         = entries();
        bool       threw          = false;
        test_hooks::fail_alloc_in = nth;
        try
        {
            (void)reclaim();
        }
        catch (const std::bad_alloc&)
        {
            threw = true;
        }
        test_hooks::fail_alloc_in = 0;
        if (!threw)
        {
            expect_le("allocations failed, at least", 5, static_cast<long>(nth) - 1);
            break; // it has no nth allocation
        }
        expect_eq(where("entries").c_str(), entries(), before);
        expect_eq(where("identifiers in use = entries").c_str(), in_use(), entries());
        {
            Arr other(static_cast<int>(nch_h * chunk_sz));
            fill(other, nch_h, chunk_sz, 16000.);
        }
        (void)reclaim();
        Arr fresh(static_cast<int>(2 * nch_h * chunk_sz));
        fill(fresh, 2 * nch_h, chunk_sz, 17000.);
        expect_values(where("new values").c_str(), fresh, 2 * nch_h, chunk_sz, 17000., 17000.);
        expect_values(where("values").c_str(), arr, nch_h, chunk_sz, 15000., 14000.);
    }
}

/// @brief I: the global array the child fills, and what reads it at exit.
static Arr late_array; // NOLINT(cert-err58-cpp)

/// @brief Built before main() and after late_array: destroyed before it.
struct LateReader
{
    long elements = 0; ///< elements of late_array to read; 0: not the child

    LateReader()                             = default;
    LateReader(const LateReader&)            = delete;
    LateReader& operator=(const LateReader&) = delete;
    ~LateReader()
    {
        if (elements == 0)
        {
            return;
        }
        long bad = 0;
        for (long i = 0; i < elements; ++i)
        {
            bad += std::as_const(late_array)[static_cast<int>(i)] == 7.5 ? 0 : 1;
        }
        println("late reads wrong: {}", bad);
        std::fflush(stdout);
    }
};
static LateReader late_reader;

/// @brief The child of I.
static int run_late_read_child()
{
    const auto elements = 10 * static_cast<long>(late_array.chunk_size());
    late_array.resize(static_cast<int>(elements));
    for (long i = 0; i < elements; ++i)
    {
        late_array[static_cast<int>(i)] = 7.5;
    }
    late_array.compress();
    late_reader.elements = elements;
    return late_array.written_chunk_count() == 0 ? 0 : 1;
}

int run(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "--late-read")
    {
        Runtime::init(true);
        return run_late_read_child();
    }
    if (argc > 3 && std::string(argv[1]) == "--rounds")
    {
        Runtime::init(true);
        return run_rounds_child(shrink_array::arg_number<long>(argv[2], 16, "chunks"),
                                shrink_array::arg_number<long>(argv[3], 12, "rounds"));
    }

    Runtime::init(true);

    const long nch      = argc > 1 ? shrink_array::arg_number<long>(argv[1], 16, "chunks") : 16;
    const auto chunk_sz = static_cast<long>(Arr(0).chunk_size()); // empty: no chunk, so no registry reference

    println("=== second_value_reclaim_validation  chunks={}  chunk_size={}  threads={} ===", nch, chunk_sz,
            CHUNK_PMP_MAX_THREADS);
    {
        Arr arr(static_cast<int>(nch * chunk_sz));

        // A: rounds at new constants.
        println("A  rounds at new constants");
        const SecondValueStats before_a = Arr::second_value_stats();
        long                   freed_a  = 0;
        for (int r = 0; r < 4; ++r)
        {
            const double base = 1000. * (r + 1);
            fill(arr, nch, chunk_sz, base);
            const auto where = [r](const char* what) { return std::format("round {}: {}", r, what); };
            expect_eq(where("entries before the reclaim").c_str(), entries(), r == 0 ? nch : 2 * nch);
            const long freed = reclaim();
            freed_a += freed;
            expect_eq(where("freed").c_str(), freed, r == 0 ? 0 : nch);
            expect_eq(where("entries after").c_str(), entries(), nch);
            expect_eq(where("identifiers in use (stats)").c_str(), in_use(), entries());
            expect_le(where("identifiers handed out").c_str(), handed_out(), 2 * nch);
            expect_values(where("values").c_str(), arr, nch, chunk_sz, base, base);
        }
        const SecondValueStats after_a = Arr::second_value_stats();
        expect_eq("stats: reclaims counted", static_cast<long>(after_a.reclaims - before_a.reclaims), 4);
        expect_eq("stats: freed counted", static_cast<long>(after_a.freed - before_a.freed), freed_a);
        expect_eq("stats: none refused", static_cast<long>(after_a.refused() - before_a.refused()), 0);
        expect_eq("stats: free + in use = handed out", static_cast<long>(after_a.free + after_a.in_use()),
                  handed_out());

        // B: half the chunks rewritten.
        println("B  even chunks rewritten");
        fill(arr, nch, chunk_sz, 5000.);
        (void)reclaim();
        fill(arr, nch, chunk_sz, 6000., true);
        expect_eq("freed", reclaim(), (nch + 1) / 2);
        expect_eq("entries after", entries(), nch);
        expect_values("values", arr, nch, chunk_sz, 6000., 5000.);

        // C: a chunk materialised again keeps its second value.
        println("C  materialised chunk");
        fill(arr, nch, chunk_sz, 7000.);
        (void)reclaim();
#pragma omp parallel
        {
            begin_phase();
#pragma omp single
            arr[1] = 1.5; // chunk 0 holds a buffer again
        }
        end_phase();
        (void)reclaim();
        if (arr[1] != 1.5)
        {
            println("  {:<48} reads {:g}  <-- WRONG", "the changed element", static_cast<double>(arr[1]));
            ++fails;
        }
#pragma omp parallel
        {
            begin_phase();
#pragma omp single
            arr[1] = constant(7000., 0); // back to the chunk's constant: folds again
        }
        end_phase();
        (void)reclaim();
        expect_values("values", arr, nch, chunk_sz, 7000., 7000.);

        // D: a copy outlives the original.
        println("D  copy");
        fill(arr, nch, chunk_sz, 8000.);
        (void)reclaim();
        {
            Arr copy(arr);
            fill(arr, nch, chunk_sz, 9000.);
            expect_eq("freed (the copy still refers to them)", reclaim(), 0);
            expect_values("copy: values", copy, nch, chunk_sz, 8000., 8000.);
            expect_values("original: values", arr, nch, chunk_sz, 9000., 9000.);
        }
        expect_eq("freed (copy destroyed)", reclaim(), nch);
        expect_values("original after the copy: values", arr, nch, chunk_sz, 9000., 9000.);

        // E: refused inside a parallel region.
        if constexpr (build_config::use_openmp)
        {
            println("E  inside a parallel region");
            fill(arr, nch, chunk_sz, 10000.);
            const std::size_t refused_before = Arr::second_value_stats().refused_parallel;
            long              in_region      = -1;
            long              why            = -1; // the ReclaimRefusal, -1 for none
            int               team           = 0;
#pragma omp parallel
            {
#ifdef __NVCOMPILER // no `masked` in nvc++ 26.3: `master` is the same construct
    #pragma omp master
#else
    #pragma omp masked
#endif
                {
                    team             = CHUNK_PMP_NUM_THREADS;
                    const auto tried = Arr::try_reclaim_second_values();
                    in_region        = static_cast<long>(tried.value_or(0));
                    why              = tried ? -1 : static_cast<long>(tried.error());
                }
            }
            // A team of one is an inactive region: no other thread, the call
            // is a sequential point and runs.
            const bool active = team > 1;
            expect_eq(active ? "freed inside the (active) region" : "freed inside the (inactive) region", in_region,
                      active ? 0 : nch);
            expect_eq("try_reclaim_second_values: the refusal says why", why,
                      active ? static_cast<long>(ReclaimRefusal::parallel_region) : -1);
            // The refusal is counted: 0 freed, but not "nothing to free".
            expect_eq("stats: refused in a parallel region",
                      static_cast<long>(Arr::second_value_stats().refused_parallel - refused_before), active ? 1 : 0);
            expect_eq("freed after it", reclaim(), active ? nch : 0);
            expect_values("values", arr, nch, chunk_sz, 10000., 10000.);
        }

        // G: reclaim across a re-chunk (CHUNK_DYNAMIC). The re-chunk rebuilds
        // every chunk and its second-value slot at the new geometry; a reclaim
        // after it must keep what the new chunks hold and nothing else.
        if constexpr (build_config::chunk_dynamic)
        {
            println("G  re-chunk");
            const unsigned ambient = active_chunk_size();
            const long     s2      = 2 * chunk_sz;
            const long     nch2    = nch / 2; // the same elements, half as many chunks
            fill(arr, nch, chunk_sz, 11000.);
            (void)reclaim();
            arr.rechunk_to(static_cast<unsigned int>(s2));
            expect_eq("chunk size after rechunk_to(2S)", static_cast<long>(arr.chunk_size()), s2);
            // Each new chunk spans two old constants: materialised, so the
            // reclaim may free them all; the values must not change.
            (void)reclaim();
            expect_values("values after the re-chunk and a reclaim", arr, nch, chunk_sz, 11000., 11000.);
            expect_eq("identifiers in use = entries", in_use(), entries());
            // Constants at the new geometry: one per new chunk survives.
            fill(arr, nch2, s2, 12000.);
            (void)reclaim();
            expect_eq("entries after a refill at 2S and a reclaim", entries(), nch2);
            expect_eq("identifiers in use = entries", in_use(), entries());
            expect_values("values at 2S", arr, nch2, s2, 12000., 12000.);
            // Back to S, then constants again.
            arr.rechunk_to(static_cast<unsigned int>(chunk_sz));
            fill(arr, nch, chunk_sz, 13000.);
            (void)reclaim();
            expect_eq("entries back at S", entries(), nch);
            expect_values("values back at S", arr, nch, chunk_sz, 13000., 13000.);
            // A reclaim while a re-chunk rebuild runs is refused, and counted.
            const std::size_t refused_before = Arr::second_value_stats().refused_rechunk;
            g_in_rechunk_rebuild.store(true, std::memory_order_release);
            const long during = reclaim();
            const auto tried  = Arr::try_reclaim_second_values();
            g_in_rechunk_rebuild.store(false, std::memory_order_release);
            expect_eq("freed during a re-chunk rebuild", during, 0);
            expect_eq("try_reclaim_second_values during a re-chunk: the refusal says why",
                      tried ? -1L : static_cast<long>(tried.error()),
                      static_cast<long>(ReclaimRefusal::rechunk_in_progress));
            expect_eq("stats: refused during a re-chunk",
                      static_cast<long>(Arr::second_value_stats().refused_rechunk - refused_before), 2);
            set_active_chunk_size(ambient);
            set_thread_chunk_size(ambient);
        }
    }
    if constexpr (test_hooks::fail_alloc_compiled)
    {
        check_reclaim_out_of_memory(nch, chunk_sz);
    }
    expect_eq("all arrays destroyed: entries", entries(), 0);

    println("I  global array read during the static destruction");
    const ProcessResult late = run_self(argv[0], {"--late-read"});
    expect_eq("child: compressed, and ended with 0", late.ok() ? 0 : 1, 0);
    expect_eq("child: right values", late.output.contains("late reads wrong: 0\n") ? 0 : 1, 0);

    // F: under a lowered identifier limit, reclaiming rounds run to the end.
    check_rounds_under_limit(argv[0], nch);

    println("=== {} ===", fails ? "SECOND_VALUE_RECLAIM FAILED" : "SECOND_VALUE_RECLAIM OK");
    return fails ? 1 : 0;
}

} // namespace validation::second_value_reclaim_validation
