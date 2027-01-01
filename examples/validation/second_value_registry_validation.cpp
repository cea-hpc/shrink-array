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
 * @file second_value_registry_validation.cpp
 * @brief zero_any's second-value registry (GlobalVecHolder) is freed by the
 *        last array of EVERY generation, not only the first.
 *
 * @details The registry of a type is shared by every zero_any::Array<T> and
 *          counted: each array takes a reference, and the last one out frees
 *          the second-value arrays, the segments and the region's pages
 *          (clear_if_last), then reinstalls an empty segment without taking a
 *          reference: one taken there, with no array alive, would keep the count
 *          above 0, and no later generation would be freed before exit.
 *
 *          The scenarios, on zero_any::Array<double> but for E to I, each value
 *          written over whole chunks so that it compresses to a registered
 *          second value:
 *
 *            A  three generations one after the other, a different value
 *               each: while alive, 1 user and >= 1 entry; once destroyed,
 *               0 users and 0 entries -- every time;
 *            B  overlap: an outer array alive across an inner one's life.
 *               The inner one's teardown must free NOTHING (2 -> 1 user, the
 *               outer value still registered and still read back); the
 *               outer one's then frees everything;
 *            C  after all that, one more array: the reinstalled registry
 *               works (values compress, read back, and are freed again);
 *            D  under a lowered identifier limit (a child process), more
 *               distinct values than identifiers: the chunks past the limit
 *               stay materialised, the values right, the run goes on, and the
 *               library warns twice (when it happens, and at the registry's end);
 *            E  on zero_any::Array<std::complex<double>>, 200 constants that
 *               share their first 8 bytes (the real part): the index tells
 *               them apart (not degraded), and every value reads back. A hash
 *               of the first 8 bytes only would pile them on one probe sequence
 *               and degrade the index (lookups by a scan of the registry,
 *               reclaims refused);
 *            F  the same on an aggregate declared with CHUNK_VALUE_IDENTITY
 *               (two doubles, the first the same): hashed member by member;
 *            G  the same on long double, constants one epsilon apart: the same
 *               double, so a hash through double piles them up;
 *            H  the same on an aggregate of two integers that declares no
 *               identity: no padding, hashed byte by byte;
 *            I  equal aggregates whose padding differs hash alike (where the
 *               compiler has __builtin_clear_padding).
 *
 *          The phase brackets as mark_path_validation: begin/finalize where the
 *          program makes the phase calls, and without OpenMP a
 *          make_block_compression() after them.
 *
 *          Usage: second_value_registry_validation [chunks] (16 by default).
 *          Exit 0 when every check holds, 1 otherwise.
 */

#include <complex> // std::complex
#include <cstdint> // std::int64_t
#include <cstring> // std::memset
#include <format>  // std::format
#include <limits>  // std::numeric_limits
#include <string>  // std::string, std::to_string, std::getline
#include <vector>  // std::vector (copy_range source)

#include "chunk/internal/chunk_traits.h" // forward decls (zero_any::Chunk) + default IntType = int
#include "chunk/zero_any_array.h"        // zero_any::Array, zero_any::Chunk complete (its registry types)
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // chunk_config::use_zero_any, build_config::needs_explicit_phases
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS
#include "chunk/phases.h"                // finalize_parallel_phase
#include "chunk/internal/env_parse.h"    // arg_number (checked, not atoi)
#include "chunk/print.h"                 // shrink_array::println
#include "chunk/range_ops.h"             // fill_range, copy_range, fill_range_mt

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, begin_phase

/// Two members: constants that differ in the second only share their first 8 bytes.
struct WidePair
{
    double first;
    double second;
    bool   operator==(const WidePair&) const = default;
};
CHUNK_VALUE_IDENTITY(WidePair, first, second);

/// Two integers and no CHUNK_VALUE_IDENTITY: no padding, so its bytes are its value.
struct PlainPair
{
    std::int64_t first;
    std::int64_t second;
    bool         operator==(const PlainPair&) const = default;
};

/// Four bytes of padding after `first`, no CHUNK_VALUE_IDENTITY.
struct PaddedPair
{
    std::int32_t first;
    double       second;
    bool         operator==(const PaddedPair&) const = default;
};

namespace validation::second_value_registry_validation
{

using namespace shrink_array;

static_assert(chunk_config::use_zero_any,
              "second_value_registry_validation is zero_any's registry: link chunk_zero_any_<size>");

/// The step between long doubles at 1: where the type is wider than double, lost in a double.
constexpr long double ld_epsilon = std::numeric_limits<long double>::epsilon();

using Arr      = zero_any::Array<double>;
using Registry = zero_any::Chunk<double>::Holder::VecHolder;

template <typename A = Arr>
static void end_phase()
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    validation::pass_of_aggressive_mode();
    // Without OpenMP: what is still queued, folded in every mode (finalize_parallel_phase()
    // compresses nothing under CHUNK_AGGRESSIVE_COMPRESSION).
    if constexpr (!build_config::use_openmp)
    {
        A::make_block_compression();
    }
}

/// @brief Write @p value everywhere in @p arr (whole chunks: it compresses to a
///        second value), then the between-region pass.
static void fill(Arr& arr, long count, double value)
{
    const auto ni = static_cast<int>(count);
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < ni; ++i)
        {
            arr[i] = value;
        }
    }
    end_phase();
}

/// @brief Elements of @p arr that do not read @p value back.
static long mismatches(const Arr& arr, long count, double value)
{
    long bad = 0;
    for (long i = 0; i < count; ++i)
    {
        bad += (arr[static_cast<int>(i)] != value) ? 1 : 0;
    }
    return bad;
}

static int fails = 0;

/// @brief Check the registry's users and entries at a quiescent point.
///        @p min_entries: at least that many; -1 for exactly 0.
static void expect(std::string_view where, int users, long min_entries)
{
    const int  nusers  = Registry::users();
    const auto entries = static_cast<long>(Registry::count_entries());
    const bool ok_u    = (nusers == users);
    const bool ok_e    = (min_entries < 0) ? (entries == 0) : (entries >= min_entries);
    println("  {:<44} users {} (expect {})  entries {} (expect {}{}){}", where, nusers, users, entries,
            min_entries < 0 ? "" : ">= ", min_entries < 0 ? 0L : min_entries, (ok_u && ok_e) ? "" : "  <-- WRONG");
    if (!ok_u || !ok_e)
    {
        ++fails;
    }
}

static void expect_values(std::string_view where, const Arr& arr, long count, double value)
{
    const long bad = mismatches(arr, count, value);
    if (bad)
    {
        println("  {:<44} {} element(s) do not read {:g} back  <-- WRONG", where, bad, value);
        ++fails;
    }
}

/// @brief --id-limit (child, run under CHUNK_SECOND_VALUE_ID_LIMIT=16): 40 chunks,
///        each at its own constant -- 40 distinct second values. The first 16
///        registered compress; the other 24 find no identifier and stay
///        materialised. It must run to the end with every value right.
static int run_id_limit_child()
{
    const auto chunk_sz = static_cast<long>(Arr(0).chunk_size());
    const auto ni       = static_cast<int>(40 * chunk_sz);
    Arr        arr(ni);
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < ni; ++i)
        {
            arr[i] = 100. + static_cast<double>(i / chunk_sz);
        }
    }
    end_phase();
    long bad = 0;
    for (int i = 0; i < ni; ++i)
    {
        bad += arr[i] != 100. + static_cast<double>(i / chunk_sz) ? 1 : 0;
    }
    const SecondValueStats st      = Arr::second_value_stats();
    const int              written = arr.written_chunk_count();
    // The refusals are counted per attempt: at least one per chunk left materialised.
    const bool ok = bad == 0 && st.handed_out == 16 && written == 24 && st.exhausted >= 24;
    println("[id-limit] 40 distinct values, limit 16: {} wrong, {} identifiers handed out, {} chunks "
            "materialised, {} refusals{}",
            bad, st.handed_out, written, st.exhausted, ok ? "" : "  <-- WRONG");

    // Whole-chunk range operations with the identifiers exhausted: a new value has no constant
    // to switch to (zero_any::Chunk::fill_constant_st returns false), so the chunk is stored
    // through a buffer and stays materialised -- it must not take a null values pointer.
    Arr                       ranges(static_cast<int>(6 * chunk_sz));
    const auto                at = [chunk_sz](long k) { return static_cast<std::size_t>(k * chunk_sz); };
    const std::vector<double> uniform(static_cast<std::size_t>(chunk_sz), 502.);
    fill_range(ranges, at(0), at(1), 500.); // a compressed chunk, a new value
    ranges[static_cast<int>(at(1)) + 1] = 1.;
    fill_range(ranges, at(1), at(2), 501.);            // a materialised chunk, a new value
    copy_range(ranges, at(2), at(3), uniform.begin()); // a uniform source span, a new value
#pragma omp parallel
    {
        begin_phase();
#pragma omp single
        fill_range_mt(ranges, at(3), at(4), 503.); // in a phase
    }
    end_phase();
    // A value that has its identifier (that of a chunk of arr the pass compressed): a constant.
    long held = 0;
    while (held < 39 && arr.chunk_list_[held].written())
    {
        ++held;
    }
    const double registered = 100. + static_cast<double>(held);
    fill_range(ranges, at(4), at(5), registered);
    long       range_bad  = 0;
    const auto range_size = static_cast<int>(6 * chunk_sz);
    for (int i = 0; i < range_size; ++i)
    {
        const long   k        = i / chunk_sz;
        const double expected = k < 4 ? 500. + static_cast<double>(k) : (k == 4 ? registered : 0.);
        range_bad += ranges[i] != expected ? 1 : 0;
    }
    const int  range_written = ranges.written_chunk_count();
    const bool range_ok      = range_bad == 0 && range_written == 4;
    println("[id-limit] range operations past the limit: {} wrong, {} chunks materialised (4 expected){}", range_bad,
            range_written, range_ok ? "" : "  <-- WRONG");
    println("[id-limit] RAN TO THE END");
    return ok && range_ok ? 0 : 1;
}

/// @brief Re-run this executable with --id-limit under a lowered identifier
///        limit: it must run on, the chunks past the limit materialised, and
///        say so when it happens and at the registry's end -- alloc_chunk()
///        must not write value_by_id[] out of bounds, nor stop the run.
static void check_id_limit(const char* self)
{
    // The child: this harness again, no shell (validation_process.h).
    validation::ProcessOptions opt;
    opt.env                               = {"CHUNK_SECOND_VALUE_ID_LIMIT=16"};
    const validation::ProcessResult child = validation::run_self(self, {"--id-limit"}, opt);
    const bool                      ok    = child.ok() && child.output.contains("RAN TO THE END");
    // Said twice: when it first happens, and the count when the registry goes (clear_if_last()).
    const bool said = child.output.contains("identifiers exhausted") && child.output.contains("identifiers ran out");
    println("D  identifier limit (16, 40 distinct values)       {}, {}{}", ok ? "ran on" : "FAILED",
            said ? "with both warnings" : "a warning missing", (ok && said) ? "" : "  <-- WRONG");
    if (!ok || !said)
    {
        println("{}", child.output);
        ++fails;
    }
}

/// @brief E to H: 200 constants make(1), make(2), ... that a hash of part of the value
///        piles on one probe sequence must not degrade the index, and read back.
template <typename T, typename Make>
static void check_distinct(const char* phase, const char* what, Make make)
{
    using VArr = zero_any::Array<T>;

    constexpr int distinct = 200; // well past the probe budget (64)
    const auto    chunk_sz = static_cast<int>(VArr(0).chunk_size());
    const int     count    = distinct * chunk_sz;
    VArr          arr(count);
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < count; ++i)
        {
            arr[i] = make(i / chunk_sz + 1);
        }
    }
    end_phase<VArr>();

    long bad = 0;
    for (int i = 0; i < count; ++i)
    {
        const T got = arr[i];
        bad += (got == make(i / chunk_sz + 1)) ? 0 : 1;
    }
    const SecondValueStats stats = arr.second_value_stats();
    const bool             ok    = !stats.degraded && bad == 0;
    println("{}  {} {:<43} {}, {} element(s) wrong{}", phase, distinct, what,
            stats.degraded ? "index DEGRADED" : "index not degraded", bad, ok ? "" : "  <-- WRONG");
    if (!ok)
    {
        ++fails;
    }
}

/// @brief I: one value whose padding holds @p fill.
static PaddedPair padded_with(int fill)
{
    PaddedPair p;
    std::memset(static_cast<void*>(&p), fill, sizeof(p));
    p.first  = 7;
    p.second = 2.5;
    return p;
}

/// @brief I: equal values hash alike whatever their padding, else each takes an identifier.
static void check_padding()
{
    const PaddedPair a  = padded_with(0x00);
    const PaddedPair b  = padded_with(0xff);
    const bool       ok = !shrink_array::internal::hash_clears_padding ||
                          shrink_array::internal::value_hash_bits(a) == shrink_array::internal::value_hash_bits(b);
    println("I  equal aggregates, different padding             {}{}",
            shrink_array::internal::hash_clears_padding ? (ok ? "same hash" : "hashes DIFFER")
                                                        : "not checked (no __builtin_clear_padding)",
            ok ? "" : "  <-- WRONG");
    if (!ok)
    {
        ++fails;
    }
}

int run(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "--id-limit")
    {
        Runtime::init(true);
        return run_id_limit_child();
    }

    Runtime::init(true);

    const long nchunks  = argc > 1 ? shrink_array::arg_number<long>(argv[1], 16, "chunks") : 16;
    const auto chunk_sz = static_cast<long>(Arr(0).chunk_size()); // empty: no chunk, so no registry reference
    const long count    = nchunks * chunk_sz;

    println("=== second_value_registry_validation  chunks={}  chunk_size={}  threads={} ===", nchunks, chunk_sz,
            CHUNK_PMP_MAX_THREADS);
    expect("start", 0, -1);

    // A: three generations, one after the other.
    println("A  successive generations");
    for (int g = 0; g < 3; ++g)
    {
        const double value = 7. + g;
        {
            Arr arr(static_cast<int>(count));
            fill(arr, count, value);
            expect_values("gen alive: values", arr, count, value);
            expect(std::format("gen {} alive (value {:g})", g + 1, value), 1, 1);
        }
        expect(std::format("gen {} destroyed", g + 1), 0, -1);
    }

    // B: an outer array alive across an inner one's life.
    println("B  overlapping lifetimes");
    {
        Arr outer(static_cast<int>(count));
        fill(outer, count, 21.);
        expect("outer alive", 1, 1);
        {
            Arr inner(static_cast<int>(count));
            fill(inner, count, 22.);
            expect("outer + inner alive", 2, 2);
            expect_values("inner: values", inner, count, 22.);
        }
        expect("inner destroyed (outer alive)", 1, 1);
        expect_values("outer after inner's teardown: values", outer, count, 21.);
        fill(outer, count, 23.); // the registry is still usable
        expect_values("outer rewritten: values", outer, count, 23.);
    }
    expect("outer destroyed", 0, -1);

    // C: the reinstalled registry works.
    println("C  after the extinctions");
    {
        Arr arr(static_cast<int>(count));
        fill(arr, count, 31.);
        expect_values("fresh array: values", arr, count, 31.);
        expect("fresh array alive", 1, 1);
    }
    expect("fresh array destroyed", 0, -1);

    // D: past the identifier limit, chunks stay materialised and the run goes on (a child process).
    check_id_limit(argv[0]);

    // E to H: constants that only a hash of the whole value tells apart.
    check_distinct<std::complex<double>>("E", "complex constants, same real part",
                                         [](int k) { return std::complex<double>(1.0, k); });
    check_distinct<WidePair>("F", "aggregates, same first member",
                             [](int k) { return WidePair{1.0, static_cast<double>(k)}; });
    check_distinct<long double>("G", "long doubles, the same once a double",
                                [](int k) { return 1.0L + static_cast<long double>(k) * ld_epsilon; });
    check_distinct<PlainPair>("H", "aggregates without a declared identity", [](int k) { return PlainPair{1, k}; });
    check_padding();

    println("=== {} ===", fails ? "SECOND_VALUE_REGISTRY FAILED" : "SECOND_VALUE_REGISTRY OK");
    return fails ? 1 : 0;
}

} // namespace validation::second_value_registry_validation
