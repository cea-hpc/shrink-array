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

// ============================================================================
// BitArray (bools packed 8 per byte) against std::vector<bool>.
// ============================================================================
//
//   1. round trip: materialise, write runs of all-false / all-true / mixed
//      chunks, compress, rewrite a quarter, compare every element with a
//      std::vector<bool> that received the same writes;
//   2. the pass compresses: after it, only the mixed runs are still
//      materialised (a third of the chunks);
//   3. neighbouring elements written by different threads (schedule(static,1):
//      element i by thread i % nthr, so every word is written by all of them
//      at once) -- none lost. OpenMP builds; serial builds run it on one
//      thread;
//   4. the element surface: `bool b = a[i]`, `a[i] = !b`, `a[i] == b`;
//   5. |= &= ^= with a bool operand, element-wise against std::vector<bool>,
//      in parallel over neighbouring elements (schedule(static,1));
//   6. the chunk-size advisor: the exact row (materialised count, memory at
//      S/8 bytes per materialised chunk) and the finer row S/2, whose
//      sub-blocks it classifies word by word -- chunks half all-true, half
//      mixed must read as one compressible half each. Also an
//      zero_or_value::Array<bool> (it did not compile: no second-value index for bool);
//   7. re-chunk (dyn builds): down and up, contents against the reference;
//   8. fill_range / copy_range (bits stored 64 per word): random spans --
//      whole chunks, partial edges, across chunk boundaries -- over constant
//      and mixed chunks, against std::vector<bool>; then a pass compresses
//      the chunks a fill left constant;
//   9. fill_range_mt from every thread of a region, on spans of 1..97
//      elements handed out round-robin (neighbouring spans of one word belong
//      to different threads), twice over, against std::vector<bool>; then
//      copy_range_mt and transform_range_mt the same way, from a byte source
//      (they keep the span's values in a per-thread buffer: it did not
//      compile for bits, std::vector<bool> having no data());
//  10. birth size (dyn builds): born at packed_bit_birth_factor times the
//      active size (capped at const_buffer_size), which it leaves unchanged --
//      an array of another type created next is born at it;
//  11. birth in a region (dyn builds): while one thread builds arrays of bits, the
//      arrays the others build are born at the active size; and a birth size no
//      array has used yet is not registered from inside a region -- the array of
//      bits is born at the active size there, at the larger one from then on.
//
// zero_or_value builds only (BitArray is zero_or_value::Array<Bit>). Exit 0 = pass.

#include <algorithm> // std::min
#include <atomic>    // std::atomic (birth_in_region)
#include <cstdint>   // std::uint64_t, std::uint32_t, std::uint8_t (the copy source)
#include <format>    // std::format
#include <random>    // std::mt19937_64
#include <utility>   // std::pair
#include <vector>    // std::vector

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int (zero_or_value::Array<bool>)
#include "chunk/bit_array.h"             // BitArray, Bit (and zero_or_value::Array with them)
#include "chunk/chunk_size_advisor.h"    // ChunkSizeAdvisor
#include "chunk/range_ops.h"             // fill_range, copy_range, and their _mt forms
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/internal/zero_chunk.h"   // release_chunk_pools, Runtime::shutdown
#include "chunk/config.h"                // build_config::chunk_dynamic
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS
#include "chunk/internal/env_parse.h"    // arg_number (checked, not atoi)
#include "chunk/print.h"                 // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, begin_phase / end_phase, run_empty_phase

namespace validation::bits_container_validation
{

using namespace shrink_array;

namespace
{

// A multiple of every chunk size the harness is built at: a run is whole chunks
// (4096 * 3: every power of two up to 4096, and 192, 384, 768...).
constexpr long run_len = 12288;

bool varied(long index)
{
    return (index % 3) == 0 || (index % 7) == 2;
}

long compare(const BitArray<>& arr, const std::vector<bool>& ref, const char* step)
{
    long bad   = 0;
    long first = -1;
    for (long i = 0; i < static_cast<long>(ref.size()); ++i)
    {
        const bool got = arr[i];
        if (got != ref[static_cast<std::size_t>(i)])
        {
            if (first < 0)
            {
                first = i;
            }
            ++bad;
        }
    }
    if (bad)
    {
        println("[bits] FAIL {}: {} mismatches, first at {} (chunk {})", step, bad, first,
                first / static_cast<long>(arr.chunk_size()));
    }
    return bad;
}

int round_trip(long count)
{
    BitArray<>        arr(count);
    std::vector<bool> ref(static_cast<std::size_t>(count), false);
    int               fails = 0;

#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            arr[i] = varied(i);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        ref[static_cast<std::size_t>(i)] = varied(i);
    }
    fails += compare(arr, ref, "materialise") != 0;

    // Runs: 0 -> all false, 1 -> all true, 2 -> left mixed.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            const long run = (i / run_len) % 3;
            if (run == 0)
            {
                arr[i] = false;
            }
            else if (run == 1)
            {
                arr[i] = true;
            }
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        if (const long run = (i / run_len) % 3; run != 2)
        {
            ref[static_cast<std::size_t>(i)] = (run == 1);
        }
    }
    fails += compare(arr, ref, "constant runs") != 0;

#pragma omp parallel
    {
        begin_phase();
#pragma omp single
        arr.compress();
    }
    end_phase();
    fails += compare(arr, ref, "after compress") != 0;

    // Only the mixed runs (run % 3 == 2) stay materialised; runs are whole
    // chunks, so the share of written chunks is that of the mixed runs.
    const double written = arr.stats_seq();
    const long   n_runs  = count / run_len;
    if (const double expect = 100.0 * static_cast<double>(n_runs / 3) / static_cast<double>(n_runs);
        written > expect + 1.0 || written < expect - 1.0)
    {
        println("[bits] FAIL compression: {:.1f}% of the chunks written, expected ~{:.1f}%", written, expect);
        ++fails;
    }

    // Rewrite the first quarter (re-materialises constant chunks).
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count / 4; ++i)
        {
            arr[i] = (i % 5) == 1;
        }
    }
    end_phase();
    for (long i = 0; i < count / 4; ++i)
    {
        ref[static_cast<std::size_t>(i)] = (i % 5) == 1;
    }
    fails += compare(arr, ref, "after refill") != 0;

    if (fails == 0)
    {
        println("[bits] OK round trip: {} elements, chunk_size={}, {:.1f}% of chunks written after the pass", count,
                arr.chunk_size(), written);
    }
    arr.clear();
    return fails;
}

int neighbours(long count)
{
    BitArray<> arr(count);
    int        fails = 0;
    // Two passes, set then clear half: each word written by every thread in both.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static, 1)
        for (long i = 0; i < count; ++i)
        {
            arr[i] = true;
        }
    }
    end_phase();
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static, 1)
        for (long i = 0; i < count; ++i)
        {
            if ((i / 2) % 2 == 1)
            {
                arr[i] = false;
            }
        }
    }
    end_phase();

    std::vector<bool> ref(static_cast<std::size_t>(count));
    for (long i = 0; i < count; ++i)
    {
        ref[static_cast<std::size_t>(i)] = (i / 2) % 2 == 0;
    }
    fails += compare(arr, ref, "neighbouring writes") != 0;
    if (fails == 0)
    {
        println("[bits] OK neighbouring elements written by {} threads: none lost", CHUNK_PMP_MAX_THREADS);
    }
    arr.clear();
    return fails;
}

int birth_size()
{
    if constexpr (!build_config::chunk_dynamic)
    {
        return 0;
    }
    const unsigned int         active = active_chunk_size();
    const unsigned int         expect = std::min(active * packed_bit_birth_factor, const_buffer_size);
    BitArray<>                 arr(1L << 16);
    zero_or_value::Array<bool> bools(1L << 16);
    int                        fails = 0;
    if (arr.chunk_size() != expect || active_chunk_size() != active || bools.chunk_size() != active)
    {
        println("[bits] FAIL birth size: bits {} (expected {}), then active {} and bool {} (expected {})",
                arr.chunk_size(), expect, active_chunk_size(), bools.chunk_size(), active);
        ++fails;
    }
    else
    {
        println("[bits] OK birth size: bits at {}, the active size stays {}", arr.chunk_size(), active);
    }
    arr.clear();
    bools.clear();
    return fails;
}

int birth_in_region()
{
    if constexpr (!build_config::chunk_dynamic)
    {
        return 0;
    }
    const unsigned int active = active_chunk_size();
    const unsigned int expect = std::min(active * packed_bit_birth_factor, const_buffer_size);
    int                fails  = 0;

    // One builder of bits against the others' arrays of bool.
    std::atomic<bool> done{false};
    std::atomic<long> wrong_bool{0};
    std::atomic<long> wrong_bits{0};
#pragma omp parallel
    {
        if (CHUNK_PMP_THREAD_RANK == 0)
        {
            for (int k = 0; k < 20000; ++k)
            {
                const BitArray<> bits(1000);
                wrong_bits += bits.chunk_size() != expect;
            }
            done = true;
        }
        else
        {
            while (!done)
            {
                const zero_or_value::Array<bool> bools(1000);
                wrong_bool += bools.chunk_size() != active;
            }
        }
    }
    if (wrong_bool != 0 || wrong_bits != 0 || active_chunk_size() != active)
    {
        println("[bits] FAIL birth in a region: {} array(s) of bool not at {}, {} of bits not at {}, active {}",
                wrong_bool.load(), active, wrong_bits.load(), expect, active_chunk_size());
        ++fails;
    }

    // A size whose birth size no array has used: 192 gives 1536.
    const unsigned int fresh       = 192;
    const unsigned int fresh_birth = std::min(fresh * packed_bit_birth_factor, const_buffer_size / fresh * fresh);
    set_active_chunk_size(fresh);
    unsigned int inside        = 0;
    unsigned int inside_expect = 0;
#pragma omp parallel
    {
#pragma omp single
        {
            const BitArray<> bits(1000);
            inside        = bits.chunk_size();
            inside_expect = CHUNK_PMP_IN_PARALLEL_REGION ? fresh : fresh_birth;
        }
    }
    unsigned int outside = 0;
    {
        const BitArray<> bits(1000);
        outside = bits.chunk_size();
    }
    unsigned int inside_after = 0;
#pragma omp parallel
    {
#pragma omp single
        {
            const BitArray<> bits(1000);
            inside_after = bits.chunk_size();
        }
    }
    const unsigned int active_after = active_chunk_size();
    set_active_chunk_size(active);
    if (inside != inside_expect || outside != fresh_birth || inside_after != fresh_birth || active_after != fresh)
    {
        println("[bits] FAIL unregistered birth size: {} in a region (expected {}), {} outside and {} in the next "
                "region (expected {}), active {} (expected {})",
                inside, inside_expect, outside, inside_after, fresh_birth, active_after, fresh);
        ++fails;
    }
    if (fails == 0)
    {
        println("[bits] OK birth in a region: the other threads' arrays stay at {}; a new birth size waits for a "
                "sequential point",
                active);
    }
    return fails;
}

int surface()
{
    BitArray<> arr(1000);
    int        fails = 0;
    arr[3]           = true;
    const bool b3    = arr[3];
    const bool b4    = arr[4];
    arr[4]           = !b4;
    fails += !(b3 && !b4 && arr[4] == true && arr[3] == b3 && arr[5] == false);
    if (fails)
    {
        println("[bits] FAIL element surface");
    }
    arr.clear();
    return fails;
}

int logical_ops(long count)
{
    BitArray<>        arr(count);
    std::vector<bool> ref(static_cast<std::size_t>(count), false);
    const auto        opnd  = [](long i, int k) { return (((i * 7) + (k * 3)) % 5) < 2; };
    int               fails = 0;

    // Start from a pattern with constant runs, so |= / &= also meet compressed chunks.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            arr[i] = ((i / run_len) % 3 == 1) || ((i / run_len) % 3 == 2 && i % 2 == 0);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        ref[static_cast<std::size_t>(i)] = ((i / run_len) % 3 == 1) || ((i / run_len) % 3 == 2 && i % 2 == 0);
    }

    for (int k = 0; k < 3; ++k)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1)
            for (long i = 0; i < count; ++i)
            {
                const bool expect = opnd(i, k);
                if (k == 0)
                {
                    arr[i] |= expect;
                }
                else if (k == 1)
                {
                    arr[i] &= expect;
                }
                else
                {
                    arr[i] ^= expect;
                }
            }
        }
        end_phase();
        for (long i = 0; i < count; ++i)
        {
            const auto pos    = static_cast<std::size_t>(i);
            const bool expect = opnd(i, k);
            ref[pos]          = k == 0 ? (ref[pos] || expect) : k == 1 ? (ref[pos] && expect) : (ref[pos] != expect);
        }
        static const char* const names[] = {"|=", "&=", "^="};
        fails += compare(arr, ref, names[k]) != 0;
    }

    // A proxy of the same container as the operand.
    BitArray<> small(8);
    small[0] = true;
    arr[0]   = false;
    arr[0] |= small[0];
    arr[1] = true;
    arr[1] &= small[1];
    fails += !(arr[0] == true && arr[1] == false);

    if (fails == 0)
    {
        println("[bits] OK |= &= ^= against std::vector<bool>, neighbouring elements in parallel");
    }
    small.clear();
    arr.clear();
    return fails;
}

int advisor_and_rechunk(long count)
{
    BitArray<> arr(count);
    int        fails = 0;
    if constexpr (build_config::chunk_dynamic)
    {
        arr.rechunk_to(256); // room for a finer row (the advisor stops at 64)
    }
    const auto chunk_sz = static_cast<long>(arr.chunk_size());

    // Runs of whole chunks: all false, all true, and chunks whose first half
    // is all true and second half mixed.
    const auto pattern = [chunk_sz](long i)
    {
        if (const long run = (i / run_len) % 3; run != 2)
        {
            return run == 1;
        }
        return (i % chunk_sz) < chunk_sz / 2 ? true : varied(i);
    };
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            arr[i] = pattern(i);
        }
    }
    end_phase();
#pragma omp parallel
    {
        begin_phase();
#pragma omp single
        arr.compress();
    }
    end_phase();
    std::vector<bool> ref(static_cast<std::size_t>(count));
    for (long i = 0; i < count; ++i)
    {
        ref[static_cast<std::size_t>(i)] = pattern(i);
    }
    fails += compare(arr, ref, "advisor setup") != 0;

    const long mat_expected = (count / run_len) / 3 * (run_len / chunk_sz);
    // The advisor does not evaluate below Options::min_size (64): at S=64 the
    // S/2 row exists only if asked for, so ask -- the finer path is what this
    // check is about. No change for S >= 128.
    ChunkSizeAdvisor<Bit>::Options opt;
    if (static_cast<long>(opt.min_size) > chunk_sz / 2)
    {
        opt.min_size = static_cast<std::uint32_t>(chunk_sz / 2);
    }
    const auto rep = ChunkSizeAdvisor<Bit>::analyze(arr, opt);
    if (rep.cur < 0)
    {
        println("[bits] FAIL advisor: no row for the current size {}", chunk_sz);
        return fails + 1;
    }
    const auto& cur = rep.table[static_cast<std::size_t>(rep.cur)];
    if (const double data_bytes = cur.mem_bytes - (static_cast<double>(cur.n_chunks) * rep.meta_bytes);
        cur.mat != mat_expected || data_bytes != static_cast<double>(mat_expected) * static_cast<double>(chunk_sz) / 8.)
    {
        println("[bits] FAIL advisor exact row: mat {} (expected {}), data {:.0f} B (expected {:.0f})",
                static_cast<long long>(cur.mat), mat_expected, data_bytes,
                static_cast<double>(mat_expected) * static_cast<double>(chunk_sz) / 8.);
        ++fails;
    }
    // At S/2 each such chunk is one compressible half (all true) and one mixed.
    bool seen_half = false;
    for (const auto& row : rep.table)
    {
        if (static_cast<long>(row.size) == chunk_sz / 2)
        {
            seen_half          = true;
            const double ratio = static_cast<double>(row.mat) / static_cast<double>(mat_expected);
            if (ratio < 0.98 || ratio > 1.02)
            {
                println("[bits] FAIL advisor finer row S={}: mat {}, expected ~{}", chunk_sz / 2,
                        static_cast<long long>(row.mat), mat_expected);
                ++fails;
            }
        }
    }
    // S / 2 is a candidate only when it is a chunk size (192 / 2 = 96 is not).
    if (!seen_half && is_valid_chunk_size(static_cast<unsigned int>(chunk_sz / 2)))
    {
        println("[bits] FAIL advisor: no finer row at S={}", chunk_sz / 2);
        ++fails;
    }

    // bool (one byte per element): the advisor analyses it too.
    {
        zero_or_value::Array<bool> bools(count);
        for (long i = 0; i < count; ++i)
        {
            bools[i] = pattern(i);
        }
        const auto rb = ChunkSizeAdvisor<bool>::analyze(bools);
        fails += rb.cur < 0;
        bools.clear();
    }

    if constexpr (build_config::chunk_dynamic)
    {
        for (const unsigned to : {static_cast<unsigned>(chunk_sz / 2), static_cast<unsigned>(chunk_sz * 2),
                                  static_cast<unsigned>(chunk_sz)})
        {
            arr.rechunk_to(to);
            if (arr.chunk_size() != to)
            {
                println("[bits] FAIL rechunk: geometry {}, expected {}", arr.chunk_size(), to);
                ++fails;
            }
            fails += compare(arr, ref, std::format("after rechunk_to({})", to).c_str()) != 0;
        }
    }

    if (fails == 0)
    {
        println("[bits] OK advisor (exact row, S/8 bytes, finer row by word){}",
                build_config::chunk_dynamic ? ", rechunk down and up" : "");
    }
    arr.clear();
    return fails;
}

int bulk_ranges(long count)
{
    BitArray<>        arr(count);
    std::vector<bool> ref(static_cast<std::size_t>(count), false);
    const auto        chunk_sz = static_cast<long>(arr.chunk_size());
    int               fails    = 0;

    // A start with constant and mixed chunks.
    for (long i = 0; i < count; ++i)
    {
        const bool value                 = ((i / run_len) % 3 == 1) || ((i / run_len) % 3 == 2 && varied(i));
        arr[i]                           = value;
        ref[static_cast<std::size_t>(i)] = value;
    }

    std::mt19937_64   rng(4242);
    std::vector<bool> src(static_cast<std::size_t>(count));
    for (long i = 0; i < count; ++i)
    {
        src[static_cast<std::size_t>(i)] = ((i * 2654435761L) >> 7) % 3 == 0;
    }

    for (int round = 0; round < 400; ++round)
    {
        auto first = static_cast<long>(rng() % static_cast<std::uint64_t>(count));
        long len   = static_cast<long>(rng() % static_cast<std::uint64_t>(4 * chunk_sz)) + 1;
        if (round % 5 == 0) // whole chunks
        {
            first = first / chunk_sz * chunk_sz;
            len   = chunk_sz * (1 + static_cast<long>(rng() % 3));
        }
        const long last = std::min(count, first + len);
        if (round % 2 == 0)
        {
            const bool value = (rng() & 1) != 0;
            fill_range(arr, static_cast<std::size_t>(first), static_cast<std::size_t>(last), value);
            for (long i = first; i < last; ++i)
            {
                ref[static_cast<std::size_t>(i)] = value;
            }
        }
        else
        {
            copy_range(arr, static_cast<std::size_t>(first), static_cast<std::size_t>(last), src.begin() + first);
            for (long i = first; i < last; ++i)
            {
                ref[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)];
            }
        }
    }
    fails += compare(arr, ref, "fill_range / copy_range") != 0;

    // Whole chunks filled with each constant must compress in the next pass.
    const long c0 = (count / chunk_sz) / 4;
    const long c1 = (count / chunk_sz) / 2;
    fill_range(arr, static_cast<std::size_t>(c0 * chunk_sz), static_cast<std::size_t>((c0 + 3) * chunk_sz), false);
    fill_range(arr, static_cast<std::size_t>(c1 * chunk_sz), static_cast<std::size_t>((c1 + 3) * chunk_sz), true);
    for (long i = c0 * chunk_sz; i < (c0 + 3) * chunk_sz; ++i)
    {
        ref[static_cast<std::size_t>(i)] = false;
    }
    for (long i = c1 * chunk_sz; i < (c1 + 3) * chunk_sz; ++i)
    {
        ref[static_cast<std::size_t>(i)] = true;
    }
#pragma omp parallel
    {
        begin_phase();
#pragma omp single
        arr.compress();
    }
    end_phase();
    fails += compare(arr, ref, "after the pass") != 0;
    for (long c = 0; c < 3; ++c)
    {
        if (arr.get_chunk_list()[static_cast<std::size_t>(c0 + c)].written() ||
            arr.get_chunk_list()[static_cast<std::size_t>(c1 + c)].written())
        {
            println("[bits] FAIL fill_range: whole chunk {} / {} filled with a constant still materialised", c0 + c,
                    c1 + c);
            ++fails;
            break;
        }
    }

    if (fails == 0)
    {
        println("[bits] OK fill_range / copy_range (64 per word), constant chunks compressed after the pass");
    }
    arr.clear();
    return fails;
}

/// A partial last chunk set all-true by fill_range / copy_range (audit B4): the word scan and,
/// in serial builds, the counter fold covered the whole buffer, whose tail past size() keeps the
/// old constant -- the chunk stayed materialised, where the element loop folds it. Phase end
/// only, no compress(): compress() would fold the miss itself.
int partial_tail()
{
    int fails = 0;
    for (const bool by_copy : {false, true})
    {
        BitArray<> arr(1);
        const auto chunk_sz = static_cast<std::size_t>(arr.chunk_size());
        const auto count    = chunk_sz + (chunk_sz / 2) + 1;
        arr.resize(static_cast<long>(count));
        for (std::size_t i = 0; i < count; ++i)
        {
            arr[static_cast<long>(i)] = (i % 2) == 0; // both chunks materialised
        }
        if (by_copy)
        {
            const std::vector<bool> src(count, true);
            copy_range(arr, 0, count, src.begin());
        }
        else
        {
            fill_range(arr, 0, count, true);
        }
        run_empty_phase();
        long wrong = 0;
        for (std::size_t i = 0; i < count; ++i)
        {
            wrong += arr[static_cast<long>(i)] != true ? 1 : 0;
        }
        const int left = arr.written_chunk_count();
        if (wrong != 0 || left != 0)
        {
            println("[bits] FAIL partial tail {}: {} elements, {} wrong, {} chunk(s) left materialised",
                    by_copy ? "copy_range" : "fill_range", count, wrong, left);
            ++fails;
        }
        arr.clear();
    }
    if (fails == 0)
    {
        println("[bits] OK partial last chunk set all-true by fill_range / copy_range: folded at the phase end");
    }
    return fails;
}

int parallel_fill(long count)
{
    BitArray<>        arr(count);
    std::vector<bool> ref(static_cast<std::size_t>(count), false);
    int               fails = 0;

    std::vector<std::pair<long, long>> spans;
    for (long lo = 0, len = 1; lo < count; lo += len, len = (len % 97) + 1)
    {
        spans.emplace_back(lo, std::min(count, lo + len));
    }
    const auto nspans = static_cast<long>(spans.size());

    for (int pass = 0; pass < 2; ++pass)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1)
            for (long s = 0; s < nspans; ++s)
            {
                const bool value = pass == 0 ? (s % 3 != 0) : (s % 2 == 0);
                fill_range_mt(arr, static_cast<std::size_t>(spans[static_cast<std::size_t>(s)].first),
                              static_cast<std::size_t>(spans[static_cast<std::size_t>(s)].second), value);
            }
        }
        end_phase();
        for (long s = 0; s < nspans; ++s)
        {
            const bool value = pass == 0 ? (s % 3 != 0) : (s % 2 == 0);
            for (long i = spans[static_cast<std::size_t>(s)].first; i < spans[static_cast<std::size_t>(s)].second; ++i)
            {
                ref[static_cast<std::size_t>(i)] = value;
            }
        }
        fails += compare(arr, ref, pass == 0 ? "fill_range_mt pass 1" : "fill_range_mt pass 2") != 0;
    }
    if (fails == 0)
    {
        println("[bits] OK fill_range_mt from {} threads, neighbouring spans in one word", CHUNK_PMP_MAX_THREADS);
    }
    arr.clear();
    return fails;
}

int parallel_copy_transform(long count)
{
    BitArray<>        arr(count);
    std::vector<bool> ref(static_cast<std::size_t>(count), false);
    int               fails = 0;

    // Runs of ones and zeros, and a mixed stretch: spans copied whole uniform
    // and spans copied mixed.
    std::vector<std::uint8_t> src(static_cast<std::size_t>(count));
    for (long i = 0; i < count; ++i)
    {
        src[static_cast<std::size_t>(i)] =
            (i / 300) % 3 == 2 ? static_cast<std::uint8_t>(i % 5 == 0) : static_cast<std::uint8_t>((i / 300) % 3 == 0);
    }

    std::vector<std::pair<long, long>> spans;
    for (long lo = 0, len = 1; lo < count; lo += len, len = (len % 97) + 1)
    {
        spans.emplace_back(lo, std::min(count, lo + len));
    }
    const auto nspans = static_cast<long>(spans.size());

    for (int pass = 0; pass < 2; ++pass) // 0: copy_range_mt, 1: transform_range_mt (negation)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1)
            for (long s = 0; s < nspans; ++s)
            {
                const auto lo = static_cast<std::size_t>(spans[static_cast<std::size_t>(s)].first);
                const auto hi = static_cast<std::size_t>(spans[static_cast<std::size_t>(s)].second);
                if (pass == 0)
                {
                    copy_range_mt(arr, lo, hi, src.begin() + static_cast<std::ptrdiff_t>(lo));
                }
                else
                {
                    transform_range_mt(arr, lo, hi, src.begin() + static_cast<std::ptrdiff_t>(lo),
                                       [](std::uint8_t byte) { return byte == 0; });
                }
            }
        }
        end_phase();
        for (long i = 0; i < count; ++i)
        {
            const bool value                 = src[static_cast<std::size_t>(i)] != 0;
            ref[static_cast<std::size_t>(i)] = pass == 0 ? value : !value;
        }
        fails += compare(arr, ref, pass == 0 ? "copy_range_mt" : "transform_range_mt") != 0;
    }
    if (fails == 0)
    {
        println("[bits] OK copy_range_mt / transform_range_mt from {} threads, neighbouring spans in one word",
                CHUNK_PMP_MAX_THREADS);
    }
    arr.clear();
    return fails;
}

} // namespace

int run(int argc, char** argv)
{
    // 85 runs: whole runs and whole chunks at every size the harness is built at.
    constexpr long default_n = 85 * run_len;
    const long     count     = argc > 1 ? shrink_array::arg_number<long>(argv[1], default_n, "N") : default_n;
    Runtime::init(true);

    println("=== bits_container_validation  N={}  threads={} ===", count, CHUNK_PMP_MAX_THREADS);
    int fails = 0;
    fails += birth_size();
    fails += birth_in_region();
    fails += surface();
    fails += round_trip(count);
    fails += neighbours(count);
    fails += logical_ops(count);
    fails += advisor_and_rechunk(count);
    fails += bulk_ranges(count);
    fails += partial_tail();
    fails += parallel_fill(count);
    fails += parallel_copy_transform(count);

    release_chunk_pools();
    Runtime::shutdown();

    println("[bits] {}", fails == 0 ? "=== ALL CHECKS PASSED ===" : "=== FAILURES ===");
    return fails;
}

} // namespace validation::bits_container_validation
