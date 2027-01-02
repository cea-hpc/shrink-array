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
 * @file pattern_validation.cpp
 * @brief pattern::Array against std::vector (docs/algo_pattern.md).
 *
 * @details Built against the zero_any library (pattern::Array is a member of
 *          the zero_any family, built on its machinery), at the default static
 *          size and in the dynamic geometry, as its own executables:
 *          pattern_validation_zero_any_<size> and pattern_validation_zero_any_dyn.
 *
 *          For int, long, unsigned and short, an array of chunks of four
 *          kinds -- zero, uniform at a value of their own, a shifted motif
 *          (the same motif plus an offset per chunk) and random values -- is
 *          checked element by element against a std::vector holding the same
 *          values, after each of the steps below. The same steps run on a
 *          zero_any::Array, and the two must compress the same number of
 *          chunks to a constant at A and B: pattern::Array is zero_any's
 *          machinery with tables of its own. At C pattern::Array compresses
 *          every uniform chunk, zero_any at most as many (see C). The motif
 *          chunks are counted apart (the motif kind is compressed to its motif
 *          by pattern::Array only).
 *
 *            A  the first write of every element, then the between-region
 *               pass: the zero and uniform chunks are compressed (the
 *               family's machinery runs for pattern::Array: its own manager,
 *               candidate lists and tables);
 *            B  every fifth element of the uniform and motif chunks rewritten;
 *            C  the uniform chunks made uniform again at a new value.
 *               pattern::Array compresses every one of them: it queues a chunk
 *               whose first or last element is written (its completion rule,
 *               docs/algo_pattern.md, section 4). zero_any marks on the values
 *               alone, so it may leave some;
 *            D  a copy (equal, then unequal after one write in it);
 *            E  a move (the source left empty);
 *            F  a shrinking then a growing resize (std::vector semantics);
 *            G  assign(count, value).
 *
 *          Then H, the second-value registry shared with zero_any: a
 *          zero_any::Array<int> and a pattern::Array<int>, every chunk at a
 *          constant of its own, draw from the same GlobalVecHolder<int>. A
 *          reclaim_second_values() called on either type frees what NEITHER
 *          names any more, and only that: the values of the other array
 *          still read back after the freed identifiers are handed out again.
 *
 *          Then the motif state, chunks put in it directly by
 *          install_motif() (the compression to motifs is M to Q), every third chunk
 *          the same motif with an offset of its own (negative ones, and for
 *          short past the type's range: the arithmetic wraps), for int, long,
 *          unsigned and short:
 *
 *            I  one motif registered for all of them; every read path against
 *               std::vector -- const operator[], the iterator, read_range,
 *               for_each_value, a copy, operator== -- and no chunk materialised;
 *            J  one write in each motif chunk: materialised from its motif
 *               (motif + offset), the other elements unchanged;
 *            K  reads through the write proxy: right, and nothing materialised;
 *            L  a compound += on motif chunks (the old value read through the
 *               proxy), then the same comparison.
 *            L2 *=, /= and %= on motif chunks (apply_atomic_op(), not the
 *               path of +=), with other chunks on the same motifs: the
 *               motifs left as they were.
 *            L3 a compound result equal to the chunk's offset (*= 0 at
 *               offset 0): written, not taken for "the second value again".
 *          M  fill_range over motif chunks (int, short): part of one with its
 *             own first element, all of one with a uniform chunk's value; the
 *             fill and the motif around it read back.
 *
 *          Then the compression to motifs, by the write path (a chunk is queued
 *          when its first or last element is written) and the pass (a motif is
 *          registered at its second sighting), for the same four types:
 *
 *            M  a connectivity -- every chunk one motif plus its own offset --
 *               written in order: every chunk compressed to the motif but the
 *               first sightings (one, or one per thread), one motif registered;
 *            N  one write in every other chunk: the motif ones materialised;
 *            O  random chunks, then the same rewritten unchanged: no motif
 *               admitted (a second sighting by the same chunk does not count);
 *            P  everything rewritten at random, reclaim_second_values(): every
 *               motif of the type freed; the connectivity again: compressed again;
 *            Q  (dynamic geometry) the connectivity rechunked to twice, half, four
 *               times and back to the chunk size: the values, and the chunks
 *               compressed again to motifs of the new size.
 *
 *          R  the chunk-size advisor on a pattern::Array and a zero_any::Array
 *             holding the same four kinds of chunks: the same constants, row for
 *             row; pattern's materialised plus motif chunks are zero_any's
 *             materialised ones (zero_any reads a motif's data as a buffer), and
 *             at the current size the motif count is exact.
 *          S  (dynamic geometry) the advisor's motif forecast: a connectivity --
 *             one motif, regular offsets -- keeps its motifs at twice the chunk
 *             size, and the model says the coarsening gains; four local motifs
 *             with irregular offsets lose them, and the model says it loses.
 *          T  install_motif() once MotifRegion<T> has no segment left (every
 *             segment taken by another motif size; unsigned short, which no
 *             other case uses): refused, counted in MotifStats::full, the chunk
 *             left at the first constant, and written afterwards like any other.
 *          U  a connectivity written in bulk (copy_range, copy_range_mt from every
 *             thread, transform_ranges_mt) over chunks holding random values:
 *             compressed to motifs at the next pass, as written element by element.
 *          V  after T, reclaim_motifs(): every segment left without a motif goes
 *             back to the region -- other sizes fill it again, three times over, with
 *             no new identifier -- and the motif a chunk points at stays.
 *          X  install_motif() gives its chunk the motif type; the last element below
 *             size() of a partial last chunk is a completion write; reclaim_motifs()
 *             inside a parallel region is refused and counted
 *             (MotifStats::refused_parallel).
 *          Y  a global array compressed to motifs from a static destructor, after the
 *             main thread's thread_local destructors: the pass's scratch containers
 *             are still usable (in a child: the old code wrote into a freed buffer).
 *             Then, where the forced deferrals are compiled in, every element written
 *             again down the deferred path: its op and its context come from per-thread
 *             pools, destroyed too (the old code ended on a signal). Then a bulk copy
 *             (copy_range_mt: the thread's span buffer) and compress() inside a region
 *             (the batch of buffers waiting for the readers): two more per-thread
 *             objects the old code used after their destruction
 *          Z  (where the forced deferrals are compiled in) compress() outside a region
 *             while writes are still deferred: it replays them first, and every chunk
 *             of a known motif is compressed (the old code scanned the buffers without
 *             them, and left most of the chunks materialised for good)
 *          W  (check builds) a raw store into a motif, which every chunk pointing at
 *             it would read, ends the process, in a child of this harness: a(i) = v
 *             without alloc_chunk() at operator()'s check, a store through the motif's
 *             own address on the read-only pages of the region. After alloc_chunk(),
 *             the same a(i) = v changes its chunk alone.
 *          AA (one thread, threaded builds) chunks compressed to motifs, then written
 *             again, get their buffers in the order they were in (buffer_order.h;
 *             printed only with the standard allocator: malloc decides).
 *          AB the probation table alone, filled by 2^18 motifs all different: none is
 *             registered by collision; a motif seen by two chunks still is.
 *
 *          Usage: pattern_validation [chunks]
 */

#include <algorithm> // std::copy (the motif chunks), std::fill (M), std::count (Y)
#include <atomic>    // std::atomic (X: the region's results)
#include <cstdint>   // std::uint64_t (the random values)
#include <cstdio>    // std::fflush, stdout (W's child), std::printf (Y's child, at exit)
#include <string>    // std::string (W's child)
#include <utility>   // std::as_const, std::move, std::pair (the motif writes)
#include <vector>    // std::vector, the reference

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/zero_any_array.h"        // zero_any::Array (H)
#include "chunk/pattern_array.h"         // pattern::Array, pattern::MotifRegion
#include "chunk/range_ops.h"             // fill_range (M), copy_range, copy_range_mt, transform_ranges_mt (U)
#include "chunk/chunk_size_advisor.h"    // ChunkSizeAdvisor (R, S)
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/internal/zero_chunk.h"   // release_chunk_pools
#include "chunk/config.h"                // chunk_config::use_zero_any, build_config::needs_explicit_phases
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS, pmp::team (X), CHUNK_PMP_IN_PARALLEL_REGION
#include "chunk/internal/const_slot.h"   // ConstSlot::motif (X)
#include "chunk/phases.h"                // finalize_parallel_phase
#include "chunk/internal/env_parse.h"    // arg_number (checked, not atoi)
#include "chunk/internal/test_hooks.h"   // force_defer_every, forced_deferrals (Y)
#include "chunk/print.h"                 // shrink_array::println

#include "buffer_order.h"       // chunk_buffers, compare_buffer_order, buffers_in_order, pass_parks_buffers (AA)
#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, begin_phase

namespace validation::pattern_validation
{

using namespace shrink_array;

static_assert(chunk_config::use_zero_any, "pattern_validation runs in the zero_any build: link chunk_zero_any_<size>");

static int fails = 0;

/// @brief End a write phase. Without OpenMP, also run the pass of @p Arr: a
///        serial finalize_parallel_phase() leaves the queue alone in aggressive mode.
template <typename Arr>
static void end_phase()
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    validation::pass_of_aggressive_mode();
    if constexpr (!build_config::use_openmp)
    {
        Arr::make_block_compression();
    }
}

/// @brief Write @p ref[i] into @p arr[i] for every i in [@p lo, @p hi), in a
///        parallel phase, then the between-region pass.
template <typename Arr, typename T>
static void write_range(Arr& arr, const std::vector<T>& ref, long lo, long hi)
{
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (long i = lo; i < hi; ++i)
        {
            arr[i] = ref[static_cast<std::size_t>(i)];
        }
    }
    end_phase<Arr>();
}

/// @brief Every element of @p arr against @p ref, and the sizes.
template <typename Arr, typename T>
static void expect_same(const char* where, const Arr& arr, const std::vector<T>& ref)
{
    if (static_cast<std::size_t>(arr.size()) != ref.size())
    {
        println("  {:<44} size {} (expect {})  <-- WRONG", where, static_cast<long>(arr.size()),
                static_cast<long>(ref.size()));
        ++fails;
        return;
    }
    long bad   = 0;
    long first = -1;
    for (std::size_t i = 0; i < ref.size(); ++i)
    {
        if (std::as_const(arr)[static_cast<long>(i)] != ref[i])
        {
            first = first < 0 ? static_cast<long>(i) : first;
            ++bad;
        }
    }
    if (bad != 0)
    {
        println("  {:<44} {} element(s) wrong, first at {}  <-- WRONG", where, bad, first);
        ++fails;
    }
}

/// @brief A count against its expected value, printed either way.
static void expect_eq(const char* where, long got, long want)
{
    println("  {:<44} {} (expect {}){}", where, got, want, got == want ? "" : "  <-- WRONG");
    if (got != want)
    {
        ++fails;
    }
}

/// @brief A condition, printed either way.
static void expect_true(const char* where, bool ok)
{
    println("  {:<44} {}", where, ok ? "yes" : "NO  <-- WRONG");
    if (!ok)
    {
        ++fails;
    }
}

/// @brief The kind of chunk @p chunk_index: zero, uniform, motif, random, in turn.
enum class Kind
{
    zero,
    uniform,
    motif,
    random
};

static Kind kind_of(long chunk_index)
{
    return static_cast<Kind>(chunk_index % 4);
}

/// @brief Element @p j of chunk @p chunk_index of kind @p kind; @p round shifts
///        the constants and offsets from one round to the next.
template <typename T>
static T value_of(Kind kind, long chunk_index, long j, long round, std::uint64_t& rng)
{
    switch (kind)
    {
        using enum Kind;
        case zero:
            return T{};
        case uniform:
            return static_cast<T>(chunk_index * 7 + 3 + round * 1000);
        case motif:
            // The same motif in every motif chunk, shifted by an offset of its own.
            return static_cast<T>((j * j) % 13 + j / 3 + chunk_index * 100 + round * 1000);
        case random:
        default:
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<T>(rng >> 33U);
    }
}

/// @brief Is chunk @p c of @p arr in the motif state? (false for a zero_any array)
template <typename Arr>
static bool is_motif_chunk(const Arr& arr, long c)
{
    using ChunkT = Arr::ChunkType;
    if constexpr (has_motif_state_v<ChunkT>)
    {
        return ChunkT::is_motif_ptr(arr.get_chunk_list()[static_cast<std::size_t>(c)].values_load());
    }
    else
    {
        return false;
    }
}

/// @brief How many chunks of @p arr are compressed to a constant (no buffer, no motif).
template <typename Arr>
static long compressed_chunks(const Arr& arr, long nch, long csz)
{
    long n = 0;
    for (long c = 0; c < nch; ++c)
    {
        n += (arr.written(c * csz) || is_motif_chunk(arr, c)) ? 0 : 1;
    }
    return n;
}

/// @brief How many chunks of @p arr are in the motif state.
template <typename Arr>
static long motif_chunks(const Arr& arr, long nch)
{
    long n = 0;
    for (long c = 0; c < nch; ++c)
    {
        n += is_motif_chunk(arr, c) ? 1 : 0;
    }
    return n;
}

/// @brief Cases A to G on ArrayT<T, long> (see the file comment).
/// @return The compressed-chunk count after each step that writes (A, B, C).
template <template <typename, typename> class ArrayT, typename T>
static std::vector<long> round_trip(const char* vname, const char* tname, long nch)
{
    using Arr      = ArrayT<T, long>;
    const auto csz = static_cast<long>(Arr(0).chunk_size());
    const long n   = nch * csz;
    println("--- {}::Array<{}>  {} chunks of {}", vname, tname, nch, csz);
    std::vector<long> census;

    std::uint64_t  rng = 12345;
    std::vector<T> ref(static_cast<std::size_t>(n));
    for (long i = 0; i < n; ++i)
    {
        ref[static_cast<std::size_t>(i)] = value_of<T>(kind_of(i / csz), i / csz, i % csz, 0, rng);
    }

    Arr arr(n);

    // A: the first write, then the pass.
    write_range(arr, ref, 0, n);
    expect_same("A  written", arr, ref);
    long zero_or_uniform = 0;
    for (long c = 0; c < nch; ++c)
    {
        zero_or_uniform += (kind_of(c) == Kind::zero || kind_of(c) == Kind::uniform) ? 1 : 0;
    }
    census.push_back(compressed_chunks(arr, nch, csz));
    expect_eq("A  compressed chunks (zero and uniform)", census.back(), zero_or_uniform);

    // B: every fifth element of the uniform and motif chunks.
    for (long i = 0; i < n; i += 5)
    {
        const Kind k = kind_of(i / csz);
        if (k == Kind::uniform || k == Kind::motif)
        {
            ref[static_cast<std::size_t>(i)] = static_cast<T>(ref[static_cast<std::size_t>(i)] + 1);
        }
    }
    write_range(arr, ref, 0, n);
    expect_same("B  every fifth element rewritten", arr, ref);
    census.push_back(compressed_chunks(arr, nch, csz));

    // C: the uniform chunks uniform again, at a new value.
    for (long i = 0; i < n; ++i)
    {
        if (kind_of(i / csz) == Kind::uniform)
        {
            ref[static_cast<std::size_t>(i)] = value_of<T>(Kind::uniform, i / csz, i % csz, 1, rng);
        }
    }
    write_range(arr, ref, 0, n);
    expect_same("C  uniform chunks at a new value", arr, ref);
    census.push_back(compressed_chunks(arr, nch, csz));
    println("  {:<44} {} of {}", "C  compressed chunks (zero and uniform)", census.back(), zero_or_uniform);
    if constexpr (std::is_same_v<Arr, pattern::Array<T, long>>)
    {
        println("  {:<44} {}", "C  motif chunks", motif_chunks(arr, nch));
    }

    // D: a copy.
    {
        Arr copy(arr);
        expect_same("D  copy", copy, ref);
        expect_true("D  copy == original", copy == arr);
        std::vector<T> ref2 = ref;
        ref2[1]             = static_cast<T>(ref2[1] + 1);
        write_range(copy, ref2, 1, 2);
        expect_true("D  copy != original after a write", !(copy == arr));
        expect_same("D  original untouched", arr, ref);

        // E: a move.
        const Arr moved(std::move(copy));
        expect_same("E  moved", moved, ref2);
        expect_eq("E  source left empty", static_cast<long>(copy.size()), 0); // NOLINT(bugprone-use-after-move)
    }

    // F: shrink, then grow (std::vector semantics: the new elements are T{}).
    const long shrunk = n / 2 + 17;
    arr.resize(shrunk);
    ref.resize(static_cast<std::size_t>(shrunk));
    expect_same("F  shrunk", arr, ref);
    arr.resize(n + 5);
    ref.resize(static_cast<std::size_t>(n + 5));
    expect_same("F  grown", arr, ref);

    // G: assign(count, value).
    arr.assign(n / 3, static_cast<T>(42));
    ref.assign(static_cast<std::size_t>(n / 3), static_cast<T>(42));
    expect_same("G  assign", arr, ref);
    return census;
}

/// @brief Cases A to G on pattern::Array<T> and on zero_any::Array<T>: the
///        same values, and the same compressed-chunk counts.
template <typename T>
static void against_zero_any(const char* tname, long nch)
{
    const std::vector<long> pc = round_trip<pattern::Array, T>("pattern", tname, nch);
    const std::vector<long> zc = round_trip<zero_any::Array, T>("zero_any", tname, nch);
    expect_true("pattern compresses as zero_any at A, B", pc[0] == zc[0] && pc[1] == zc[1]);
    expect_true("pattern compresses at least as zero_any at C", pc[2] >= zc[2]);
}

/// @brief Write @p value into @p arr[@p i] for each (i, value) of @p writes,
///        from one thread of a parallel phase, then the between-region pass.
template <typename Arr, typename T>
static void write_some(Arr& arr, const std::vector<std::pair<long, T>>& writes)
{
#pragma omp parallel
    {
        begin_phase();
#pragma omp single
        for (const auto& [i, value] : writes)
        {
            arr[i] = value;
        }
    }
    end_phase<Arr>();
}

/// @brief Cases I to L on pattern::Array<T> (see the file comment).
template <typename T>
static void motif_state(const char* tname, long nch)
{
    using Arr      = pattern::Array<T, long>;
    using Ch       = pattern::Chunk<T>;
    const auto csz = static_cast<long>(Arr(0).chunk_size());
    const long n   = nch * csz;
    println("--- pattern::Array<{}>  motif chunks", tname);

    // Every third chunk: the same motif shifted by an offset of its own -- negative
    // ones for a signed T, and past the range of a short (the arithmetic wraps).
    const auto motif_chunk = [&](long c, long shift)
    {
        const auto     off = static_cast<T>((c - nch / 2) * 1000003L + shift);
        std::vector<T> vals(static_cast<std::size_t>(csz));
        for (long j = 0; j < csz; ++j)
        {
            vals[static_cast<std::size_t>(j)] = Ch::wrapping_add(static_cast<T>((j * j) % 13 + j / 3), off);
        }
        return vals;
    };
    const auto install = [&](Arr& arr, std::vector<T>& ref, long first, long shift)
    {
        long installed = 0;
        for (long c = first; c < nch; c += 3)
        {
            const std::vector<T> vals = motif_chunk(c, shift);
            if (!arr.install_motif(static_cast<int>(c), vals.data()))
            {
                println("  install_motif refused chunk {}  <-- WRONG", c);
                ++fails;
            }
            std::copy(vals.begin(), vals.end(), ref.begin() + c * csz);
            ++installed;
        }
        return installed;
    };
    const auto materialised = [&](const Arr& arr, long first)
    {
        long count = 0;
        for (long c = first; c < nch; c += 3)
        {
            count += arr.written(c * csz) ? 1 : 0;
        }
        return count;
    };

    const std::size_t entries_before = pattern::MotifRegion<T>::entries();
    std::vector<T>    ref(static_cast<std::size_t>(n), T{});
    Arr               arr(n);
    const long        n_motif = install(arr, ref, 0, 0);
    {
        // All the installed chunks point at the same entry: one motif, shared.
        const T* shared = nullptr;
        long     others = 0;
        for (long c = 0; c < nch; c += 3)
        {
            const T* const p = arr.get_chunk_list()[static_cast<std::size_t>(c)].values_load();
            shared           = shared == nullptr ? p : shared;
            others += (p != shared) ? 1 : 0;
        }
        expect_eq("I  installed chunks on another motif than the first", others, 0);
        expect_true("I  at most one motif registered for them",
                    pattern::MotifRegion<T>::entries() <= entries_before + 1);
    }
    expect_eq("I  motif chunks materialised", materialised(arr, 0), 0);

    // I: every read path.
    expect_same("I  const operator[]", arr, ref);
    {
        long        bad = 0;
        std::size_t i   = 0;
        for (const T v : std::as_const(arr))
        {
            bad += (v != ref[i++]) ? 1 : 0;
        }
        expect_eq("I  iterator: elements wrong", bad, 0);
    }
    {
        std::vector<T> out(static_cast<std::size_t>(n));
        arr.read_range(0, n, out.data());
        expect_true("I  read_range", out == ref);
    }
    {
        std::vector<T> got;
        arr.for_each_value(0, n, [&got](const T& v) { got.push_back(v); });
        expect_true("I  for_each_value", got == ref);
    }
    {
        Arr copy(arr);
        expect_same("I  copy", copy, ref);
        expect_true("I  copy == original", copy == arr);
    }

    // J: one write in each motif chunk materialises it from its motif.
    {
        std::vector<std::pair<long, T>> writes;
        for (long c = 0; c < nch; c += 3)
        {
            const long i                     = c * csz + c % csz;
            ref[static_cast<std::size_t>(i)] = static_cast<T>(ref[static_cast<std::size_t>(i)] + 7);
            writes.emplace_back(i, ref[static_cast<std::size_t>(i)]);
        }
        write_some(arr, writes);
        expect_same("J  one write per motif chunk", arr, ref);
        expect_eq("J  motif chunks materialised", materialised(arr, 0), n_motif);
    }

    // K and L on fresh motif chunks: a read through the write proxy, then a
    // compound operation (its old value read through the proxy too).
    {
        std::vector<T> ref2(static_cast<std::size_t>(n), T{});
        Arr            arr2(n);
        const long     n_motif2 = install(arr2, ref2, 1, 11);
        long           bad      = 0;
#pragma omp parallel
        {
            begin_phase();
#pragma omp single
            for (long i = 0; i < n; ++i)
            {
                const T v = arr2[i]; // the write proxy's read (read_pure)
                bad += (v != ref2[static_cast<std::size_t>(i)]) ? 1 : 0;
            }
        }
        end_phase<Arr>();
        expect_eq("K  proxy reads wrong", bad, 0);
        expect_eq("K  motif chunks materialised (reads only)", materialised(arr2, 1), 0);
#pragma omp parallel
        {
            begin_phase();
#pragma omp single
            for (long c = 1; c < nch; c += 3)
            {
                arr2[c * csz + 3] += static_cast<T>(5);
            }
        }
        end_phase<Arr>();
        for (long c = 1; c < nch; c += 3)
        {
            auto& e = ref2[static_cast<std::size_t>(c * csz + 3)];
            e       = static_cast<T>(e + 5);
        }
        expect_same("L  compound += on motif chunks", arr2, ref2);
        if constexpr (shrink_array::chunk_config::write_marking)
        {
            expect_eq("L  motif chunks materialised", materialised(arr2, 1), n_motif2);
        }
        else
        {
            // The += gave every chunk the same new motif. The pass scans them all, not only
            // those a write queued: all but the first sightings are on it.
            expect_true("L  the new motif shared", materialised(arr2, 1) < n_motif2);
        }
    }
    // L, by *=, /= and %=: apply_atomic_op(), not arithmetic_assign(). It must
    // materialise a motif chunk, never store into the shared motif, which every
    // chunk on it reads.
    {
        std::vector<T> ref3(static_cast<std::size_t>(n), T{});
        Arr            arr3(n);
        const long     n_motif3 = install(arr3, ref3, 2, 23);
        // Two chunks on the motif of each written one: the motif is shared.
        static_cast<void>(install(arr3, ref3, 1, 29));
#pragma omp parallel
        {
            begin_phase();
#pragma omp single
            for (long c = 2; c < nch; c += 3)
            {
                const long i = c * csz + 5 + (c % 3);
                switch ((c / 3) % 3)
                {
                    case 0:
                        arr3[i] *= static_cast<T>(3);
                        break;
                    case 1:
                        arr3[i] /= static_cast<T>(2);
                        break;
                    default:
                        arr3[i] %= static_cast<T>(7);
                        break;
                }
            }
        }
        end_phase<Arr>();
        for (long c = 2; c < nch; c += 3)
        {
            auto& e = ref3[static_cast<std::size_t>(c * csz + 5 + (c % 3))];
            switch ((c / 3) % 3)
            {
                case 0:
                    e = static_cast<T>(e * 3);
                    break;
                case 1:
                    e = static_cast<T>(e / 2);
                    break;
                default:
                    e = static_cast<T>(e % 7);
                    break;
            }
        }
        expect_same("L2 compound *=, /=, %= on motif chunks", arr3, ref3);
        expect_eq("L2 motif chunks materialised", materialised(arr3, 2), n_motif3);
    }
    // L3: a result equal to the chunk's OFFSET. The motif chunk counts as compressed
    // for the write engine, but its slot holds the offset, not a second value: the
    // shortcut "the result is the second value, nothing changes" must not apply.
    // Chunk 2 at offset 0, its element 5 at 13, times 0.
    {
        std::vector<T> ref4(static_cast<std::size_t>(n), T{});
        Arr            arr4(n);
        static_cast<void>(install(arr4, ref4, 2, (nch / 2 - 2) * 1000003L));
        const long i = 2 * csz + 5;
        expect_eq("L3 element before (offset 0)", static_cast<long>(static_cast<T>(std::as_const(arr4)[i])), 13);
#pragma omp parallel
        {
            begin_phase();
#pragma omp single
            arr4[i] *= static_cast<T>(0);
        }
        end_phase<Arr>();
        ref4[static_cast<std::size_t>(i)] = T{};
        expect_same("L3 *= 0 on a motif chunk at offset 0", arr4, ref4);
    }
}

/// @brief fill_range over motif chunks: a motif chunk is no constant, whatever
///        its values pointer resembles. Each one filled -- part of it with its
///        own first element, all of it with the value of a uniform chunk
///        elsewhere -- must read back the fill, and the rest of it its motif.
template <typename T>
static void fill_over_motifs(const char* tname, long nch)
{
    using Arr      = pattern::Array<T, long>;
    using Ch       = pattern::Chunk<T>;
    const auto csz = static_cast<long>(Arr(0).chunk_size());
    const long n   = nch * csz;
    println("--- pattern::Array<{}>  fill_range over motif chunks", tname);

    std::vector<T> ref(static_cast<std::size_t>(n), T{});
    Arr            arr(n);
    const auto     uniform = static_cast<T>(7);
    // Chunk 1 uniform (its second constant once the pass ran), every third
    // chunk from 0 a motif.
    std::fill(ref.begin() + csz, ref.begin() + 2 * csz, uniform);
    write_range(arr, ref, csz, 2 * csz);
    for (long c = 0; c < nch; c += 3)
    {
        std::vector<T> vals(static_cast<std::size_t>(csz));
        for (long j = 0; j < csz; ++j)
        {
            vals[static_cast<std::size_t>(j)] =
                Ch::wrapping_add(static_cast<T>((j * j) % 13 + j / 3), static_cast<T>(c));
        }
        if (!arr.install_motif(static_cast<int>(c), vals.data()))
        {
            println("  install_motif refused chunk {}  <-- WRONG", c);
            ++fails;
        }
        std::copy(vals.begin(), vals.end(), ref.begin() + c * csz);
    }
    expect_same("M  motifs installed", arr, ref);

    for (long c = 0; c < nch; c += 3)
    {
        const long base = c * csz;
        if ((c / 3) % 2 == 0)
        {
            const T own = ref[static_cast<std::size_t>(base)];
            shrink_array::fill_range(arr, static_cast<std::size_t>(base + 1), static_cast<std::size_t>(base + csz - 2),
                                     own);
            std::fill(ref.begin() + base + 1, ref.begin() + base + csz - 2, own);
        }
        else
        {
            shrink_array::fill_range(arr, static_cast<std::size_t>(base), static_cast<std::size_t>(base + csz),
                                     uniform);
            std::fill(ref.begin() + base, ref.begin() + base + csz, uniform);
        }
    }
    expect_same("M  after the fills", arr, ref);
    write_range(arr, ref, 0, 0); // a pass: the filled chunks may compress
    expect_same("M  after a pass", arr, ref);
}

/// @brief Case U: a connectivity written in bulk -- copy_range, copy_range_mt from every
///        thread, transform_ranges_mt -- over chunks that hold a buffer (random values)
///        compresses to motifs at the next pass, as when written element by element.
template <typename T>
static void bulk_motifs(const char* tname, long nch)
{
    using Arr      = pattern::Array<T, long>;
    using Ch       = pattern::Chunk<T>;
    const auto csz = static_cast<long>(Arr(0).chunk_size());
    const long n   = nch * csz;
    println("--- pattern::Array<{}>  motifs written in bulk", tname);

    std::vector<T> conn(static_cast<std::size_t>(n));
    std::vector<T> noise(static_cast<std::size_t>(n));
    std::uint64_t  seed = 77;
    for (long i = 0; i < n; ++i)
    {
        conn[static_cast<std::size_t>(i)] =
            Ch::wrapping_add(static_cast<T>(((i % csz) % 7) * 3 + (i % csz) / 8 + 1), static_cast<T>((i / csz) * 1000));
        seed                               = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        noise[static_cast<std::size_t>(i)] = static_cast<T>(seed >> 33U);
    }
    const long first_sightings = 2L * CHUNK_PMP_MAX_THREADS; // as case M

    const char* const names[] = {"U  copy_range", "U  copy_range_mt", "U  transform_ranges_mt"};
    for (int k = 0; k < 3; ++k)
    {
        const char* how = names[k];
        Arr         arr(n);
        write_range(arr, noise, 0, n); // every chunk materialised, none a motif
        if (k == 0)
        {
            copy_range(arr, 0, static_cast<std::size_t>(n), conn.begin());
        }
        else if (k == 1)
        {
#pragma omp parallel
            {
                begin_phase();
#pragma omp for schedule(static)
                for (long c = 0; c < nch; ++c)
                {
                    copy_range_mt(arr, static_cast<std::size_t>(c * csz), static_cast<std::size_t>((c + 1) * csz),
                                  conn.begin() + (c * csz));
                }
            }
            end_phase<Arr>();
        }
        else
        {
            transform_ranges_mt(arr, 0, static_cast<std::size_t>(n), [](T v) { return v; }, conn);
        }
        write_range(arr, conn, 0, 0); // a pass
        expect_same(how, arr, conn);
        const long nm = motif_chunks(arr, nch);
        println("  {:<44} {} of {}", how, nm, nch);
        expect_true(how, nm >= nch - first_sightings);
    }
}

/// @brief Cases M to P on pattern::Array<T> (see the file comment): the
///        compression to motifs, by the write path and the pass.
template <typename T>
static void motif_compression(const char* tname, long nch)
{
    using Arr      = pattern::Array<T, long>;
    using Ch       = pattern::Chunk<T>;
    using Region   = pattern::MotifRegion<T>;
    const auto csz = static_cast<long>(Arr(0).chunk_size());
    const long n   = nch * csz;
    println("--- pattern::Array<{}>  compression to motifs", tname);

    // A connectivity: chunk c is a motif plus c times a stride (every chunk the same motif,
    // shifted); not the motif of the cases I to L.
    const auto connectivity = [&](long stride)
    {
        std::vector<T> ref(static_cast<std::size_t>(n));
        for (long i = 0; i < n; ++i)
        {
            const long c = i / csz;
            const long j = i % csz;
            ref[static_cast<std::size_t>(i)] =
                Ch::wrapping_add(static_cast<T>((j % 7) * 3 + j / 8 + 1), static_cast<T>(c * stride));
        }
        return ref;
    };
    const auto random = [&](std::uint64_t seed)
    {
        std::vector<T> ref(static_cast<std::size_t>(n));
        for (auto& v : ref)
        {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            v    = static_cast<T>(seed >> 33U);
        }
        return ref;
    };
    // A first sighting leaves its chunk materialised: one per motif, one per thread when the
    // threads' passes see it at once, and a few more: the probation tag has 8 bits, so two
    // chunks can count as one sighter (find_or_admit()). A bound, not a count.
    const long first_sightings = 2L * CHUNK_PMP_MAX_THREADS;

    // M: the connectivity written in order.
    const pattern::MotifStats before = Region::stats();
    std::vector<T>            ref    = connectivity(1000);
    Arr                       arr(n);
    write_range(arr, ref, 0, n);
    expect_same("M  written in order", arr, ref);
    const long nm = motif_chunks(arr, nch);
    println("  {:<44} {} of {}", "M  motif chunks", nm, nch);
    // Without write_marking a second pass scans the first sighting again, and compresses it.
    const long at_most = shrink_array::chunk_config::write_marking ? nch - 1 : nch;
    expect_true("M  every chunk but the first sightings", nm >= nch - first_sightings && nm <= at_most);
    expect_eq("M  motifs registered", static_cast<long>(Region::stats().registered - before.registered), 1);
    {
        std::vector<T> out(static_cast<std::size_t>(n));
        arr.read_range(0, n, out.data());
        expect_true("M  read_range", out == ref);
    }

    // N: one write in every other chunk materialises the motif ones from their motif.
    {
        std::vector<std::pair<long, T>> writes;
        long                            hit = 0;
        for (long c = 0; c < nch; c += 2)
        {
            hit += is_motif_chunk(arr, c) ? 1 : 0;
            const long i                     = c * csz + csz / 2;
            ref[static_cast<std::size_t>(i)] = static_cast<T>(ref[static_cast<std::size_t>(i)] + 1);
            writes.emplace_back(i, ref[static_cast<std::size_t>(i)]);
        }
        write_some(arr, writes);
        expect_same("N  one write in every other chunk", arr, ref);
        if constexpr (shrink_array::chunk_config::write_marking)
        {
            expect_eq("N  motif chunks left", motif_chunks(arr, nch), nm - hit);
        }
        else
        {
            expect_true("N  motif chunks left, or on the new motif", motif_chunks(arr, nch) >= nm - hit); // as L
        }
    }

    // O: random chunks: no motif is admitted (each is a first sighting).
    {
        const pattern::MotifStats before_o = Region::stats();
        const auto                ref_r    = random(777);
        Arr                       arr_r(n);
        write_range(arr_r, ref_r, 0, n);
        expect_same("O  random chunks", arr_r, ref_r);
        expect_eq("O  motif chunks", motif_chunks(arr_r, nch), 0);
        expect_eq("O  motifs registered", static_cast<long>(Region::stats().registered - before_o.registered), 0);
        // The same chunks rewritten unchanged: each motif seen again, by the same chunk.
        write_range(arr_r, ref_r, 0, n);
        expect_same("O  rewritten unchanged", arr_r, ref_r);
        expect_eq("O  motifs registered, rewritten",
                  static_cast<long>(Region::stats().registered - before_o.registered), 0);
    }

    // P: the reclaim. Every chunk rewritten at random: no chunk points at a motif any more,
    // so reclaim_second_values() frees every motif of T. Then the connectivity again.
    {
        ref = random(4242);
        write_range(arr, ref, 0, n);
        expect_same("P  rewritten at random", arr, ref);
        expect_eq("P  motif chunks after the rewrite", motif_chunks(arr, nch), 0);
        const pattern::MotifStats before_p = Region::stats();
        (void)Arr::reclaim_second_values();
        expect_true("P  motifs freed", Region::stats().freed > before_p.freed);
        expect_eq("P  motifs left", static_cast<long>(Region::entries()), 0);
        ref = connectivity(3);
        write_range(arr, ref, 0, n);
        expect_same("P  the connectivity again", arr, ref);
        const long nm2 = motif_chunks(arr, nch);
        println("  {:<44} {} of {}", "P  motif chunks again", nm2, nch);
        expect_true("P  compressed again", nm2 >= nch - first_sightings && nm2 <= at_most);
    }

    // Q (dynamic geometry): the connectivity rechunked to twice, half, four times and
    // back to the chunk size: the values read back, and the rebuilt chunks -- written
    // by the refill, queued by the completion rule -- are compressed again to motifs of
    // the NEW size (a size class of their own in the region), once the pass has run.
    if constexpr (build_config::chunk_dynamic)
    {
        for (const long size : {2 * csz, csz / 2, 4 * csz, csz})
        {
            arr.rechunk_to(static_cast<int>(size));
            const long nch_q = (n + size - 1) / size;
            expect_same("Q  rechunked", arr, ref);
            end_phase<Arr>();
            const long nm_q = motif_chunks(arr, nch_q);
            println("  {:<44} {} of {} at {}", "Q  motif chunks", nm_q, nch_q, size);
            // A chunk of half the size holds one of two motifs; back at the chunk
            // size the motif is registered already: no first sighting at all.
            const long distinct = size < csz ? csz / size : 1;
            expect_true("Q  compressed at the new size", nm_q >= nch_q - distinct * first_sightings && nm_q <= nch_q);
            expect_same("Q  after the pass", arr, ref);
        }
        expect_true("Q  one size class per chunk size", Region::stats().sizes >= 3);
    }
}

/// @brief R (see the file comment): the chunk-size advisor on pattern::Array<T>
///        and on zero_any::Array<T> holding the same values: the same table, row
///        for row (a motif chunk's data is read as zero_any reads a buffer).
template <typename T>
static void advisor_agrees(const char* tname, long nch)
{
    using PArr     = pattern::Array<T, long>;
    using ZArr     = zero_any::Array<T, long>;
    const auto csz = static_cast<long>(PArr(0).chunk_size());
    const long n   = nch * csz;
    println("--- pattern::Array<{}>  the advisor", tname);
    std::uint64_t  rng = 99;
    std::vector<T> ref(static_cast<std::size_t>(n));
    for (long i = 0; i < n; ++i)
    {
        ref[static_cast<std::size_t>(i)] = value_of<T>(kind_of(i / csz), i / csz, i % csz, 0, rng);
    }
    PArr parr(n);
    ZArr zarr(n);
    write_range(parr, ref, 0, n);
    write_range(zarr, ref, 0, n);
    const long nm = motif_chunks(parr, nch);
    expect_true("R  pattern has motif chunks", nm > 0);
    const ChunkSizeReport pr   = ChunkSizeAdvisor<T>::analyze(parr);
    const ChunkSizeReport zr   = ChunkSizeAdvisor<T>::analyze(zarr);
    bool                  same = pr.table.size() == zr.table.size() && !pr.table.empty() && pr.cur == zr.cur;
    for (std::size_t i = 0; same && i < pr.table.size(); ++i)
    {
        const auto& a = pr.table[i];
        const auto& b = zr.table[i];
        same = a.size == b.size && a.n_chunks == b.n_chunks && a.mat + a.motif == b.mat && a.constant == b.constant &&
               a.exact == b.exact && b.motif == 0;
        if (!same)
        {
            println("  R  row {}: pattern {} chunks {} mat {} motif {} constant; zero_any {} chunks {} mat {} constant",
                    a.size, a.n_chunks, a.mat, a.motif, a.constant, b.n_chunks, b.mat, b.constant);
        }
    }
    println("  {:<44} {} rows", "R  advisor table", pr.table.size());
    expect_true("R  zero_any's constants, its mat split into mat + motif", same);
    if (pr.cur >= 0)
    {
        expect_eq("R  current size: the motif chunks, exact",
                  static_cast<long>(pr.table[static_cast<std::size_t>(pr.cur)].motif), nm);
    }
}

/// @brief S (see the file comment): the advisor's motif forecast, at twice the
///        chunk size. Dynamic geometry only: a static build has no coarser candidate.
template <typename T>
static void advisor_motif_forecast(const char* tname, long nch)
{
    using PArr     = pattern::Array<T, long>;
    const auto csz = static_cast<long>(PArr(0).chunk_size());
    const long n   = nch * csz;
    println("--- pattern::Array<{}>  the advisor's motif forecast ({} chunks)", tname, nch);
    std::uint64_t rng  = 7;
    const auto    next = [&rng]
    {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng >> 33U;
    };
    // Four local motifs (element 0 at 0), and per chunk an irregular offset.
    std::vector<std::vector<T>> local(4, std::vector<T>(static_cast<std::size_t>(csz)));
    for (auto& m : local)
    {
        for (long j = 1; j < csz; ++j)
        {
            m[static_cast<std::size_t>(j)] = static_cast<T>(next() % 97);
        }
    }
    std::vector<T> conn(static_cast<std::size_t>(n));
    std::vector<T> irregular(static_cast<std::size_t>(n));
    T              base = 0;
    for (long c = 0; c < nch; ++c)
    {
        const auto& m = local[static_cast<std::size_t>(next() % 4)];
        base          = static_cast<T>(base + static_cast<T>(1 + (next() % 900000))); // below 2^31 for int
        for (long j = 0; j < csz; ++j)
        {
            conn[static_cast<std::size_t>((c * csz) + j)] =
                static_cast<T>(local[0][static_cast<std::size_t>(j)] + c * 3);
            irregular[static_cast<std::size_t>((c * csz) + j)] = static_cast<T>(m[static_cast<std::size_t>(j)] + base);
        }
    }
    const auto row_at = [](const ChunkSizeReport& rep, long size) -> const ChunkSizeEstimate*
    {
        for (const auto& row : rep.table)
        {
            if (static_cast<long>(row.size) == size)
            {
                return &row;
            }
        }
        return nullptr;
    };
    for (int pass = 0; pass < 2; ++pass)
    {
        const bool  regular = pass == 0;
        PArr        arr(n);
        const auto& ref = regular ? conn : irregular;
        write_range(arr, ref, 0, n);
        write_range(arr, ref, 0, n); // the second sightings: every chunk a motif
        const ChunkSizeReport rep = ChunkSizeAdvisor<T>::analyze(arr);
        const auto*           cur = rep.cur >= 0 ? &rep.table[static_cast<std::size_t>(rep.cur)] : nullptr;
        const auto*           two = row_at(rep, 2 * csz);
        if (cur == nullptr || two == nullptr)
        {
            println("  {:<44} no row at {} (static geometry): skipped", "S  forecast", 2 * csz);
            return;
        }
        const char* what = regular ? "S  connectivity" : "S  irregular offsets";
        println("  {:<44} current {} motif / {:.0f} B, at {}: {} motif / {:.0f} B", what,
                static_cast<long long>(cur->motif), cur->mem_bytes, 2 * csz, static_cast<long long>(two->motif),
                two->mem_bytes);
        expect_true("S  current size: motif chunks counted", cur->motif >= nch / 2 && cur->mat <= nch / 2);
        if (regular)
        {
            expect_true("S  connectivity: motifs kept at twice the size", two->motif >= (nch / 2) - 2);
            expect_true("S  connectivity: coarsening forecast as a gain", two->mem_bytes < cur->mem_bytes);
        }
        else
        {
            expect_true("S  irregular: (almost) no motif at twice the size", two->motif <= 2);
            expect_true("S  irregular: coarsening forecast as a loss", two->mem_bytes > cur->mem_bytes);
            expect_true("S  irregular: the best size is not coarser",
                        rep.best >= 0 && rep.table[static_cast<std::size_t>(rep.best)].size <= cur->size);
        }
    }
}

/// @brief T (see the file comment): install_motif() on a full motif region. Takes
///        every segment of MotifRegion<T>: T must be a type no other case uses. Then V,
///        the reclaim that gives them back.
template <typename T>
static void motif_region_full(const char* tname)
{
    using Arr    = pattern::Array<T, long>;
    using Region = pattern::MotifRegion<T>;
    println("--- pattern::Array<{}>  install_motif() on a full motif region", tname);

    Arr            arr(2 * static_cast<long>(Arr(0).chunk_size()));
    const auto     csz = static_cast<std::size_t>(arr.chunk_size());
    std::vector<T> motif(4 * Region::segment_count);
    for (std::size_t j = 0; j < motif.size(); ++j)
    {
        motif[j] = static_cast<T>(j); // normalised: motif[0] = 0
    }
    // One motif per size other than the chunk size: each size opens a segment of its own.
    std::size_t taken = 0;
    for (std::size_t count = 1; count < motif.size(); ++count)
    {
        if (count == csz)
        {
            continue;
        }
        if (Region::find_or_register(motif.data(), count) == nullptr)
        {
            break;
        }
        ++taken;
    }
    expect_true("every segment taken", taken >= 1 && Region::stats().full >= 1);

    const auto     full_before = static_cast<long>(Region::stats().full);
    std::vector<T> elems(csz);
    for (std::size_t j = 0; j < csz; ++j)
    {
        elems[j] = static_cast<T>(7 + ((j * j) % 11));
    }
    expect_true("install_motif refused", !arr.install_motif(0, elems.data()));
    expect_eq("  the refusal counted (MotifStats::full)", static_cast<long>(Region::stats().full) - full_before, 1);
    expect_true("  chunk 0 left at the first constant", !arr.written(0) && !is_motif_chunk(arr, 0));
    std::vector<T> ref(2 * csz, T{});
    expect_same("  values: all T{}", arr, ref);

    // Written like any other chunk; the pass's own registration is refused too.
    std::copy(elems.begin(), elems.end(), ref.begin());
    write_range(arr, ref, 0, static_cast<long>(csz));
    expect_same("  values after writing chunk 0", arr, ref);
    expect_true("  chunk 0 materialised, not a motif", arr.written(0) && !is_motif_chunk(arr, 0));

    // V: no chunk points at any of those motifs. The reclaim gives every segment back, so a
    // new size finds one, the identifiers are reused, and the region can be filled again.
    println("--- pattern::Array<{}>  a reclaim gives the empty segments back", tname);
    expect_eq("V  segments before the reclaim", static_cast<long>(Region::stats().segments),
              static_cast<long>(Region::segment_count));
    const auto carved = static_cast<long>(Region::ids_carved());
    expect_eq("V  motifs freed", static_cast<long>(Arr::reclaim_motifs()), static_cast<long>(taken));
    expect_eq("V  segments after it", static_cast<long>(Region::stats().segments), 0);
    expect_eq("V  entry sizes after it", static_cast<long>(Region::stats().sizes), 0);
    expect_true("V  install_motif accepted", arr.install_motif(1, elems.data()));
    std::copy(elems.begin(), elems.end(), ref.begin() + static_cast<std::ptrdiff_t>(csz));
    expect_same("V  values", arr, ref);
    // Sizes above the array's, one per segment left and one refused: the longest has
    // csz + segment_count elements.
    std::vector<T> longer(csz + Region::segment_count);
    for (std::size_t j = 0; j < longer.size(); ++j)
    {
        longer[j] = static_cast<T>(j);
    }
    for (int round = 0; round < 3; ++round)
    {
        std::size_t again = 0;
        for (std::size_t count = csz + 1;
             count <= longer.size() && Region::find_or_register(longer.data(), count) != nullptr; ++count)
        {
            ++again;
        }
        expect_eq("V  sizes registered beside the array's", static_cast<long>(again),
                  static_cast<long>(Region::segment_count) - 1);
        expect_eq("V  freed again", static_cast<long>(Arr::reclaim_motifs()), static_cast<long>(again));
        expect_eq("V  the array's segment stays", static_cast<long>(Region::stats().segments), 1);
        expect_same("V  values after the reclaim", arr, ref);
    }
    expect_eq("V  identifiers carved: none more", static_cast<long>(Region::ids_carved()), carved);
}

/// @brief W, in the child: two chunks at one motif, then the raw store @p how into chunk 0:
///        "reference" (a(1) = v), "address" (through the motif's address) or "alloc"
///        (a(1) = v after alloc_chunk(), the contract).
/// @return 0 when the store went through and chunk 1 kept its values.
static int raw_store_child(const std::string& how)
{
    using Arr = pattern::Array<int, long>;
    Arr              arr(2 * static_cast<long>(Arr(0).chunk_size()));
    const auto       csz = static_cast<std::size_t>(arr.chunk_size());
    std::vector<int> elems(2 * csz);
    for (std::size_t j = 0; j < 2 * csz; ++j)
    {
        elems[j] = static_cast<int>((j % csz) * (j % csz) % 11) + (j < csz ? 7 : 107);
    }
    expect_true("child: two motif chunks",
                arr.install_motif(0, elems.data()) && arr.install_motif(1, elems.data() + csz));
    if (how == "alloc")
    {
        arr.alloc_chunk(1);
    }
    println("[raw store] {}: motifs in place", how);
    std::fflush(stdout); // the store may end the process
    if (how == "address")
    {
        std::vector<int> motif(csz);
        for (std::size_t j = 0; j < csz; ++j)
        {
            motif[j] = elems[j] - elems[0];
        }
        const int* const entry     = pattern::MotifRegion<int>::find_or_register(motif.data(), csz);
        const_cast<int*>(entry)[1] = 42; // NOSONAR(cpp:S859): the store under test
    }
    else
    {
        arr(1)   = 42;
        elems[1] = 42;
    }
    expect_same("child: values after the store", arr, elems);
    println("[raw store] {}: RAN TO THE END", how);
    return fails == 0 ? 0 : 1;
}

/// @brief Y: the global array the child fills, and what compresses it at exit.
static pattern::Array<int, long> late_array; // NOLINT(cert-err58-cpp)

/// @brief Y's value of element @p i at @p round: chunks of one motif, each at its own offset.
static int late_value(long i, long csz, long round)
{
    return static_cast<int>((i % csz) * (i % csz) % 11 + (i / csz) * 100 + round * 1000);
}

/// @brief Y's bulk copy and passes inside a region, at @p round: copy_range_mt() borrows the
///        calling thread's span buffer, and compress() inside a region parks the buffers
///        it releases in the thread's batch until the readers have gone.
/// @return The elements that do not read back.
static long late_range_and_region(long elements, long csz, long round)
{
    std::vector<int> src(static_cast<std::size_t>(elements));
    for (long i = 0; i < elements; ++i)
    {
        src[static_cast<std::size_t>(i)] = late_value(i, csz, round);
    }
    copy_range_mt(late_array, 0, static_cast<std::size_t>(elements), src.begin());
    long bad = 0;
    for (long i = 0; i < elements; ++i)
    {
        bad += std::as_const(late_array)[i] == src[static_cast<std::size_t>(i)] ? 0 : 1;
    }
    // Twice: motif chunks, then one constant a chunk -- each pass releases every buffer.
    for (long turn = 0; turn < 2; ++turn)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static)
            for (long i = 0; i < elements; ++i)
            {
                late_array[i] = src[static_cast<std::size_t>(i)];
            }
#ifdef __NVCOMPILER // no `masked` in nvc++ 26.3: `master` is the same construct
    #pragma omp master
#else
    #pragma omp masked
#endif
            late_array.compress();
#pragma omp barrier
#pragma omp for schedule(static)
            for (long i = 0; i < elements; ++i)
            {
                late_array[i] = static_cast<int>(i / csz + round + turn);
            }
#ifdef __NVCOMPILER // no `masked` in nvc++ 26.3: `master` is the same construct
    #pragma omp master
#else
    #pragma omp masked
#endif
            late_array.compress();
        }
        end_phase<pattern::Array<int, long>>();
    }
    for (long i = 0; i < elements; ++i)
    {
        bad += std::as_const(late_array)[i] == static_cast<int>(i / csz + round + 1) ? 0 : 1;
    }
    return bad;
}

/// @brief Built before main() and after late_array: destroyed before it, and after the
///        main thread's thread_local objects.
struct LatePass
{
    long elements = 0; ///< elements of late_array; 0: not the child

    ~LatePass()
    {
        if (elements == 0)
        {
            return;
        }
        const auto csz = static_cast<long>(late_array.chunk_size());
        // The pass first, without a forced deferral (a CHUNK_FORCE_DEFER_EVERY build): a
        // chunk with a deferred write is not compressed, and every chunk is counted below.
        test_hooks::force_defer_every = 0;
        // Blocks of the size of the pass's scratch buffer (a chunk's elements), taken now: one
        // that this thread's thread_local destructors have just freed is handed out again here.
        constexpr int                 sentinel = 0x5A5A5A5A;
        std::vector<std::vector<int>> probes(256, std::vector<int>(static_cast<std::size_t>(csz), sentinel));
        for (long i = 0; i < elements; ++i)
        {
            late_array[i] = late_value(i, csz, 1);
        }
        late_array.compress(); // the pass: find_motif()'s scratch, the candidate list
        long bad = 0;
        for (long i = 0; i < elements; ++i)
        {
            bad += std::as_const(late_array)[i] == late_value(i, csz, 1) ? 0 : 1;
        }
        // A probe written by the pass: the pass wrote through a pointer to freed memory.
        for (const auto& probe : probes)
        {
            bad += std::count(probe.begin(), probe.end(), sentinel) == csz ? 0 : 1;
        }
        std::printf("late pass wrong: %ld, materialised: %ld\n", bad,
                    static_cast<long>(late_array.written_chunk_count()));
        std::fflush(stdout);
        if constexpr (test_hooks::force_defer_compiled)
        {
            // Every write deferred: an op and a context each, from this thread's pools.
            const auto before             = test_hooks::forced_deferrals.load();
            test_hooks::force_defer_every = 1;
            for (long i = 0; i < elements; ++i)
            {
                late_array[i] = late_value(i, csz, 2);
            }
            test_hooks::force_defer_every = 0;
            bad                           = test_hooks::forced_deferrals.load() == before ? 1 : 0;
            for (long i = 0; i < elements; ++i)
            {
                bad += std::as_const(late_array)[i] == late_value(i, csz, 2) ? 0 : 1;
            }
            std::printf("late deferred writes wrong: %ld\n", bad);
            std::fflush(stdout);
        }
        // Blocks of every small size, taken now: the freed span buffer and the freed batch
        // are handed out again among them.
        constexpr char                 mark = 0x5A;
        std::vector<std::vector<char>> blocks;
        for (std::size_t bytes = 16; bytes <= 8192; bytes += 16)
        {
            blocks.insert(blocks.end(), 4, std::vector<char>(bytes, mark));
        }
        bad = late_range_and_region(elements, csz, 5);
        for (const auto& block : blocks)
        {
            bad += std::count(block.begin(), block.end(), mark) == static_cast<long>(block.size()) ? 0 : 1;
        }
        // The span buffer has a chunk's size: it may be one of the probes taken first.
        for (const auto& probe : probes)
        {
            bad += std::count(probe.begin(), probe.end(), sentinel) == csz ? 0 : 1;
        }
        std::printf("late range and region wrong: %ld\n", bad);
        std::fflush(stdout);
    }

    LatePass()                           = default;
    LatePass(const LatePass&)            = delete;
    LatePass& operator=(const LatePass&) = delete;
    LatePass(LatePass&&)                 = delete;
    LatePass& operator=(LatePass&&)      = delete;
};
static LatePass late_pass; // NOLINT(cert-err58-cpp)

/// @brief Y, in the child: the array compressed to motifs once in main (this thread's scratch
///        containers now exist), then again by LatePass.
static int late_pass_child()
{
    const auto csz      = static_cast<long>(late_array.chunk_size());
    const long elements = 40 * csz;
    late_array.resize(elements);
    for (long i = 0; i < elements; ++i)
    {
        late_array[i] = late_value(i, csz, 0);
    }
    late_array.compress();
    if constexpr (test_hooks::force_defer_compiled)
    {
        // This thread's op and context pools now exist too: LatePass finds them destroyed.
        pattern::Array<int> warm(csz);
        test_hooks::force_defer_every = 1;
        for (long i = 0; i < csz; ++i)
        {
            warm[i] = late_value(i, csz, 3);
        }
        test_hooks::force_defer_every = 0;
        warm.compress();
    }
    // This thread's span buffer and batch now exist too.
    if (late_range_and_region(elements, csz, 4) != 0)
    {
        return 1;
    }
    late_pass.elements = elements;
    return 0;
}

/// @brief Z (see the file comment).
static void pass_replays_deferred_writes()
{
    if constexpr (test_hooks::force_defer_compiled)
    {
        println("--- pattern::Array<int>  compress() with writes still deferred");
        pattern::Array<int, long> arr;
        const auto                csz      = static_cast<long>(arr.chunk_size());
        const long                elements = 40 * csz;
        arr.resize(elements);
        const auto saved = test_hooks::force_defer_every;
        // The motif registered first, every write on the normal path.
        test_hooks::force_defer_every = 0;
        for (long i = 0; i < elements; ++i)
        {
            arr[i] = late_value(i, csz, 0);
        }
        arr.compress();
        // Then one write in three deferred, from serial code: nothing replays them before the pass.
        const auto before             = test_hooks::forced_deferrals.load();
        test_hooks::force_defer_every = 3;
        for (long i = 0; i < elements; ++i)
        {
            arr[i] = late_value(i, csz, 1);
        }
        test_hooks::force_defer_every = saved;
        expect_true("Z  writes were deferred", test_hooks::forced_deferrals.load() != before);
        arr.compress();
        expect_eq("Z  chunks left materialised", static_cast<long>(arr.written_chunk_count()), 0);
        long bad = 0;
        for (long i = 0; i < elements; ++i)
        {
            bad += std::as_const(arr)[i] == late_value(i, csz, 1) ? 0 : 1;
        }
        expect_eq("Z  wrong values", bad, 0);
    }
}

/// @brief Y (see the file comment).
static void late_pass_survives(const char* self)
{
    println("--- pattern::Array<int>  a pass from a static destructor");
    validation::ProcessOptions opt;
    opt.no_core                           = true;
    const validation::ProcessResult child = validation::run_self(self, {"--late-pass"}, opt);
    expect_true("Y  the child ends normally", child.ok());
    expect_true("Y  the late pass: values right, every chunk a motif",
                child.output.find("late pass wrong: 0, materialised: 0") != std::string::npos);
    if constexpr (test_hooks::force_defer_compiled)
    {
        expect_true("Y  the late deferred writes: values right",
                    child.output.find("late deferred writes wrong: 0") != std::string::npos);
    }
    expect_true("Y  the late bulk copy and the late passes in a region: values right",
                child.output.find("late range and region wrong: 0") != std::string::npos);
}

/// @brief W (see the file comment).
static void raw_store_stopped(const char* self)
{
    println("--- pattern::Array<int>  a raw store into a motif");
    for (const char* const how : {"alloc", "reference", "address"})
    {
        validation::ProcessOptions opt;
        opt.no_core                                = true;
        const validation::ProcessResult child      = validation::run_self(self, {"--raw-store", how}, opt);
        const bool                      in_place   = child.output.find("motifs in place") != std::string::npos;
        const bool                      to_the_end = child.output.find("RAN TO THE END") != std::string::npos;
        if (std::string(how) == "alloc")
        {
            expect_true("W  after alloc_chunk(): its chunk alone changes", child.ok() && to_the_end);
        }
        else
        {
            expect_true(how, in_place && child.stopped() && !to_the_end);
        }
    }
}

/// @brief H (see the file comment): the registry shared with zero_any.
static void shared_registry(long nch)
{
    using Za       = zero_any::Array<int, long>;
    using Pa       = pattern::Array<int, long>;
    using Registry = zero_any::Chunk<int>::Holder::VecHolder;
    const auto csz = static_cast<long>(Za(0).chunk_size());
    const long n   = nch * csz;
    println("--- H  zero_any::Array<int> and pattern::Array<int>: one second-value registry");

    // Chunk j whole at base + j.
    const auto constants = [&](int base)
    {
        std::vector<int> ref(static_cast<std::size_t>(n));
        for (long i = 0; i < n; ++i)
        {
            ref[static_cast<std::size_t>(i)] = base + static_cast<int>(i / csz);
        }
        return ref;
    };
    const auto entries = [] { return static_cast<long>(Registry::count_entries()); };

    Za za(n);
    Pa pa(n);
    write_range(za, constants(1000), 0, n);
    write_range(pa, constants(5000), 0, n);
    expect_eq("both filled: registered values", entries(), 2 * nch);

    write_range(za, constants(2000), 0, n);
    expect_eq("zero_any refilled: reclaim on zero_any frees", static_cast<long>(Za::reclaim_second_values()), nch);
    expect_eq("registered values after", entries(), 2 * nch);

    // The identifiers just freed go to new values: the pattern array must
    // not have lost its own to them.
    write_range(za, constants(3000), 0, n);
    expect_same("pattern values after zero_any's reclaim", pa, constants(5000));
    expect_same("zero_any values", za, constants(3000));

    write_range(pa, constants(6000), 0, n);
    expect_eq("both refilled: reclaim on pattern frees", static_cast<long>(Pa::reclaim_second_values()), 2 * nch);
    write_range(pa, constants(7000), 0, n);
    expect_same("zero_any values after pattern's reclaim", za, constants(3000));
    expect_same("pattern values", pa, constants(7000));
}

template <typename T>
static void pattern_contracts(const char* tname)
{
    using Arr      = pattern::Array<T, long>;
    using Region   = pattern::MotifRegion<T>;
    const auto csz = static_cast<long>(Arr(0).chunk_size());
    println("--- X  {}: install_motif's type, a partial chunk's completion write, reclaim_motifs() in a region", tname);

    // An installed motif chunk is typed as a compressed one is: ConstSlot::motif.
    {
        Arr            arr(3 * csz);
        std::vector<T> vals(static_cast<std::size_t>(csz));
        for (long j = 0; j < csz; ++j)
        {
            vals[static_cast<std::size_t>(j)] = static_cast<T>(10 + (3 * j));
        }
        expect_true("X  install_motif accepted", arr.install_motif(1, vals.data()));
        expect_true("X  the installed chunk's type is motif",
                    Arr::ProxyType::const_slots[arr.array_id_][1] == ConstSlot::motif);
        expect_eq("X  its last element", static_cast<long>(std::as_const(arr)[(2 * csz) - 1]),
                  static_cast<long>(vals.back()));
    }

    // The completion rule on an array's partial last chunk: its last element below
    // size() completes it, the one before does not.
    if (csz >= 8)
    {
        const long n = (2 * csz) + (csz / 2);
        Arr        arr(n);
        expect_true("X  a[size-1] (partial last chunk) is a completion write",
                    arr.element_proxy(n - 1).is_completion_write());
        expect_true("X  a[size-2] is not", !arr.element_proxy(n - 2).is_completion_write());
        expect_true("X  a full chunk's last element still is", arr.element_proxy((2 * csz) - 1).is_completion_write());
        expect_true("X  a full chunk's first element still is", arr.element_proxy(2 * csz).is_completion_write());
    }

    // reclaim_motifs() is a sequential point: refused inside a region, counted.
    {
        const auto        refused_before = static_cast<long>(Region::stats().refused_parallel);
        std::atomic<long> in_region{0};
        std::atomic<long> freed{0};
        pmp::team(pmp::Options{},
                  [&](pmp::Team& team)
                  {
                      team.masked(
                          [&]
                          {
                              in_region.store(CHUNK_PMP_IN_PARALLEL_REGION ? 1 : 0);
                              freed.store(static_cast<long>(Arr::reclaim_motifs()));
                          });
                  });
        if (in_region.load() != 0)
        {
            expect_eq("X  reclaim_motifs() in a region: nothing freed", freed.load(), 0);
            expect_eq("X  the refusal counted", static_cast<long>(Region::stats().refused_parallel) - refused_before,
                      1);
        }
        else
        {
            println("    (no parallel region in this build: the refusal is not exercised)");
        }
    }
}

/// @brief AA: the buffers the motif pass gives back, taken by the next writes.
static void motif_buffer_order()
{
    if constexpr (build_config::threaded)
    {
        if (CHUNK_PMP_MAX_THREADS != 1)
        {
            return; // a list per rank
        }
        using Arr = pattern::Array<int>;
        for (const long chunks : {60L, 6000L}) // compressed at the region's end; by the writes' passes too
        {
            const auto csz = static_cast<long>(Arr(1).chunk_size());
            Arr        arr(static_cast<int>(chunks * csz));
            const auto write = [&](auto value)
            {
                std::vector<int> ref(static_cast<std::size_t>(chunks * csz));
                for (long i = 0; i < chunks * csz; ++i)
                {
                    ref[static_cast<std::size_t>(i)] = value(i / csz, i % csz);
                }
                write_range(arr, ref, 0, chunks * csz);
            };
            const auto noise = [](long c, long j) { return static_cast<int>(((c * 7919) + (j * j * j)) ^ (c * j)); };
            write(noise);
            const auto before = chunk_buffers(arr, chunks);
            write([](long c, long j) { return static_cast<int>((c * 100) + ((j * j) % 13)); });
            long motifs = 0;
            for (long c = 0; c < chunks; ++c)
            {
                motifs += is_motif_chunk(arr, c) ? 1 : 0;
            }
            // The motif is registered at its second sighting: the chunk of the first one keeps its buffer.
            expect_eq("AA: every chunk but the first compressed to a motif", motifs >= chunks - 1, true);
            write(noise);
            const BufferOrder order = compare_buffer_order(before, chunk_buffers(arr, chunks));
            println("--- AA: {} chunks: {} pairs of buffers kept, {} reversed", chunks, order.kept, order.reversed);
            if constexpr (pass_parks_buffers)
            {
                expect_eq("AA: buffers taken back in the order they were in", buffers_in_order(order, chunks - 1),
                          true);
            }
        }
    }
}

/// @brief AB: the probation table, full, admits no motif seen once.
static void probation_collisions()
{
    using Region                 = pattern::MotifRegion<long long>; // a type no other case uses
    constexpr std::size_t  count = 4;
    std::vector<long long> motif(count);
    const auto             admit = [&](long long id, std::uint8_t tag)
    {
        motif = {0, id, id * 3, id ^ 0x55};
        return Region::find_or_admit(motif.data(), count, Region::hash(motif.data(), count), tag) != nullptr;
    };
    // 2^18 motifs, all different, each from another chunk than the one before: four per entry.
    // With 8 check bits about 800 were registered; with 24, one run in 80 would register one, and
    // the hashes are the same at every run.
    long admitted = 0;
    for (long long id = 1; id <= (1LL << 18); ++id)
    {
        admitted += admit(id, static_cast<std::uint8_t>(1 + (id % 255))) ? 1 : 0;
    }
    expect_eq("AB: motifs seen once registered", admitted, 0);
    expect_eq("AB: entries", static_cast<long>(Region::entries()), 0);

    // The rule itself: not the same chunk again, but another one.
    expect_true("AB: first sighting refused", !admit(-7, 1));
    expect_true("AB: the same chunk again refused", !admit(-7, 1));
    expect_true("AB: another chunk admitted", admit(-7, 2));
}

int run(int argc, char** argv)
{
    Runtime::init(true);

    if (argc > 1 && std::string(argv[1]) == "--late-pass")
    {
        return late_pass_child();
    }
    if (argc > 2 && std::string(argv[1]) == "--raw-store")
    {
        return raw_store_child(argv[2]);
    }

    const long nch = argc > 1 ? shrink_array::arg_number<long>(argv[1], 64, "chunks") : 64;
    println("=== pattern_validation  chunks={}  threads={} ===", nch, CHUNK_PMP_MAX_THREADS);

    {
        // Copy-list-initialisation, as for a std::vector: the constructor is not explicit.
        pattern::Array listed = {1, 2, 3};
        expect_eq("a = {1, 2, 3}: size", listed.size(), 3);
        expect_eq("a = {1, 2, 3}: a[1]", static_cast<int>(listed[1]), 2);
    }

    against_zero_any<int>("int", nch);
    // long: a motif chunk keeps its offset in the second-value slot, which
    // CHUNK_SECOND_VALUE_INDEXED turns into a 4-byte identifier for a type
    // wider than 4 bytes -- pattern::Chunk refuses such a type (pattern_chunk.h).
    if constexpr (!SecondValueTraits<long>::indexed)
    {
        against_zero_any<long>("long", nch);
        motif_state<long>("long", nch);
        motif_compression<long>("long", nch);
        advisor_agrees<long>("long", nch);
        advisor_motif_forecast<long>("long", nch < 2048 ? 2048 : nch);
    }
    else
    {
        println("--- long skipped: CHUNK_SECOND_VALUE_INDEXED (pattern::Array holds types of at most 4 bytes there)");
    }
    against_zero_any<unsigned>("unsigned", nch);
    against_zero_any<short>("short", nch);
    shared_registry(nch / 4 > 0 ? nch / 4 : 1);
    motif_state<int>("int", nch);
    motif_state<unsigned>("unsigned", nch);
    motif_state<short>("short", nch);
    fill_over_motifs<int>("int", nch);
    fill_over_motifs<short>("short", nch);
    motif_compression<int>("int", nch);
    motif_compression<unsigned>("unsigned", nch);
    motif_compression<short>("short", nch);
    bulk_motifs<int>("int", nch);
    bulk_motifs<short>("short", nch);
    advisor_agrees<int>("int", nch);
    advisor_motif_forecast<int>("int", nch < 2048 ? 2048 : nch);
    motif_region_full<unsigned short>("unsigned short");
    pattern_contracts<int>("int");
    motif_buffer_order();
    probation_collisions();
    pass_replays_deferred_writes();
    late_pass_survives(argv[0]);
    if constexpr (build_config::any_check)
    {
        raw_store_stopped(argv[0]);
    }

    release_chunk_pools();
    Runtime::shutdown();

    println("\n{}", fails == 0 ? "=== PATTERN OK ===" : "=== PATTERN FAILURES ===");
    return fails == 0 ? 0 : 1;
}

} // namespace validation::pattern_validation
