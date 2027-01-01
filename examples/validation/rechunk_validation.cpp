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

// ============================================================================
// Re-chunk validation harness: each case serially, then in parallel regions (--mode).
// Variant-agnostic: tests zero / zero_or_value / zero_any depending on the
// compile-time macro (CHUNK_VARIANT_ZERO*), like shrink_bench.cpp.
// ============================================================================
//
// Proves CONTENT INVARIANCE and, on failure, LOCATES the cause:
//   - first checks that the SNAPSHOT (read at the old geometry) is correct;
//   - traces the geometry before/after;
//   - shows the first mismatches along with the corresponding chunk boundary.
//
// The variant is selected by the macro passed by CMake (one executable per
// variant, linked against the matching dyn lib: chunk_zero_or_value_dyn / chunk_zero_any_dyn /
// chunk_zero_dyn). No std::vector fallback: re-chunk is specific to the chunked
// variants, hence the static_assert.
//
// zero_or_value: the compression-candidate lists are indexed by second value
// (zero_or_value_candidates_map_thr[thr][second_value]). create() installs the
// T{} key's lists (register_no_second_value_key, threaded builds) and
// set_second_value() installs its value's lists. Each case declares a second
// value present in its data, as the bench does through maybe_set_second_value,
// so the second-value compression is exercised. zero_any / zero: no-op.
//
// Compile NON-OMP (or OMP), dyn, check. Exit 0 = every invariant holds.
//
// Each case runs twice by default (--mode both): serially, then with its writes
// and checks in parallel regions (--mode parallel) -- the candidate lists per
// rank, the deferred path and the ambient chunk size of worker threads around a
// re-chunk, which the serial pass never reaches.
// rechunk_to() itself is always called outside any region.
//
//   rechunk_validation [N [target [rounds]]] [--case NAME] [--mode serial|parallel|both] [--list]
//
// --case runs one case: CMake registers one test per case, so `ctest -j`
// spreads them over the cores (the cases share global re-chunk state -- the
// ambient chunk size, the registries -- so they run in separate processes,
// never side by side in one).

#include <algorithm>   // std::min
#include <cstdio>      // std::fprintf, stderr
#include <cstring>     // std::strcmp
#include <expected>    // std::expected (the try_ forms' refusals)
#include <functional>  // std::copyable_function
#include <limits>      // std::numeric_limits (index-split)
#include <memory>      // std::make_unique (the reference values)
#include <string>      // std::string
#include <vector>      // std::vector
#include <cmath>       // std::floor, std::sin
#include <type_traits> // std::is_same_v
#include <utility>     // std::pair (try_set_active_chunk_size's cases), std::cmp_not_equal

#include "chunk/internal/chunk_traits.h"      // forward decls + default IntType = int
#include "chunk/runtime.h"                    // Runtime::register_chunk_size, init
#include "chunk/internal/chunk_size_policy.h" // set_active_chunk_size, set_thread_chunk_size
#include "chunk/config.h"                     // chunk_config::use_zero*
#include "chunk/range_ops.h"                  // fill_range / copy_range
#include "chunk/phases.h"                     // finalize_parallel_phase (compression backlog drain)
#include "chunk/internal/env_parse.h"         // env_number / arg_number (checked, not atoi)
#include "chunk/print.h"                      // shrink_array::println

using namespace shrink_array;

#include "chunk/internal/zero_chunk.h" // release_chunk_pools
#include "validation_harness.h"        // run() is called by validation_driver.cpp
#include "validation_variant.h"        // Array, variant_name

namespace validation::rechunk_validation
{

namespace
{

// ── Compression backlog drain ────────────────────────────────────────────────
// A write only QUEUES its chunk as a compression candidate; the queue is
// drained at phase boundaries. When OMPT is compiled in, its callbacks do it;
// otherwise the application must, which is what shrink_bench.cpp does around
// each of its parallel phases.
//
// The serial passes open no parallel region, so the backlog is drained here,
// after each pass (and after each parallel pass, as shrink_bench.cpp does):
// otherwise the all-zero chunks stay materialised until compress_int() finds
// and folds them, and the incremental compression goes untested past the first
// round. A serial build's finalize_parallel_phase() drains the zero_any
// family's backlog too; skipped under OMPT, whose callbacks already drain.
void drain_compression_backlog()
{
    if constexpr (build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    pass_of_aggressive_mode();
}

// ── Serial or parallel passes ────────────────────────────────────────────────
bool g_parallel = false; ///< --mode: the pass being run

/// @brief @p func(i) for i in [0, @p count): a plain loop, or a work-shared parallel
///        region (static schedule) followed by the phase-end drain.
template <typename F>
void for_each_index(long count, F&& func)
{
    if (!g_parallel)
    {
        for (long i = 0; i < count; ++i)
        {
            func(i);
        }
        return;
    }
#pragma omp parallel
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            shrink_array::begin_parallel_phase();
        }
#pragma omp for schedule(static)
        for (long i = 0; i < count; ++i)
        {
            func(i);
        }
    }
    drain_compression_backlog();
}

/// @brief How many i in [0, @p nindex) satisfy @p bad(i) -- the checks, in the same
///        serial or parallel pass. Details are then printed by a serial scan.
template <typename F>
long count_if_index(long nindex, F&& bad)
{
    long count = 0;
    if (!g_parallel)
    {
        for (long i = 0; i < nindex; ++i)
        {
            count += bad(i) ? 1 : 0;
        }
        return count;
    }
#pragma omp parallel reduction(+ : count)
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            shrink_array::begin_parallel_phase();
        }
#pragma omp for schedule(static)
        for (long i = 0; i < nindex; ++i)
        {
            count += bad(i) ? 1 : 0;
        }
    }
    drain_compression_backlog();
    return count;
}

/// @brief The case label with the pass it runs in.
std::string pass_label(const char* label)
{
    return std::string(label) + (g_parallel ? "@par" : "@ser");
}

} // namespace

// --- Active variant selection (same shape as shrink_bench.cpp) -------
static_assert(chunk_config::use_zero || chunk_config::use_zero_or_value || chunk_config::use_zero_any,
              "rechunk_validation must be built with CHUNK_VARIANT_ZERO, _ZERO_OR_VALUE or _ZERO_ANY "
              "(re-chunk is chunk-only; no std::vector fallback here)");

// set_second_value only exists on zero_or_value / zero_any: no-op elsewhere. It
// installs the value's candidate lists on zero_or_value (see the top of the file) and
// exercises the second-value path (second_value preservation + second_value_buffers
// queue on growth, for zero_or_value).
template <typename Arr, typename Val>
void maybe_set_second_value(Arr& arr, const Val& value)
{
    // bool's second value is true, always: zero_or_value warns on the call.
    if constexpr (!std::is_same_v<Val, bool> && requires(Arr probe) { probe.set_second_value(value); })
    {
        arr.set_second_value(value);
    }
}

// sv_value: the value declared as second_value. Choosing a value present in
// the data makes second-value compression actually kick in (a stronger test); any
// value installs its candidate lists on zero_or_value.
template <typename T>
int check_invariance(const char* label,
                     long        count,
                     unsigned    new_size,
                     T (*gen)(long),
                     T   sv_value    = T(1),
                     int post_rounds = 0)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    // A serial build's "parallel" pass differs from the serial one before the
    // re-chunk alone (the candidates drained after the fill). Its rewrite rounds
    // are the serial pass's: one is enough.
    if (!build_config::threaded && g_parallel)
    {
        post_rounds = std::min(post_rounds, 1);
    }

    Array<T> arr(count);
    maybe_set_second_value(arr, sv_value); // no-op on zero; on zero_or_value, the value the chunks compress to

    fprintf(stderr, "[%s/%s] arr built: chunk_size=%u (g_active should be 512)\n", variant_name(), label,
            arr.chunk_size());

    // Not std::vector<T>: for T = bool that is a bit vector, and the parallel
    // fill below (and the post_rounds rewrite) would have two threads
    // read-modify-write the same 64-bit word where their static blocks meet,
    // losing bits -- a wrong reference, reported as PRE-FAIL mismatches.
    const auto ref = std::make_unique<T[]>(static_cast<std::size_t>(count));
    for_each_index(count,
                   [&](long i)
                   {
                       const T value = gen(i);
                       arr[i]        = value;
                       ref[i]        = value;
                   });

    const unsigned old_size = arr.chunk_size();

    // (a) pre-rechunk DIAGNOSTIC: is the content read at the old geometry correct?
    const long pre_bad   = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
    long       pre_first = -1;
    for (long i = 0; pre_bad && pre_first < 0 && i < count; ++i)
    {
        if (arr[i] != ref[i])
        {
            pre_first = i;
        }
    }
    if (pre_bad)
    {
        println("[{}/{}] PRE-FAIL: {} mismatches BEFORE rechunk (setup/read bug, not rechunk); "
                "first at i={} (chunk #{}, offset {}) got={:g} expected={:g}",
                variant_name(), label, pre_bad, pre_first, pre_first / (long)old_size, pre_first % (long)old_size,
                (double)arr[pre_first], (double)ref[pre_first]);
        return 1;
    }

    arr.rechunk_to(new_size);
    const unsigned got_size = arr.chunk_size();

    if (got_size != new_size)
    {
        println("[{}/{}] FAIL: geometry {} -> {} (expected {})", variant_name(), label, old_size, got_size, new_size);
        return 1;
    }
    if ((long)arr.size() != count)
    {
        println("[{}/{}] FAIL: size {} -> {}", variant_name(), label, count, (long)arr.size());
        return 1;
    }
    const long mismatches = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
    long       first      = -1;
    for (long i = 0, shown = 0; mismatches && shown < 5 && i < count; ++i)
    {
        if (arr[i] != ref[i])
        {
            if (first < 0)
            {
                first = i;
            }
            println("[{}/{}] MISMATCH i={} got={:.17g} exp={:.17g} (new-chunk #{}, offset {})", variant_name(), label,
                    i, (double)arr[i], (double)ref[i], i / (long)new_size, i % (long)new_size);
            ++shown;
        }
    }
    if (mismatches)
    {
        println("[{}/{}] FAIL: {}/{} mismatches after rechunk {}->{} (first at i={})", variant_name(), label,
                mismatches, count, old_size, new_size, first);
        return 1;
    }
    // ── POST-RECHUNK PHASE: writes and compression on the freshly re-chunked
    //    geometry. Each round overwrites with changing data, forces a compression
    //    pass, and re-checks invariance against the ground-truth ref.
    for (int round = 0; round < post_rounds; ++round)
    {
        for_each_index(count,
                       [&](long i)
                       {
                           const T value = gen(i + ((long)round * 7919));
                           arr[i]        = value;
                           ref[i]        = value;
                       });
        // Hand the queued candidates to the compression pass before asking for
        // the result -- see drain_compression_backlog() above.
        drain_compression_backlog();
        // compress_int signature differs across variants: zero takes a
        // verbose bool; zero_or_value / zero_any take none.
        if constexpr (requires { arr.compress_int(false); })
        {
            arr.compress_int(false);
        }
        else
        {
            arr.compress_int();
        }
        const long bad    = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
        long       firstb = -1;
        for (long i = 0; bad && firstb < 0 && i < count; ++i)
        {
            if (arr[i] != ref[i])
            {
                firstb = i;
            }
        }
        if (bad)
        {
            println("[{}/{}] POST-FAIL round {}: {}/{} mismatches after compress (first i={}, new-chunk #{} off {})",
                    variant_name(), label, round, bad, count, firstb, firstb / (long)new_size, firstb % (long)new_size);
            return 1;
        }
    }
    println("[{}/{}] OK: {} elements invariant, geometry {}->{} (second_value={:.17g}){}", variant_name(), label, count,
            old_size, new_size, (double)sv_value, post_rounds ? " [+post-rechunk compress rounds]" : "");
    return 0;
}

// ── COEXISTENCE CASE ─────────────────────────────────────────────────────────
// Every check above has ONE array at a time, so all live arrays share a single
// geometry. A program whose advisor re-chunks some arrays and leaves the others
// at the original size has arrays of DIFFERENT geometries alive and written to
// in the same loop. Here: two arrays, one re-chunked and one left alone, written
// alternately.
template <typename T>
int check_coexistence(const char* label, long count, unsigned moved_size, int rounds)
{
    using Arr = Array<T>;

    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    // `fixed` first: it takes the lower registry index (array_id), so a re-chunk
    // of `moved` whose teardown released the wrong row of the per-type flag
    // table would pull it from under `fixed` -- the writes below then fault.
    Arr fixed(static_cast<int>(count)); // stays at the ambient geometry
    Arr moved(static_cast<int>(count)); // will be re-chunked

    for_each_index(count,
                   [&](long i)
                   {
                       moved[i] = static_cast<T>((i % 7) ? 0 : i);
                       fixed[i] = static_cast<T>((i % 5) ? 0 : i);
                   });

    moved.rechunk_to(moved_size);

    // Alternate writes between the two geometries, the way the bench's loop does.
    for (int r = 0; r < rounds; ++r)
    {
        for_each_index(count,
                       [&](long i)
                       {
                           moved[i] = static_cast<T>((i + r) % 11 ? 0 : (i + r));
                           fixed[i] = static_cast<T>((i + r) % 13 ? 0 : (i + r));
                       });
    }

    // Verify both arrays still read back what was last written.
    const int  last_round = rounds - 1;
    const long nbad       = count_if_index(
        count,
        [&](long i)
        {
            return !(static_cast<T>(moved[i]) == static_cast<T>((i + last_round) % 11 ? 0 : (i + last_round))) ||
                   !(static_cast<T>(fixed[i]) == static_cast<T>((i + last_round) % 13 ? 0 : (i + last_round)));
        });
    int bad = 0;
    for (long i = 0; nbad && i < count && bad < 5; ++i)
    {
        const T em = static_cast<T>((i + last_round) % 11 ? 0 : (i + last_round));
        const T ef = static_cast<T>((i + last_round) % 13 ? 0 : (i + last_round));
        if (!(static_cast<T>(moved[i]) == em) || !(static_cast<T>(fixed[i]) == ef))
        {
            println("[{}/{}] MISMATCH at {}: moved={:g} exp {:g} | fixed={:g} exp {:g}", variant_name(), label, i,
                    (double)static_cast<T>(moved[i]), (double)em, (double)static_cast<T>(fixed[i]), (double)ef);
            ++bad;
        }
    }
    if (!bad)
    {
        println("[{}/{}] OK: {} elements, geometries {} and ambient coexisting", variant_name(), label, count,
                moved_size);
    }
    return bad ? 1 : 0;
}

// ── RANGE OPS ────────────────────────────────────────────────────────────────
// fill_range / copy_range take one decision per CHUNK where operator[] takes one
// per element. Correctness is checked against the element-by-element path on the
// SAME data, so any divergence -- a stale zero counter, a chunk wrongly left
// constant, a boundary off by one -- shows up as a mismatch rather than as a
// slow drift noticed three compression passes later.
template <typename T>
int check_range_ops(const char* label, long count)
{
    using Arr = Array<T>;

    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    Arr via_range(static_cast<int>(count));
    Arr via_elem(static_cast<int>(count));

    const auto expected = [](long i) -> T
    {
        // Long constant runs (so chunks really do compress) with scattered
        // non-constant values, which is what makes the two paths diverge if the
        // bookkeeping is wrong.
        if ((i / 100) % 3 == 0)
        {
            return static_cast<T>(0);
        }
        if ((i % 37) == 0)
        {
            return static_cast<T>(i % 1000);
        }
        return static_cast<T>(0);
    };

    // 1) whole-array zero fill: the case where a correct implementation must
    //    allocate NOTHING (every chunk set constant outright).
    shrink_array::fill_range(via_range, 0, static_cast<std::size_t>(count), static_cast<T>(0));
    for (long i = 0; i < count; ++i)
    {
        via_elem[i] = static_cast<T>(0);
    }

    // 2) scattered writes, both paths identical
    for (long i = 0; i < count; ++i)
    {
        const T want = expected(i);
        if (!(want == static_cast<T>(0)))
        {
            via_range[i] = want;
            via_elem[i]  = want;
        }
    }

    // 3) partial fills straddling chunk boundaries, deliberately unaligned
    const unsigned chunk_sz = via_range.chunk_size();
    for (const long off : {1L, (long)chunk_sz - 1, (long)chunk_sz + 1, (long)(2 * chunk_sz) + 3})
    {
        const auto a0 = static_cast<std::size_t>(off);
        const auto b0 = static_cast<std::size_t>(off) + (5 * static_cast<std::size_t>(chunk_sz)) + 7;
        if (b0 >= static_cast<std::size_t>(count))
        {
            continue;
        }
        shrink_array::fill_range(via_range, a0, b0, static_cast<T>(7));
        for (std::size_t i = a0; i < b0; ++i)
        {
            via_elem[static_cast<long>(i)] = static_cast<T>(7);
        }
    }

    // 4) copy_range from a plain vector -- the generic/overloaded pair in use
    std::vector<T> src(static_cast<std::size_t>(count));
    for (long i = 0; i < count; ++i)
    {
        src[static_cast<std::size_t>(i)] = static_cast<T>((i % 11) ? 0 : i);
    }
    const std::size_t ca = 3;
    const std::size_t cb = static_cast<std::size_t>(count) - 3;
    shrink_array::copy_range(via_range, ca, cb, src.begin() + 0);
    for (std::size_t i = ca; i < cb; ++i)
    {
        via_elem[static_cast<long>(i)] = src[i - ca];
    }

    const long nbad =
        count_if_index(count, [&](long i) { return !(static_cast<T>(via_range[i]) == static_cast<T>(via_elem[i])); });
    int bad = 0;
    for (long i = 0; nbad && i < count && bad < 5; ++i)
    {
        const T got  = static_cast<T>(via_range[i]);
        const T want = static_cast<T>(via_elem[i]);
        if (!(got == want))
        {
            println("[{}/{}] MISMATCH at {}: range={:g} element={:g}", variant_name(), label, i, (double)got,
                    (double)want);
            ++bad;
        }
    }
    if (!bad)
    {
        println("[{}/{}] OK: {} elements, range ops match the element path", variant_name(), label, count);
    }
    return bad ? 1 : 0;
}

/// @brief A re-chunk keeps the capacity a reserve() gave an array that holds elements -- to a
///        larger chunk size, then to a smaller one -- and its elements; the array then grows
///        up to that capacity.
int check_reserved_capacity(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    const long    count    = 1000;
    const long    reserved = 1000000;
    Array<double> arr;
    arr.reserve(static_cast<int>(reserved));
    for (long i = 0; i < count; ++i)
    {
        arr.push_back(static_cast<double>(i % 7));
    }
    const unsigned start = arr.chunk_size();
    int            bad   = 0;
    for (const unsigned to : {start * 2U, start / 2U})
    {
        const auto before = arr.capacity();
        arr.rechunk_to(to);
        const long mism = count_if_index(count, [&](long i) { return arr[i] != static_cast<double>(i % 7); });
        if (arr.chunk_size() != to || arr.capacity() < static_cast<std::size_t>(reserved) ||
            std::cmp_not_equal(arr.size(), count) || mism != 0)
        {
            println("[{}/{}] FAIL: re-chunk to {}: chunk size {}, capacity {} -> {} (reserved {}), size {}, {} "
                    "element(s) changed",
                    variant_name(), label, to, arr.chunk_size(), before, arr.capacity(), reserved, arr.size(), mism);
            ++bad;
        }
    }
    arr.resize(static_cast<int>(reserved));
    arr[static_cast<int>(reserved) - 1] = 3.;
    const long mism = count_if_index(count, [&](long i) { return arr[i] != static_cast<double>(i % 7); });
    if (mism != 0 || static_cast<double>(arr[static_cast<int>(reserved) - 1]) != 3.)
    {
        println("[{}/{}] FAIL: grown to the reserved capacity: {} element(s) changed", variant_name(), label, mism);
        ++bad;
    }
    if (!bad)
    {
        println("[{}/{}] OK: capacity {} kept across two re-chunks of {} elements", variant_name(), label, reserved,
                count);
    }
    return bad ? 1 : 0;
}

/// @brief A size that is neither a power of two nor a multiple of 64 (48, 96,
///        3, S + 1) is refused -- by rechunk_to() on a filled array and on an
///        empty one, and by set_chunk_size() -- and so is set_chunk_size() of a
///        VALID other size on the filled array (it would remap the indices
///        without moving the elements), and, on the empty array,
///        a valid size wider than const_buffer_size (it would read the shared
///        constant buffers out of bounds); geometry, content and the ambient
///        size stay as they were. An accepted size is that array's only. A legal re-chunk must still work afterwards.
int check_non_pow2_refused(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    const long          count = 100000;
    Array<double>       arr(count);
    std::vector<double> ref(count);
    maybe_set_second_value(arr, 1.0);
    for_each_index(count,
                   [&](long i)
                   {
                       const double value = double((i / 700) % 3);
                       arr[i]             = value;
                       ref[i]             = value;
                   });
    const unsigned old_size = arr.chunk_size();
    const unsigned ambient  = active_chunk_size();

    int bad = 0;
    for (const unsigned new_size : {48u, 96u, 3u, old_size + 1u})
    {
        arr.rechunk_to(new_size);
        if (arr.chunk_size() != old_size)
        {
            println("[{}/{}] FAIL: rechunk_to({}) applied: geometry {} -> {}", variant_name(), label, new_size,
                    old_size, arr.chunk_size());
            ++bad;
        }
    }
    // A valid size, but the array has chunks: refused (rechunk_to() moves the
    // elements; set_chunk_size() would only remap the indices, and make it the
    // ambient size).
    for (const unsigned new_size : {old_size * 2u, old_size / 2u})
    {
        arr.set_chunk_size(new_size);
        if (arr.chunk_size() != old_size)
        {
            println("[{}/{}] FAIL: set_chunk_size({}) on a filled array applied: geometry {} -> {}", variant_name(),
                    label, new_size, old_size, arr.chunk_size());
            ++bad;
        }
    }
    const long mism = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
    if (mism)
    {
        println("[{}/{}] FAIL: {} element(s) changed by the refused re-chunks", variant_name(), label, mism);
        ++bad;
    }

    // The try_ forms say why, and change nothing either.
    const auto expect_refused = [&](const char* what, std::expected<void, ChunkSizeError> got, ChunkSizeError want)
    {
        if (got || got.error() != want)
        {
            println("[{}/{}] FAIL: {}: {}, expected refused ({})", variant_name(), label, what,
                    got ? "accepted" : to_string(got.error()), to_string(want));
            ++bad;
        }
    };
    expect_refused("try_rechunk_to(48)", arr.try_rechunk_to(48u), ChunkSizeError::not_pow2_or_x64);
    expect_refused("try_rechunk_to(0)", arr.try_rechunk_to(0u), ChunkSizeError::not_pow2_or_x64);
    expect_refused("try_rechunk_to(2 * const_buffer_size)", arr.try_rechunk_to(2u * const_buffer_size),
                   ChunkSizeError::exceeds_buffer);
    if (!arr.try_rechunk_to(old_size))
    {
        println("[{}/{}] FAIL: try_rechunk_to(the current size) refused", variant_name(), label);
        ++bad;
    }
    if (arr.chunk_size() != old_size)
    {
        println("[{}/{}] FAIL: try_rechunk_to moved the geometry {} -> {}", variant_name(), label, old_size,
                arr.chunk_size());
        ++bad;
    }

    Array<double>  empty(0);
    const unsigned e0 = empty.chunk_size();
    empty.rechunk_to(48u);
    empty.set_chunk_size(96u);
    expect_refused("empty.try_set_chunk_size(96)", empty.try_set_chunk_size(96u), ChunkSizeError::not_pow2_or_x64);
    expect_refused("empty.try_set_chunk_size(2 * const_buffer_size)", empty.try_set_chunk_size(2u * const_buffer_size),
                   ChunkSizeError::exceeds_buffer);
    empty.rechunk_to(2u * const_buffer_size);
    empty.set_chunk_size(2u * const_buffer_size);
    if (empty.chunk_size() != e0)
    {
        println("[{}/{}] FAIL: empty array: geometry {} -> {}", variant_name(), label, e0, empty.chunk_size());
        ++bad;
    }
    if (active_chunk_size() != ambient)
    {
        println("[{}/{}] FAIL: ambient size {} -> {}", variant_name(), label, ambient, active_chunk_size());
        ++bad;
    }

    // Accepted on an empty array: that array's geometry, and no other's.
    empty.set_chunk_size(old_size * 2u);
    const Array<double> later(10);
    if (empty.chunk_size() != old_size * 2u || active_chunk_size() != ambient || later.chunk_size() != ambient)
    {
        println("[{}/{}] FAIL: set_chunk_size({}) on an empty array: its geometry {}, ambient size {} -> {}, a later "
                "array's {}",
                variant_name(), label, old_size * 2u, empty.chunk_size(), ambient, active_chunk_size(),
                later.chunk_size());
        ++bad;
    }

    // The refusals left the array usable: a legal re-chunk, content intact.
    arr.rechunk_to(old_size * 2u);
    const long after = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
    if (arr.chunk_size() != old_size * 2u || after)
    {
        println("[{}/{}] FAIL: legal rechunk_to({}) afterwards: geometry {}, {} mismatch(es)", variant_name(), label,
                old_size * 2u, arr.chunk_size(), after);
        ++bad;
    }
    // Back to the case's start geometry for the next pass.
    set_active_chunk_size(ambient);
    set_thread_chunk_size(ambient);

    if (!bad)
    {
        println("[{}/{}] OK: 48/96/3/{} refused (filled and empty arrays, try_ forms with their reason), {} on "
                "the empty one, content and geometry kept, {} -> {} still works",
                variant_name(), label, old_size + 1u, 2u * const_buffer_size, old_size, old_size * 2u);
    }
    return bad ? 1 : 0;
}

/// @brief rechunk_to() on an EMPTY array changes that array's geometry and no
///        other: the active size is the one it found, an array built
///        afterwards is born at it, and the empty
///        one, resized and filled, keeps the size it was given and reads back.
int check_empty_rechunk_ambient(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    const unsigned ambient = active_chunk_size();
    const unsigned target  = ambient * 2u;
    int            bad     = 0;

    Array<double> empty(0);
    empty.rechunk_to(target);
    if (empty.chunk_size() != target)
    {
        println("[{}/{}] FAIL: empty array: rechunk_to({}) not applied (geometry {})", variant_name(), label, target,
                empty.chunk_size());
        ++bad;
    }
    if (active_chunk_size() != ambient)
    {
        println("[{}/{}] FAIL: active size {} -> {}", variant_name(), label, ambient, active_chunk_size());
        ++bad;
    }
    {
        Array<double> later(1000);
        if (later.chunk_size() != ambient)
        {
            println("[{}/{}] FAIL: an array built afterwards is born at {} (ambient {})", variant_name(), label,
                    later.chunk_size(), ambient);
            ++bad;
        }
    }

    const long count = 50000;
    if constexpr (requires { empty.resize(count); })
    {
        empty.resize(count);
    }
    else
    {
        empty.resize(count, 0.0);
    }
    maybe_set_second_value(empty, 1.0);
    for_each_index(count, [&](long i) { empty[i] = double((i / 300) % 4); });
    const long mism = count_if_index(count, [&](long i) { return empty[i] != double((i / 300) % 4); });
    if (empty.chunk_size() != target || mism)
    {
        println("[{}/{}] FAIL: the empty array resized and filled: geometry {} (expect {}), {} mismatch(es)",
                variant_name(), label, empty.chunk_size(), target, mism);
        ++bad;
    }
    // Back to the case's start geometry for the next pass (the writes above made
    // `target` this thread's size, as any write does for its array).
    set_active_chunk_size(ambient);
    set_thread_chunk_size(ambient);
    if (!bad)
    {
        println("[{}/{}] OK: empty array re-chunked {} -> {}, ambient kept, a later array born at {}, the empty one "
                "filled at {}",
                variant_name(), label, ambient, target, ambient, target);
    }
    return bad ? 1 : 0;
}

/// @brief At the largest chunk of the build (const_buffer_size), chunks written with
///        varied values then zeroed, or set to the second value, compress again.
///        The per-chunk counters of the serial builds must hold that size
///        (CounterValueT), 65536 and more with CHUNK_DYN_MAX_SIZE.
int check_max_size(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    constexpr long chunks = 4;
    const long     count  = chunks * static_cast<long>(const_buffer_size);
    Array<double>  arr(count);
    maybe_set_second_value(arr, 2.0);
    arr.rechunk_to(const_buffer_size);
    int bad = 0;
    if (arr.chunk_size() != const_buffer_size)
    {
        println("[{}/{}] FAIL: geometry {} (expect {})", variant_name(), label, arr.chunk_size(), const_buffer_size);
        return 1;
    }
    // One thread per chunk at most: a chunk shared by two writers may wait for a later pass.
    const auto write = [&](auto&& value)
    {
        for_each_index(chunks,
                       [&](long c)
                       {
                           const long first = c * static_cast<long>(const_buffer_size);
                           for (long i = first; i < first + static_cast<long>(const_buffer_size); ++i)
                           {
                               arr[i] = value(i);
                           }
                       });
        drain_compression_backlog();
        // OMPT: the phase ends at a region's end, and the serial pass opens none --
        // the check's written_chunk_count() would count before its own region's end
        // compresses. An empty phase closes the one these writes opened.
        if constexpr (build_config::threaded && !build_config::needs_explicit_phases)
        {
            if (!g_parallel)
            {
                shrink_array::parallel_phase([] {});
            }
        }
        if constexpr (!build_config::threaded)
        {
            shrink_array::finalize_parallel_phase(); // serial zero_any: its queue
        }
        pass_of_aggressive_mode();
    };
    const auto check = [&](const char* what, long want, auto&& value)
    {
        const long written = arr.written_chunk_count();
        const long mism    = count_if_index(count, [&](long i) { return arr[i] != value(i); });
        if (written != want || mism != 0)
        {
            println("[{}/{}] FAIL: {}: {} chunk(s) materialised (expect {}), {} mismatch(es)", variant_name(), label,
                    what, written, want, mism);
            ++bad;
        }
    };
    const auto varied = [](long i) { return 3.0 + static_cast<double>(i % 7); };
    const auto zero   = [](long) { return 0.0; };
    const auto second = [](long) { return 2.0; };
    write(varied);
    check("varied", chunks, varied);
    write(zero);
    check("zeroed", 0, zero);
    write(varied);
    write(second);
    check("second value", chunk_config::use_zero ? chunks : 0, second);
    if (bad == 0)
    {
        println("[{}/{}] OK: {} chunks of {} elements compressed again", variant_name(), label, chunks,
                const_buffer_size);
    }
    return bad != 0 ? 1 : 0;
}

/// @brief set_active_chunk_size() refuses, in every build, a size that is not
///        a chunk geometry (0: the next DynamicChunkSize divided by 0; 100)
///        or wider than const_buffer_size: the active size is kept, and an
///        array born afterwards has it.
int check_active_size_refused(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();
    const unsigned ambient  = active_chunk_size();

    int bad = 0;
    for (const unsigned new_size : {0u, 100u, 2u * const_buffer_size})
    {
        set_active_chunk_size(new_size);
        if (active_chunk_size() != ambient)
        {
            println("[{}/{}] FAIL: set_active_chunk_size({}) accepted: active size {}", variant_name(), label, new_size,
                    active_chunk_size());
            ++bad;
            set_active_chunk_size(ambient);
        }
    }
    // try_set_active_chunk_size() says why.
    const std::pair<unsigned, ChunkSizeError> tries[] = {{0u, ChunkSizeError::not_pow2_or_x64},
                                                         {100u, ChunkSizeError::not_pow2_or_x64},
                                                         {2u * const_buffer_size, ChunkSizeError::exceeds_buffer}};
    for (const auto& [s, want] : tries)
    {
        const auto got = try_set_active_chunk_size(s);
        if (got || got.error() != want || active_chunk_size() != ambient)
        {
            println("[{}/{}] FAIL: try_set_active_chunk_size({}): {}, expected refused ({}); active size {}",
                    variant_name(), label, s, got ? "accepted" : to_string(got.error()), to_string(want),
                    active_chunk_size());
            ++bad;
            set_active_chunk_size(ambient);
        }
    }
    Array<double> arr(1000);
    if (arr.chunk_size() != ambient)
    {
        println("[{}/{}] FAIL: array born at {}, not {}", variant_name(), label, arr.chunk_size(), ambient);
        ++bad;
    }

    if (!bad)
    {
        println("[{}/{}] OK: set_active_chunk_size(0 / 100 / {}) refused, {} kept", variant_name(), label,
                2u * const_buffer_size, ambient);
    }
    return bad ? 1 : 0;
}

/// @brief The index split of the run-time geometry (DynamicChunkSize::chunk_of
///        / offset_of: a shift and a mask for a power of two, a magic-number
///        multiplication otherwise) equals i / S and i % S, for every valid
///        size up to 4096 and 32- and 64-bit indexes.
int check_index_split(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();
    const unsigned ambient  = active_chunk_size();

    long bad   = 0;
    long count = 0;
    for (unsigned d = 32; d <= 4096; d += (d < 64 ? 32 : 64))
    {
        if (!is_valid_chunk_size(d))
        {
            continue;
        }
        DynamicChunkSize policy;
        policy.set_size(d);
        const auto one = [&](auto i)
        {
            using I = decltype(i);
            ++count;
            if (policy.chunk_of(i) != static_cast<I>(i / static_cast<I>(d)) ||
                policy.offset_of(i) != static_cast<I>(i % static_cast<I>(d)))
            {
                if (bad++ < 5)
                {
                    println("[{}/{}] FAIL: size {} index {}: chunk {} offset {}", variant_name(), label, d,
                            static_cast<long long>(i), static_cast<long long>(policy.chunk_of(i)),
                            static_cast<long long>(policy.offset_of(i)));
                }
            }
        };
        for (int i = 0; i <= 20000; ++i)
        {
            one(i);
        }
        for (long k = 1; k < 2000; ++k)
        {
            one(static_cast<int>((k * 1103515245L) & 0x7fffffffL));
            one(static_cast<long>(k) * 4611686018427387L);
        }
        one(std::numeric_limits<int>::max());
        one(std::numeric_limits<long>::max());
    }
    set_active_chunk_size(ambient); // set_size() moved the process-wide size
    set_thread_chunk_size(ambient);
    if (!bad)
    {
        println("[{}/{}] OK: chunk_of / offset_of == / and % for every valid size up to 4096 ({} indexes)",
                variant_name(), label, count);
    }
    return bad ? 1 : 0;
}

/// @brief Re-chunk through sizes that are multiples of 64 but do not divide
///        each other (256 -> 384 -> 192 -> 576 -> ...): the geometry follows
///        and the content survives every step. In a threaded build this drives
///        the refill's early release with old chunks shared by two new ones.
int check_multiple_of_64_chain(const char* label)
{
    const std::string lab_s = pass_label(label);
    label                   = lab_s.c_str();

    const long          count = 200000;
    Array<double>       arr(count);
    std::vector<double> ref(count);
    maybe_set_second_value(arr, 1.0);
    // Runs of 1000 (not a multiple of any size here): constant chunks and
    // chunks straddling two values at every geometry.
    for_each_index(count,
                   [&](long i)
                   {
                       const double value = (i / 1000) % 4 == 3 ? double(i % 7) : double((i / 1000) % 3);
                       arr[i]             = value;
                       ref[i]             = value;
                   });
    const unsigned ambient = active_chunk_size();

    int bad = 0;
    for (const unsigned new_size : {384u, 192u, 576u, 320u, 1024u, 448u, 512u, 256u})
    {
        arr.rechunk_to(new_size);
        const long mism = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
        if (arr.chunk_size() != new_size || mism)
        {
            println("[{}/{}] FAIL: rechunk_to({}): geometry {}, {} mismatch(es)", variant_name(), label, new_size,
                    arr.chunk_size(), mism);
            ++bad;
        }
    }
    // Writes and reads at the last geometry, across chunk boundaries.
    for (long i = 255; i < count; i += 4093)
    {
        arr[i] = ref[static_cast<std::size_t>(i)] = double(i % 11);
    }
    const long after = count_if_index(count, [&](long i) { return arr[i] != ref[i]; });
    if (after)
    {
        println("[{}/{}] FAIL: {} mismatch(es) after writes at {}", variant_name(), label, after, arr.chunk_size());
        ++bad;
    }
    set_active_chunk_size(ambient);
    set_thread_chunk_size(ambient);

    if (!bad)
    {
        println("[{}/{}] OK: 256 -> 384 -> 192 -> 576 -> 320 -> 1024 -> 448 -> 512 -> 256, content kept",
                variant_name(), label);
    }
    return bad ? 1 : 0;
}

namespace
{
/// bool content for the bool cases: runs of false, runs of true, and varied
/// spans, 3000 elements each.
bool bool_runs(long i)
{
    switch ((i / 3000) % 3)
    {
        case 0:
            return false;
        case 1:
            return true;
        default:
            return i % 3 == 0;
    }
}

/// double content for the sliced second-value cases: runs of 0, runs of the second
/// value 0.5 and varied data, 2600 elements each (several chunks at every
/// geometry the cases use).
double sliced_second_value_mix(long i)
{
    switch ((i / 2600) % 5)
    {
        case 0:
            return 0.0;
        case 1:
        case 3:
            return 0.5;
        default:
            return double(i % 977) + 0.75;
    }
}

/// @brief One case: its name (--case), the geometry it starts from, its body.
struct Case
{
    const char*                         name;
    unsigned                            start_size;
    std::copyable_function<int() const> run;
};

/// @brief Declare @p size as the ambient geometry, to the arrays AND to the
///        allocators. set_active_chunk_size() only moves the ARRAY-side
///        geometry: without the registration, arrays report chunk_size() ==
///        size but draw their buffers from whatever size init()
///        primed, and every read past that width returns another chunk's data.
void set_start_geometry(unsigned size)
{
    set_active_chunk_size(size);
    set_thread_chunk_size(size);
    Runtime::register_chunk_size(size);
}
} // namespace

static int run_body(int argc, char** argv)
{
    // Positional arguments (the scale case: N and its 64->target geometry):
    //   [N (1e6)] [target size (1024)] [rounds (200)]
    // Flags: --case NAME, --mode serial|parallel|both (both), --list.
    std::vector<const char*> pos;
    const char*              only = nullptr;
    const char*              mode = "both";
    bool                     list = false;
    for (int a = 1; a < argc; ++a)
    {
        if (!std::strcmp(argv[a], "--case") && a + 1 < argc)
        {
            only = argv[++a];
        }
        else if (!std::strcmp(argv[a], "--mode") && a + 1 < argc)
        {
            mode = argv[++a];
        }
        else if (!std::strcmp(argv[a], "--list"))
        {
            list = true;
        }
        else
        {
            pos.push_back(argv[a]);
        }
    }
    const long     n_scale = !pos.empty() ? shrink_array::arg_number<long>(pos[0], 1000000L, "N") : 1000000L;
    const unsigned tgt     = pos.size() > 1 ? shrink_array::arg_number<unsigned>(pos[1], 1024u, "target size") : 1024u;
    const int      rounds  = pos.size() > 2 ? shrink_array::arg_number<int>(pos[2], 200, "rounds") : 200;
    const bool     run_ser = std::strcmp(mode, "parallel") != 0;
    const bool     run_par = std::strcmp(mode, "serial") != 0;
    if (!run_ser && !run_par)
    {
        println("unknown --mode '{}' (serial, parallel or both)", mode);
        return 2;
    }

    const long count = 1000000;
    // Each case declares a second_value present in its data (value -> second value
    // compression actually kicks in); on zero_any / zero it is a no-op. The scale case
    // starts at 64 and grows to the target; each case's start size is the second field below.
    const std::vector<Case> cases = {
        // Coexistence first: the cheapest.
        {"coexistence", 64, [] { return check_coexistence<double>("coexistence-64-and-256", 200000L, 256u, 3); }},
        {"range-ops", 64, [] { return check_range_ops<double>("range-ops", 200000L); }},
        {"scale-64-to-tgt", 64,
         [&]
         {
             return check_invariance<double>(
                 "scale-64-to-tgt", n_scale, tgt, [](long i) -> double { return double((i / 5000) % 3); },
                 /*sv_value=*/2.0, /*post_rounds=*/rounds);
         }},
        // Growth 512 -> 2048 with a second value: targets the second_value_buffers queue
        // (zero_or_value) + the second_value round-trip.
        {"mostly-constant", 512,
         [&]
         {
             return check_invariance<double>(
                 "mostly-constant", count, 2048, [](long i) -> double { return double((i / 5000) % 3); },
                 /*sv_value=*/2.0);
         }},
        {"sin-quantized", 512,
         [&]
         {
             return check_invariance<double>(
                 "sin-quantized", count, 4096,
                 [](long i) -> double { return std::floor(std::sin(double(i) * 0.001) * 4.0); }, /*sv_value=*/1.0);
         }},
        // Shrink with a second value (queue never read past S', must pass).
        {"shrink-to-smaller", 512,
         [&]
         {
             return check_invariance<double>(
                 "shrink-to-smaller", count, 256, [](long i) -> double { return double((i / 1000) % 2); },
                 /*sv_value=*/1.0);
         }},
        // 4096, not 8192: rechunk_to() refuses anything above const_buffer_size
        // (CHUNK_DYN_MAX_SIZE, 4096 by default) because the shared first_value/second_value
        // buffers are sized to that ceiling and a wider chunk would read them out of
        // bounds. Raise the target here only together with -DCHUNK_DYN_MAX_SIZE.
        {"all-same", 512,
         [&]
         {
             return check_invariance<double>(
                 "all-same", count, 4096, [](long) -> double { return 42.0; },
                 /*sv_value=*/42.0);
         }},
        {"all-different", 512,
         []
         {
             return check_invariance<double>(
                 "all-different", 100000, 1024, [](long i) -> double { return double(i); }, /*sv_value=*/1.0);
         }},
        // A size that is neither a power of two nor a multiple of 64: refused, nothing changed.
        {"invalid-size-refused", 512, [] { return check_non_pow2_refused("invalid-size-refused"); }},
        {"reserved-capacity", 512, [] { return check_reserved_capacity("reserved-capacity"); }},
        {"empty-ambient", 64, [] { return check_empty_rechunk_ambient("empty-ambient"); }},
        // set_active_chunk_size: 0, 100 and a size over const_buffer_size refused in every build.
        {"active-size-refused", 512, [] { return check_active_size_refused("active-size-refused"); }},
        {"max-size", 64, [] { return check_max_size("max-size"); }},
        {"multiple-of-64-chain", 256, [] { return check_multiple_of_64_chain("multiple-of-64-chain"); }},
        {"index-split", 256, [] { return check_index_split("index-split"); }},
        // bool, one byte per element: the refill's bulk read (memcpy per source
        // chunk, zero_any's shared array of true filled as a constant). Runs of
        // false, runs of true and varied spans; grown, shrunk, and to a size the
        // old one does not divide (768), whose new chunks straddle old ones.
        {"bool-grow", 512,
         []
         {
             return check_invariance<bool>("bool-grow-512-to-2048", 1000000L, 2048, bool_runs, /*sv_value=*/true,
                                           /*post_rounds=*/1);
         }},
        {"bool-shrink", 512,
         [] { return check_invariance<bool>("bool-shrink-512-to-64", 1000000L, 64, bool_runs, /*sv_value=*/true); }},
        {"bool-uneven", 512,
         [] { return check_invariance<bool>("bool-uneven-512-to-768", 1000000L, 768, bool_runs, /*sv_value=*/true); }},
        // Array<bool> through the SLICED path (fast-alloc threaded builds): 4M
        // bools 64 -> 256, 16384 new chunks, 4 slices. Sources at false (first value),
        // at true (the second constant: a shared array, never released) and
        // live ones, released during the copy; then rewritten and recompressed.
        {"bool-sliced", 64,
         []
         {
             return check_invariance<bool>("bool-sliced-64-to-256", 4L << 20, 256, bool_runs, /*sv_value=*/true,
                                           /*post_rounds=*/2);
         }},
        // The zero refill's SLICED path (fast-alloc threaded builds): it slices
        // only from 8192 new chunks on (n_new / 4096 slices, up to 16), as
        // bool-sliced above does. Every slice boundary drains the old geometry's
        // parked blocks and recycles the slabs they empty into the next slice's
        // allocations (always): stale buffers that must come back zero-filled
        // where the data is zero, and exact elsewhere. Mostly
        // distinct values (no constant chunk to fold) with zero spans; grown
        // (4 slices) and shrunk (8 slices), then rewritten and recompressed.
        {"sliced-grow", 64,
         []
         {
             return check_invariance<double>(
                 "sliced-grow-64-to-256", 4L << 20, 256,
                 [](long i) -> double { return (i / 3000) % 4 == 0 ? 0.0 : double(i % 977) + 0.5; },
                 /*sv_value=*/0.5, /*post_rounds=*/2);
         }},
        {"sliced-shrink", 512,
         []
         {
             return check_invariance<double>(
                 "sliced-shrink-512-to-64", 2L << 20, 64,
                 [](long i) -> double { return (i / 5000) % 3 == 0 ? 0.0 : double(i % 613) + 0.25; },
                 /*sv_value=*/0.25, /*post_rounds=*/2);
         }},
        // The same sliced path with sources of all three kinds side by side:
        // runs of zero, runs of the second value (compressed to it by the
        // rechunk's prologue) and varied data. zero_or_value and zero_any
        // release their materialised sources during the copy like zero, and
        // must leave the second-constant ones alone (a shared array, never
        // freed). Grown 64 -> 256 (aligned, 4 slices), and shrunk 512 -> 192,
        // a size the old one does not divide: new chunks straddle old ones,
        // released by the last of their readers.
        {"sliced-second-value-grow", 64,
         []
         {
             return check_invariance<double>("sliced-second-value-grow-64-to-256", 4L << 20, 256,
                                             sliced_second_value_mix,
                                             /*sv_value=*/0.5, /*post_rounds=*/2);
         }},
        {"sliced-second-value-uneven", 512,
         []
         {
             return check_invariance<double>("sliced-second-value-uneven-512-to-192", 2L << 20, 192,
                                             sliced_second_value_mix,
                                             /*sv_value=*/0.5, /*post_rounds=*/2);
         }},
    };

    if (list)
    {
        for (const Case& test_case : cases)
        {
            println("{}", test_case.name);
        }
        return 0;
    }
    if (only)
    {
        bool known = false;
        for (const Case& test_case : cases)
        {
            known = known || !std::strcmp(test_case.name, only);
        }
        if (!known)
        {
            println("unknown --case '{}' (--list gives the names)", only);
            return 2;
        }
    }

    Runtime::init(true);

    println("=== rechunk_validation [variant = {}]  N_scale={}  64->{}  case={}  mode={} ===", variant_name(), n_scale,
            tgt, only ? only : "all", mode);

    int      fails    = 0;
    unsigned geometry = 0;
    for (const Case& test_case : cases)
    {
        if (only && std::strcmp(test_case.name, only) != 0)
        {
            continue;
        }
        if (test_case.start_size != geometry)
        {
            set_start_geometry(test_case.start_size);
            geometry = test_case.start_size;
        }
        if (run_ser)
        {
            g_parallel = false;
            fails += test_case.run();
        }
        if (run_par)
        {
            g_parallel = true;
            fails += test_case.run();
        }
    }

    println("\n[{}] {}", variant_name(),
            fails == 0 ? "=== ALL INVARIANCE CHECKS PASSED ===" : "=== INVARIANCE FAILURES ===");
    return fails == 0 ? 0 : 1; // a count could read as 77 (skipped) or wrap to 0 mod 256
}

int run(int argc, char** argv)
{
    // The arrays live in run_body() and are destroyed when it returns, which
    // parks their buffers in the reuse lists; release_chunk_pools() frees them.
    // Without it they stay parked until exit, and LeakSanitizer reports every
    // one in the std-alloc builds (each buffer is a real malloc there).
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::rechunk_validation
