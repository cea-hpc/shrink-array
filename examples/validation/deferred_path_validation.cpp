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
// Deferred-write path harness. Variant-agnostic: zero / zero_or_value / zero_any by
// the compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// Default static size and dyn, at 1 and 8 threads.
// ============================================================================
//
// Guards one property: a write that the engine refuses on the spot and parks
// in the writer's rank queue (ProxyBase::enqueue_deferred_write()) lands in
// program order with every other write and read of the same element -- the
// direct writes before and after it, the read-modify-writes that need its
// value, the reads from another array, the replays at the backlog drain, at the
// read gate (reader_sync), at the end of the region, and the WAW guard that
// retires a superseded op before a direct store.
//
// WHY A SEPARATE HARNESS
//
//   The deferred path runs only when a compressor holds the chunk at the very
//   instant of a write, a microsecond-sized window: a bench or a fuzz replay
//   defers next to nothing. This harness turns on the forced-deferral hook at
//   start (test_hooks::force_defer_every, test_hooks.h; 7 unless a
//   CHUNK_FORCE_DEFER_EVERY build fixed another N): one write in N per thread
//   takes the deferred exit with no compressor in sight, alternating check #1
//   and check #2, so the path runs a few hundred thousand times in a second on
//   an ordinary laptop, at 1 thread and at 8.
//
// WHAT IT EXERCISES
//
//   The operator chains of shrink_bench's compute phase, verbatim in shape:
//   plain assignment, compound arithmetic (+= -= *= /=), compound bitwise
//   (|= ^= <<= >>=), pre/post increment and decrement, "x = f(x)" read-then-
//   write, the constant written onto a constant chunk over a pending op (the
//   early-outs before the engine), reads of a second array written in the
//   previous region, a compression pass between regions (compress() by the
//   whole team, as the bench does it) so that deferred ops, replays and the
//   compressor coexist, and one region of three loops separated by plain
//   barriers with no phase bracket: reads of elements another thread wrote
//   before the barrier while its ops are still queued (the foreign-pending
//   read gate), and writes under a remapped schedule over elements whose ops
//   sit in another rank's queue (the cross-rank WAW drain). Then the same
//   drain with the order set by something other than a barrier: writes to a
//   few hot elements from every thread inside an omp critical, and blocks
//   handed from one thread to the next by an atomic release/acquire flag,
//   with no barrier between the two writes. The same chain is applied, by
//   the same template, to a std::vector reference; every element must
//   compare equal at the end of each region. int, double and bool.
//
//   And the compound operators' return contract: `y = (a[i] op= x)` must
//   yield the value now stored, whether the write went through or was
//   deferred. Every compound operator, for int, long, unsigned long, float,
//   double and std::complex<double>, is applied with its result used: the
//   returned value is compared bit by bit with a fresh read of the element.
//
//   And resize() with ops still queued: a sequential fill (writes outside any
//   region take the same gate, so the hook defers them too, and no region end
//   drains them), then a growth, a shrink and a growth, each straight after
//   writes, with no explicit flush. resize() must drain the queue itself
//   before it reallocates chunk_list_ (otherwise a queued op references a
//   freed chunk).
//
//   And `a[i] = b[i]` between two element types, deferred, then b[i] changed
//   before the replay: a[i] gets the value b[i] had at the statement.
//
//   And chunks made uniform by replays alone: the replays queue them, and the
//   next pass leaves none materialised.
//
//   And writes made after finalize_parallel_phase_only_flush(), against its
//   contract: finalize_parallel_phase_after_flush() applies them late (and says
//   so on the log: the lines are expected), and leaves no op counted as pending
//   -- a counter left raised stops a check build at the array's destruction.
//
//   And compound writes that change nothing (0 += 0, 0 |= 0) over folded chunks:
//   they give no chunk a buffer, whether an op of the thread was applied by
//   another one or is still queued on another chunk. Nothing would queue such a
//   chunk for compression.
//
//   And the owner field of a chunk's pending word, for ranks up to 65535.
//
// WHAT IT DOES NOT COVER
//
//   Re-chunking (a sequential quiescent point: it drains first), array
//   copies (sequential, no concurrent contract), geometry sweeps. One
//   geometry per executable.
//
// Exit 0 = every check holds, and, in a build that has the hook, at least one
// write really was forced down the deferred path (CHUNK_STATS builds: counted by
// the statistics too).

#include <algorithm>   // std::min
#include <atomic>      // std::atomic, std::memory_order
#include <cstdlib>     // std::abs (int, chain_int)
#include <cmath>       // std::floor
#include <complex>     // std::complex<double> (the return-contract region)
#include <cstring>     // std::memcmp (the return-contract region)
#include <thread>      // std::this_thread::yield
#include <type_traits> // std::is_same_v, std::is_integral_v
#include <utility>     // std::forward (the returns lambdas: an element proxy is a temporary), std::as_const
#include <vector>      // std::vector

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/internal/zero_chunk.h"   // release_chunk_pools, Runtime::shutdown
#include "chunk/config.h"                // build_config::force_defer_every
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS
#include "chunk/internal/env_parse.h"    // env_number / arg_number (checked, not atoi)
#include "chunk/print.h"                 // shrink_array::println
#if CHUNK_OPT_STATS
    #include "chunk/internal/chunk_stats.h" // chunk_stats_n_variant, reduce_chunk_stats
#endif

#include "chunk/internal/compression_manager.h" // CompressionManager::any_pending_ops
#include "chunk/internal/test_hooks.h"          // force_defer_every
#include "chunk/phases.h"                       // the split phase end
#include "chunk/range_ops.h"                    // fill_range_mt
#include "chunk/threads.h"                      // pmp::thread_rank, pmp::team_size
#include "validation_harness.h"                 // run() is called by validation_driver.cpp
#include "validation_variant.h"                 // Array, variant_name, begin_phase / end_phase, maybe_set_second_value

namespace validation::deferred_path_validation
{

using namespace shrink_array;

// Runs of run_len elements alternate constant 0 / second constant / varied, so
// that the pass between regions has blocks to collapse.
constexpr long run_len = 2048;

// The values regions 6 and 7 write: 0 among them, so some writes are the
// constant a still-compressed chunk holds (the early-outs).
template <typename T>
static T waw_value(long index)
{
    if constexpr (std::is_same_v<T, bool>)
    {
        return (index % 3) != 0;
    }
    else
    {
        return static_cast<T>(index % 23);
    }
}

// ── The compound operators' return contract ─────────────────────────────────
// `y = (a[i] op= x)` must yield the value now stored. A discarded result keeps
// the operation deferrable; a converted one synchronises the element and reads
// the result. On the deferred path the result must be the value stored, not
// the operand: a wrong result leaves the arrays' contents correct and only a
// caller USING it wrong -- which a check of the contents never sees.

/// @brief Bit-wise equality: a NaN (x /= 0-ish, inf - inf) never compares equal
///        to itself, and the question is "same value", not "==".
template <typename T>
static bool same_bits(const T& lhs, const T& rhs)
{
    return std::memcmp(&lhs, &rhs, sizeof(T)) == 0;
}

/// @brief Apply @p op to arr[index] -- a compound operator whose result @p op
///        converts to T -- and check that result against a fresh read of the
///        element. @return 1 on a mismatch, 0 otherwise.
/// @note Sound under a static schedule only: each thread re-reads an element
///       it wrote itself.
template <typename T, typename C, typename Op>
static long check_returned(C& arr, long index, Op op)
{
    const T returned = op(arr[index]);
    const T stored   = arr[index];
    return same_bits(returned, stored) ? 0 : 1;
}

template <typename T>
constexpr bool is_complex_v = false;
template <typename V>
constexpr bool is_complex_v<std::complex<V>> = true;

/// @brief Every compound operator of T on arr[index], each result used and checked.
///        Values stay small: no overflow, no shift past the width, no division
///        by zero. @return the number of results that were not the stored value.
template <typename T, typename C>
static long returns_chain(C& arr, long index)
{
    long bad = 0;
    bad += check_returned<T>(arr, index, [&](auto&& elem)
                             { return T(std::forward<decltype(elem)>(elem) = static_cast<T>((index % 17) + 1)); });
    if constexpr (is_complex_v<T>)
    {
        bad += check_returned<T>(arr, index,
                                 [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) += T(1.5, -0.5)); });
        bad += check_returned<T>(arr, index,
                                 [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) -= T(0.25, 0.75)); });
        bad += check_returned<T>(arr, index,
                                 [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) *= T(2.0, 1.0)); });
        bad += check_returned<T>(arr, index,
                                 [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) /= T(2.0, 3.0)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) *= 2.0); });
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        bad +=
            check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) += T(1.25)); });
        bad +=
            check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) -= T(0.5)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) *= T(3)); });
        bad +=
            check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) /= T(1.01)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(++std::forward<decltype(elem)>(elem)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(--std::forward<decltype(elem)>(elem)); });
    }
    else
    {
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) += T(5)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) -= T(2)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) *= T(3)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) %= T(7)); });
        bad +=
            check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) |= T(0x1)); });
        bad +=
            check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) &= T(0x1F)); });
        bad +=
            check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) ^= T(0x3)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) <<= 2); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(std::forward<decltype(elem)>(elem) >>= 1); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(++std::forward<decltype(elem)>(elem)); });
        bad += check_returned<T>(arr, index, [](auto&& elem) { return T(--std::forward<decltype(elem)>(elem)); });
    }
    return bad;
}

/**
 * @brief The return contract for T: returns_chain() on every element, in a
 *        parallel region with the deferred path forced, then the same chain on
 *        a reference vector and a comparison of the contents.
 * @return 0 if every result and every element matched, 1 otherwise.
 */
template <typename T>
static int run_returns(const char* label, long count)
{
    Array<T>       arr(count);
    std::vector<T> ref(count, T{});
    long           bad = 0;
#pragma omp parallel reduction(+ : bad)
    {
        begin_phase();
#pragma omp for schedule(static)
        for (long i = 0; i < count; ++i)
        {
            bad += returns_chain<T>(arr, i);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        returns_chain<T>(ref, i);
    }
    long mismatched = 0;
    for (long i = 0; i < count; ++i)
    {
        const T got = arr[i];
        if (!same_bits(got, ref[i]))
        {
            ++mismatched;
        }
    }
    if (bad != 0 || mismatched != 0)
    {
        println("[{}/returns-{}] FAIL: {} compound result(s) not the stored value, {}/{} elements off the "
                "reference",
                variant_name(), label, bad, mismatched, count);
    }
    else
    {
        println("[{}/returns-{}] OK: every compound operator returned the stored value ({} elements)", variant_name(),
                label, count);
    }
    arr.clear();
    return (bad != 0 || mismatched != 0) ? 1 : 0;
}

// ── The chains, one per type, applied to the array AND to the reference ─────
// Every read of the container goes through T(c[i]) -- the proxy's conversion
// -- so the expression is the same one whether c is an Array<T> or a vector.

template <typename C>
static void chain_int(C& arr, long index)
{
    using T    = int;
    arr[index] = static_cast<T>(index & 0xF);
    arr[index] |= 0x1;
    arr[index] ^= 0x3;
    arr[index] <<= 2;
    arr[index] >>= 1;
    arr[index] = (T(arr[index]) & 0xF) | 0x2;
    arr[index] %= 5;
    arr[index] = ~T(arr[index]);
    arr[index] = 1;
    if (index % 3 == 0)
    {
        arr[index] = (T(arr[index]) == 1) ? 2 : 0;
    }
    ++arr[index];
    arr[index]--;
    arr[index] += 5;
    arr[index] -= 2;
    arr[index] *= 3;
    arr[index] = -T(arr[index]);
    arr[index] = std::abs(T(arr[index]));
    if (index % 5 == 0)
    {
        arr[index] = 0; // a run of the first constant, here and there
    }
}

template <typename C>
static void chain_double(C& arr, long index)
{
    using T    = double;
    arr[index] = static_cast<T>(index % 97) + 0.5;
    arr[index] += 1.25;
    arr[index] *= 2.0;
    arr[index] -= 0.75;
    arr[index] /= 4.0;
    arr[index] = std::floor(T(arr[index]) * 3.0);
    arr[index] = T(arr[index]) + 1.0;
    if (index % 4 == 0)
    {
        arr[index] = 0.0;
    }
    else if (index % 4 == 1)
    {
        arr[index] = 3.5; // the second constant of the scenario
    }
}

template <typename C>
static void chain_bool(C& arr, long index)
{
    arr[index] = (index % 3) == 0;
    arr[index] = !bool(arr[index]);
    arr[index] = bool(arr[index]) || (index % 7 == 0);
    arr[index] = bool(arr[index]) && (index % 11 != 0);
    if (index % 5 == 0)
    {
        arr[index] = true;
    }
    if (index % 13 == 0)
    {
        arr[index] = false;
    }
}

// "x[i] op= other[j]": the read of `other` is the read gate on an array whose
// ops were deferred -- in the previous region, or by another thread of this
// one when j is not i.
template <typename T, typename C, typename O>
static void mix_other(C& arr, const O& other, long other_index, long index)
{
    if constexpr (std::is_same_v<T, bool>)
    {
        arr[index] = bool(arr[index]) != bool(other[other_index]);
    }
    else if constexpr (std::is_integral_v<T>)
    {
        arr[index] += T(other[other_index]) & 0x7;
    }
    else
    {
        arr[index] += T(other[other_index]) * 0.5;
    }
}

template <typename T>
struct Scenario
{
    T second;
    void (*chain)(Array<T>&, long);
    void (*chain_ref)(std::vector<T>&, long);
};

template <typename T>
static long compare(const char* label, const char* stage, const Array<T>& arr, const std::vector<T>& ref)
{
    const auto count = static_cast<long>(ref.size());
    long       bad   = 0;
    long       first = -1;
    T          got_first{};
    T          exp_first{};
    for (long i = 0; i < count; ++i)
    {
        const T got = arr[i];
        if (got != ref[i])
        {
            if (first < 0)
            {
                first     = i;
                got_first = got;
                exp_first = ref[i];
            }
            ++bad;
        }
    }
    if (bad)
    {
        const auto csz = static_cast<long>(arr.chunk_size());
        println("[{}/{}] FAIL after {}: {}/{} mismatches, first at i={} (chunk #{}, offset {}) "
                "got={:g} expected={:g}",
                variant_name(), label, stage, bad, count, first, first / csz, first % csz, (double)got_first,
                (double)exp_first);
    }
    return bad;
}

/**
 * @brief Run the chains on the array and on the reference, region by region,
 *        with a compression pass in the middle; compare after each region.
 * @return 0 if every element matched every time, 1 otherwise.
 */
template <typename T>
static int run(const char* label, long count, const Scenario<T>& sc)
{
    Array<T> arr(count);
    Array<T> other(count);
    maybe_set_second_value(arr, sc.second);
    maybe_set_second_value(other, sc.second);
    std::vector<T> ref(count);
    std::vector<T> ref_other(count);

    long fails = 0;

    // Region 1: fill both arrays with the run pattern. Every element is first
    // written a varied value, then the run's: on a still-constant chunk whose
    // first write was deferred, the second write is the constant the chunk
    // already holds -- the early-out before the engine, which must not fire
    // while that older op is pending.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            const long run   = (i / run_len) % 3;
            const T    value = run == 0 ? T(0) : run == 1 ? sc.second : static_cast<T>((i % 23) + 1);
            arr[i]           = static_cast<T>((i % 23) + 1);
            arr[i]           = value;
            other[i]         = static_cast<T>(i % 13);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        const long run = (i / run_len) % 3;
        ref[i]         = run == 0 ? T(0) : run == 1 ? sc.second : static_cast<T>((i % 23) + 1);
        ref_other[i]   = static_cast<T>(i % 13);
    }
    fails += compare(label, "fill", arr, ref);
    fails += compare(label, "fill(other)", other, ref_other);

    // Region 2: the chains, every element.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            sc.chain(arr, i);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        sc.chain_ref(ref, i);
    }
    fails += compare(label, "chains", arr, ref);

    // A pass between regions, the way the bench drives it: compress() by
    // every thread of the region (zero_or_value workshares its scan; zero and
    // zero_any compress the chunks the calling thread queued).
#pragma omp parallel
    {
        begin_phase();
        arr.compress();
        other.compress();
    }
    end_phase();
    fails += compare(label, "compress", arr, ref);

    // Region 3: mix in the other array (its reads go through the gate), then
    // the chains again on the odd elements, so writes land on blocks the pass
    // just compressed and on blocks it left alone.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            mix_other<T>(arr, other, i, i);
            if (i & 1)
            {
                sc.chain(arr, i);
            }
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        mix_other<T>(ref, ref_other, i, i);
        if (i & 1)
        {
            sc.chain_ref(ref, i);
        }
    }
    fails += compare(label, "mix+chains", arr, ref);

    // Region 4: one region, three loops, two plain barriers and no phase
    // bracket around them. Loop A leaves ops pending in every rank's queue;
    // loop B, under another schedule, reads elements loop A wrote from OTHER
    // threads (the foreign-pending read gate); loop C, same remapped
    // schedule, writes over elements whose loop-A ops sit in another rank's
    // queue (the cross-rank WAW drain before a direct write). The reference
    // runs the three loops in sequence, which is what the barriers promise.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (long i = 0; i < count; ++i)
        {
            sc.chain(other, i);
        }
        // (the omp for's own barrier)
#pragma omp for schedule(static, 37)
        for (long i = 0; i < count; ++i)
        {
            mix_other<T>(arr, other, (i + (count / 2)) % count, i);
        }
#pragma omp for schedule(static, 37)
        for (long i = 0; i < count; ++i)
        {
            if (i % 3 != 1)
            {
                sc.chain(other, i);
            }
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        sc.chain_ref(ref_other, i);
    }
    for (long i = 0; i < count; ++i)
    {
        mix_other<T>(ref, ref_other, (i + (count / 2)) % count, i);
    }
    for (long i = 0; i < count; ++i)
    {
        if (i % 3 != 1)
        {
            sc.chain_ref(ref_other, i);
        }
    }
    fails += compare(label, "barriers", arr, ref);
    fails += compare(label, "barriers(other)", other, ref_other);

    // Region 5: `other` rewritten from `arr` -- the gate on arr this time.
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            other[i] = T(arr[i]);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        ref_other[i] = ref[i];
    }
    fails += compare(label, "copy(other)", other, ref_other);

    // Region 6: the cross-rank WAW drain with the order set by an omp critical
    // instead of a barrier. A few hot elements, spread over the chunks, each
    // written by every thread in turn (consecutive k, schedule(static, 1): k,
    // k+1 and k+2 hit the same element from three threads). The reference is
    // updated inside the same critical, so it records the order the threads
    // actually took; a write deferred on one rank and replayed after the next
    // thread's write would leave the older value.
    {
        const long hot    = std::min<long>(count, 256);
        const long stride = count / hot;
        const long writes = 3 * 64 * hot; // every hot element written 192 times
        long       tick   = 0;            // only touched inside the critical
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1)
            for (long k = 0; k < writes; ++k)
            {
                const long index = ((k / 3) % hot) * stride;
#pragma omp critical(deferred_waw)
                {
                    const long stamp = tick++;
                    if constexpr (!std::is_same_v<T, bool>)
                    {
                        if (stamp % 4 == 3)
                        {
                            arr[index] += T(1); // a compound op over a maybe-pending write
                            ref[index] += T(1);
                        }
                        else
                        {
                            arr[index] = waw_value<T>(stamp);
                            ref[index] = waw_value<T>(stamp);
                        }
                    }
                    else
                    {
                        arr[index] = waw_value<T>(stamp);
                        ref[index] = waw_value<T>(stamp);
                    }
                }
            }
        }
        end_phase();
        fails += compare(label, "critical", arr, ref);
    }

    // Region 7: the same drain with the order set by an atomic flag. One region,
    // no barrier between its two loops (nowait): block b is written by its
    // owner, which then publishes ready[b] with release; the thread that owns
    // block b-1 in the second loop waits for it with acquire and overwrites
    // it. The first loop never waits, so every flag is eventually set.
    {
        constexpr long                block_len = 1000; // not a chunk multiple: blocks straddle chunks
        const long                    n         = (count + block_len - 1) / block_len;
        std::vector<std::atomic<int>> ready(n);
        for (auto& flag : ready)
        {
            flag.store(0, std::memory_order_relaxed);
        }
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1) nowait
            for (long b = 0; b < n; ++b)
            {
                for (long i = b * block_len; i < std::min(count, (b + 1) * block_len); ++i)
                {
                    arr[i] = waw_value<T>(i);
                }
                ready[b].store(1, std::memory_order_release);
            }
#pragma omp for schedule(static, 1)
            for (long j = 0; j < n; ++j)
            {
                const long other_block = (j + 1) % n; // another thread's block of the first loop
                while (ready[other_block].load(std::memory_order_acquire) == 0)
                {
                    std::this_thread::yield();
                }
                for (long i = other_block * block_len; i < std::min(count, (other_block + 1) * block_len); ++i)
                {
                    arr[i] = waw_value<T>(i + 5);
                    if constexpr (!std::is_same_v<T, bool>)
                    {
                        if (i % 4 == 0)
                        {
                            arr[i] += T(2);
                        }
                    }
                }
            }
        }
        end_phase();
        for (long i = 0; i < count; ++i)
        {
            ref[i] = waw_value<T>(i + 5);
            if constexpr (!std::is_same_v<T, bool>)
            {
                if (i % 4 == 0)
                {
                    ref[i] += T(2);
                }
            }
        }
        fails += compare(label, "acq-rel flags", arr, ref);
    }

    if (!fails)
    {
        println("[{}/{}] OK: {} elements, chunk_size={}", variant_name(), label, count,
                static_cast<long>(arr.chunk_size()));
    }

    arr.clear();
    other.clear();
    return fails ? 1 : 0;
}

// ── resize() with deferred ops still queued ─────────────────────────────────

/**
 * @brief Sequential writes (one in force_defer_every left queued by the hook),
 *        then resize() with no flush in between -- grow, shrink, grow -- each
 *        checked against a std::vector.
 * @details The writes are outside any parallel region: they take the same
 *          gate, the hook defers them all the same, and there is no region end
 *          to drain the queue before the resize. Growth reallocates
 *          chunk_list_ under the queued ops; the shrink drops chunks that may
 *          hold some. New elements read the first constant, T{}.
 * @return 0 if every element matched after every resize, 1 otherwise.
 */
template <typename T>
static int run_resize(const char* label, long count)
{
    Array<T>       arr(count);
    std::vector<T> ref(static_cast<std::size_t>(count));
    long           fails = 0;

    const auto write_range = [&](long lo, long hi, long salt)
    {
        for (long i = lo; i < hi; ++i)
        {
            const T value                    = waw_value<T>(i + salt);
            arr[i]                           = value;
            ref[static_cast<std::size_t>(i)] = value;
        }
    };
    const auto resize_both = [&](long new_size)
    {
        arr.resize(new_size);
        ref.resize(static_cast<std::size_t>(new_size), T{});
        if (static_cast<long>(arr.size()) != new_size)
        {
            println("[{}/resize] FAIL: size() = {} after resize({})", label, static_cast<long>(arr.size()), new_size);
            ++fails;
        }
    };

    write_range(0, count, 1);
    resize_both(2 * count); // growth, ops queued on the old chunks
    fails += compare(label, "resize-grow", arr, ref);

    write_range(count / 2, 2 * count, 5);
    resize_both(count + count / 3); // shrink, the dropped chunks may hold queued ops
    fails += compare(label, "resize-shrink", arr, ref);

    write_range(0, count + count / 3, 11);
    resize_both(3 * count); // growth again
    fails += compare(label, "resize-grow-again", arr, ref);

    arr.clear();
    if (fails == 0)
    {
        println("[{}/resize] ok: grow, shrink, grow with deferred ops queued", label);
    }
    return fails ? 1 : 0;
}

// ── a deferred `a[i] = b[i]` across element types: b[i]'s value at the statement ──

/**
 * @brief `dst[i] = src[i]` between arrays of two element types, every such
 *        write deferred, then `src[i] = 0` before the phase ends: dst holds
 *        what src held when the statement ran.
 * @details `a[i] = b[j]` reads b[j], then writes a[i] (docs/api.md, section
 *          4), between two element types as between two proxies of one type. A
 *          deferred write must keep the value, not the source proxy: its replay
 *          would read src[i] at the end of the phase -- its value by then, or
 *          freed storage if src has been resized.
 * @return 0 if every element of dst has src's value at the time, 1 otherwise.
 */
template <typename D, typename S>
static int run_cross_type_assign(const char* label, long count)
{
    if constexpr (!build_config::use_openmp || !test_hooks::force_defer_compiled)
    {
        return 0;
    }
    Array<D> dst(count);
    Array<S> src(count);

    const unsigned int every      = test_hooks::force_defer_every;
    test_hooks::force_defer_every = 0U; // src is written directly
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            src[i] = static_cast<S>((i % 7) + 1);
        }
#pragma omp single
        test_hooks::force_defer_every = 1U; // every dst[i] = src[i] takes the deferred exit
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            dst[i] = src[i];
        }
#pragma omp single
        test_hooks::force_defer_every = 0U;
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            src[i] = S{}; // before the replays, which run at the end of the phase
        }
    }
    end_phase();
    test_hooks::force_defer_every = every;

    long wrong = 0;
    for (long i = 0; i < count; ++i)
    {
        wrong += (static_cast<D>(std::as_const(dst)[i]) != static_cast<D>((i % 7) + 1)) ? 1 : 0;
        wrong += (static_cast<S>(std::as_const(src)[i]) != S{}) ? 1 : 0;
    }
    dst.clear();
    src.clear();
    if (wrong != 0)
    {
        println("[{}/cross-type-assign] FAIL: {} wrong values of {}", label, wrong, count);
        return 1;
    }
    println("[{}/cross-type-assign] OK", label);
    return 0;
}

// ── a replayed write that makes a chunk uniform queues it ───────────────────

/**
 * @brief Every chunk materialised, then written back to the first constant
 *        with every write deferred, then one compression pass: no chunk may
 *        stay materialised.
 * @details The direct path marks a chunk when a write makes it a candidate;
 *          a deferred write runs no body on the spot, so only its replay can
 *          mark it. Without that, the chunks rewritten here by replays alone
 *          are on no candidate list and the pass never sees them.
 * @note Inside a region, where it is called here, the compress() of zero and
 *       zero_any takes the queued chunks alone. zero_or_value's is an audit that
 *       compresses every constant chunk, queued or not: there the count passes
 *       either way, and a missed mark shows as its self-heal report
 *       (CHUNK_LOG=compress=info).
 * @return 0 if no chunk is left materialised, 1 otherwise.
 */
template <typename T>
static int run_replay_marks(const char* label, long count)
{
    if constexpr (!build_config::use_openmp || !test_hooks::force_defer_compiled)
    {
        return 0;
    }
    Array<T> arr(count);

#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            arr[i] = static_cast<T>(1);
        }
    }
    end_phase();
    // Drain the candidate lists those writes may have filled: below, only a
    // replay can put a chunk back on one.
#pragma omp parallel
    {
        begin_phase();
        arr.compress();
    }
    end_phase();

    const unsigned int every      = test_hooks::force_defer_every;
    test_hooks::force_defer_every = 1U; // every write below takes the deferred exit
#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            arr[i] = T{};
        }
    }
    end_phase(); // the replays
    test_hooks::force_defer_every = every;

#pragma omp parallel
    {
        begin_phase();
        arr.compress();
    }
    end_phase();

    const auto chunk_sz     = static_cast<long>(arr.chunk_size());
    const long n_chunks     = (count + chunk_sz - 1) / chunk_sz;
    const int  second_index = internal::second_value_index(arr);
    long       left         = 0;
    long       wrong        = 0;
    for (long c = 0; c < n_chunks; ++c)
    {
        left += internal::materialised(arr, arr.chunk_ref(static_cast<std::size_t>(c)), second_index) ? 1 : 0;
    }
    for (long i = 0; i < count; ++i)
    {
        wrong += (static_cast<T>(std::as_const(arr)[i]) != T{}) ? 1 : 0;
    }
    arr.clear();
    if (left != 0 || wrong != 0)
    {
        println("[{}/replay-marks] FAIL: {} of {} chunks left materialised, {} wrong values", label, left, n_chunks,
                wrong);
        return 1;
    }
    println("[{}/replay-marks] ok: {} chunks rewritten by replays alone, all compressed", label, n_chunks);
    return 0;
}

/// @brief Writes queued between the two halves of the split phase end: applied by the second
///        half, with the pending counters back to 0, and the next phases as usual.
template <typename T>
int run_late_writes([[maybe_unused]] const char* tname, [[maybe_unused]] long count)
{
    // The split end is the program's own call: none under OMPT nor CHUNK_PHASES=auto, and the
    // std backend has no such end (phases.h).
    if constexpr (build_config::use_openmp && build_config::needs_explicit_phases)
    {
        using Manager = CompressionManager<T, typename Array<T>::ChunkType>;

        const unsigned int every = test_hooks::force_defer_every;
        long               bad   = 0;
        bool               ran   = true; // the premise: ops were queued at the end of the region
        bool               clean = true;
        {
            Array<T>        arr(static_cast<int>(count));
            const Array<T>& view = arr;
            for (int phase = 0; phase < 3; ++phase)
            {
                const bool late               = phase == 0;
                test_hooks::force_defer_every = late ? 1U : every;
#pragma omp parallel
                {
                    begin_parallel_phase();
#pragma omp for schedule(static)
                    for (long i = 0; i < count; ++i)
                    {
                        arr[static_cast<int>(i)] = static_cast<T>(1 + phase);
                    }
                    finalize_parallel_phase_only_flush();
                    if (late)
                    {
#pragma omp for schedule(static)
                        for (long i = 0; i < count; ++i)
                        {
                            arr[static_cast<int>(i)] += static_cast<T>(i % 7);
                        }
                    }
                }
                if (late && test_hooks::force_defer_compiled)
                {
                    ran = Manager::any_pending_ops();
                }
                finalize_parallel_phase_after_flush();
                clean = clean && !Manager::any_pending_ops();
                for (long i = 0; i < count; ++i)
                {
                    const auto want = static_cast<T>(1 + phase + (late ? i % 7 : 0));
                    bad += view[static_cast<int>(i)] != want ? 1 : 0;
                }
            }
            test_hooks::force_defer_every = every;
        }
        const bool fine = bad == 0 && ran && clean;
        println("[{}/{}] writes after the split flush: {} bad{}{} {}", variant_name(), tname, bad,
                ran ? "" : ", nothing was queued (premise)", clean ? "" : ", ops still counted as pending",
                fine ? "OK" : "FAIL");
        return fine ? 0 : 1;
    }
    else
    {
        return 0;
    }
}

/// @brief Several threads iterate over one chunk that holds a deferred write, all at once:
///        one applies it, the others find it applied.
/// @details In a check build the iterator stops the program when an op is pending on the chunk
///          it has entered: the count must be back to 0 once the queue is empty.
template <typename T>
int run_shared_iteration(const char* what)
{
    if constexpr (build_config::use_openmp && test_hooks::force_defer_compiled && test_hooks::read_delay_compiled)
    {
        constexpr int n_chunks = 2000;
        Array<T>      arr(0);
        const auto    chunk_size = static_cast<int>(arr.chunk_size());
        arr.resize(n_chunks * chunk_size);
        const Array<T>& view = arr;

        const unsigned int every      = test_hooks::force_defer_every;
        const unsigned int delay      = test_hooks::read_delay_every;
        const unsigned int delay_us   = test_hooks::read_delay_us;
        test_hooks::force_defer_every = 1U;
        test_hooks::read_delay_every  = 1U;
        test_hooks::read_delay_us     = 5U; // the thread that applied the write, its locks released
        std::atomic<int> written{-1};
        std::atomic<int> done{0};
        long             bad = 0;
#pragma omp parallel reduction(+ : bad)
        {
            begin_phase();
            const int team                 = pmp::team_size();
            test_hooks::read_delay_enabled = pmp::thread_rank() == 0;
            for (int chunk = 0; chunk < n_chunks; ++chunk) // no barrier: one may drain the ops
            {
                const int first = chunk * chunk_size;
                if (pmp::thread_rank() == 0)
                {
                    while (done.load(std::memory_order_acquire) < chunk * team)
                    {
                        std::this_thread::yield();
                    }
                    arr[first + 1] = static_cast<T>(1); // deferred
                    written.store(chunk, std::memory_order_release);
                }
                while (written.load(std::memory_order_acquire) < chunk)
                {
                    std::this_thread::yield();
                }
                auto it = view.begin() + first;
                for (int i = 0; i < 8; ++i, ++it)
                {
                    bad += static_cast<T>(*it) != static_cast<T>(i == 1 ? 1 : 0) ? 1 : 0;
                }
                done.fetch_add(1, std::memory_order_acq_rel);
            }
            test_hooks::read_delay_enabled = false;
        }
        end_phase();
        test_hooks::force_defer_every = every;
        test_hooks::read_delay_every  = delay;
        test_hooks::read_delay_us     = delay_us;
        println("[{}/{}] a chunk with a deferred write iterated by the whole team: {} bad {}", variant_name(), what,
                bad, bad == 0 ? "OK" : "FAIL");
        return bad == 0 ? 0 : 1;
    }
    else
    {
        static_cast<void>(what);
        return 0;
    }
}

/// @brief A thread's deferred write, then the chunk's constant over it by the same thread,
///        while another thread reads another element of the chunk: the read applies the
///        deferred write, and the constant must still land.
/// @details The write of a constant to a chunk that holds it is skipped, unless an op is
///          pending. The delay hook sits between the two reads of that test, on the writer.
/// @param constant what the chunks hold, and the last value written.
/// @param overwrite `void(arr, i)`: writes @p constant to element i.
template <typename T, typename Overwrite>
int run_constant_over_own_op(const char* what, T constant, Overwrite overwrite)
{
    if constexpr (build_config::use_openmp && test_hooks::force_defer_compiled && test_hooks::read_delay_compiled)
    {
        if (CHUNK_PMP_MAX_THREADS < 2)
        {
            return 0;
        }
        constexpr int n_chunks = 2000;
        Array<T>      arr(0);
        const auto    chunk_size = static_cast<int>(arr.chunk_size());
        arr.resize(n_chunks * chunk_size);
        maybe_set_second_value(arr, constant);
        const Array<T>& view = arr;

        const unsigned int every      = test_hooks::force_defer_every;
        const unsigned int delay      = test_hooks::read_delay_every;
        const unsigned int delay_us   = test_hooks::read_delay_us;
        test_hooks::force_defer_every = 0U;
        if (constant != T{})
        {
            for (int i = 0; i < n_chunks * chunk_size; ++i)
            {
                arr[i] = constant;
            }
            arr.compress();
        }
        const int folded = n_chunks - static_cast<int>(arr.written_chunk_count());

        test_hooks::force_defer_every = 1U;
        test_hooks::read_delay_every  = 1U;
        std::atomic<int> written{-1};
        std::atomic<int> read{-1};
        long             lost  = 0;
        long             other = 0;
#pragma omp parallel num_threads(2) reduction(+ : lost, other)
        {
            begin_phase();
            const bool writer = pmp::thread_rank() == 0;
            for (int chunk = 0; chunk < n_chunks && pmp::team_size() == 2; ++chunk)
            {
                const int first = chunk * chunk_size;
                if (writer)
                {
                    arr[first + 1] = constant == T{} ? static_cast<T>(1) : T{}; // deferred
                    // The reader's drain takes longer or shorter: a delay of 1 to 40 us, the writer's own.
                    test_hooks::read_delay_us      = 1U + static_cast<unsigned int>(chunk % 40);
                    test_hooks::read_delay_enabled = true;
                    written.store(chunk, std::memory_order_release);
                    overwrite(arr, first + 1);
                    test_hooks::read_delay_enabled = false;
                    while (read.load(std::memory_order_acquire) < chunk)
                    {
                        std::this_thread::yield();
                    }
                    lost += static_cast<T>(view[first + 1]) != constant ? 1 : 0;
                }
                else
                {
                    while (written.load(std::memory_order_acquire) < chunk)
                    {
                        std::this_thread::yield();
                    }
                    other += static_cast<T>(view[first + 3]) != constant ? 1 : 0;
                    read.store(chunk, std::memory_order_release);
                }
            }
        }
        end_phase();
        test_hooks::force_defer_every = every;
        test_hooks::read_delay_every  = delay;
        test_hooks::read_delay_us     = delay_us;
        const bool fine               = lost == 0 && other == 0 && folded > 0;
        println("[{}/{}] constant over the thread's own deferred write, chunk read by another: {} lost, {} wrong "
                "beside it{} {}",
                variant_name(), what, lost, other, folded > 0 ? "" : ", no chunk at the constant (premise)",
                fine ? "OK" : "FAIL");
        return fine ? 0 : 1;
    }
    else
    {
        static_cast<void>(what), static_cast<void>(constant), static_cast<void>(overwrite);
        return 0;
    }
}

/// @brief `arr[i] op= 0` over an array of zeros, but for one element per thread, whose write is
///        deferred: no chunk but those gets a buffer.
/// @param drained_by_others each thread's op is applied by another thread, which reads the
///        element, with no barrier in between (one would drain the op by its own thread);
///        otherwise it stays queued.
template <typename T, typename Op>
int run_no_op_writes(const char* tname, bool drained_by_others, Op no_op)
{
    if constexpr (build_config::use_openmp)
    {
        const unsigned int every      = test_hooks::force_defer_every;
        test_hooks::force_defer_every = 1U;
        Array<T>         arr(1 << 18);
        const auto       size  = static_cast<int>(arr.chunk_size());
        const int        count = (1 << 18) / size; // chunks
        int              team  = 1;
        long             bad   = 0;
        std::atomic<int> wrote{0};
        std::atomic<int> read{0};
#pragma omp parallel num_threads(4) reduction(+ : bad)
        {
            begin_phase();
            const int  me           = pmp::thread_rank();
            const int  size_of_team = pmp::team_size();
            const auto all          = [size_of_team](std::atomic<int>& arrived)
            {
                arrived.fetch_add(1, std::memory_order_acq_rel);
                while (arrived.load(std::memory_order_acquire) < size_of_team)
                {
                    std::this_thread::yield();
                }
            };
            if (me == 0)
            {
                team = size_of_team;
            }
            arr[me * size] = T{5};
            all(wrote);
            if (drained_by_others)
            {
                bad += std::as_const(arr)[((me + 1) % size_of_team) * size] != T{5} ? 1 : 0;
            }
            all(read);
#pragma omp for schedule(static)
            for (int i = size_of_team * size; i < count * size; ++i)
            {
                no_op(arr, i);
            }
        }
        end_phase();
        test_hooks::force_defer_every = every;

        int held = 0;
        for (int c = 0; c < count; ++c)
        {
            const auto& chunk = arr.chunk_ref(static_cast<std::size_t>(c));
            if constexpr (requires { chunk.owns_live_buffer(); })
            {
                held += chunk.owns_live_buffer() ? 1 : 0; // zero_or_value
            }
            else
            {
                held += chunk.written() ? 1 : 0;
            }
        }
        const bool fine = bad == 0 && held <= team;
        println("[{}/{}] writes that change nothing, ops {}: {} chunks of {} hold a buffer, {} written, {} bad {}",
                variant_name(), tname, drained_by_others ? "applied by another thread" : "still queued", held, count,
                team, bad, fine ? "OK" : "FAIL");
        return fine ? 0 : 1;
    }
    else
    {
        return 0;
    }
}

/// @brief The owner field of a chunk's pending word: foreign_pending() for one rank, for
///        several, and for rank 4094, whose rank + 1 is the "several ranks" value.
int run_pending_owner()
{
    struct Word : DeferredReadGate<Word, DeferReadGate::precise>
    {
        std::atomic<std::int32_t> pending_ops_{0};
    };
    int  bad = 0;
    Word one;
    one.pending_publish(7);
    bad += one.foreign_pending(7, 0) ? 1 : 0;
    bad += one.foreign_pending(8, 0) ? 0 : 1;
    Word several;
    several.pending_publish(1);
    several.pending_publish(2);
    for (const int rank : {1, 2, 3, 4093, 4094, 4095, 65535})
    {
        bad += several.foreign_pending(rank, 0) ? 0 : 1;
    }
    println("[{}] the owner of a chunk's pending ops, ranks up to 65535: {} wrong {}", variant_name(), bad,
            bad == 0 ? "OK" : "FAIL");
    return bad == 0 ? 0 : 1;
}

int run(int argc, char** argv)
{
    // The forced-deferral hook (test_hooks.h), on for this harness only: one
    // write in 7 of every thread, unless a whole-tree build fixed another N.
    if constexpr (build_config::force_defer_every != 0U)
    {
        test_hooks::force_defer_every = build_config::force_defer_every;
    }
    else
    {
        test_hooks::force_defer_every = 7U;
    }
    if constexpr (!build_config::use_openmp)
    {
        println("[deferred_path] note: no OpenMP, no region to force the deferred path in");
    }
    else if constexpr (!test_hooks::force_defer_compiled)
    {
        println("[deferred_path] note: this build has no test hooks (CHUNK_TEST_HOOKS): no write is forced down "
                "the deferred path");
    }

    // 128 Ki elements: 512 chunks of 256, over a million deferred writes per run
    // of the harness, and a Debug build still under 20 s at 1 thread (each
    // deferred op is a context, a map entry and a replay -- forty times the cost
    // of the write it stands for).
    const long count = argc > 1 ? shrink_array::arg_number<long>(argv[1], 1L << 17, "N") : (1L << 17);

    Runtime::init(true);

    println("=== deferred_path_validation [variant = {}]  N={}  threads={}  force_defer_every={} ===", variant_name(),
            count, CHUNK_PMP_MAX_THREADS, test_hooks::force_defer_compiled ? test_hooks::force_defer_every : 0U);

    int fails = 0;

    const Scenario<int>    si{7, &chain_int<Array<int>>, &chain_int<std::vector<int>>};
    const Scenario<double> sd{3.5, &chain_double<Array<double>>, &chain_double<std::vector<double>>};
    const Scenario<bool>   sb{true, &chain_bool<Array<bool>>, &chain_bool<std::vector<bool>>};

    fails += run<int>("int", count, si);
    fails += run<double>("double", count, sd);
    fails += run<bool>("bool", count, sb);

    fails += run_returns<int>("int", count);
    fails += run_returns<long>("long", count);
    fails += run_returns<unsigned long>("ulong", count);
    fails += run_returns<float>("float", count);
    fails += run_returns<double>("double", count);
    fails += run_returns<std::complex<double>>("complex", count);

    fails += run_resize<int>("int", count);
    fails += run_resize<double>("double", count);
    fails += run_resize<bool>("bool", count);

    fails += run_cross_type_assign<double, int>("double = int", count);
    fails += run_cross_type_assign<long, int>("long = int", count);

    fails += run_replay_marks<int>("int", count);
    fails += run_replay_marks<double>("double", count);
    fails += run_replay_marks<bool>("bool", count);

    fails += run_late_writes<int>("int", count);
    fails += run_late_writes<double>("double", count);

    fails += run_pending_owner();

    fails += run_shared_iteration<int>("int");
    fails += run_shared_iteration<double>("double");

    fails += run_constant_over_own_op<int>("int = 0", 0, [](auto& arr, int i) { arr[i] = 0; });
    fails += run_constant_over_own_op<bool>("bool = false", false, [](auto& arr, int i) { arr[i] = false; });
    fails += run_constant_over_own_op<int>(
        "int fill_range_mt", 0,
        [](auto& arr, int i) { fill_range_mt(arr, static_cast<std::size_t>(i), static_cast<std::size_t>(i) + 1, 0); });
    if constexpr (!chunk_config::use_zero)
    {
        fails += run_constant_over_own_op<int>("int = 3", 3, [](auto& arr, int i) { arr[i] = 3; });
        fails += run_constant_over_own_op<int>(
            "int fill_range_mt 3", 3, [](auto& arr, int i)
            { fill_range_mt(arr, static_cast<std::size_t>(i), static_cast<std::size_t>(i) + 1, 3); });
        fails += run_constant_over_own_op<bool>("bool = true", true, [](auto& arr, int i) { arr[i] = true; });
    }

    for (const bool drained_by_others : {true, false})
    {
        fails += run_no_op_writes<int>("int +=", drained_by_others, [](auto& arr, int i) { arr[i] += 0; });
        fails += run_no_op_writes<int>("int |=", drained_by_others, [](auto& arr, int i) { arr[i] |= 0; });
        fails += run_no_op_writes<double>("double +=", drained_by_others, [](auto& arr, int i) { arr[i] += 0.0; });
    }

    // The hook really fired, in every build that has it (the deferral count
    // below needs CHUNK_STATS).
    if (test_hooks::force_defer_compiled && test_hooks::force_defer_every > 0)
    {
        const unsigned long forced = test_hooks::forced_deferrals.load();
        println("[{}] writes forced down the deferred path: {}", variant_name(), forced);
        if (forced == 0)
        {
            println("[{}] FAIL: the forced-deferral hook is on and fired 0 times -- the path was not exercised",
                    variant_name());
            ++fails;
        }
    }

#if CHUNK_OPT_STATS
    if (test_hooks::force_defer_compiled && test_hooks::force_defer_every > 0)
    {
        long deferred = 0;
        for (int v = 0; v < chunk_stats_n_variant; ++v)
        {
            deferred += reduce_chunk_stats(v).gate_deferred;
        }
        println("[{}] writes deferred: {}", variant_name(), deferred);
        if (deferred == 0)
        {
            println("[{}] FAIL: the knob is on and nothing was deferred -- the path was not exercised", variant_name());
            ++fails;
        }
    }
#endif

    release_chunk_pools();
    Runtime::shutdown();

    println("\n[{}] {}", variant_name(), fails == 0 ? "=== DEFERRED PATH OK ===" : "=== DEFERRED PATH FAILURES ===");
    return fails == 0 ? 0 : 1; // a count could read as 77 (skipped) or wrap to 0 mod 256
}

} // namespace validation::deferred_path_validation
