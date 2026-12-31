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

/**
 * @file region_storage_validation.cpp
 * @brief An array created, grown, shrunk and grown again INSIDE a parallel
 *        region -- one per thread, or one shared under `omp single` -- reads back
 *        exactly what std::vector would.
 *
 * @details The storage paths (create, resize, resize with a value, the
 *          written-chunk count) must never open an orphaned `omp for` when called
 *          inside a region. It is right only when the whole team runs it for the
 *          same array; called by ONE thread of the team -- under `omp single` or
 *          `omp masked`, the way a program grows an array in the middle of a
 *          parallel section -- the loop's implicit barrier is one the rest of the
 *          team never reaches (a hang; with `nowait`, 1/N of the range silently
 *          done).
 *
 *          Only one thread at a time for a shared array: its resize is a
 *          sequential point of the library. The other threads wait, at single's
 *          barrier or at the region's end.
 *
 *          Then the whole team at once: every thread builds, fills, reads back
 *          and destroys work arrays of its own, while the team also writes a
 *          shared array. Construction and destruction take the cold-path lock
 *          (internal/cold_path_lock.h), which keeps two constructors from growing
 *          the per-array tables at once; the element accesses take none. Each
 *          thread also grows its array there, with chunks of the shared one in
 *          its candidate list: resize()'s pass, which takes no writer handshake,
 *          runs on the resized array's candidates only
 *          (internal/own_candidates.h), never under the other threads' writes.
 *
 *          And a SHARED array resized under `omp single`, the team waiting at
 *          the single's barrier (docs/getting_started.md, section 5): every
 *          thread has chunks of it in its candidate list by then. resize() must
 *          purge the lists of every rank, not the caller's alone: the others
 *          would keep pointers into the chunk list it reallocates, and flags in
 *          the row it replaces.
 *
 *          The same array DESTROYED under `omp single`, and another built in its
 *          place: the lists of every rank must lose its chunks before they are
 *          freed, and keep those of a second array, which the team goes on
 *          writing. And the misuse, in a child process: a rank that queues a
 *          chunk while another tears a shared array down stops a check build
 *          (internal::ArrayUsers::SharedTeardown).
 *
 *          Each case checks every element. A hang shows as the ctest timeout.
 */

#include <atomic>      // std::atomic
#include <memory>      // std::unique_ptr, std::make_unique
#include <string>      // std::string
#include <thread>      // std::this_thread::yield
#include <type_traits> // std::conditional_t
#include <utility>     // std::as_const

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/zero_array.h"            // zero::Array
#include "chunk/zero_or_value_array.h"   // zero_or_value::Array
#include "chunk/zero_any_array.h"        // zero_any::Array
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/config.h"                // chunk_config::use_zero*, build_config::needs_explicit_phases
#include "chunk/phases.h"                // begin_parallel_phase / finalize_parallel_phase
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS, CHUNK_PMP_THREAD_RANK
#include "chunk/print.h"                 // shrink_array::println

#include "chunk/internal/array_users.h" // ArrayUsers::SharedTeardown (the misuse case)
#include "validation_harness.h"         // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h"         // Array, variant_name

namespace validation::region_storage_validation
{

using namespace shrink_array;

namespace
{

using Arr = std::conditional_t<
    chunk_config::use_zero_any,
    zero_any::Array<double>,
    std::conditional_t<chunk_config::use_zero_or_value, zero_or_value::Array<double>, zero::Array<double>>>;

/// @brief Elements of [@p first, @p last) that do not read @p want.
long mismatches(const Arr& arr, int first, int last, double want)
{
    long bad = 0;
    for (int i = first; i < last; ++i)
    {
        if (static_cast<double>(std::as_const(arr)[i]) != want)
        {
            ++bad;
        }
    }
    return bad;
}

/// @brief An array to grow and the one whose written chunks are counted.
struct Arrays
{
    explicit Arrays(int count) : a(count), w(count) {}
    Arr a;
    Arr w;
};

/**
 * @brief The storage life of an array created at @p count, on the calling thread:
 *        grown with and without a value, shrunk after writes, grown again (the
 *        regrown range must read 0); and the written-chunk count of @p arr.w.
 * @return the number of elements (or counts) that came out wrong
 */
long life_of_one_array(Arrays& arr, int count)
{
    long bad   = 0;
    Arr& arr_a = arr.a;

    bad += mismatches(arr_a, 0, count, 0.0); // as created (rebuild_storage)

    arr_a.resize(2 * count); // growth: new chunks constructed and initialised
    bad += mismatches(arr_a, 0, 2 * count, 0.0);

    arr_a.resize(3 * count, 2.5); // growth with a value: [2n, 3n) at 2.5
    bad += mismatches(arr_a, 0, 2 * count, 0.0);
    bad += mismatches(arr_a, 2 * count, 3 * count, 2.5);

    for (int i = 0; i < 3 * count; ++i) // every element non-zero
    {
        arr_a[i] = 1.0 + i;
    }
    arr_a.resize(count / 3 + 1); // shrink inside a chunk
    arr_a.resize(2 * count);     // regrown range: zeros, not the old values
    bad += mismatches(arr_a, count / 3 + 1, 2 * count, 0.0);

    // One element written in each of the first m chunks: m chunks written.
    Arr&       arr_w = arr.w;
    const auto csz   = static_cast<int>(arr_w.chunk_size());
    const int  half  = (count / csz) / 2;
    for (int c = 0; c < half; ++c)
    {
        arr_w[c * csz] = 7.0;
    }
    if (arr_w.written_chunk_count() != half)
    {
        ++bad;
    }
    return bad;
}

/// @brief What element @p index holds after round @p round of thread @p rank:
///        by chunk of 256, zeros, one constant, or values that all differ -- so
///        that the passes compress and the writes materialise.
double work_value(int rank, int round, int index)
{
    const int kind = (index / 256 + round) % 3;
    if (kind == 0)
    {
        return 0.0;
    }
    return kind == 1 ? 7.0 + rank : 1.0 + index + rank + round;
}

/// @brief One thread's work arrays, @p rounds times: one built, written twice
///        and read back, a second one built from it while the first is alive,
///        the first one grown, both destroyed.
/// @details Between its writes and its resize() the thread also writes its
///          share of @p shared, as the others do (a static `omp for`, nowait:
///          the same elements for a thread at every round, and nobody waits):
///          its candidate list then holds chunks of an array other threads
///          are writing, which the resize's pass must leave alone.
/// @param rank a number of this thread's own, to tell its values from the others'
/// @note Called by every thread of the team, the same number of rounds: the
///       loop on @p shared is a worksharing construct.
long work_arrays(Arr& shared, int count, int rank, int rounds)
{
    long bad = 0;
    for (int round = 0; round < rounds; ++round)
    {
        const int len = count / 16 + 37 * ((rank + round) % 5);
        Arr       mine(len);
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int i = 0; i < len; ++i)
            {
                mine[i] = work_value(rank, round + pass, i);
            }
        }
        Arr other(len / 2);
        for (int i = 0; i < len / 2; ++i)
        {
            other[i] = static_cast<double>(std::as_const(mine)[i]);
        }
#pragma omp for schedule(static) nowait
        for (int i = 0; i < count; ++i)
        {
            shared[i] = work_value(0, round, i);
        }
        const int grown = len + 700;
        mine.resize(grown);
        for (int i = len; i < grown; ++i)
        {
            mine[i] = work_value(rank, round, i);
        }
        for (int i = 0; i < grown; ++i)
        {
            bad += static_cast<double>(std::as_const(mine)[i]) != work_value(rank, i < len ? round + 1 : round, i);
        }
        for (int i = 0; i < len / 2; ++i)
        {
            bad += static_cast<double>(std::as_const(other)[i]) != work_value(rank, round + 1, i);
        }
    }
    return bad;
}

/// @brief A shared array of @p count elements, written then zeroed by the team
///        (each rank queues the chunks it zeroed), resized to @p new_count
///        under `omp single`, written again by the team; a second phase
///        zeroes it. @return the wrong elements.
long shared_resized_under_single(int count, int new_count)
{
    Arr shared(count);
#pragma omp parallel
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            begin_parallel_phase();
        }
#pragma omp for schedule(static)
        for (int i = 0; i < count; ++i)
        {
            shared[i] = 1.0;
        }
#pragma omp for schedule(static)
        for (int i = 0; i < count; ++i)
        {
            shared[i] = 0.0;
        }
#pragma omp single
        shared.resize(new_count); // a sequential point: the team is at this single's barrier
#pragma omp for schedule(static)
        for (int i = 0; i < new_count; ++i)
        {
            shared[i] = 2.0 + (i % 5);
        }
    }
    if constexpr (build_config::needs_explicit_phases)
    {
        finalize_parallel_phase();
    }
    long bad = static_cast<long>(shared.size()) != new_count;
    for (int i = 0; i < new_count; ++i)
    {
        bad += static_cast<double>(std::as_const(shared)[i]) != 2.0 + (i % 5);
    }
#pragma omp parallel
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            begin_parallel_phase();
        }
#pragma omp for schedule(static)
        for (int i = 0; i < new_count; ++i)
        {
            shared[i] = 0.0;
        }
    }
    if constexpr (build_config::needs_explicit_phases)
    {
        finalize_parallel_phase();
    }
    return bad + mismatches(shared, 0, new_count, 0.0);
}

/// @brief Two shared arrays of @p count elements, each written then zeroed by the
///        team (every rank has queued chunks of both). One is destroyed under
///        `omp single`, and a third one built there, which may take its memory
///        and its array_id; the team then writes the two that are left.
/// @return the wrong elements.
long shared_destroyed_under_single(int count)
{
    Arr  kept(count);
    auto doomed = std::make_unique<Arr>(count);
    auto fresh  = std::unique_ptr<Arr>();
#pragma omp parallel
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            begin_parallel_phase();
        }
        for (const double v : {1.0, 0.0})
        {
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i)
            {
                kept[i]      = v;
                (*doomed)[i] = v;
            }
        }
#pragma omp single
        {
            doomed.reset(); // a sequential point: the team is at this single's barrier
            fresh = std::make_unique<Arr>(count);
        }
#pragma omp for schedule(static)
        for (int i = 0; i < count; ++i)
        {
            kept[i]     = work_value(0, 0, i);
            (*fresh)[i] = work_value(0, 1, i);
        }
    }
    if constexpr (build_config::needs_explicit_phases)
    {
        finalize_parallel_phase();
    }
    long bad = 0;
    for (int i = 0; i < count; ++i)
    {
        bad += static_cast<double>(std::as_const(kept)[i]) != work_value(0, 0, i);
        bad += static_cast<double>(std::as_const(*fresh)[i]) != work_value(0, 1, i);
    }
    return bad;
}

/// @brief The child of the misuse case: one thread is inside the teardown of a
///        shared array while the other writes. Must not return.
/// @return 77 when the region got one thread, 1 when nothing stopped the write.
int write_during_shared_teardown()
{
    using Users = shrink_array::internal::ArrayUsers<Arr::ChunkType>;
    Arr               arr(100000);
    std::atomic<bool> tearing{false};
    std::atomic<bool> written{false};
    int               team = 1;
#pragma omp parallel num_threads(2)
    {
        if constexpr (build_config::needs_explicit_phases)
        {
            begin_parallel_phase();
        }
#pragma omp single
        team = CHUNK_PMP_NUM_THREADS;
        if (team == 2 && CHUNK_PMP_THREAD_RANK == 0)
        {
            const Users::SharedTeardown scope(/*own_rank=*/false);
            tearing.store(true);
            while (!written.load())
            {
                std::this_thread::yield();
            }
        }
        else if (team == 2)
        {
            while (!tearing.load())
            {
                std::this_thread::yield();
            }
            for (const double v : {1.0, 0.0}) // the zeros queue the chunk
            {
                for (int i = 0; i < 1024; ++i)
                {
                    arr[i] = v;
                }
            }
            written.store(true);
        }
    }
    println("[misuse] {}", team == 2 ? "the write went through" : "one thread: skipped");
    return team == 2 ? 1 : 77;
}

/// @brief The misuse case: the child must stop on the invariant. @return 1 if it does not.
int check_misuse_stops(const char* self)
{
    if constexpr (!build_config::any_check || !build_config::use_openmp || !chunk_config::write_marking)
    {
        println("[{}/region-storage] note: misuse case skipped (no check, no OpenMP, or no pass in the regions)",
                variant_name());
        return 0;
    }
    else
    {
        validation::ProcessOptions opt;
        opt.timeout_s                         = 60;
        opt.no_core                           = true;
        const validation::ProcessResult child = validation::run_self(self, {"--misuse"}, opt);
        if (child.exited && child.code == 77)
        {
            return 0;
        }
        const bool ok =
            child.stopped() && !child.timed_out && child.output.find("while rank 0 destroys") != std::string::npos;
        println("[{}/region-storage] write during a shared teardown : {}", variant_name(),
                ok ? "ok, stopped" : "FAIL, not stopped by the invariant");
        if (!ok)
        {
            println("---- child output (status {}) ----\n{}", child.shell_status(), child.output.c_str());
        }
        return ok ? 0 : 1;
    }
}

int report(const char* what, int count, long bad)
{
    println("[{}/region-storage] {:<22} n={:7} : {}", variant_name(), what, count, bad ? "FAIL" : "ok");
    if (bad)
    {
        println("  {} wrong element(s) or count(s)", bad);
    }
    return bad ? 1 : 0;
}

} // namespace

int run(int argc, char** argv)
{
    Runtime::init(true);
    if (argc > 1 && std::string(argv[1]) == "--misuse")
    {
        return write_during_shared_teardown();
    }
    println("=== region_storage_validation [variant = {}]  threads={} ===", variant_name(), CHUNK_PMP_MAX_THREADS);

    int fails = 0;
    // Below and above the 500-chunk threshold of the init loops, at any
    // geometry this suite builds (64 to 1024 elements per chunk).
    for (const int count : {20000, 700000})
    {
        {
            Arrays arr(count);
            fails += report("serial", count, life_of_one_array(arr, count));
        }

        long bad_single = 0;
#pragma omp parallel
        {
#pragma omp single
            {
                Arrays arr(count); // one thread of the team creates and uses it
                bad_single = life_of_one_array(arr, count);
            }
        }
        fails += report("omp single", count, bad_single);

        long bad_masked = 0;
#pragma omp parallel
        {
#ifdef __NVCOMPILER // no `masked` in nvc++ 26.3: `master` is the same construct
    #pragma omp master
#else
    #pragma omp masked
#endif
            {
                Arrays arr(count); // the primary thread; the others go to the region's end
                bad_masked = life_of_one_array(arr, count);
            }
        }
        fails += report("omp masked", count, bad_masked);

        // The whole team: work arrays of each thread's own, built and destroyed
        // at the same time, between two team loops on a shared array.
        long bad_each = 0;
        {
            constexpr int rounds = 6;
            Arr           shared(count);
#pragma omp parallel reduction(+ : bad_each)
            {
                if constexpr (build_config::needs_explicit_phases)
                {
                    begin_parallel_phase();
                }
                const int rank = CHUNK_PMP_THREAD_RANK;
#pragma omp for schedule(static)
                for (int i = 0; i < count; ++i)
                {
                    shared[i] = work_value(0, 0, i);
                }
                bad_each += work_arrays(shared, count, rank, rounds);
#pragma omp for schedule(static)
                for (int i = 0; i < count; ++i)
                {
                    shared[i] = work_value(0, 1, i);
                }
            }
            if constexpr (build_config::needs_explicit_phases)
            {
                finalize_parallel_phase();
            }
            for (int i = 0; i < count; ++i)
            {
                bad_each += static_cast<double>(std::as_const(shared)[i]) != work_value(0, 1, i);
            }
        }
        fails += report("omp parallel (each)", count, bad_each);

        fails += report("shared, grown in single", count, shared_resized_under_single(count, 4 * count));
        fails += report("shared, shrunk in single", count, shared_resized_under_single(count, count / 4));
        fails += report("shared, destroyed", count, shared_destroyed_under_single(count));
    }

    fails += check_misuse_stops(argv[0]);

    println("{}", fails ? "region_storage_validation: FAILED" : "region_storage_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::region_storage_validation
