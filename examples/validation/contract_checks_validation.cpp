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
// Contract checks harness. Every variant, by the compile-time macro
// (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: in a check build, a call that breaks one of these
// contracts stops the program with a message that names it.
//   force          a thread writes during another's Runtime::force_compression();
//   second_value   (zero_or_value) a thread writes during another's
//                  set_second_value() with a value new to the process;
//   finalize       two threads in finalize_parallel_phase() at once;
//   import_index   import_chunk() past the last chunk;
//   import_data    import_chunk() of a materialised state with no data.
// The first three are forced, not raced: the element's comparisons, which the
// step makes, hold it until the other thread has done the forbidden thing.
//
// Each misuse is a child process, which must die on the invariant. In `legal` the
// same calls are made as the contract asks, by a team at a barrier: nothing stops.
//
// Exit 0 = every misuse stopped, 1 = one went through, 77 = not a check build.
// ============================================================================

#include <atomic>  // std::atomic
#include <chrono>  // std::chrono::steady_clock, seconds
#include <compare> // std::strong_ordering
#include <cstddef> // std::size_t
#include <cstdint> // std::int64_t
#include <string>  // std::string
#include <thread>  // std::thread, std::this_thread::yield
#include <utility> // std::as_const

#include "chunk/internal/chunk_traits.h"   // forward decls + default IntType = int
#include "chunk/runtime.h"                 // Runtime::init, force_compression
#include "chunk/config.h"                  // build_config, chunk_config
#include "chunk/chunk_exchange.h"          // import_chunk, ChunkState
#include "chunk/phases.h"                  // finalize_parallel_phase
#include "chunk/internal/exclusive_step.h" // ExclusiveStep::active
#include "chunk/internal/pmp_chunk.h"      // CHUNK_PMP_NUM_THREADS, CHUNK_PMP_THREAD_RANK
#include "chunk/print.h"                   // shrink_array::println
#include "chunk/internal/zero_chunk.h"     // release_chunk_pools

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase / end_phase

namespace validation::contract_checks_validation
{

using namespace shrink_array;

namespace
{

std::atomic<bool> g_hold{false};   ///< the next comparison made inside the step under test waits
std::atomic<bool> g_inside{false}; ///< it does: the step is in progress
std::atomic<bool> g_done{false};   ///< the other thread did the forbidden thing, and survived

/// Which step a comparison must be in to be held.
bool (*g_in_step)() = nullptr;

template <typename Cond>
bool wait_until(const Cond& cond) noexcept
{
    const auto t0 = std::chrono::steady_clock::now();
    while (!cond())
    {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10))
        {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

void on_compare() noexcept
{
    if (g_hold.load(std::memory_order_relaxed) && g_in_step() && g_hold.exchange(false))
    {
        g_inside.store(true);
        static_cast<void>(wait_until([] { return g_done.load(); }));
    }
}

/// An integer whose comparisons can hold the step that makes them.
struct Probe
{
    std::int64_t v = 0;

    bool operator==(const Probe& other) const noexcept
    {
        on_compare();
        return v == other.v;
    }
    std::strong_ordering operator<=>(const Probe& other) const noexcept
    {
        on_compare();
        return v <=> other.v;
    }
};

using Arr  = Array<Probe>;
using Step = shrink_array::internal::ExclusiveStep<Arr::ChunkType>;

constexpr int chunks = 8;

/// Every chunk written, then zeroed: queued by the calling thread.
void queue_chunks(Arr& arr)
{
    const auto len = static_cast<int>(arr.size());
    for (const std::int64_t v : {1, 0})
    {
        for (int i = 0; i < len; ++i)
        {
            arr[i] = Probe{v};
        }
    }
}

int new_array_size()
{
    const Arr probe(0);
    return chunks * static_cast<int>(probe.chunk_size());
}

/// @brief Rank 0 runs @p step on its array; while it is held inside, rank 1 writes another
///        array of the type. Must not return 0.
template <typename StepFn>
int write_during(const StepFn& step)
{
    Arr arr(new_array_size());
    Arr other(new_array_size());
    maybe_set_second_value(arr, Probe{3});
    maybe_set_second_value(other, Probe{4});
    g_in_step = +[] { return Step::active(); };
    int team  = 1;
#pragma omp parallel num_threads(2)
    {
        begin_phase();
#pragma omp single
        team = CHUNK_PMP_NUM_THREADS;
        if (team == 2 && CHUNK_PMP_THREAD_RANK == 0)
        {
            queue_chunks(arr);
            g_hold.store(true);
            step(arr);
            g_done.store(true);
        }
        else if (team == 2)
        {
            if (wait_until([] { return g_inside.load() || g_done.load(); }) && g_inside.load())
            {
                other[0] = Probe{5};
            }
            g_done.store(true);
        }
    }
    println("[child] {}", team != 2 ? "one thread" : (g_inside.load() ? "the write went through" : "step NOT held"));
    return team == 2 ? 1 : 77;
}

/// @brief Two threads of the program end the phase at once.
int two_finalizes()
{
    static std::atomic<bool> in_pass{false};
    Arr                      arr(new_array_size());
    g_in_step = +[] { return in_pass.load(); };
#pragma omp parallel num_threads(2)
    {
        begin_phase();
#pragma omp single
        queue_chunks(arr);
    }
    in_pass.store(true);
    g_hold.store(true);
    std::thread second(
        []
        {
            if (wait_until([] { return g_inside.load() || g_done.load(); }) && g_inside.load())
            {
                finalize_parallel_phase();
            }
            g_done.store(true);
        });
    finalize_parallel_phase();
    g_done.store(true);
    second.join();
    println("[child] {}", g_inside.load() ? "both went through" : "the first one was NOT held");
    return 1;
}

int import_misuse(bool bad_index)
{
    Array<double>      arr(new_array_size());
    ChunkState<double> state;
    state.kind       = bad_index ? ChunkKind::second_value : ChunkKind::materialised; // no data
    state.value      = 2.0;
    const auto index = bad_index ? static_cast<std::size_t>(arr.chunk_count()) : 0U;
    const bool ok    = import_chunk(arr, index, state);
    println("[child] import_chunk returned {}", ok);
    return 1;
}

/// @brief The same calls inside the contract. @return the wrong elements.
int legal()
{
    Arr       arr(new_array_size());
    const int len = static_cast<int>(arr.size());
#pragma omp parallel num_threads(2)
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < len; ++i)
        {
            arr[i] = Probe{1};
        }
#pragma omp for schedule(static)
        for (int i = 0; i < len; ++i)
        {
            arr[i] = Probe{0};
        }
        Runtime::force_compression(); // every rank its own list; the loop's barrier before, one after
#pragma omp barrier
#pragma omp single
        maybe_set_second_value(arr, Probe{9});
#pragma omp for schedule(static)
        for (int i = 0; i < len; ++i)
        {
            arr[i] = Probe{i % 7};
        }
    }
    end_phase();
    int bad = 0;
    for (int i = 0; i < len; ++i)
    {
        bad += static_cast<Probe>(std::as_const(arr)[i]).v == i % 7 ? 0 : 1;
    }
    return bad;
}

int child(const std::string& mode)
{
    if (mode == "--force")
    {
        return write_during([](Arr&) { Runtime::force_compression(); });
    }
    if constexpr (chunk_config::use_zero_or_value)
    {
        if (mode == "--second_value")
        {
            return write_during([](Arr& arr) { maybe_set_second_value(arr, Probe{8}); });
        }
    }
    if (mode == "--finalize")
    {
        return two_finalizes();
    }
    return import_misuse(mode == "--import_index");
}

/// @brief Child @p mode must stop on a message that holds @p text. @return 1 if it does not.
int expect_stop(const char* self, const char* mode, const char* text)
{
    validation::ProcessOptions opt;
    opt.timeout_s                          = 60;
    opt.no_core                            = true;
    const validation::ProcessResult result = validation::run_self(self, {mode}, opt);
    if (result.exited && result.code == 77)
    {
        println("[{}] {:<15} skipped", variant_name(), mode);
        return 0;
    }
    const bool ok = result.stopped() && !result.timed_out && result.output.find(text) != std::string::npos;
    println("[{}] {:<15} {}", variant_name(), mode, ok ? "stopped" : "NOT STOPPED by its check");
    if (!ok)
    {
        println("---- child output (status {}) ----\n{}", result.shell_status(), result.output.c_str());
    }
    return ok ? 0 : 1;
}

int run_body(int argc, char** argv)
{
    if constexpr (!build_config::any_check)
    {
        println("=== contract_checks_validation [variant = {}]: check builds only, skipped ===", variant_name());
        return 77;
    }
    else
    {
        Runtime::init(true);
        if (argc > 1)
        {
            return child(argv[1]);
        }
        println("=== contract_checks_validation [variant = {}] ===", variant_name());
        int fails = expect_stop(argv[0], "--import_index", "import_chunk: chunk");
        fails += expect_stop(argv[0], "--import_data", "with no data");
        if constexpr (build_config::use_openmp)
        {
            // CHUNK_PHASES=between: force_compression() does nothing inside a region.
            if constexpr (chunk_config::embedded_compression)
            {
                fails += expect_stop(argv[0], "--force", "is in Runtime::force_compression()");
            }
            if constexpr (chunk_config::use_zero_or_value)
            {
                fails += expect_stop(argv[0], "--second_value", "is in set_second_value()");
            }
            // Where the library ends the phases, the queue is empty by the program's call.
            if constexpr (build_config::needs_explicit_phases)
            {
                fails += expect_stop(argv[0], "--finalize", "while another thread is ending the phase");
            }
        }
        const int bad = legal();
        println("[{}] legal calls: {} wrong element(s)", variant_name(), bad);
        println("=== CONTRACT CHECKS {} ===", fails + bad == 0 ? "OK" : "FAILED");
        return fails + bad == 0 ? 0 : 1;
    }
}

} // namespace

int run(int argc, char** argv)
{
    const int rc = run_body(argc, argv);
    release_chunk_pools();
    Runtime::shutdown();
    return rc;
}

} // namespace validation::contract_checks_validation
