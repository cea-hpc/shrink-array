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

// ============================================================================
// The process-wide membarrier() registration, reached from several policies
// at once. Variant-agnostic, like the other harnesses here.
// ============================================================================
//
// WriteCompressSyncPolicy<ProxyT>::ensure_initialized() runs once per policy
// -- one per element type -- and each one calls dekker::register_membarrier(),
// which sets process-wide state: membarrier_ready, asymmetric_mode and
// phase_start. The first arrays of two element types built on two threads at
// once reach it together; it must run its body once for the process, not
// once per policy (a late second body would rewrite asymmetric_mode under a
// phase another thread had already started, and phase_start is a plain
// variable).
//
// The harness starts one std::thread per element type, lets them all go at
// once (std::latch), and each builds the FIRST array of its type -- empty, so
// nothing is allocated and only the initialisation runs. Nothing before them
// builds an array or calls Runtime::init(). Then:
//
//   - register_membarrier() ran its body once (dekker::registrations), and
//     a later call does not run it again;
//   - membarrier_ready agrees with what register_membarrier() returns;
//   - asymmetric_mode is what the registration sets before any phase:
//     ready, and CHUNK_DEKKER not `symmetric`.
//
// The count is the check: the race leaves no other trace a test could rely
// on, and ThreadSanitizer misses it here (the constructors' cold-path lock
// orders the threads around their short bodies). Before the fix, every one
// of the eight threads ran the body, on every run. Serial
// builds have no policy to initialise: 77 = skipped.
// ============================================================================

#include <atomic>     // std::memory_order_acquire
#include <functional> // std::ref
#include <latch>      // std::latch (the threads start together)
#include <thread>     // std::thread
#include <vector>     // std::vector

#include "chunk/config.h"                              // build_config::threaded, chunk_config::asymmetric_dekker
#include "chunk/internal/write_compress_sync_policy.h" // dekker::*
#include "chunk/internal/zero_chunk.h"                 // release_chunk_pools
#include "chunk/print.h"                               // shrink_array::println
#include "chunk/runtime.h"                             // Runtime::shutdown

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name

namespace validation::membarrier_init_validation
{

using namespace shrink_array;

namespace
{

/// Build the first array of element type @p T once @p go opens.
template <typename T>
void first_array(std::latch& go)
{
    go.arrive_and_wait();
    const Array<T> arr;
    static_cast<void>(arr.size());
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    println("=== membarrier_init_validation [variant = {}] ===", variant_name());

    if constexpr (!build_config::threaded)
    {
        println("serial build: no policy to initialise, skipped");
        return 77;
    }

    // One thread per element type: eight policies, eight first constructors.
    constexpr int            n_types = 8;
    std::latch               go(n_types);
    std::vector<std::thread> threads;
    threads.reserve(n_types);
    threads.emplace_back(first_array<double>, std::ref(go));
    threads.emplace_back(first_array<float>, std::ref(go));
    threads.emplace_back(first_array<int>, std::ref(go));
    threads.emplace_back(first_array<unsigned>, std::ref(go));
    threads.emplace_back(first_array<long>, std::ref(go));
    threads.emplace_back(first_array<unsigned long>, std::ref(go));
    threads.emplace_back(first_array<short>, std::ref(go));
    threads.emplace_back(first_array<long long>, std::ref(go));
    for (auto& t : threads)
    {
        t.join();
    }

    int            fails  = 0;
    const unsigned bodies = dekker::registrations.load(std::memory_order_relaxed);
    const bool     ok     = dekker::register_membarrier(); // already done: returns the first answer
    const bool     ready  = dekker::membarrier_ready.load(std::memory_order_acquire);
    const bool     asym   = dekker::asymmetric_mode.load(std::memory_order_acquire);
    println("asymmetric_dekker={} registrations={} registered={} membarrier_ready={} asymmetric_mode={} protocol={}",
            chunk_config::asymmetric_dekker, bodies, ok, ready, asym, dekker::protocol_name());
    if (bodies != 1 || dekker::registrations.load(std::memory_order_relaxed) != 1)
    {
        println("FAIL: register_membarrier() ran its body {} times for {} policies (once per process expected)",
                dekker::registrations.load(std::memory_order_relaxed), n_types);
        ++fails;
    }
    if (ok != ready)
    {
        println("FAIL: register_membarrier() says {}, membarrier_ready is {}", ok, ready);
        ++fails;
    }
    if (!chunk_config::asymmetric_dekker && ready)
    {
        println("FAIL: membarrier_ready set in a build without the asymmetric handshake");
        ++fails;
    }
    if (const bool asym_expected = ready && dekker::protocol_choice() != dekker::ProtocolChoice::symmetric;
        asym != asym_expected)
    {
        println("FAIL: asymmetric_mode is {} before any phase, expected {}", asym, asym_expected);
        ++fails;
    }

    release_chunk_pools();
    Runtime::shutdown();

    println("\n[{}] {}", variant_name(),
            fails == 0 ? "=== MEMBARRIER INIT OK ===" : "=== MEMBARRIER INIT FAILURES ===");
    return fails == 0 ? 0 : 1;
}

} // namespace validation::membarrier_init_validation
