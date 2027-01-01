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
// The guard of dekker::choose_next_phase_protocol(): one caller at a time.
// ============================================================================
//
// The choice of the next phase's handshake shape runs at a phase end, where
// no thread writes or reads through the handshake; it changes
// asymmetric_mode and plain variables (phase_start, ns_per_request), so two
// callers at once would break the protocol, not only its statistics. Check
// builds stop on it (ChoiceGuard, write_compress_sync_policy.h). Here:
//
//   - calls one after the other -- on one thread, then on threads joined in
//     turn, through the early returns (membarrier not registered yet) and
//     through the whole choice (registered, CHUNK_DEKKER auto) -- run on:
//     the guard is released on every return;
//   - in a child (this executable again, --concurrent): one thread holds the
//     guard, as a choice in progress would, while another calls the choice.
//     The child must stop, with the guard's message.
//
// Check builds with the asymmetric handshake only (the guard and the choice
// are compiled in there): 77 = skipped elsewhere (release, ThreadSanitizer,
// not Linux). Variant-agnostic; built for zero.
// ============================================================================

#include <atomic>  // std::atomic, std::memory_order
#include <chrono>  // std::chrono::milliseconds
#include <cstring> // std::strcmp
#include <latch>   // std::latch (the guard held before the second call)
#include <string>  // std::string
#include <thread>  // std::thread, std::this_thread::sleep_for

#include "chunk/config.h"                              // build_config::any_check, chunk_config::asymmetric_dekker
#include "chunk/internal/write_compress_sync_policy.h" // dekker::choose_next_phase_protocol, enter_choice, leave_choice
#include "chunk/internal/zero_chunk.h"                 // release_chunk_pools
#include "chunk/print.h"                               // shrink_array::println
#include "chunk/runtime.h"                             // Runtime::shutdown

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name

namespace validation::choice_guard_validation
{

using namespace shrink_array;

namespace
{

/// The child: a thread holds the guard while this one calls the choice. Returns
/// only if the guard did not stop it.
int concurrent()
{
    std::latch        held(1);
    std::atomic<bool> release{false};
    std::thread       holder(
        [&]
        {
            dekker::enter_choice(); // a choice in progress
            held.count_down();
            while (!release.load(std::memory_order_acquire))
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            dekker::leave_choice();
        });
    held.wait();
    dekker::choose_next_phase_protocol(); // the second caller: must stop here
    release.store(true, std::memory_order_release);
    holder.join();
    println("[choice_guard] the second caller was not stopped");
    return 0;
}

/// Calls in turn: three on this thread, then one on each of four threads,
/// joined one after the other.
void in_turn()
{
    for (int i = 0; i < 3; ++i)
    {
        dekker::choose_next_phase_protocol();
    }
    for (int t = 0; t < 4; ++t)
    {
        std::thread th([] { dekker::choose_next_phase_protocol(); });
        th.join();
    }
}

} // namespace

int run(int argc, char** argv)
{
    if (argc > 1 && std::strcmp(argv[1], "--concurrent") == 0)
    {
        return concurrent();
    }

    println("=== choice_guard_validation [variant = {}] ===", variant_name());
    if constexpr (!build_config::any_check || !chunk_config::asymmetric_dekker)
    {
        println("skipped: the guard is compiled in check builds with the asymmetric handshake only");
        return 77;
    }

    // In turn, before the registration (the early return), then after it.
    in_turn();
    {
        const Array<double> first(1); // registers membarrier()
    }
    in_turn();
    println("[choice_guard] calls in turn, before and after the registration: not stopped");

    const ProcessResult child = run_self(argv[0], {"--concurrent"});
    const bool          stop  = child.stopped();
    const bool          message =
        child.output.find("choose_next_phase_protocol() called by two threads at once") != std::string::npos;
    println("[choice_guard] two callers at once: {}, {}", stop ? "stopped" : "RAN ON",
            message ? "with the guard's message" : "WITHOUT the guard's message");
    if (!stop || !message)
    {
        println("---- child output ----\n{}----------------------", child.output);
    }

    release_chunk_pools();
    Runtime::shutdown();

    const bool ok = stop && message;
    println("\n[{}] {}", variant_name(), ok ? "=== CHOICE GUARD OK ===" : "=== CHOICE GUARD FAILURES ===");
    return ok ? 0 : 1;
}

} // namespace validation::choice_guard_validation
