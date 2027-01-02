/*
 * Copyright 2027 CEA (www.cea.fr)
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
 * @file memory_budget.cpp
 * @brief The memory budget of the process (chunk/memory_budget.h) and its check at the phase ends.
 */

#include <atomic>    // std::atomic, std::atomic_flag
#include <chrono>    // std::chrono::steady_clock (the pace of the exact readings)
#include <cstddef>   // std::size_t
#include <cstdint>   // std::int64_t
#include <exception> // std::exception, std::uncaught_exceptions
#include <mutex>     // std::mutex, std::scoped_lock
#include <utility>   // std::move

#include "chunk/internal/invariant_check.h"          // CHUNK_INVARIANT_FAILED (a handler that throws)
#include "chunk/internal/memory_budget_check.h"      // the verbs defined here
#include "chunk/internal/pmp_chunk.h"                // pmp::active_level
#include "chunk/log.h"                               // CHUNK_LOG
#include "chunk/memory_budget.h"                     // the declarations defined here
#include "fast_allocators/internal/os_diagnostics.h" // os::exact_resident_kib, os::resident_kib_estimate

namespace shrink_array
{

namespace
{

using BudgetClock = std::chrono::steady_clock;

/// The budget, alone: what a phase end reads when there is none.
constinit std::atomic<std::size_t> g_memory_budget{0};

/// A check, or the handler it called, is running: the phase ends of the handler check nothing.
constinit std::atomic_flag g_budget_checking{};

/// MemoryBudgetHold objects alive on this thread.
constinit thread_local int t_budget_holds = 0;

/// What goes with the budget. Under its mutex, which is not held while the handler runs.
struct BudgetState
{
    std::mutex              mtx;
    MemoryBudgetHandler     handler;
    std::size_t             last_estimate = 0; ///< the kernel's count at the last check
    BudgetClock::time_point next_exact{};      ///< no exact reading before
    bool                    told = false;      ///< the handler has been called for this excess
};

/// Immortal: an array destroyed at the exit of the process may still end a phase.
BudgetState& budget_state()
{
    static auto* const state = new BudgetState; // NOLINT(cppcoreguidelines-owning-memory): immortal
    return *state;
}

/// @p kib in bytes; 0 for the -1 of a system that does not say.
std::size_t budget_bytes(std::int64_t kib) noexcept
{
    return kib > 0 ? static_cast<std::size_t>(kib) * 1024 : 0;
}

/// Read the process's memory if it is time to, and say whether the handler is due.
/// @param usage  receives what was read.
/// @param handler receives the handler to call, which may itself set a new budget.
bool budget_passed(MemoryUsage& usage, MemoryBudgetHandler& handler)
{
    BudgetState&           state = budget_state();
    const std::scoped_lock lock(state.mtx);
    usage.budget = g_memory_budget.load(std::memory_order_relaxed);
    if (usage.budget == 0)
    {
        return false;
    }

    // The handler is due again once the process has come back under this.
    const std::size_t rearm = usage.budget - usage.budget / 10;
    // The kernel's count says which side of the line that matters the process is on; an exact
    // reading is made at once when it changes sides, and at its own pace otherwise.
    const std::size_t estimate = budget_bytes(fast_alloc::os::resident_kib_estimate());
    const std::size_t line     = state.told ? rearm : usage.budget;
    const bool        crossed  = (estimate > line) != (state.last_estimate > line);
    state.last_estimate        = estimate;
    const auto before          = BudgetClock::now();
    if (!crossed && before < state.next_exact)
    {
        return false;
    }
    usage.resident   = budget_bytes(fast_alloc::os::exact_resident_kib());
    const auto after = BudgetClock::now();
    state.next_exact = after + 100 * (after - before); // 1 % of the time

    if (usage.resident <= rearm)
    {
        state.told = false;
        return false;
    }
    if (state.told || !usage.over_budget())
    {
        return false;
    }
    handler    = state.handler; // may throw: before the handler counts as called
    state.told = true;
    return true;
}

} // namespace

void set_memory_budget(std::size_t bytes, MemoryBudgetHandler handler)
{
    BudgetState&           state = budget_state();
    const std::scoped_lock lock(state.mtx);
    state.handler       = std::move(handler);
    state.last_estimate = 0;
    state.next_exact    = {};
    state.told          = false;
    g_memory_budget.store(bytes, std::memory_order_relaxed);
    if (bytes != 0 && fast_alloc::os::resident_kib_estimate() < 0)
    {
        CHUNK_LOG(warn, memory,
                  "set_memory_budget(): the system does not give the process's memory, nothing is checked");
    }
}

MemoryUsage memory_usage()
{
    return MemoryUsage{.resident = budget_bytes(fast_alloc::os::exact_resident_kib()),
                       .budget   = g_memory_budget.load(std::memory_order_relaxed)};
}

void internal::check_memory_budget() noexcept
{
    if (g_memory_budget.load(std::memory_order_relaxed) == 0) [[likely]]
    {
        return;
    }
    // Inside a region: a compress_all() that did nothing, and no place for the handler.
    if (t_budget_holds != 0 || pmp::active_level() > 0 || g_budget_checking.test_and_set(std::memory_order_acquire))
    {
        return;
    }
    try
    {
        MemoryUsage         usage;
        MemoryBudgetHandler handler;
        if (budget_passed(usage, handler))
        {
            if (handler)
            {
                handler(usage);
            }
            else
            {
                CHUNK_LOG(warn, memory, "the process holds {} MiB, over its budget of {} MiB", usage.resident >> 20U,
                          usage.budget >> 20U);
            }
        }
    }
    catch (const std::exception& e)
    {
        // A phase may end in the OpenMP runtime's callback, which no exception can cross.
        CHUNK_INVARIANT_FAILED("an exception left the handler of set_memory_budget(): {}", e.what());
    }
    catch (...)
    {
        CHUNK_INVARIANT_FAILED("an exception left the handler of set_memory_budget()");
    }
    g_budget_checking.clear(std::memory_order_release);
}

internal::MemoryBudgetHold::MemoryBudgetHold() noexcept
{
    ++t_budget_holds;
}

internal::MemoryBudgetHold::~MemoryBudgetHold()
{
    --t_budget_holds;
}

internal::MemoryBudgetCheck::MemoryBudgetCheck() noexcept : exceptions_(std::uncaught_exceptions()) {}

internal::MemoryBudgetCheck::~MemoryBudgetCheck()
{
    if (std::uncaught_exceptions() == exceptions_)
    {
        check_memory_budget();
    }
}

} // namespace shrink_array
