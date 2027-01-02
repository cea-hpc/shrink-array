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

#pragma once

/**
 * @file memory_budget.h
 * @brief A memory budget for the process, checked where the phases end: the program is told
 *        before the system refuses memory, or kills it.
 *
 * A write to a compressed chunk may need a buffer, and running out of memory there is fatal
 * (docs/api.md, section 3). Most often the program does not even get that far: Linux grants
 * address space it cannot back, and kills the process (or the batch system does, at the job's
 * limit) when the pages are touched. A budget set below that limit leaves the program the time to
 * write a checkpoint, free something, or stop:
 *
 *     std::atomic<bool> stop_soon{false};
 *     shrink_array::set_memory_budget(std::size_t{200} << 30U, // 200 GiB
 *                                     [&](const shrink_array::MemoryUsage&) { stop_soon = true; });
 *     while (!stop_soon) { ... one time step ... }
 *
 * What is measured is the resident memory of the whole PROCESS, the program's own data and
 * other libraries included: it is what the system's limits count. Nothing is looked at during a
 * phase: one phase that goes from under the budget to over the system's limit is not seen in time.
 */

#include <cstddef>    // std::size_t
#include <functional> // std::function

namespace shrink_array
{

/// @brief The process's memory against the budget (set_memory_budget()).
struct MemoryUsage
{
    std::size_t resident = 0; ///< bytes of the process in memory; 0 where the system does not say
    std::size_t budget   = 0; ///< bytes allowed; 0: no budget

    /// @brief Is there a budget, and is the process over it?
    [[nodiscard]] bool over_budget() const noexcept
    {
        return budget != 0 && resident > budget;
    }
};

/// @brief What set_memory_budget() calls when the process is over its budget.
using MemoryBudgetHandler = std::function<void(const MemoryUsage&)>;

/**
 * @brief Call @p handler at the end of a phase that leaves the process over @p bytes of
 *        resident memory; @p bytes 0 takes the budget away.
 *
 * @details Checked at the end of finalize_parallel_phase(), finalize_parallel_phase_after_flush()
 *          and compress_all(), and of the parallel regions that the library sees end (OMPT,
 *          CHUNK_PHASES=auto or between), after the compression pass. In a serial build,
 *          finalize_parallel_phase() is the only place: call it after the writes.
 *
 *          Called ONCE when the budget is passed, then not again until the process has come
 *          back to 90 % of it or a new budget is set.
 *
 *          The exact size costs a walk of the page tables (tens of milliseconds for tens of
 *          gigabytes): taken at most 1 % of the time, and at once when the kernel's own count,
 *          cheap but late with many threads, passes the budget or comes back under it.
 *
 * @param bytes   the budget. Below the system's limit by what a phase may add.
 * @param handler run by the thread that ends the phase, outside any parallel region, maybe from
 *                the OpenMP runtime's callback. It may read arrays, call compress_all(),
 *                release_chunk_pools(), set_memory_budget() and memory_usage(), write files,
 *                set a flag for the program's main loop, or end the process. It must not write, resize,
 *                re-chunk or destroy an array: the phase may end inside a member of it, as
 *                shrink_to_fit(). An exception that leaves it stops the program.
 *                Empty: a warning in the library's log.
 * @note Sequential context, as Runtime::init(). One budget per process: the last one set.
 */
extern void set_memory_budget(std::size_t bytes, MemoryBudgetHandler handler = {});

/// @brief The process's resident memory now, exact, and its budget.
/// @details For a program that prefers to look by itself, once per time step for instance. Any
///          thread, any time; the cost is that of a walk of the page tables.
[[nodiscard]] extern MemoryUsage memory_usage();

} // namespace shrink_array
