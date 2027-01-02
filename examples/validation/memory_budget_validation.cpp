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

// ============================================================================
// Memory budget harness (chunk/memory_budget.h). Variant-agnostic.
// ============================================================================
//
// The process's memory is driven by a ballast, pages mapped and touched here, so that the
// figures do not depend on the allocator of the build:
//   under    under the budget, the phase ends call nothing;
//   passed   over it, the handler is called once, outside any region, with figures that say
//            so, and not again while the process stays over;
//   again    back under the budget, then over it: called a second time;
//   library  a handler that compresses, gives the pools back, reads an array and sets another
//            budget: no deadlock, no second call, the values intact;
//   removed  budget 0: nothing is called;
//   log      without a handler, one warning on the log;
//   throws   an exception that leaves the handler stops the program with a message (a child).
//
// EXIT STATUS: 0 when every check holds, 1 otherwise, 77 where the process's memory cannot be read.

#include <algorithm>   // std::max, std::min
#include <chrono>      // std::chrono::steady_clock
#include <cstddef>     // std::size_t
#include <cstdlib>     // std::exit
#include <cstring>     // std::memset
#include <stdexcept>   // std::runtime_error (the handler that throws)
#include <string>      // std::string
#include <string_view> // std::string_view
#include <utility>     // std::as_const

#include "chunk/internal/pmp_chunk.h"           // CHUNK_PMP_IN_PARALLEL_REGION, pmp::team
#include "chunk/internal/zero_chunk.h"          // release_chunk_pools
#include "chunk/log.h"                          // logging::set_sink
#include "chunk/memory_budget.h"                // what is checked
#include "chunk/phases.h"                       // compress_all
#include "chunk/print.h"                        // shrink_array::println
#include "chunk/runtime.h"                      // Runtime::init
#include "fast_allocators/internal/os_memory.h" // os::map_pages, os::unmap_pages

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase, end_phase

#if defined(__SANITIZE_ADDRESS__)
    #define MEMORY_BUDGET_VALIDATION_ASAN 1
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer)
        #define MEMORY_BUDGET_VALIDATION_ASAN 1
    #endif
#endif
#ifndef MEMORY_BUDGET_VALIDATION_ASAN
    #define MEMORY_BUDGET_VALIDATION_ASAN 0
#endif

namespace validation::memory_budget_validation
{

using namespace shrink_array;

namespace
{

using Clock = std::chrono::steady_clock;

constexpr int n_elements = 1 << 16;

/// @brief Pages of this process, touched: its resident memory goes up, and down again.
class Ballast
{
  public:
    explicit Ballast(std::size_t bytes) : bytes_(bytes), pages_(fast_alloc::os::map_pages(bytes))
    {
        if (pages_ != nullptr)
        {
            std::memset(pages_, 1, bytes_);
        }
    }
    ~Ballast()
    {
        if (pages_ != nullptr)
        {
            (void)fast_alloc::os::unmap_pages(pages_, bytes_);
        }
    }
    Ballast(const Ballast&)            = delete;
    Ballast& operator=(const Ballast&) = delete;
    Ballast(Ballast&&)                 = delete;
    Ballast& operator=(Ballast&&)      = delete;

  private:
    std::size_t bytes_;
    void*       pages_;
};

double value(int i, int round)
{
    return (i / 1024) % 2 == 0 ? 0. : static_cast<double>(i % 7 + round);
}

/// @brief One phase: the team writes the whole array.
void run_phase(Array<double>& arr, int round)
{
    pmp::team(pmp::Options{},
              [&](pmp::Team& team)
              {
                  begin_phase();
                  team.for_static(0, n_elements, [&](int i) { arr[i] = value(i, round); });
              });
    end_phase();
}

int wrong_values(const Array<double>& arr, int round)
{
    int wrong = 0;
    for (int i = 0; i < n_elements; ++i)
    {
        wrong += static_cast<double>(arr[i]) == value(i, round) ? 0 : 1;
    }
    return wrong;
}

/// @brief Phases until @p done() or @p limit; whether it was done.
template <typename Done>
bool phases_until(Array<double>& arr, Clock::duration limit, Done done)
{
    const auto t0 = Clock::now();
    do
    {
        run_phase(arr, 1);
        if (done())
        {
            return true;
        }
    } while (Clock::now() - t0 < limit);
    return false;
}

/// @brief Longer than the library waits between two exact readings (100 times one's cost), 2 s at
///        most: on a loaded machine a reading can look far longer than it is.
Clock::duration exact_reading_period()
{
    const auto t0 = Clock::now();
    (void)memory_usage();
    return std::min<Clock::duration>(150 * (Clock::now() - t0) + std::chrono::milliseconds(50),
                                     std::chrono::seconds(2));
}

/// @brief Least distance from what the process holds to its budget. AddressSanitizer keeps up to
///        256 MiB of freed memory (its quarantine), which the phases fill as they go: the process
///        would not come back under 90 % of a closer budget.
constexpr std::size_t least_margin = std::size_t{MEMORY_BUDGET_VALIDATION_ASAN != 0 ? 384 : 64} << 20U;

/// @brief What the cases share: a budget above what the process holds, and a ballast past it.
struct Sizes
{
    std::size_t budget;
    std::size_t ballast;
};

Sizes sizes_now()
{
    const std::size_t held   = memory_usage().resident;
    const std::size_t margin = std::max(least_margin, held / 4);
    return Sizes{.budget = held + margin, .ballast = 2 * margin};
}

int report(const char* what, bool ok)
{
    println("[{}] {}{}", variant_name(), what, ok ? "" : "  FAIL");
    return ok ? 0 : 1;
}

constexpr auto deadline = std::chrono::seconds(60);

int run_calls(Array<double>& arr)
{
    int         fails = 0;
    int         calls = 0;
    bool        sane  = true;
    const Sizes sizes = sizes_now();
    set_memory_budget(sizes.budget,
                      [&](const MemoryUsage& usage)
                      {
                          ++calls;
                          sane = sane && usage.over_budget() && usage.budget == sizes.budget &&
                                 !CHUNK_PMP_IN_PARALLEL_REGION;
                      });
    (void)phases_until(arr, exact_reading_period(), [] { return false; });
    fails += report("under: no call", calls == 0 && !memory_usage().over_budget());
    {
        const Ballast ballast(sizes.ballast);
        (void)phases_until(arr, deadline, [&] { return calls != 0; });
        fails += report("passed: called at a phase end, outside any region", calls == 1 && sane);
        fails += report("passed: memory_usage() says so", memory_usage().over_budget());
        (void)phases_until(arr, exact_reading_period(), [] { return false; });
        fails += report("passed: once", calls == 1);
    }
    (void)phases_until(arr, exact_reading_period(), [] { return false; });
    {
        const Ballast ballast(sizes.ballast);
        (void)phases_until(arr, deadline, [&] { return calls != 1; });
        fails += report("again: a second call", calls == 2 && sane);
        set_memory_budget(0);
        (void)phases_until(arr, exact_reading_period(), [] { return false; });
        fails += report("removed: no call", calls == 2 && memory_usage().budget == 0);
    }
    return fails;
}

int run_library_calls(Array<double>& arr)
{
    int         calls      = 0;
    int         wrong      = -1;
    std::size_t new_budget = 0;
    const Sizes sizes      = sizes_now();
    set_memory_budget(sizes.budget,
                      [&](const MemoryUsage& usage)
                      {
                          ++calls;
                          compress_all();
                          release_chunk_pools();
                          wrong      = wrong_values(std::as_const(arr), 1);
                          new_budget = usage.resident + sizes.ballast;
                          set_memory_budget(new_budget, [&](const MemoryUsage&) { calls += 100; });
                      });
    const Ballast ballast(sizes.ballast);
    (void)phases_until(arr, deadline, [&] { return calls != 0; });
    (void)phases_until(arr, exact_reading_period(), [] { return false; });
    const bool kept = memory_usage().budget == new_budget;
    set_memory_budget(0);
    run_phase(arr, 2);
    return report("library: a handler that calls the library",
                  calls == 1 && wrong == 0 && kept && wrong_values(arr, 2) == 0);
}

void count_budget_warnings(const logging::Record& record, void* count) noexcept
{
    const bool budget = record.message.find("over its budget") != std::string_view::npos;
    *static_cast<int*>(count) += record.level == logging::Level::warn && budget ? 1 : 0;
}

int run_log(Array<double>& arr)
{
    int         warnings = 0;
    const Sizes sizes    = sizes_now();
    logging::set_sink(count_budget_warnings, &warnings);
    set_memory_budget(sizes.budget);
    const Ballast ballast(sizes.ballast);
    (void)phases_until(arr, deadline, [&] { return warnings != 0; });
    (void)phases_until(arr, exact_reading_period(), [] { return false; });
    logging::set_sink(nullptr);
    set_memory_budget(0);
    return report("log: one warning without a handler", warnings == 1);
}

[[noreturn]] void run_throwing_child(Array<double>& arr)
{
    set_memory_budget(1, [](const MemoryUsage&) { throw std::runtime_error("out of budget"); });
    run_phase(arr, 1);
    std::exit(0); // not expected: the handler was due at that phase end
}

} // namespace

int run(int argc, char** argv)
{
    Runtime::init(false);
    Array<double> arr(n_elements);
    if (argc > 1 && std::string_view(argv[1]) == "--throw")
    {
        run_throwing_child(arr);
    }
    if (memory_usage().resident == 0)
    {
        println("memory_budget_validation: the process's memory cannot be read: skipped");
        return 77;
    }
    int fails = run_calls(arr);
    fails += run_library_calls(arr);
    fails += run_log(arr);

    const ProcessResult child = run_self(argv[0], {"--throw"});
    fails += report("throws: the program stops and says why",
                    child.stopped() && child.output.find("out of budget") != std::string::npos);
    return fails == 0 ? 0 : 1;
}

} // namespace validation::memory_budget_validation
