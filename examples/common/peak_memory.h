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
 * @file example_utils.h
 * @brief What the example programs (simple_array, vectorisation_demo,
 *        multi_mat) and shrink_bench share, none of it about the library: the
 *        memory figure in MiB, also left in memory_mo.txt, and the random seed
 *        kept in a file so that a run can be replayed.
 */

#pragma once

/**
 * @file peak_memory.h
 * @brief The largest resident size the process has had, for the examples' reports.
 */

#include <cstdint> // std::int64_t
#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h> // GetCurrentProcess

    #include <psapi.h> // GetProcessMemoryInfo
#else
    #include <sys/resource.h> // getrusage
#endif

namespace example_utils
{

/// @brief The peak resident size in KiB; -1 when the system does not say.
[[nodiscard]] inline std::int64_t peak_resident_kib()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &counters, sizeof(counters)) == 0)
    {
        return -1;
    }
    return static_cast<std::int64_t>(counters.PeakWorkingSetSize / 1024);
#else
    rusage usage{};
    return ::getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
#endif
}

} // namespace example_utils
