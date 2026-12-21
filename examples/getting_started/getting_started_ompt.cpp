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

// Parallel multi-threaded writes to a compressed array, written as for a
// std::vector: plain `#pragma omp parallel for` loops, no parallel_phase().
// The same function fills a std::vector<double> and a zero_any::Array<double>
// from many threads at once; exit status 0 when the two read back the same,
// element by element.
//
// The library has to see where each parallel region begins and ends. Two builds do:
//   - Clang, oneAPI: the OpenMP runtime tells it, through the OMPT tool the library carries;
//   - GCC, whose libgomp has no OMPT: a library built with CHUNK_AUTOMATIC_PHASES=ON, which
//     defines libgomp's entry points in front of the runtime's (docs/getting_started.md,
//     section 5, says what that rests on).
// In another OpenMP build the phases would never be marked: write the regions with
// parallel_phase(), as getting_started.cpp does.

#include <utility> // std::as_const
#include <vector>  // std::vector, the reference

#include "chunk/zero_any_array.h" // shrink_array::zero_any::Array
#include "chunk/config.h"         // build_config::needs_explicit_phases
#include "chunk/print.h"          // shrink_array::println

namespace sa = shrink_array;
using shrink_array::println;

static_assert(
    sa::build_config::not_use_openmp || !sa::build_config::needs_explicit_phases,
    "getting_started_ompt needs a library that sees the parallel regions: the OMPT tool (Clang or oneAPI), or "
    "CHUNK_AUTOMATIC_PHASES=ON with GCC; otherwise, open the regions with parallel_phase() "
    "(getting_started.cpp)");

// Written once for both containers, run by all the threads of the region: the
// first eighth of the array gets varied values (those chunks keep a buffer),
// the rest of the first half one constant (those chunks compress), the second
// half is never written (compressed from the start).
template <typename Array>
static void fill(Array& arr, int count)
{
#pragma omp parallel for
    for (int i = 0; i < count / 2; ++i)
    {
        arr[i] = i < count / 8 ? 1.0 + static_cast<double>(i % 7) : 3.5;
    }
}

int main()
{
    const int                   count = 1 << 24; // 16 M doubles: 128 MiB as a std::vector
    std::vector<double>         ref(count);      // the reference: every element 0.0
    sa::zero_any::Array<double> arr(count);      // every element 0.0, no buffer allocated yet

    fill(ref, count);
    fill(arr, count); // the same parallel loop: no parallel_phase(), no begin/finalize calls

    // Read back in parallel, through a const reference (operator[] then returns a double).
    const auto& ca   = std::as_const(arr);
    int         diff = 0;
#pragma omp parallel for reduction(+ : diff)
    for (int i = 0; i < count; ++i)
    {
        if (ca[i] != ref[i])
        {
            ++diff;
        }
    }

    println("n = {} elements, {} different from the std::vector, chunks holding a buffer: {:.1f} %", count, diff,
            arr.stats());
    return diff == 0 ? 0 : 1;
}
