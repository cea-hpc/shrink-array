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

/**
 * @file shrink_to_fit_validation.cpp
 * @brief After shrink_to_fit(), no uniform chunk keeps a buffer, in every build.
 *
 * @details shrink_to_fit() folds every chunk that has become constant. A serial
 *          zero_any queues its compression candidates and folds them in batches
 *          of half its list, from the write path; shrink_to_fit() swept the last,
 *          partial batch only in the OpenMP builds, so a serial build left up to
 *          that many uniform chunks materialised -- right values, memory kept.
 *          Here a few uniform chunks (far below a batch), each its own constant
 *          in zero_any (the first one, or a second one per chunk; the first one
 *          in the other variants), then shrink_to_fit(): every chunk must be
 *          compressed and read back its value.
 *
 *          Then the partial last chunk: a size that is not a multiple of the chunk
 *          size, every element written to a constant other than the one the chunk
 *          held (zero_any: a second constant; zero_or_value: its declared second
 *          value; zero: nothing to fold, the case passes trivially). The elements
 *          past size() keep the old constant; the scan compares only the elements
 *          below size(), so the last chunk folds too. A push_back() into the tail of
 *          that chunk, queued again, keeps its value (the pass reads the size at the
 *          scan, not at the enqueue); a resize() up then reads T{} past the old size,
 *          and the old elements keep their value.
 *          zero_or_value's serial build folds by counters, which count the whole
 *          chunk: there a counter that reaches the elements below size() is
 *          confirmed on the buffer (counter_says_full()).
 */

#include <type_traits> // std::conditional_t
#include <utility>     // std::as_const

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/zero_array.h"            // zero::Array
#include "chunk/zero_or_value_array.h"   // zero_or_value::Array
#include "chunk/zero_any_array.h"        // zero_any::Array
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/phases.h"                // parallel_phase
#include "chunk/config.h"                // chunk_config::use_zero*
#include "chunk/internal/pmp_chunk.h"    // pmp::current_team
#include "chunk/print.h"                 // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name

namespace validation::shrink_to_fit_validation
{

using namespace shrink_array;

namespace
{

using Arr = std::conditional_t<
    chunk_config::use_zero_any,
    zero_any::Array<double>,
    std::conditional_t<chunk_config::use_zero_or_value, zero_or_value::Array<double>, zero::Array<double>>>;

/// The value of chunk @p chunk. zero_any: zero for the even ones (the first
/// constant), chunk + 1 for the odd ones (one second constant per chunk, the
/// queued kind). zero and zero_or_value: zero everywhere -- zero compresses
/// to that constant only, and zero_or_value to a second one only when the
/// array declares it.
double chunk_value(int chunk)
{
    if (!chunk_config::use_zero_any || chunk % 2 == 0)
    {
        return 0.0;
    }
    return static_cast<double>(chunk + 1);
}

/// @p n_chunks uniform chunks written, then shrink_to_fit(): the chunks
/// still holding a buffer, plus the elements that read back wrong.
int one_case(int n_chunks)
{
    Arr        arr(0);
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    const int  count      = n_chunks * chunk_size;
    arr.resize(count);
    // The team's worksharing, not `omp for`: the std backend has no OpenMP, the
    // pragma would vanish and every rank would write every chunk.
    parallel_phase(
        [&]
        {
            pmp::current_team().for_static(0, n_chunks,
                                           [&](int chunk)
                                           {
                                               const double value = chunk_value(chunk);
                                               // Materialised first: a zero written into a chunk
                                               // never written would leave nothing to fold.
                                               arr[chunk * chunk_size] = value + 1.0;
                                               for (int offset = 0; offset < chunk_size; ++offset)
                                               {
                                                   arr[(chunk * chunk_size) + offset] = value;
                                               }
                                           });
        });
    arr.shrink_to_fit();

    const int   written = arr.written_chunk_count();
    int         wrong   = 0;
    const auto& carr    = std::as_const(arr);
    for (int index = 0; index < count; ++index)
    {
        if (carr[index] != chunk_value(index / chunk_size))
        {
            ++wrong;
        }
    }
    println("[{}/shrink-to-fit] {:4} uniform chunks: {} still hold a buffer, {} wrong element(s)  {}", variant_name(),
            n_chunks, written, wrong, written == 0 && wrong == 0 ? "ok" : "FAIL");
    return written + wrong;
}

/// A size of @p n_full chunks plus a partial one, every element written to the
/// fold value, then shrink_to_fit(): the chunks still holding a buffer, plus the
/// elements that read back wrong,
/// before and after a resize() up by one chunk. A template, so that the
/// set_second_value() branch is discarded for the variants without it.
template <typename A = Arr>
int tail_case(int n_full)
{
    A          arr(0);
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    const int  count      = (n_full * chunk_size) + (chunk_size / 2) + 3;
    // zero folds to zero only: written zero, nothing to fold.
    const double value = chunk_config::use_zero_any || chunk_config::use_zero_or_value ? 2.5 : 0.0;
    arr.resize(count);
    if constexpr (chunk_config::use_zero_or_value)
    {
        arr.set_second_value(value, /*message=*/false);
    }
    parallel_phase(
        [&]
        {
            pmp::current_team().for_static(0, count,
                                           [&](int index)
                                           {
                                               arr[index] = value + 1.0; // materialised first, as in one_case()
                                               arr[index] = value;
                                           });
        });
    arr.shrink_to_fit();

    const int   written = arr.written_chunk_count();
    int         wrong   = 0;
    const auto& carr    = std::as_const(arr);
    for (int index = 0; index < count; ++index)
    {
        wrong += carr[index] != value ? 1 : 0;
    }
    // The last chunk queued again (its last element changed and changed back), then a
    // push_back() of another value into its tail before any pass: the pass must
    // scan the size it reads then, not the one of the enqueue, or it folds the
    // pushed element away. push_back() does not empty the candidate lists.
    const double pushed = value + 4.0;
    arr[count - 1]      = pushed;
    arr[count - 1]      = value;
    arr.push_back(pushed);
    arr.shrink_to_fit();
    wrong += carr[count] != pushed ? 1 : 0;
    arr.pop_back();
    arr.resize(count + chunk_size);
    for (int index = 0; index < count + chunk_size; ++index)
    {
        wrong += carr[index] != (index < count ? value : 0.0) ? 1 : 0;
    }
    const bool ok = written == 0 && wrong == 0;
    println("[{}/shrink-to-fit] {:4} chunks + a partial one: {} still hold a buffer, {} wrong element(s)  {}",
            variant_name(), n_full, written, wrong, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    Runtime::init(true);
    int fails = 0;
    for (const int n_chunks : {1, 10, 100})
    {
        fails += one_case(n_chunks) != 0 ? 1 : 0;
    }
    for (const int n_full : {0, 1, 10})
    {
        fails += tail_case(n_full);
    }
    println("{}", fails ? "shrink_to_fit_validation: FAILED" : "shrink_to_fit_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::shrink_to_fit_validation
