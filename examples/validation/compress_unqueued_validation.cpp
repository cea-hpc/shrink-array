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
// compress() compresses the uniform chunks that no write had queued.
// ============================================================================
//
// A pass takes the queued chunks. A chunk can become uniform and stay out of the
// queues (zero_any: two threads completing it together on its first and last
// elements): outside a region, compress() scans the array for such chunks and
// compresses them.
//
// The miss is made here without a race: the elements of drained, varied chunks
// are overwritten in the buffers themselves, which marks nothing. compress() must
// then give every buffer back but those of the chunks left varied; the array must
// read back, take new writes and compress again.
//
// Then compress() inside a region, each thread on an array of its own: the
// chunks that thread queued are compressed there (zero, zero_any), but in a
// build that never compresses inside a region; all of them by compress() after it.
//
// And an array shrunk into the middle of a chunk: what the buffer holds past the
// new size must not keep that chunk materialised (zero scans the whole chunk).
//
// Every variant, every static size and dyn, at 1 and 8 threads. Exit status: 0
// when every check holds, 1 otherwise.
// ============================================================================

#include <utility> // std::as_const
#include <vector>  // std::vector

#include "chunk/config.h"             // build_config::threaded, chunk_config::embedded_compression
#include "chunk/internal/pmp_chunk.h" // pmp::team
#include "chunk/print.h"              // shrink_array::println
#include "chunk/runtime.h"            // Runtime::init

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, run_empty_phase

namespace validation::compress_unqueued_validation
{

using namespace shrink_array;

namespace
{

constexpr int n_chunks = 200;

int check(const char* what, long got, long want)
{
    println("  {:58} {:6} (want {}){}", what, got, want, got == want ? "" : "   <-- FAIL");
    return got == want ? 0 : 1;
}

/// The value the unqueued chunks hold: zero compresses to 0 only.
template <typename T>
T uniform_value()
{
    return chunk_config::use_zero_any || chunk_config::use_zero_or_value ? static_cast<T>(7) : T{};
}

template <typename T>
int run_unqueued(const char* type)
{
    println(" {}:", type);
    const T    uniform = uniform_value<T>();
    const auto sz      = static_cast<int>(Array<T>(1).chunk_size());
    const int  count   = (n_chunks * sz) - (sz / 2); // the last chunk partial
    const auto varied  = [](int i) { return static_cast<T>((i % 5) + 1); };
    const auto stays   = [](int c) { return c % 4 == 3; }; // these chunks stay varied
    Array<T>   arr(count);
    maybe_set_second_value(arr, uniform);
    for (int i = 0; i < count; ++i)
    {
        arr[i] = varied(i);
    }
    run_empty_phase();
    arr.compress();
    int fails = check("varied chunks, compress(): buffers", arr.written_chunk_count(), n_chunks);

    int kept = 0;
    for (int c = 0; c < n_chunks; ++c)
    {
        if (stays(c))
        {
            ++kept;
            continue;
        }
        T* const values = arr.chunk_ref(static_cast<std::size_t>(c)).values_load();
        for (int k = 0; k < sz; ++k)
        {
            values[k] = uniform;
        }
    }
    arr.compress();
    fails += check("uniform chunks never queued, compress(): buffers", arr.written_chunk_count(), kept);

    const auto wrong = [&](auto&& want)
    {
        long bad = 0;
        for (int i = 0; i < count; ++i)
        {
            bad += std::as_const(arr)[i] == want(i) ? 0 : 1;
        }
        return bad;
    };
    fails += check("wrong elements", wrong([&](int i) { return stays(i / sz) ? varied(i) : uniform; }), 0);

    // Materialised again, then uniform by ordinary writes: the queues still work.
    for (int i = 0; i < count; ++i)
    {
        arr[i] = varied(i + 1);
    }
    run_empty_phase();
    fails += check("written again: wrong elements", wrong([&](int i) { return varied(i + 1); }), 0);
    for (int i = 0; i < count; ++i)
    {
        arr[i] = uniform;
    }
    run_empty_phase();
    arr.compress();
    fails += check("uniform again, compress(): buffers", arr.written_chunk_count(), 0);
    fails += check("uniform again: wrong elements", wrong([&](int) { return uniform; }), 0);
    return fails;
}

/// A shrink into the middle of a chunk: what its buffer holds past the new size must
/// not keep the chunk materialised.
template <typename T>
int run_shrunk(const char* type)
{
    println(" {}, shrunk into the middle of a chunk:", type);
    const T    uniform = uniform_value<T>();
    const auto sz      = static_cast<int>(Array<T>(1).chunk_size());
    const int  count   = 3 * sz;
    const int  shrunk  = sz + (sz / 2);
    Array<T>   arr(count);
    maybe_set_second_value(arr, uniform);
    for (int i = 0; i < count; ++i)
    {
        arr[i] = static_cast<T>((i % 5) + 1);
    }
    run_empty_phase();
    arr.resize(shrunk);
    for (int i = 0; i < shrunk; ++i)
    {
        arr[i] = uniform;
    }
    run_empty_phase();
    int fails = 0;
    if constexpr (!build_config::threaded && chunk_config::use_zero)
    {
        // Serial zero: the last write compresses, no pass is needed.
        arr.assign(count, uniform_value<T>() + T{1});
        arr.resize(shrunk);
        for (int i = 0; i < shrunk; ++i)
        {
            arr[i] = T{};
        }
        fails += check("zero up to the new size, no compress(): buffers", arr.written_chunk_count(), 0);
    }
    arr.compress();
    fails += check("uniform up to the new size, compress(): buffers", arr.written_chunk_count(), 0);
    arr.resize(count);
    long bad = 0;
    for (int i = 0; i < count; ++i)
    {
        bad += std::as_const(arr)[i] == (i < shrunk ? uniform : T{}) ? 0 : 1;
    }
    fails += check("regrown: wrong elements", bad, 0);
    return fails;
}

/// Each thread of a region compresses its own array.
int run_in_region()
{
    println(" inside a region, an array per thread:");
    const int               n_arrays = 8;
    const int               uniform  = uniform_value<int>();
    std::vector<Array<int>> arrays(static_cast<std::size_t>(n_arrays));
    const int               count = 50 * static_cast<int>(Array<int>(1).chunk_size());
    for (auto& arr : arrays)
    {
        arr.resize(count);
        maybe_set_second_value(arr, uniform);
    }
    std::vector left(static_cast<std::size_t>(n_arrays), 0);
    begin_parallel_phase();
    pmp::team(pmp::Options{},
              [&](pmp::Team& team)
              {
                  team.for_static(0, n_arrays,
                                  [&](int a)
                                  {
                                      auto& arr = arrays[static_cast<std::size_t>(a)];
                                      for (int i = 0; i < count; ++i)
                                      {
                                          arr[i] = i % 3 + 1;
                                      }
                                      for (int i = 0; i < count; ++i)
                                      {
                                          arr[i] = uniform;
                                      }
                                      arr.compress();
                                      left[static_cast<std::size_t>(a)] = arr.written_chunk_count();
                                  });
              });
    finalize_parallel_phase();
    long left_inside = 0;
    long left_after  = 0;
    long bad         = 0;
    for (int a = 0; a < n_arrays; ++a)
    {
        auto& arr = arrays[static_cast<std::size_t>(a)];
        arr.compress();
        left_inside += left[static_cast<std::size_t>(a)];
        left_after += arr.written_chunk_count();
        for (int i = 0; i < count; ++i)
        {
            bad += std::as_const(arr)[i] == uniform ? 0 : 1;
        }
    }
    int fails = 0;
    // zero_or_value's compress() leaves the queued chunks to their pass inside a region.
    if (chunk_config::embedded_compression && !chunk_config::use_zero_or_value)
    {
        fails += check("buffers left by compress() in the region", left_inside, 0);
    }
    fails += check("buffers left by compress() after it", left_after, 0);
    fails += check("wrong elements", bad, 0);
    return fails;
}

} // namespace

int run([[maybe_unused]] int argc, [[maybe_unused]] char** argv)
{
    Runtime::init(true);
    println("=== compress_unqueued_validation [variant = {}] ===", variant_name());
    const int fails = run_unqueued<double>("double") + run_unqueued<int>("int") + run_shrunk<double>("double") +
                      run_shrunk<int>("int") + run_in_region();
    println("compress_unqueued_validation: {}", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}

} // namespace validation::compress_unqueued_validation
