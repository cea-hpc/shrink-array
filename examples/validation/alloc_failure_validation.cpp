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
// Out-of-memory harness. Every variant, default static size and dyn.
// ============================================================================
//
// The per-chunk tables (chunk list, dirty bits, candidate flags, zero_any's
// slots) are the allocations of an array that grow with its size. Each one a
// call makes is failed in turn (test_hooks::fail_alloc_in):
//
//   grow       resize(), reserve(), push_back() past the capacity: std::bad_alloc,
//              and the array is the one before the call -- size, capacity,
//              elements -- still writable; the same call then succeeds;
//   shrink     resize() to fewer elements never throws;
//   rechunk    (dyn) rechunk_to(): std::bad_alloc, the elements, size and chunk size
//              those before the call, the active chunk size too; the same call then
//              succeeds; the chunks then compress as those of an array that never failed,
//              and the scratch array of the failed call logs no census.
//              RechunkDecider gives up without an exception;
//   second     (zero_or_value) set_second_value() to a new value: std::bad_alloc, the elements
//              and second value those before the call; another array declaring the value, and
//              the same call again, both get chunks that compress to it;
//   construct  std::bad_alloc, and nothing of the array is left registered.
//
// EXIT STATUS: 0 when every check holds, 1 otherwise, 77 without the hooks.

#include <new>         // std::bad_alloc
#include <string_view> // std::string_view
#include <utility>     // std::as_const

#include "chunk/runtime.h"             // Runtime::init
#include "chunk/bit.h"                 // is_bool_like_v
#include "chunk/internal/pmp_chunk.h"  // CHUNK_PMP_THREAD_CAPACITY
#include "chunk/internal/array_ids.h"  // ArrayIds::count
#include "chunk/internal/test_hooks.h" // fail_alloc_in
#include "chunk/internal/zero_chunk.h" // release_chunk_pools, Runtime::shutdown
#include "chunk/log.h"                 // logging::set_sink, configure (the census of a failed re-chunk)
#include "chunk/phases.h"              // compress_all
#include "chunk/print.h"               // shrink_array::println
#include "chunk/rechunk_decider.h"     // RechunkDecider

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name

namespace validation::alloc_failure_validation
{

using namespace shrink_array;

namespace
{

template <typename T>
using Index = Array<T>::IndexType;

/// @brief Chunks constant at T{}, constant at 1, and mixed, in turn.
template <typename T>
T expected(long i, long chunk_size)
{
    const long kind = (i / chunk_size) % 3;
    return static_cast<T>(kind == 0 ? 0 : (kind == 1 ? 1 : i % 2));
}

template <typename T>
void fill(Array<T>& arr)
{
    const auto csz = static_cast<long>(arr.chunk_size());
    for (long i = 0; i < static_cast<long>(arr.size()); ++i)
    {
        arr[static_cast<Index<T>>(i)] = static_cast<T>(1 - i % 2); // materialised first
    }
    for (long i = 0; i < static_cast<long>(arr.size()); ++i)
    {
        arr[static_cast<Index<T>>(i)] = expected<T>(i, csz);
    }
}

/// @brief Elements that differ from fill()'s below @p filled, from T{} above.
template <typename T>
long mismatches(const Array<T>& arr, long size, long filled)
{
    const auto csz = static_cast<long>(arr.chunk_size());
    long       bad = static_cast<long>(arr.size()) == size ? 0 : 1;
    for (long i = 0; i < static_cast<long>(arr.size()); ++i)
    {
        const T want = i < filled ? expected<T>(i, csz) : T{};
        bad += static_cast<T>(arr[static_cast<Index<T>>(i)]) == want ? 0 : 1;
    }
    return bad;
}

int report(const char* type, const char* what, int failures, long bad)
{
    // No allocation failed: the hook missed the call, and the check proved nothing.
    const bool ok = failures > 0 && bad == 0;
    println("[{}<{}>] {}: {} allocations failed in turn, {} wrong{}", variant_name(), type, what, failures, bad,
            ok ? "" : "  FAIL");
    return ok ? 0 : 1;
}

/// @brief Fail each allocation of @p grow in turn on a fresh array of @p size elements.
/// @param added how many elements @p grow adds.
template <typename T, typename Grow>
int run_grow(const char* type, const char* what, long size, long added, Grow grow)
{
    int  failures = 0;
    long bad      = 0;
    for (unsigned nth = 1;; ++nth)
    {
        Array<T> arr(static_cast<Index<T>>(size));
        fill<T>(arr);
        const auto capacity = arr.capacity();

        bool threw                = false;
        test_hooks::fail_alloc_in = nth;
        try
        {
            grow(arr);
        }
        catch (const std::bad_alloc&)
        {
            threw = true;
        }
        const bool fired          = test_hooks::fail_alloc_in == 0;
        test_hooks::fail_alloc_in = 0;
        if (!fired)
        {
            bad += mismatches<T>(arr, size + added, size); // went through: every allocation was tried
            break;
        }
        ++failures;
        bad += threw ? 0 : 1;
        bad += arr.capacity() == capacity ? 0 : 1;
        bad += mismatches<T>(arr, size, size);
        fill<T>(arr); // still writable
        compress_all();
        bad += mismatches<T>(arr, size, size);
        grow(arr);
        bad += mismatches<T>(arr, size + added, size);
    }
    return report(type, what, failures, bad);
}

template <typename T>
int run_shrink(const char* type)
{
    int  failures = 0;
    long bad      = 0;
    for (unsigned nth = 1;; ++nth)
    {
        Array<T> arr(static_cast<Index<T>>(100000));
        fill<T>(arr);
        test_hooks::fail_alloc_in = nth;
        try
        {
            arr.resize(static_cast<Index<T>>(1000));
        }
        catch (const std::bad_alloc&)
        {
            ++bad;
        }
        const bool fired          = test_hooks::fail_alloc_in == 0;
        test_hooks::fail_alloc_in = 0;
        bad += mismatches<T>(arr, 1000, 1000);
        arr.resize(static_cast<Index<T>>(100000)); // over the tables kept, or not
        bad += mismatches<T>(arr, 100000, 1000);
        fill<T>(arr);
        compress_all();
        bad += mismatches<T>(arr, 100000, 100000);
        if (!fired)
        {
            break;
        }
        ++failures;
    }
    // A serial build reallocates nothing to shrink zero and zero_or_value.
    return report(type, "shrink", failures + (build_config::threaded ? 0 : 1), bad);
}

template <typename T>
int run_construct(const char* type)
{
    using Ids           = internal::ArrayIds<typename Array<T>::ChunkType>;
    auto&      arrays   = *Array<T>::ProxyType::array_registry;
    const int  ids      = Ids::count();
    int        failures = 0;
    long       bad      = 0;
    const auto live     = [&arrays]
    {
        int count = 0;
        arrays.for_each_key([&count](auto) { ++count; });
        return count;
    };
    const int before = live();
    for (unsigned nth = 1;; ++nth)
    {
        bool threw                = false;
        test_hooks::fail_alloc_in = nth;
        try
        {
            const Array<T> arr(static_cast<Index<T>>(50000));
            bad += test_hooks::fail_alloc_in == 0 ? 1 : 0; // swallowed
        }
        catch (const std::bad_alloc&)
        {
            threw = true;
        }
        test_hooks::fail_alloc_in = 0;
        bad += live() == before ? 0 : 1;
        if (!threw)
        {
            break;
        }
        ++failures;
        Array<T> next(static_cast<Index<T>>(3000)); // takes the id the failed one gave back
        fill<T>(next);
        compress_all(); // walks the registered arrays
        bad += mismatches<T>(next, 3000, 3000);
    }
    bad += Ids::count() <= ids + 1 ? 0 : 1;
    return report(type, "construct", failures, bad);
}

/// @brief Elements that differ from @p expected at the geometry fill() ran at.
template <typename T>
long mismatches_at(const Array<T>& arr, long size, long fill_chunk_size)
{
    long bad = static_cast<long>(arr.size()) == size ? 0 : 1;
    for (long i = 0; i < static_cast<long>(arr.size()); ++i)
    {
        bad += static_cast<T>(arr[static_cast<Index<T>>(i)]) == expected<T>(i, fill_chunk_size) ? 0 : 1;
    }
    return bad;
}

/// @brief Sink: counts the census lines (an array's end-of-life statistics) in the int @p user.
///        Used by the dyn geometry only.
[[maybe_unused]] void count_census_lines(const logging::Record& record, void* user) noexcept
{
    if (record.message.find("chunks compressed") != std::string_view::npos)
    {
        ++*static_cast<int*>(user);
    }
}

/// @brief Fail each allocation of a re-chunk from @p from to @p to elements per chunk in turn.
/// @param size elements; 0: an empty array with a reserved capacity.
/// @param by_decider through RechunkDecider, which must not throw.
template <typename T>
int run_rechunk(const char* type, const char* what, long size, unsigned from, unsigned to, bool by_decider = false)
{
    const unsigned at_entry = active_chunk_size();
    int            failures = 0;
    long           bad      = 0;
    // The chunks an array filled twice, with no failed call in between, keeps materialised.
    long written_ref = 0;
    {
        Array<T> ref;
        ref.set_chunk_size(from);
        set_active_chunk_size(from);
        ref.resize(static_cast<Index<T>>(size));
        fill<T>(ref);
        fill<T>(ref);
        compress_all();
        written_ref = static_cast<long>(ref.written_chunk_count());
    }
    for (unsigned nth = 1;; ++nth)
    {
        Array<T> arr;
        arr.set_chunk_size(from);
        set_active_chunk_size(from);
        arr.resize(static_cast<Index<T>>(size));
        if (size == 0)
        {
            arr.reserve(100000);
        }
        fill<T>(arr);
        const unsigned active   = active_chunk_size();
        const auto     capacity = arr.capacity();
        RechunkPolicy  policy;
        policy.force_size = to;
        policy.force_at   = 0;
        policy.dry_run    = false;
        RechunkDecider decider(policy);

        const auto rechunk = [&]
        {
            if (by_decider)
            {
                (void)decider.template consider<T>(arr, 0, 0, "arr");
            }
            else
            {
                arr.rechunk_to(to);
            }
        };
        bool threw        = false;
        int  census_lines = 0; // the scratch array of a failed re-chunk is not an array that dies
        static_cast<void>(logging::configure("compress=info"));
        logging::set_sink(count_census_lines, &census_lines);
        test_hooks::fail_alloc_in = nth;
        try
        {
            rechunk();
        }
        catch (const std::bad_alloc&)
        {
            threw = true;
        }
        const bool fired          = test_hooks::fail_alloc_in == 0;
        test_hooks::fail_alloc_in = 0;
        logging::set_sink(nullptr);
        static_cast<void>(logging::configure("compress=warn"));
        bad += census_lines == 0 ? 0 : 1;
        bad += active_chunk_size() == active ? 0 : 1;
        if (fired)
        {
            ++failures;
            bad += threw != by_decider ? 0 : 1;
            bad += arr.chunk_size() == from ? 0 : 1;
            bad += arr.capacity() == capacity ? 0 : 1;
            bad += mismatches_at<T>(arr, size, from);
            fill<T>(arr); // still writable
            compress_all();
            bad += mismatches_at<T>(arr, size, from);
            // ... and still compressed: the chunks queued before the failed call are queued again.
            bad += static_cast<long>(arr.written_chunk_count()) == written_ref ? 0 : 1;
            rechunk();
        }
        bad += arr.chunk_size() == to ? 0 : 1;
        bad += static_cast<long>(arr.capacity()) >= (size == 0 ? 100000 : size) ? 0 : 1;
        compress_all();
        bad += mismatches_at<T>(arr, size, from);
        if (!fired)
        {
            break;
        }
    }
    set_active_chunk_size(at_entry);
    set_thread_chunk_size(at_entry);
    return report(type, what, failures, bad);
}

/// @brief Chunks of @p arr left materialised once it is written, then filled with @p value.
template <typename T>
long left_materialised(Array<T>& arr, T value)
{
    fill<T>(arr);
    for (long i = 0; i < static_cast<long>(arr.size()); ++i)
    {
        arr[static_cast<Index<T>>(i)] = value;
    }
    compress_all();
    return static_cast<long>(arr.written_chunk_count());
}

/// @brief Fail the steps of a new second value's registration in turn. A value per step: once
///        registered, it stays so for the program's life.
template <typename T>
int run_second_value(const char* type)
{
    constexpr long size     = 5000;
    const auto     n_steps  = static_cast<unsigned>(CHUNK_PMP_THREAD_CAPACITY) + 4U; // a list per rank, then the rest
    int            failures = 0;
    long           bad      = 0;
    for (unsigned nth = 1; nth <= n_steps; ++nth)
    {
        if (nth > 3 && nth + 6 < n_steps && nth != n_steps / 2)
        {
            continue; // the ranks' lists: the first, the middle and the last ones
        }
        const auto before = static_cast<T>(5);
        const auto value  = static_cast<T>(1000 + nth);
        Array<T>   arr(static_cast<Index<T>>(size));
        arr.set_second_value(before);
        fill<T>(arr);

        bool threw                = false;
        test_hooks::fail_alloc_in = nth;
        try
        {
            arr.set_second_value(value);
        }
        catch (const std::bad_alloc&)
        {
            threw = true;
        }
        const bool fired          = test_hooks::fail_alloc_in == 0;
        test_hooks::fail_alloc_in = 0;
        bad += threw == fired ? 0 : 1;
        bad += arr.second_value() == (fired ? before : value) ? 0 : 1;
        bad += mismatches<T>(arr, size, size);
        if (fired)
        {
            ++failures;
            bad += left_materialised<T>(arr, before);
        }
        Array<T> other(static_cast<Index<T>>(size));
        other.set_second_value(value);
        bad += left_materialised<T>(other, value);
        arr.set_second_value(value);
        bad += left_materialised<T>(arr, value);
    }
    return report(type, "second value", failures, bad);
}

template <typename T>
int run_type(const char* type)
{
    int fails = run_grow<T>(type, "resize", 5000, 95000, [](auto& arr) { arr.resize(100000); });
    fails += run_grow<T>(type, "resize from empty", 0, 50000, [](auto& arr) { arr.resize(50000); });
    fails += run_grow<T>(type, "reserve", 5000, 0, [](auto& arr) { arr.reserve(100000); });
    fails += run_grow<T>(type, "push_back", 0, 1, [](auto& arr) { arr.push_back(T{}); });
    if constexpr (build_config::chunk_dynamic)
    {
        fails += run_rechunk<T>(type, "rechunk x2", 100000, 64, 128);
        fails += run_rechunk<T>(type, "rechunk /2", 100000, 128, 64);
        fails += run_rechunk<T>(type, "rechunk x3/2", 100000, 256, 384);     // sizes that do not divide each other
        fails += run_rechunk<T>(type, "rechunk, sliced", 3000000, 256, 128); // > 8192 new chunks: several slices
        fails += run_rechunk<T>(type, "rechunk, reserved", 0, 128, 64);
        fails += run_rechunk<T>(type, "rechunk by the decider", 100000, 64, 128, /*by_decider=*/true);
    }
    if constexpr (requires { Array<T>::ProxyType::has_candidate_list(T{}); } && !is_bool_like_v<T>)
    {
        fails += run_second_value<T>(type);
    }
    return fails + run_shrink<T>(type) + run_construct<T>(type);
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    if constexpr (!test_hooks::fail_alloc_compiled)
    {
        println("alloc_failure_validation: the test hooks are not compiled in, skipped");
        return 77;
    }
    Runtime::init(true);
    println("=== alloc_failure_validation ({}) ===", variant_name());
    const int fails = run_type<double>("double") + run_type<bool>("bool");
    release_chunk_pools();
    Runtime::shutdown();
    println("\n[{}] {}", variant_name(), fails ? "=== ALLOC FAILURE FAILED ===" : "=== ALLOC FAILURE OK ===");
    return fails ? 1 : 0;
}

} // namespace validation::alloc_failure_validation
