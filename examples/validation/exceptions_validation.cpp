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
// The exceptions of docs/api.md section 3, out-of-memory apart
// (alloc_failure_validation). Variant-agnostic, static or dyn.
// ============================================================================
//
// Guards ONE property: a wrong index or size throws the documented exception,
// that type and no other, and leaves the array as it was.
//
//   std::out_of_range    at(i) for i < 0, i == size(), i past it, on a const
//                        array and on one being written; front() and back() of
//                        an empty array: never filled, cleared, popped empty;
//   std::length_error    a negative count to the constructor, resize(),
//                        reserve() and assign(n, v).
//
// After each throw: same size and capacity, same elements; the array then takes
// writes, a resize and a compression as if nothing had happened. A constructor
// that threw leaves no array registered.
// An exception that leaves the body of a team or of a loop of the backend ends
// the program, at any team size, one included, and with a message (each case in a
// child); in a serial build it reaches the caller.
//
// Element types double, int and bool; indices int and std::int64_t.
//
// Exit status: 0 when every check holds, 1 otherwise.

#include <cstddef>   // std::size_t
#include <cstdint>   // std::int64_t
#include <exception> // std::exception
#include <limits>    // std::numeric_limits
#include <stdexcept> // std::out_of_range, std::length_error, std::runtime_error
#include <string>    // std::string, std::to_string (the children)
#include <typeinfo>  // typeid: that type and no other
#include <utility>   // std::as_const
#include <vector>    // std::vector (the reference)

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/internal/array_ids.h"    // ArrayIds::count
#include "chunk/internal/pmp_chunk.h"    // pmp::team, pmp::parallel_for, pmp::backend
#include "chunk/internal/zero_chunk.h"   // release_chunk_pools
#include "chunk/phases.h"                // parallel_phase
#include "chunk/print.h"                 // shrink_array::println

#include "validation_harness.h" // run_self; run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, maybe_set_second_value

namespace validation::exceptions_validation
{
using namespace shrink_array;

namespace
{

/// @brief Runs @p call: it must throw an @p Expected, exactly, with a message.
/// @return 1 when it does not, 0 otherwise.
template <typename Expected, typename Call>
int must_throw(const char* what, Call&& call)
{
    try
    {
        call();
    }
    catch (const std::exception& e)
    {
        if (typeid(e) == typeid(Expected) && e.what()[0] != '\0')
        {
            return 0;
        }
        println("[{}] {}: throws {} \"{}\"", variant_name(), what, typeid(e).name(), e.what());
        return 1;
    }
    println("[{}] {}: throws nothing", variant_name(), what);
    return 1;
}

template <typename T>
T value_at(std::size_t i)
{
    return i % 5 == 0 || i / 256 == 1 ? T{} : static_cast<T>((i % 50) + 1);
}

/// @brief 1 when @p a no longer holds @p ref at capacity @p capacity.
template <typename Arr, typename T>
int unchanged(const Arr& a, const std::vector<T>& ref, std::size_t capacity, const char* what)
{
    bool same = static_cast<std::size_t>(a.size()) == ref.size() && static_cast<std::size_t>(a.capacity()) == capacity;
    for (std::size_t i = 0; same && i < ref.size(); ++i)
    {
        same = a.at(static_cast<typename Arr::IndexType>(i)) == ref[i];
    }
    if (!same)
    {
        println("[{}] {}: the array changed", variant_name(), what);
    }
    return same ? 0 : 1;
}

template <typename T, typename Index>
int run_type()
{
    using Arr         = Array<T, Index>;
    const Index count = 900;
    int         fails = 0;

    Arr            a(count);
    std::vector<T> ref(static_cast<std::size_t>(count));
    for (Index i = 0; i < count; ++i)
    {
        a[i]                             = value_at<T>(static_cast<std::size_t>(i));
        ref[static_cast<std::size_t>(i)] = value_at<T>(static_cast<std::size_t>(i));
    }
    const auto  capacity = static_cast<std::size_t>(a.capacity());
    const Index lowest   = std::numeric_limits<Index>::min();
    const Index highest  = std::numeric_limits<Index>::max();

    // ---- at() ----
    for (const Index bad : {Index{-1}, lowest, count, static_cast<Index>(count + 1), highest})
    {
        fails += must_throw<std::out_of_range>("at(i) const", [&] { (void)std::as_const(a).at(bad); });
        fails += must_throw<std::out_of_range>("at(i) = v", [&] { a.at(bad) = T{1}; });
        fails += unchanged(a, ref, capacity, "at()");
    }

    // ---- a negative count ----
    for (const Index bad : {Index{-1}, lowest})
    {
        fails += must_throw<std::length_error>("resize(n)", [&] { a.resize(bad); });
        fails += unchanged(a, ref, capacity, "resize(n)");
        fails += must_throw<std::length_error>("reserve(n)", [&] { a.reserve(bad); });
        fails += unchanged(a, ref, capacity, "reserve(n)");
        fails += must_throw<std::length_error>("assign(n, v)", [&] { a.assign(bad, T{1}); });
        fails += unchanged(a, ref, capacity, "assign(n, v)");

        // A refused array that stayed registered would raise the count of identifiers.
        {
            const Arr warm(1);
        }
        const auto ids = internal::ArrayIds<typename Arr::ChunkType>::count();
        for (int k = 0; k < 20; ++k)
        {
            fails += must_throw<std::length_error>("Array(n)", [&] { const Arr refused(bad); });
        }
        {
            const Arr after(1);
        }
        if (internal::ArrayIds<typename Arr::ChunkType>::count() != ids)
        {
            println("[{}] Array(n): a refused constructor leaves an array registered", variant_name());
            ++fails;
        }
    }

    // ---- an empty array: never filled, cleared, popped ----
    Arr never(0);
    Arr cleared(a);
    cleared.clear();
    Arr popped(2);
    popped.pop_back();
    popped.pop_back();
    for (Arr* const empty : {&never, &cleared, &popped})
    {
        fails += must_throw<std::out_of_range>("front() const", [&] { (void)std::as_const(*empty).front(); });
        fails += must_throw<std::out_of_range>("back() const", [&] { (void)std::as_const(*empty).back(); });
        fails += must_throw<std::out_of_range>("front() = v", [&] { empty->front() = T{1}; });
        fails += must_throw<std::out_of_range>("back() = v", [&] { empty->back() = T{1}; });
        fails += must_throw<std::out_of_range>("at(0), empty", [&] { (void)std::as_const(*empty).at(0); });
        empty->push_back(T{1});
        if (empty->size() != 1 || T(empty->front()) != T{1} || T(empty->back()) != T{1})
        {
            println("[{}] an empty array does not take push_back() after a throw", variant_name());
            ++fails;
        }
    }

    // ---- and it goes on ----
    a.at(count - 1) = T{1};
    ref.back()      = T{1};
    a.at(0)         = T{1};
    ref.front()     = T{1};
    a.resize(count + 300);
    ref.resize(static_cast<std::size_t>(count) + 300);
    a.compress();
    fails += unchanged(a, ref, static_cast<std::size_t>(a.capacity()), "writes, resize() and compress() afterwards");
    return fails;
}

constexpr const char* thrown_text = "thrown in a region";

/// How a child of check_regions() opens the region its body throws in.
enum class Region
{
    team,           ///< pmp::team()
    team_of_one,    ///< pmp::team(), one thread asked
    no_team,        ///< pmp::parallel_for(), use_team false: what a short loop is
    loop,           ///< pmp::parallel_for()
    parallel_phase, ///< shrink_array::parallel_phase()
    count_
};

constexpr const char* region_names[] = {"team", "team of one", "loop without a team", "loop", "parallel_phase()"};

/// @brief The child: throw from the last rank's body, 0 when the exception came back here.
int child(Region region)
{
    try
    {
        const auto in_team = [](const pmp::Team& t)
        {
            if (t.rank() == t.size() - 1)
            {
                throw std::runtime_error(thrown_text);
            }
        };
        const auto in_loop = [](int i)
        {
            if (i == 99)
            {
                throw std::runtime_error(thrown_text);
            }
        };
        switch (region)
        {
            case Region::team:
                pmp::team(pmp::Options{.num_threads = 4}, in_team);
                break;
            case Region::team_of_one:
                pmp::team(pmp::Options{.num_threads = 1}, in_team);
                break;
            case Region::no_team:
                pmp::parallel_for(0, 100, pmp::Options{.use_team = false}, in_loop);
                break;
            case Region::loop:
                pmp::parallel_for(0, 100, pmp::Options{.num_threads = 4}, in_loop);
                break;
            case Region::parallel_phase:
                parallel_phase([&] { in_team(pmp::current_team()); });
                break;
            case Region::count_:
                break;
        }
    }
    catch (const std::runtime_error& e)
    {
        return std::string(e.what()) == thrown_text ? 0 : 1;
    }
    return 1;
}

/// @brief Every way to open a region: the program stops and says why (serial: the caller catches).
int check_regions(const char* self)
{
    int fails = 0;
    for (int k = 0; k < static_cast<int>(Region::count_); ++k)
    {
        const ProcessResult result = run_self(self, {"--throw", std::to_string(k)});
        bool                pass   = false;
        if constexpr (!pmp::threaded)
        {
            pass = result.ok();
        }
        else
        {
            pass = result.stopped() && !result.exited && result.output.find(thrown_text) != std::string::npos;
            if constexpr (pmp::backend == pmp::BackendKind::std_threads)
            {
                pass = pass && result.output.find("left the body of a parallel region") != std::string::npos;
            }
        }
        if (!pass)
        {
            println("[{}] an exception in a {}: status {}, output:\n{}", variant_name(), region_names[k],
                    result.shell_status(), result.output);
            ++fails;
        }
    }
    return fails;
}

} // namespace

int run(int argc, char** argv)
{
    Runtime::init(true);
    if (argc > 2 && std::string(argv[1]) == "--throw")
    {
        return child(static_cast<Region>(std::stoi(argv[2])));
    }
    println("=== exceptions_validation [variant = {}] ===", variant_name());
    int fails = 0;
    fails += run_type<double, int>();
    fails += run_type<double, std::int64_t>();
    fails += run_type<int, int>();
    fails += run_type<bool, int>();
    fails += check_regions(argv[0]);
    release_chunk_pools();
    Runtime::shutdown();
    println("{}", fails ? "=== EXCEPTIONS FAILED ===" : "=== EXCEPTIONS OK ===");
    return fails ? 1 : 0;
}

} // namespace validation::exceptions_validation
