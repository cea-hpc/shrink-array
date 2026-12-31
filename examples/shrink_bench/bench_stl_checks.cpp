/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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

/// @file bench_stl_checks.cpp
/// @brief Bodies of the --test_stl self-checks.

#include <cstdint>     // std::int64_t
#include <algorithm>   // std::find
#include <cstddef>     // std::size_t
#include <iostream>    // std::cout
#include <numeric>     // std::accumulate -- STL self-checks
#include <stdexcept>   // std::out_of_range, std::length_error -- STL self-checks
#include <type_traits> // std::is_same_v -- STL self-checks
#include <utility>     // std::as_const -- STL self-checks
#include <vector>      // std::vector

#include "bench_array.h"      // Array, second_value_d1
#include "bench_stl_checks.h" // the declarations defined here
#include "bench_utils.h"      // maybe_set_second_value

// The terminal colours. Declared here: the `using namespace shrink_array` of
// bench_init.cpp reaches this file in a unity build only (SHRINK_BENCH_UNITY).
using shrink_array::tc;

/// @brief Whether assign(count, value) gives count elements reading value.
/// @details A function of its own: inlined in run_stl_self_checks() with the other
///          blocks, GCC 16.1 warns of an uninitialised pointer in the vector baseline
///          (-Wmaybe-uninitialized, a false positive).
[[gnu::noinline]] static bool assign_sizes_and_fills(Int count)
{
    Array<double> arr(5);
    arr.assign(count, 2.5);
    const std::size_t size = arr.size();
    bool              all  = (size == static_cast<std::size_t>(count));
    for (std::size_t i = 0; all && i < size; ++i)
    {
        all = (arr[i] == 2.5);
    }
    return all;
}

bool run_stl_self_checks(bool test_stl)
{
    bool passed = true;

    // ─────────────────────────────────────────────────────────────────────────
    // STL-interface self-checks (--test_stl). Exercises the vector-like surface of
    // the chunked arrays (typedefs, at/front/back, iterators, rbegin/rend,
    // assign/swap, push_back, constructors, copies) against an independent oracle.
    // Everything used here exists on std::vector too, but the throw of front() on
    // an empty array: the same code runs on the std::vector baseline. Serial.
    if (test_stl)
    {
        std::cout << tc.bold << tc.cyan << "\n=== STL interface self-checks ===\n" << tc.reset;
        Int  failures = 0;
        auto expect   = [&](bool ok, const char* what)
        {
            if (!ok)
            {
                ++failures;
                std::cerr << "  [FAIL] " << what << "\n"; // stderr: the runner logs its tail
            }
            else
            {
                std::cout << "  [ ok ] " << what << "\n";
            }
        };

        // Fresh, deterministic array so the checks don't depend on the compute
        // loop's final state. Its size spans several chunks up to a chunk size of
        // 512; at 1024 it is a single partial chunk, without a boundary.
        constexpr Int n_stl = 1000;
        Array<double> vec(n_stl);
        for (Int i = 0; i < n_stl; ++i)
        {
            vec[i] = static_cast<double>(i);
        }

        // Independent oracle.
        double oracle_sum = 0.0;
        for (Int i = 0; i < n_stl; ++i)
        {
            oracle_sum += static_cast<double>(i);
        }

        // --- member typedefs are present and sane -----------------------------
        static_assert(std::is_same_v<Array<double>::value_type, double>);
        static_assert(std::is_same_v<Array<double>::size_type, std::size_t>);
        expect(vec.size() == static_cast<std::size_t>(n_stl), "size()");
        expect(!vec.empty(), "empty() == false on non-empty");

        // --- forward const iteration (range-for) matches operator[] -----------
        {
            double it_sum = 0.0;
            Int    count  = 0;
            for (const double value : std::as_const(vec))
            {
                it_sum += value;
                ++count;
            }
            expect(count == n_stl, "range-for visits every element");
            expect(it_sum == oracle_sum, "range-for sum == oracle");
        }

        // --- std::accumulate / std::find over const_iterator ------------------
        {
            const double acc = std::accumulate(vec.begin(), vec.end(), 0.0);
            expect(acc == oracle_sum, "std::accumulate == oracle");
            const auto it = std::find(vec.begin(), vec.end(), 512.0);
            expect(it != vec.end() && *it == 512.0, "std::find locates value across a chunk boundary");
        }

        // --- reverse iteration visits elements in reverse ---------------------
        {
            double rev_sum       = 0.0;
            Int    count         = 0;
            double prev          = 1e300;
            bool   monotone_down = true;
            for (auto r = vec.rbegin(); r != vec.rend(); ++r)
            {
                if (*r > prev)
                {
                    monotone_down = false;
                }
                prev = *r;
                rev_sum += *r;
                ++count;
            }
            expect(count == n_stl, "rbegin/rend visit every element");
            expect(rev_sum == oracle_sum, "reverse sum == forward sum");
            expect(monotone_down, "reverse order is strictly descending");
        }

        // --- at() / front() / back() ------------------------------------------
        expect(vec.at(0) == 0.0, "at(0)");
        expect(vec.at(n_stl - 1) == double(n_stl - 1), "at(last)");
        expect(vec.front() == 0.0, "front()");
        expect(vec.back() == double(n_stl - 1), "back()");

        // at() out-of-range throws, as std::vector's.
        {
            bool threw = false;
            try
            {
                (void)vec.at(n_stl);
            }
            catch (const std::out_of_range&)
            {
                threw = true;
            }
            expect(threw, "at(out-of-range) throws std::out_of_range");
        }
        // front()/back() on empty: our chunk container throws (safety choice);
        // std::vector leaves it UB, so only assert the throw in chunk mode.
        if constexpr (chunk_config::use_zero || chunk_config::use_zero_or_value || chunk_config::use_zero_any)
        {
            Array<double> empty_arr(0);
            bool          threw = false;
            try
            {
                (void)empty_arr.front();
            }
            catch (const std::out_of_range&)
            {
                threw = true;
            }
            expect(threw, "front() on empty throws (chunk mode)");
        }

        // A negative count: std::length_error from resize(), reserve() and the
        // constructor, as std::vector (whose size_type turns -1 into a count
        // past max_size()); the array is left as it was.
        {
            Array<double> arr(5);
            const auto    throws = [](auto&& call)
            {
                try
                {
                    call();
                }
                catch (const std::length_error&)
                {
                    return true;
                }
                return false;
            };
            expect(throws([&] { arr.resize(static_cast<Int>(-1)); }), "resize(-1) throws std::length_error");
            expect(throws([&] { arr.reserve(static_cast<Int>(-1)); }), "reserve(-1) throws std::length_error");
            expect(arr.size() == 5 && arr.capacity() < (std::size_t{1} << 32),
                   "resize(-1) / reserve(-1) leave the array as it was");
            expect(throws([] { Array<double> neg(static_cast<Int>(-1)); }), "Array(-1) throws std::length_error");
        }

        // --- non-const at() returns a write proxy (assignment goes through it) -
        vec.at(3) = -7.0;
        expect(vec.at(3) == -7.0, "non-const at() assigns via proxy");
        vec.at(3) = 3.0; // restore

        // --- assign(count, val) ----------------------------------------------
        expect(assign_sizes_and_fills(n_stl), "assign(count,val) sizes and fills");

        // --- swap() exchanges contents ----------------------------------------
        {
            Array<double> arr(n_stl);
            Array<double> other(n_stl);
            for (Int i = 0; i < n_stl; ++i)
            {
                arr[i]   = 1.0;
                other[i] = 9.0;
            }
            arr.swap(other);
            bool ok = true;
            for (Int i = 0; ok && i < n_stl; ++i)
            {
                ok = (arr[i] == 9.0 && other[i] == 1.0);
            }
            expect(ok, "swap() exchanges element contents");
        }

        // --- capacity() / reserve() / push_back / emplace_back / pop_back ----
        // The growth by one: within the capacity a push_back is a size
        // increment and one write; reserve() moves the chunk allocation up
        // front. std::vector has the same words, so the baseline runs this too.
        {
            Array<double> single(1);
            single.reserve(n_stl);
            const std::size_t cap = single.capacity();
            expect(cap >= static_cast<std::size_t>(n_stl), "reserve(n): capacity() >= n");
            expect(single.size() == 1, "reserve() leaves size() alone");
            for (Int i = 1; i < n_stl; ++i)
            {
                single.push_back(static_cast<double>(i));
            }
            expect(single.size() == static_cast<std::size_t>(n_stl), "push_back grows size() by one each");
            expect(single.capacity() == cap, "push_back within the capacity does not change it");
            single.emplace_back(2.5);
            expect(single.size() == static_cast<std::size_t>(n_stl) + 1 && single.back() == 2.5, "emplace_back(args)");
            single.pop_back();
            expect(single.size() == static_cast<std::size_t>(n_stl) && single.back() == double(n_stl - 1), "pop_back");
            bool ok = true;
            for (Int i = 1; i < n_stl; ++i)
            {
                ok = ok && (std::as_const(single)[i] == static_cast<double>(i));
            }
            expect(ok, "push_back'd elements read back");
            // Past the capacity: the push_back that needs a new chunk.
            const std::size_t before = single.size();
            for (std::size_t i = single.size(); i < cap + 3; ++i)
            {
                single.push_back(-1.0);
            }
            expect(static_cast<std::size_t>(single.size()) == cap + 3 && single.capacity() > cap &&
                       single.back() == -1.0 &&
                       std::as_const(single)[static_cast<Int>(before) - 1] == double(n_stl - 1),
                   "push_back past the capacity grows the storage and keeps the contents");
            single.clear();
        }

        // --- (first, last) and {…} constructors, assign(first, last) ---------
        {
            std::vector<double> src(n_stl);
            for (Int i = 0; i < n_stl; ++i)
            {
                src[static_cast<std::size_t>(i)] = 0.5 * static_cast<double>(i);
            }
            Array<double> ranged(src.begin(), src.end());
            bool          ok = static_cast<std::size_t>(ranged.size()) == src.size();
            for (Int i = 0; ok && i < n_stl; ++i)
            {
                ok = std::as_const(ranged)[i] == src[static_cast<std::size_t>(i)];
            }
            expect(ok, "(first, last) constructor copies the range");

            Array<double> il{1.0, 2.0, 3.0, 4.0};
            expect(il.size() == 4 && std::as_const(il)[0] == 1.0 && std::as_const(il)[3] == 4.0,
                   "initializer-list constructor");

            il.assign(src.begin() + 10, src.begin() + 20);
            expect(il.size() == 10 && std::as_const(il)[0] == 5.0 && std::as_const(il)[9] == 9.5,
                   "assign(first, last)");
            ranged.clear();
            il.clear();
        }

        // --- the copy is deep -------------------------------------------------
        // Copy constructor and copy-assignment: the copy reads back the source,
        // a write in the copy leaves the source alone (no aliasing of the
        // chunks), and a destination that held data is overwritten whole.
        {
            Array<double> copy(vec);
            bool          same = copy.size() == vec.size();
            for (Int i = 0; same && i < n_stl; ++i)
            {
                same = std::as_const(copy)[i] == std::as_const(vec)[i];
            }
            expect(same, "copy constructor: every element equal");
            copy[5] = -99.0;
            expect(std::as_const(vec)[5] == 5.0 && std::as_const(copy)[5] == -99.0,
                   "a write in the copy leaves the source alone (deep, not an alias)");

            Array<double> dst(3 * n_stl);
            for (Int i = 0; i < 3 * n_stl; ++i)
            {
                dst[i] = 7.0;
            }
            dst  = vec;
            same = dst.size() == vec.size();
            for (Int i = 0; same && i < n_stl; ++i)
            {
                same = std::as_const(dst)[i] == std::as_const(vec)[i];
            }
            expect(same, "copy-assignment over a larger array: sized and equal");
            const auto& d_alias = dst;     // through an alias: clang flags a literal `dst = dst`
            dst                 = d_alias; // self-assignment: a no-op
            expect(std::as_const(dst)[7] == 7.0, "self-assignment is a no-op");
            copy.clear();
            dst.clear();

            // zero_or_value: the array-level second value travels with the copy. A
            // generic lambda, so that the `if constexpr` discards the body on the
            // arrays that have no second_value().
            [&]<typename A>(A*)
            {
                if constexpr (requires(A probe) { probe.second_value(); })
                {
                    A s2(n_stl);
                    maybe_set_second_value(s2, second_value_d1);
                    for (Int i = 0; i < n_stl; ++i)
                    {
                        s2[i] = (i % 3 == 0) ? second_value_d1 : 0.0;
                    }
                    A    t2(s2);
                    bool ok = t2.second_value() == second_value_d1;
                    for (Int i = 0; ok && i < n_stl; ++i)
                    {
                        ok = std::as_const(t2)[i] == std::as_const(s2)[i];
                    }
                    expect(ok, "copy constructor carries zero_or_value's second value and its runs");
                    s2.clear();
                    t2.clear();
                }
            }(static_cast<Array<double>*>(nullptr));
        }

        // --- shrink_to_fit(): folds the candidates, returns the parked buffers.
        // Observable here as: it returns, and the contents are unchanged.
        {
            Array<double> zeros(n_stl);
            for (Int i = 0; i < n_stl; ++i)
            {
                zeros[i] = (i < n_stl / 2) ? 0.0 : static_cast<double>(i);
            }
            zeros.shrink_to_fit();
            bool ok = zeros.size() == static_cast<std::size_t>(n_stl);
            for (Int i = 0; ok && i < n_stl; ++i)
            {
                ok = std::as_const(zeros)[i] == ((i < n_stl / 2) ? 0.0 : static_cast<double>(i));
            }
            expect(ok, "shrink_to_fit keeps size and contents");
            zeros.clear();
        }

        if (failures == 0)
        {
            std::cout << tc.bold << tc.green << "STL self-checks: ALL PASSED\n" << tc.reset;
        }
        else
        {
            passed = false;
            std::cout << tc.bold << "STL self-checks: " << failures << " FAILURE(S)\n" << tc.reset;
        }
    }

    // === read-idempotence self-checks (--test_stl) ==========================
    // A read must have no observable side effect: two consecutive reads of the
    // same index return the same value, and the proxy's operator!= agrees with
    // operator T(). Both go through read_pure(): a comparison reading the chunk
    // without its synchronisation would make "arr[i] != x" disagree with
    // "T v = arr[i]" after a deferred write.
    if (test_stl)
    {
        std::cout << tc.bold << tc.cyan << "\n=== read-idempotence self-checks ===\n" << tc.reset;

        // Size spans many chunks (≈195 at chunk_size 512) so reads cross chunk
        // boundaries. Mixed data: one element in seven at the second value, the others
        // distinct. No chunk is uniform, so every read is of a materialised chunk.
        // maybe_set_second_value: zero_or_value only, a no-op on the other arrays.
        const std::int64_t nr = 100000;
        Array<double>      reads(nr);
        maybe_set_second_value(reads, second_value_d1); // second_value = 2.0
        for (std::int64_t i = 0; i < nr; ++i)
        {
            reads[i] = (i % 7 == 0) ? second_value_d1 : static_cast<double>(i);
        }

        std::int64_t idem_bad = 0; // two consecutive reads disagree (read has a side effect)
        std::int64_t ne_bad   = 0; // operator!= disagrees with operator T()
        std::int64_t first_i  = -1;
        for (std::int64_t i = 0; i < nr; ++i)
        {
            const double first_read  = reads[i]; // operator T() -> read_pure()
            const double second_read = reads[i]; // re-read: must equal first_read
            if (first_read != second_read)
            {
                if (first_i < 0)
                {
                    first_i = i;
                }
                ++idem_bad;
            }

            const double exp   = (i % 7 == 0) ? second_value_d1 : static_cast<double>(i);
            const bool   ne_op = (reads[i] != exp);   // through operator!=
            const bool   ne_t  = (first_read != exp); // through operator T()
            if (ne_op != ne_t)
            {
                if (first_i < 0)
                {
                    first_i = i;
                }
                ++ne_bad;
            }
        }

        if (idem_bad == 0 && ne_bad == 0)
        {
            std::cout << tc.bold << tc.green << "read-idempotence: ALL PASSED\n" << tc.reset;
        }
        else
        {
            passed = false;
            std::cerr << tc.bold << "read-idempotence: FAILURE(S) — " << idem_bad << " non-idempotent reads, " << ne_bad
                      << " operator!=/operatorT disagreements"
                      << " (first at i=" << first_i << ")\n"
                      << tc.reset;
        }

        reads.clear();
    }

    return passed;
}
