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

// ============================================================================
// 64-bit index harness. Variant-agnostic: tests zero / zero_or_value / zero_any
// depending on the compile-time macro (CHUNK_VARIANT_ZERO*), like the
// other harnesses here.
// ============================================================================
//
// The arrays take their index type as a template parameter (IntType, `int`
// by default). Guards what a 64-bit index needs, an `int` one near the top of its
// range, and the re-chunk of every array of a type:
//
//   past-int-max  one Array<char, std::int64_t> of more than INT_MAX elements,
//                 written on both sides of 2^31 (sequentially, then from a
//                 parallel region), read back, zeroed and compressed. Almost
//                 every chunk stays at the first constant, so the array costs
//                 its chunk metadata (a few hundred MB), not the 2 GB of its
//                 elements -- the reason this can run anywhere.
//
//   mixed         `<double, int>` and `<double, std::int64_t>` arrays alive in one
//                 process, written in parallel, compressed, read back. The
//                 per-T machinery (proxies, registries, per-array_id tables,
//                 allocator keys) is shared by the two index types; it must
//                 neither cast every array to `<T, int>` (a 64-bit array read
//                 four bytes off) nor number the arrays of each index type
//                 separately (two arrays sharing one array_id). Under
//                 CHUNK_DYNAMIC, rechunk_all_to() is then run over the mixed
//                 registry: every array, of either index type, must come out
//                 at the new geometry with its values.
//
//   int-top-rechunk (CHUNK_DYNAMIC builds) one Array<char, int> of INT_MAX
//                 elements, its last ten written, re-chunked to the other
//                 geometry and back. The last chunk then ends at 2^31 or
//                 beyond, past the int range: the re-chunk must not compute
//                 that end, base + chunk_size, in int.
//                 Cheap like past-int-max: every other chunk is constant.
//
//   rechunk-all-16 (CHUNK_DYNAMIC builds) sixteen Array<float, int>, a type
//                 no other case uses, so float's registry holds exactly 16
//                 keys when rechunk_all_to()'s first re-chunk registers its
//                 tmp: the 17th, which reallocates a fresh std::vector
//                 (capacity 16) and moves zero_any's small table (16 inline)
//                 to its large one. rechunk_all_to() must not be walking the
//                 registry meanwhile. Every array must come out at the new
//                 geometry with its values.
//
// --size N (CHUNK_DYNAMIC builds): `mixed` starts at geometry N and re-chunks
// to 2N (to N/2 from N = 1024 on), where `past-int-max` then runs. With a size
// that is not a power of two (the ctest _np2 runs 384, so 384 -> 768), chunk_of /
// offset_of take the magic-number division rather than the shift, on both sides
// of 2^31 too.
//
// Exit 0 = every check holds. Any thread count (the tests run it at 1 and 8).

#include <climits>     // INT_MAX
#include <cstdint>     // std::int64_t
#include <memory>      // std::unique_ptr (rechunk-all-16)
#include <string_view> // --size
#include <utility>     // std::as_const
#include <vector>      // std::vector

#include "chunk/internal/chunk_traits.h"      // forward decls + default IntType = int
#include "chunk/zero_array.h"                 // zero::Array
#include "chunk/runtime.h"                    // Runtime::register_chunk_size, init
#include "chunk/internal/zero_chunk.h"        // release_chunk_pools
#include "chunk/config.h"                     // chunk_config::use_zero*, build_config::chunk_dynamic
#include "chunk/internal/pmp_chunk.h"         // CHUNK_PMP_MAX_THREADS
#include "chunk/internal/chunk_size_policy.h" // set_active_chunk_size, set_thread_chunk_size
#include "chunk/print.h"                      // shrink_array::println
#include "chunk/internal/env_parse.h"         // arg_number (checked, not atoi)

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase / end_phase, maybe_set_second_value

namespace validation::index64_validation
{

using namespace shrink_array;

namespace
{

static_assert(chunk_config::use_zero || chunk_config::use_zero_or_value || chunk_config::use_zero_any,
              "index64_validation must be built with CHUNK_VARIANT_ZERO, _ZERO_OR_VALUE or _ZERO_ANY");

/// The compression pass, driven the way the bench drives it: from a region.
template <typename Arr>
void compress_in_region(Arr& arr)
{
#pragma omp parallel
    {
        begin_phase();
#pragma omp single
        arr.compress();
    }
    end_phase();
}

// ---------------------------------------------------------------------------
// past-int-max
// ---------------------------------------------------------------------------
int check_past_int_max()
{
    const char* label = "past-int-max";
    using Big         = Array<char, std::int64_t>;

    // Three chunks' worth past INT_MAX at the largest geometry (4096), and an
    // odd tail so the last chunk is partial.
    const std::int64_t count = static_cast<std::int64_t>(INT_MAX) + (std::int64_t{3} * 4096) + 5;
    Big                big(count);
    maybe_set_second_value(big, char(9));
    const auto chunk_sz = static_cast<std::int64_t>(big.chunk_size());

    int bad = 0;
    if (big.size() != count)
    {
        println("[{}/{}] FAIL: size() = {}, expected {}", variant_name(), label, static_cast<std::int64_t>(big.size()),
                count);
        ++bad;
    }
    if (big.capacity() < static_cast<std::size_t>(count))
    {
        println("[{}/{}] FAIL: capacity() = {} < {}", variant_name(), label, big.capacity(), count);
        ++bad;
    }

    // Both sides of 2^31, and the chunk boundaries around it.
    const std::int64_t              huge = INT_MAX;
    const std::vector<std::int64_t> pos{0,
                                        1,
                                        chunk_sz - 1,
                                        chunk_sz,
                                        huge - chunk_sz,
                                        huge - 1,
                                        huge,
                                        huge + 1,
                                        huge + 2,
                                        huge + chunk_sz - 1,
                                        huge + chunk_sz,
                                        huge + (2 * chunk_sz),
                                        count - chunk_sz - 1,
                                        count - 2,
                                        count - 1};
    const auto                      value_at = [](std::size_t k) { return static_cast<char>(1 + (k % 7)); };

    // (1) sequential writes
    for (std::size_t k = 0; k < pos.size(); ++k)
    {
        big[pos[k]] = value_at(k);
    }

    const auto verify = [&](const char* step, auto expected)
    {
        int         nbad = 0;
        const auto& cbig = std::as_const(big);
        for (std::size_t k = 0; k < pos.size(); ++k)
        {
            const char want = expected(k);
            const char got  = cbig[pos[k]];
            if (const char gat = cbig.at(pos[k]); got != want || gat != want)
            {
                if (nbad < 5)
                {
                    println("[{}/{}] FAIL {}: [{}] = {}, at() = {}, expected {}", variant_name(), label, step, pos[k],
                            static_cast<int>(got), static_cast<int>(gat), static_cast<int>(want));
                }
                ++nbad;
            }
            // The neighbours nobody wrote are still the first constant.
            for (const std::int64_t probe_pos : {pos[k] - 2, pos[k] + 2})
            {
                if (probe_pos < 0 || probe_pos >= count)
                {
                    continue;
                }
                bool written = false;
                for (const std::int64_t position : pos)
                {
                    written = written || position == probe_pos;
                }
                if (!written && cbig[probe_pos] != char(0))
                {
                    if (nbad < 5)
                    {
                        println("[{}/{}] FAIL {}: untouched [{}] = {}", variant_name(), label, step, probe_pos,
                                static_cast<int>(cbig[probe_pos]));
                    }
                    ++nbad;
                }
            }
        }
        return nbad;
    };
    bad += verify("sequential", value_at);

    // (2) the same positions rewritten from a parallel region, one per
    //     iteration: each thread writes on both sides of 2^31
    const auto npos = static_cast<std::int64_t>(pos.size());
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static, 1)
        for (std::int64_t k = 0; k < npos; ++k)
        {
            big[pos[static_cast<std::size_t>(k)]] = value_at(static_cast<std::size_t>(k) + 3);
        }
    }
    end_phase();
    bad += verify("parallel", [&](std::size_t k) { return value_at(k + 3); });

    // (3) back to the first constant, then a compression pass
    for (const std::int64_t position : pos)
    {
        big[position] = char(0);
    }
    compress_in_region(big);
    bad += verify("zeroed+compressed", [](std::size_t) { return char(0); });

    if (!bad)
    {
        println("[{}/{}] OK: N={} (INT_MAX + {}), {} positions across 2^31, chunk_size={}", variant_name(), label,
                count, count - huge, pos.size(), chunk_sz);
    }
    return bad ? 1 : 0;
}

// ---------------------------------------------------------------------------
// int-top-rechunk
// ---------------------------------------------------------------------------
int check_int_top_rechunk()
{
    if constexpr (!build_config::chunk_dynamic)
    {
        return 0;
    }
    else
    {
        const char* label = "int-top-rechunk";
        using Top         = Array<char, int>;
        // INT_MAX elements: the last chunk, at any power-of-two (or 384, 768)
        // geometry, ends at or past 2^31.
        const int count = INT_MAX;
        Top       top(count);
        maybe_set_second_value(top, char(9));
        const auto     start = top.chunk_size();
        const unsigned other = (start >= 1024) ? start / 2 : start * 2;

        std::vector<int> pos;
        for (int k = 10; k >= 1; --k)
        {
            pos.push_back(count - k);
        }
        pos.push_back(count - static_cast<int>(start) - 1); // the chunk before the last
        pos.push_back(0);
        const auto value_at = [](std::size_t k) { return static_cast<char>(1 + (k % 7)); };
        for (std::size_t k = 0; k < pos.size(); ++k)
        {
            top[pos[k]] = value_at(k);
        }

        const auto verify = [&](const char* step, unsigned want_size)
        {
            int         nbad = 0;
            const auto& ctop = std::as_const(top);
            if (ctop.chunk_size() != want_size || ctop.size() != count)
            {
                println("[{}/{}] FAIL {}: chunk_size {} size {}, expected {} and {}", variant_name(), label, step,
                        ctop.chunk_size(), static_cast<std::int64_t>(ctop.size()), want_size, count);
                ++nbad;
            }
            for (std::size_t k = 0; k < pos.size(); ++k)
            {
                if (ctop[pos[k]] != value_at(k))
                {
                    if (nbad < 5)
                    {
                        println("[{}/{}] FAIL {}: [{}] = {}, expected {}", variant_name(), label, step, pos[k],
                                static_cast<int>(ctop[pos[k]]), static_cast<int>(value_at(k)));
                    }
                    ++nbad;
                }
            }
            for (const int untouched : {count - 11, count - static_cast<int>(start) - 2, 1})
            {
                if (ctop[untouched] != char(0))
                {
                    if (nbad < 5)
                    {
                        println("[{}/{}] FAIL {}: untouched [{}] = {}", variant_name(), label, step, untouched,
                                static_cast<int>(ctop[untouched]));
                    }
                    ++nbad;
                }
            }
            return nbad;
        };

        int bad = verify("written", start);
        top.rechunk_to(other);
        bad += verify("rechunked", other);
        top.rechunk_to(start);
        bad += verify("rechunked back", start);

        if (!bad)
        {
            println("[{}/{}] OK: <char,int> N=INT_MAX, last ten written, {} -> {} -> {}", variant_name(), label, start,
                    other, start);
        }
        return bad ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// mixed
// ---------------------------------------------------------------------------

/// Whole chunks of one value, so that the compression pass has constant
/// chunks to fold (to the first value, and to the second where one exists).
double pattern(int which, std::int64_t index, std::int64_t chunk_sz)
{
    const std::int64_t chunk_index = index / chunk_sz;
    switch (which)
    {
        case 0:
            return (chunk_index % 3 == 0) ? 0.0 : (chunk_index % 3 == 1) ? 1.0 : 1.0 + static_cast<double>(index % 97);
        case 1:
            return (chunk_index % 4 == 0)   ? 0.0
                   : (chunk_index % 4 == 1) ? 100.0
                                            : 100.0 + static_cast<double>(index % 89);
        default:
            return (chunk_index % 2 == 0) ? 7.0 : static_cast<double>(index % 5);
    }
}

template <typename Arr>
int verify_mixed(const char*  label,
                 const char*  step,
                 const Arr&   arr,
                 int          which,
                 std::int64_t count,
                 std::int64_t chunk_sz)
{
    int nbad = 0;
    for (std::int64_t i = 0; i < count; ++i)
    {
        const double want = pattern(which, i, chunk_sz);
        const double got  = arr[static_cast<Arr::IndexType>(i)];
        if (got != want)
        {
            if (nbad < 5)
            {
                println("[{}/{}] FAIL {}: array {} [{}] = {:g}, expected {:g}", variant_name(), label, step, which, i,
                        got, want);
            }
            ++nbad;
        }
    }
    return nbad;
}

int check_mixed()
{
    const char* label = "mixed";

    // Built alternately, so the per-T numbering is shared: <int>, <int64>, <int>.
    Array<double, int>          int_arr;
    Array<double, std::int64_t> long_arr;
    Array<double, int>          int_arr2;
    const auto                  chunk_sz = static_cast<std::int64_t>(int_arr.chunk_size());
    const std::int64_t          count    = (50 * chunk_sz) + 7;
    int_arr.resize(static_cast<int>(count));
    long_arr.resize(count);
    int_arr2.resize(static_cast<int>(count));
    maybe_set_second_value(int_arr, 1.0);
    maybe_set_second_value(long_arr, 100.0);
    maybe_set_second_value(int_arr2, 7.0);

    const auto fill = [&](std::int64_t round)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1)
            for (std::int64_t i = 0; i < count; ++i)
            {
                int_arr[static_cast<int>(i)]  = pattern(0, i, chunk_sz) + static_cast<double>(round);
                long_arr[i]                   = pattern(1, i, chunk_sz) + static_cast<double>(round);
                int_arr2[static_cast<int>(i)] = pattern(2, i, chunk_sz) + static_cast<double>(round);
            }
        }
        end_phase();
    };
    // A round of other values first, so the real one overwrites materialised
    // chunks and leaves some of them constant again: compression candidates.
    fill(3);
    fill(0);

    int bad = 0;
    bad += verify_mixed(label, "written", std::as_const(int_arr), 0, count, chunk_sz);
    bad += verify_mixed(label, "written", std::as_const(long_arr), 1, count, chunk_sz);
    bad += verify_mixed(label, "written", std::as_const(int_arr2), 2, count, chunk_sz);

    compress_in_region(int_arr);
    compress_in_region(long_arr);
    compress_in_region(int_arr2);
    bad += verify_mixed(label, "compressed", std::as_const(int_arr), 0, count, chunk_sz);
    bad += verify_mixed(label, "compressed", std::as_const(long_arr), 1, count, chunk_sz);
    bad += verify_mixed(label, "compressed", std::as_const(int_arr2), 2, count, chunk_sz);

    if constexpr (build_config::chunk_dynamic)
    {
        // One walk of the per-T registry, which holds both index types.
        const unsigned int tgt =
            (chunk_sz >= 1024) ? static_cast<unsigned int>(chunk_sz / 2) : static_cast<unsigned int>(chunk_sz * 2);
        Array<double, int>::rechunk_all_to(tgt);
        // rechunk_all_to() leaves the active geometry as it found it: the
        // caller moves it, once, before the next writes.
        set_active_chunk_size(tgt);
        set_thread_chunk_size(tgt);
        Runtime::register_chunk_size(tgt);

        for (const unsigned int got : {int_arr.chunk_size(), long_arr.chunk_size(), int_arr2.chunk_size()})
        {
            if (got != tgt)
            {
                println("[{}/{}] FAIL rechunk_all_to: chunk_size {}, expected {}", variant_name(), label, got, tgt);
                ++bad;
            }
        }
        bad += verify_mixed(label, "rechunked", std::as_const(int_arr), 0, count, chunk_sz);
        bad += verify_mixed(label, "rechunked", std::as_const(long_arr), 1, count, chunk_sz);
        bad += verify_mixed(label, "rechunked", std::as_const(int_arr2), 2, count, chunk_sz);

        // And the arrays still take writes and compress at the new geometry.
        fill(0);
        compress_in_region(long_arr);
        bad += verify_mixed(label, "rechunked+rewritten", std::as_const(int_arr), 0, count, chunk_sz);
        bad += verify_mixed(label, "rechunked+rewritten", std::as_const(long_arr), 1, count, chunk_sz);
        bad += verify_mixed(label, "rechunked+rewritten", std::as_const(int_arr2), 2, count, chunk_sz);
    }

    if (!bad)
    {
        println("[{}/{}] OK: <double,int> x2 and <double,int64> x1, M={}, written in parallel, compressed{}",
                variant_name(), label, count, build_config::chunk_dynamic ? ", rechunked together" : "");
    }
    return bad ? 1 : 0;
}

/// @brief Element @p i of array @p k in rechunk-all-16: even chunks at 2 (a second
///        value where the variant has one), the others varied; exact in a float.
float growing_value(int k, std::int64_t i, std::int64_t chunk_sz)
{
    return ((i / chunk_sz) % 2 == 0) ? 2.0F : static_cast<float>((k * 1000) + (i % 97));
}

int check_rechunk_all_growing_registry()
{
    if constexpr (!build_config::chunk_dynamic)
    {
        return 0;
    }
    const char*   label = "rechunk-all-16";
    constexpr int n_arr = 16;
    using A             = Array<float, int>;

    std::vector<std::unique_ptr<A>> arrs;
    arrs.reserve(n_arr);
    for (int k = 0; k < n_arr; ++k)
    {
        arrs.push_back(std::make_unique<A>());
    }
    const auto         chunk_sz = static_cast<std::int64_t>(arrs[0]->chunk_size());
    const std::int64_t count    = (3 * chunk_sz) + (chunk_sz / 2);
    for (int k = 0; k < n_arr; ++k)
    {
        A& arr = *arrs[static_cast<std::size_t>(k)];
        arr.resize(static_cast<int>(count));
        maybe_set_second_value(arr, 2.0F);
        for (std::int64_t i = 0; i < count; ++i)
        {
            arr[static_cast<int>(i)] = growing_value(k, i, chunk_sz);
        }
    }

    const unsigned int tgt =
        (chunk_sz >= 1024) ? static_cast<unsigned int>(chunk_sz / 2) : static_cast<unsigned int>(chunk_sz * 2);
    A::rechunk_all_to(tgt);

    int bad = 0;
    for (int k = 0; k < n_arr; ++k)
    {
        const A& arr = *arrs[static_cast<std::size_t>(k)];
        if (arr.chunk_size() != tgt)
        {
            println("[{}/{}] FAIL array {}: chunk_size {}, expected {}", variant_name(), label, k, arr.chunk_size(),
                    tgt);
            ++bad;
        }
        for (std::int64_t i = 0; i < count; ++i)
        {
            const float want = growing_value(k, i, chunk_sz);
            if (const float got = arr[static_cast<int>(i)]; got != want)
            {
                if (bad < 5)
                {
                    println("[{}/{}] FAIL array {} [{}] = {:g}, expected {:g}", variant_name(), label, k, i, got, want);
                }
                ++bad;
            }
        }
    }
    if (!bad)
    {
        println("[{}/{}] OK: {} arrays of float re-chunked {} -> {} by one rechunk_all_to()", variant_name(), label,
                n_arr, chunk_sz, tgt);
    }
    return bad ? 1 : 0;
}

} // namespace

int run(int argc, char** argv)
{
    Runtime::init(true);

    // --size N (CHUNK_DYNAMIC): start at geometry N instead of the build's.
    if (argc > 2 && std::string_view(argv[1]) == "--size")
    {
        const auto size = shrink_array::arg_number<unsigned int>(argv[2], 0u, "size");
        if (!build_config::chunk_dynamic || !is_valid_chunk_size(size) || size > const_buffer_size / 2)
        {
            println("index64_validation: --size {}: a dynamic build and a valid size up to {}", size,
                    const_buffer_size / 2);
            return 1;
        }
        set_active_chunk_size(size);
        set_thread_chunk_size(size);
        Runtime::register_chunk_size(size);
    }

    println("=== index64_validation [variant = {}]  threads={}  chunk_size={} ===", variant_name(),
            CHUNK_PMP_MAX_THREADS, active_chunk_size());

    int fails = 0;
    fails += check_mixed();
    fails += check_past_int_max();
    fails += check_int_top_rechunk();
    fails += check_rechunk_all_growing_registry();

    release_chunk_pools();
    Runtime::shutdown();

    println("\n[{}] {}", variant_name(), fails ? "=== INDEX64 FAILED ===" : "=== INDEX64 OK ===");
    return fails ? 1 : 0;
}

} // namespace validation::index64_validation
