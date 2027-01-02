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
// alloc_chunk() harness, and what follows a chunk's materialisation: raw
// stores, a second value declared again, compress(), writes that change
// nothing. Every variant, every static size and dyn, at 1 and 8 threads.
// ============================================================================
//
// alloc_chunk(i) materialises the chunk holding element i ahead of the loop
// that fills it. Its point: once a chunk has its buffer, the loop can go
// through operator()(i), the raw reference (a T& into the buffer, no write
// proxy, no materialisation test: the cost of a read), instead of operator[].
// That is only right if alloc_chunk() leaves the chunk
//
//   - materialised (written(i)), whatever constant it was compressed to: a
//     chunk left on its shared constant block would take the raw stores into
//     that block, read by every chunk of the type at that constant;
//   - holding what it held: T{} for a fresh chunk, the second value for a
//     chunk compressed to it, its elements for a chunk already materialised;
//   - with a buffer of the ARRAY's chunk size, not of the size the calling
//     thread used last (dyn).
//
// CASES (for double, int and bool, unless said otherwise)
//
//   window   a fresh array, a window of chunks preallocated in a region (the
//            rank overload in the threaded builds), filled through
//            operator()(i) in a second region: the window's chunks and no
//            other are materialised, they read T{} before the fill, and the
//            whole array reads back as a std::vector does;
//   again    alloc_chunk() on a chunk already materialised changes nothing;
//   first    chunks written, zeroed and folded back (shrink_to_fit()), then
//            preallocated again: T{} everywhere, raw stores stay in their
//            chunk;
//   second   the same from the second value (zero_or_value: the declared
//            one, bool's `true`; zero_any: any constant): the preallocated
//            chunks read the second value, and the raw stores into one of
//            them leave the others, compressed or not, as they were;
//   geometry (dyn) an array at twice the size the thread used last: the
//            preallocated chunks hold chunk_size() elements each;
//   redeclare (zero_or_value; double, int) set_second_value() on an array
//            whose chunks are compressed to its second value: they are
//            materialised by the call, still read the old value, and take
//            writes; the old read-only block stays intact;
//   queued   the same with the chunks still queued under the old value
//            (threaded builds): the type-wide pass run after the call must not
//            fold them onto the old block;
//   deferred the same with the writes still deferred when the value changes
//            (OpenMP builds that have the test hooks): replayed after the
//            call, they must not fold a chunk onto the old block;
//   refold   (zero_or_value; double, int) chunks filled with the new second
//            value fold to it, whatever they held when it was declared: a
//            serial build recounts its constants at the call;
//   census   (zero_or_value; double, int) the census of an array that dies: a
//            chunk constant to a third value is not counted as compressed, a
//            constant partial last chunk is;
//   compress() chunks written then put back to T{}: the call folds them, no chunk stays materialised;
//   noop writes  writes that change nothing (T{} over T{}, += 0, a range of
//            T{}...) leave no chunk materialised after the pass;
//   noop compound (zero; int) the same for the compound operations that leave
//            zero alone, and a compound operation that changes the element
//            still writes;
//   nonzero T{} a class type whose T{} is not all-zero bytes (int v = 7): a
//            fresh buffer holds T{}, whatever the allocator;
//   large element (serial builds) a type whose chunk buffer is larger than the
//            allocation block: the slab grows to hold it;
//   mixed    a raw store of another value into a chunk preallocated from its
//            constant, then the constant through operator[] over the rest of
//            the chunk: the raw value survives. A serial build counts the
//            constants of a chunk from the proxy writes, which do not see the
//            raw store: the buffer has to be counted before a fold.
//
// EXIT STATUS: 0 when every check holds, 1 otherwise.

#include <array>       // std::array (case_large_element)
#include <cstddef>     // std::size_t
#include <memory>      // std::make_unique (case_large_element)
#include <string>      // std::string
#include <string_view> // std::string_view
#include <type_traits> // std::conditional_t, std::is_same_v
#include <utility>     // std::as_const
#include <vector>      // std::vector

#include "chunk/internal/chunk_traits.h"      // forward decls + default IntType = int
#include "chunk/zero_array.h"                 // zero::Array
#include "chunk/zero_or_value_array.h"        // zero_or_value::Array
#include "chunk/zero_any_array.h"             // zero_any::Array
#include "chunk/runtime.h"                    // Runtime::init
#include "chunk/phases.h"                     // parallel_phase
#include "chunk/range_ops.h"                  // fill_range, copy_range
#include "chunk/config.h"                     // chunk_config::use_zero*, build_config
#include "chunk/internal/chunk_size_policy.h" // const_buffer_size
#include "chunk/internal/pmp_chunk.h"         // pmp::current_team, get_thr_rank_fast
#include "chunk/internal/test_hooks.h"        // force_defer_every, forced_deferrals
#include "chunk/log.h"                        // logging::set_sink, configure (case_census)
#include "chunk/print.h"                      // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase / end_phase

namespace validation::alloc_chunk_validation
{

using namespace shrink_array;

namespace
{

template <typename T>
using Arr =
    std::conditional_t<chunk_config::use_zero_any,
                       zero_any::Array<T>,
                       std::conditional_t<chunk_config::use_zero_or_value, zero_or_value::Array<T>, zero::Array<T>>>;

template <typename T>
constexpr const char* type_name()
{
    if constexpr (std::is_same_v<T, bool>)
    {
        return "bool";
    }
    else if constexpr (std::is_same_v<T, int>)
    {
        return "int";
    }
    else
    {
        return "double";
    }
}

/// A value that is never T{} nor second_value<T>(): what the fills store.
/// bool has two values only: `true` two times out of three.
template <typename T>
T ramp(int index)
{
    if constexpr (std::is_same_v<T, bool>)
    {
        return (index % 3) != 0;
    }
    else
    {
        return static_cast<T>((index % 251) + 10);
    }
}

/// The constant of the `second` case.
template <typename T>
constexpr T second_value()
{
    if constexpr (std::is_same_v<T, bool>)
    {
        return true;
    }
    else
    {
        return static_cast<T>(7);
    }
}

/// zero_or_value compresses to the second value its array declares, before
/// the writes. bool's is `true` by construction; zero has none; zero_any
/// takes any.
template <typename T>
void declare_second_value(Arr<T>& arr, T value)
{
    if constexpr (!std::is_same_v<T, bool> && requires { arr.set_second_value(value); })
    {
        arr.set_second_value(value);
    }
}

/// alloc_chunk() of chunks [@p first, @p last) in a region, each thread its
/// share, from its own pool in the threaded builds.
template <typename T>
void prealloc_in_region(Arr<T>& arr, int first, int last)
{
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    parallel_phase(
        [&]
        {
            pmp::current_team().for_static(first, last,
                                           [&](int chunk)
                                           {
                                               if constexpr (build_config::threaded)
                                               {
                                                   arr.alloc_chunk(chunk * chunk_size, get_thr_rank_fast());
                                               }
                                               else
                                               {
                                                   arr.alloc_chunk(chunk * chunk_size);
                                               }
                                           });
        });
}

/// Chunks [@p first, @p last) of @p arr written through operator[] in a
/// region: @p value everywhere, or the ramp when @p use_ramp.
template <typename T>
void proxy_fill(Arr<T>& arr, int first, int last, T value, bool use_ramp)
{
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    parallel_phase(
        [&]
        {
            pmp::current_team().for_static(first, last,
                                           [&](int chunk)
                                           {
                                               for (int offset = 0; offset < chunk_size; ++offset)
                                               {
                                                   const int index = (chunk * chunk_size) + offset;
                                                   arr[index]      = use_ramp ? ramp<T>(index) : value;
                                               }
                                           });
        });
}

/// The elements of @p arr that do not read as @p ref, through both const reads.
template <typename T>
int mismatches(const Arr<T>& arr, const std::vector<T>& ref)
{
    int bad = 0;
    for (int index = 0; index < static_cast<int>(ref.size()); ++index)
    {
        const T want = ref[static_cast<std::size_t>(index)];
        if (static_cast<T>(arr[index]) != want || arr(index) != want)
        {
            ++bad;
        }
    }
    return bad;
}

/// The chunks of [@p first, @p last) materialised, and those outside it.
template <typename T>
void count_written(const Arr<T>& arr, int n_chunks, int first, int last, int& inside, int& outside)
{
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    inside                = 0;
    outside               = 0;
    for (int chunk = 0; chunk < n_chunks; ++chunk)
    {
        if (arr.written(chunk * chunk_size))
        {
            ++((chunk >= first && chunk < last) ? inside : outside);
        }
    }
}

int report(const char* type, const char* what, bool ok, int a = 0, int b = 0, int c = 0)
{
    println("[{}/alloc-chunk/{}] {:<9} {}  ({}, {}, {})", variant_name(), type, what, ok ? "ok" : "FAIL", a, b, c);
    return ok ? 0 : 1;
}

// ── window + again ──────────────────────────────────────────────────────────
template <typename T>
int case_window()
{
    constexpr int n_chunks = 16;
    constexpr int first    = 4;
    constexpr int last     = 8;
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    arr.resize(count);
    std::vector<T> ref(static_cast<std::size_t>(count), T{});

    prealloc_in_region<T>(arr, first, last);
    int inside  = 0;
    int outside = 0;
    count_written<T>(arr, n_chunks, first, last, inside, outside);
    // A preallocated chunk reads the first constant, through the raw reference too.
    int not_zero = mismatches<T>(arr, ref);
    for (int index = first * chunk_size; index < last * chunk_size; ++index)
    {
        if (arr(index) != T{})
        {
            ++not_zero;
        }
    }
    int fails = report(type_name<T>(), "window", inside == last - first && outside == 0 && not_zero == 0, inside,
                       outside, not_zero);
    if (inside != last - first)
    {
        return fails; // a raw store into a chunk with no buffer of its own: not attempted
    }

    // The loop alloc_chunk() is for: raw stores, in a region, nothing to materialise.
    parallel_phase(
        [&]
        {
            pmp::current_team().for_static(first, last,
                                           [&](int chunk)
                                           {
                                               for (int offset = 0; offset < chunk_size; ++offset)
                                               {
                                                   const int index = (chunk * chunk_size) + offset;
                                                   arr(index)      = ramp<T>(index);
                                               }
                                           });
        });
    for (int index = first * chunk_size; index < last * chunk_size; ++index)
    {
        ref[static_cast<std::size_t>(index)] = ramp<T>(index);
    }
    count_written<T>(arr, n_chunks, first, last, inside, outside);
    int bad = mismatches<T>(arr, ref);
    fails +=
        report(type_name<T>(), "raw fill", inside == last - first && outside == 0 && bad == 0, inside, outside, bad);

    // On a chunk that has its buffer: nothing moves, in a region or outside.
    prealloc_in_region<T>(arr, first, last);
    arr.alloc_chunk(first * chunk_size);
    count_written<T>(arr, n_chunks, first, last, inside, outside);
    bad = mismatches<T>(arr, ref);
    fails += report(type_name<T>(), "again", inside == last - first && outside == 0 && bad == 0, inside, outside, bad);
    return fails;
}

// ── first / second: from a chunk compressed to @p constant ──────────────────
template <typename T>
int case_from_constant(const char* what, T constant)
{
    constexpr int n_chunks = 8;
    constexpr int first    = 2; // chunks 2..5 are folded to the constant,
    constexpr int last     = 6; // 3 and 4 preallocated, 3 filled raw
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    arr.resize(count);
    declare_second_value<T>(arr, second_value<T>());
    std::vector<T> ref(static_cast<std::size_t>(count), T{});

    proxy_fill<T>(arr, first, last, T{}, true);
    proxy_fill<T>(arr, first, last, constant, false);
    arr.shrink_to_fit();
    for (int index = first * chunk_size; index < last * chunk_size; ++index)
    {
        ref[static_cast<std::size_t>(index)] = constant;
    }
    int inside  = 0;
    int outside = 0;
    count_written<T>(arr, n_chunks, first, last, inside, outside);
    int bad = mismatches<T>(arr, ref);
    if (inside != 0 || outside != 0 || bad != 0)
    {
        // Not this harness's subject, but the case below would prove nothing.
        return report(type_name<T>(), what, false, inside, outside, bad);
    }

    arr.alloc_chunk(3 * chunk_size);
    arr.alloc_chunk((4 * chunk_size) + (chunk_size / 2));
    count_written<T>(arr, n_chunks, 3, 5, inside, outside);
    bad         = mismatches<T>(arr, ref);
    int raw_bad = 0;
    if (inside == 2)
    {
        for (int index = 3 * chunk_size; index < 5 * chunk_size; ++index)
        {
            if (arr(index) != constant)
            {
                ++raw_bad;
            }
        }
    }
    int fails =
        report(type_name<T>(), what, inside == 2 && outside == 0 && bad == 0 && raw_bad == 0, inside, outside, bad);
    if (inside != 2)
    {
        return fails; // chunk 3 may still be on the shared block: no raw store into it
    }

    // Raw stores into chunk 3: chunks 2 and 5 (compressed, on the shared block
    // of the constant) and chunk 4 (preallocated) keep the constant.
    for (int offset = 0; offset < chunk_size; ++offset)
    {
        const int index                      = (3 * chunk_size) + offset;
        arr(index)                           = ramp<T>(index);
        ref[static_cast<std::size_t>(index)] = ramp<T>(index);
    }
    count_written<T>(arr, n_chunks, 3, 5, inside, outside);
    bad = mismatches<T>(arr, ref);
    // A fresh array of the type reads its first constant, and one at the same
    // constant reads it: the shared blocks took none of the stores.
    Arr<T> other(0);
    other.resize(2 * chunk_size);
    declare_second_value<T>(other, second_value<T>());
    proxy_fill<T>(other, 0, 1, constant, false);
    other.shrink_to_fit();
    int other_bad = 0;
    for (int index = 0; index < 2 * chunk_size; ++index)
    {
        if (std::as_const(other)(index) != (index < chunk_size ? constant : T{}))
        {
            ++other_bad;
        }
    }
    fails += report(type_name<T>(), "raw store", inside == 2 && outside == 0 && bad == 0 && other_bad == 0, inside, bad,
                    other_bad);
    return fails;
}

// ── geometry (dyn) ──────────────────────────────────────────────────────────
/// An array at twice the chunk size the thread used last: every preallocated
/// chunk must take chunk_size() raw stores without reaching its neighbours.
template <typename T>
int case_geometry()
{
    if constexpr (build_config::chunk_dynamic)
    {
        constexpr int n_chunks = 32;
        Arr<T>        small(0);
        const auto    small_size = static_cast<unsigned int>(small.chunk_size());
        if (2U * small_size > const_buffer_size)
        {
            println("[{}/alloc-chunk/{}] geometry  skipped: {} is the widest chunk size", variant_name(),
                    type_name<T>(), small_size);
            return 0;
        }
        Arr<T> wide(0);
        wide.set_chunk_size(2U * small_size);
        const auto chunk_size = static_cast<int>(wide.chunk_size());
        const int  count      = n_chunks * chunk_size;
        wide.resize(count);
        small.resize(4 * static_cast<int>(small_size));
        std::vector<T> ref(static_cast<std::size_t>(count), T{});

        // Half of the chunks from a region (its threads never served `wide`),
        // half from this thread, which `small` used last.
        prealloc_in_region<T>(wide, 0, n_chunks / 2);
        small[0] = ramp<T>(1);
        for (int chunk = n_chunks / 2; chunk < n_chunks; ++chunk)
        {
            wide.alloc_chunk(chunk * chunk_size);
        }
        int inside  = 0;
        int outside = 0;
        count_written<T>(wide, n_chunks, 0, n_chunks, inside, outside);
        if (inside != n_chunks)
        {
            return report(type_name<T>(), "geometry", false, inside, chunk_size, 0);
        }
        for (int index = 0; index < count; ++index)
        {
            wide(index)                          = ramp<T>(index);
            ref[static_cast<std::size_t>(index)] = ramp<T>(index);
        }
        const int bad = mismatches<T>(wide, ref);
        return report(type_name<T>(), "geometry", chunk_size == static_cast<int>(2U * small_size) && bad == 0, inside,
                      chunk_size, bad);
    }
    else
    {
        return 0;
    }
}

// ── mixed: raw store, then operator[] on the same chunk ─────────────────────
/// A value that is not @p constant.
template <typename T>
T other_than(T constant)
{
    if constexpr (std::is_same_v<T, bool>)
    {
        return !constant;
    }
    else
    {
        return static_cast<T>(constant + static_cast<T>(100));
    }
}

template <typename T>
int case_mixed(const char* what, T constant)
{
    constexpr int n_chunks = 4;
    constexpr int chunk    = 1;
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    arr.resize(count);
    declare_second_value<T>(arr, second_value<T>());
    std::vector<T> ref(static_cast<std::size_t>(count), T{});

    // Chunk 1 written, then folded to the constant.
    proxy_fill<T>(arr, chunk, chunk + 1, T{}, true);
    proxy_fill<T>(arr, chunk, chunk + 1, constant, false);
    arr.shrink_to_fit();
    const int base = chunk * chunk_size;
    for (int index = base; index < base + chunk_size; ++index)
    {
        ref[static_cast<std::size_t>(index)] = constant;
    }

    // One raw store of another value, then the constant through operator[]
    // over every other element of the chunk: each of these writes asks the
    // counter whether the chunk is all constant.
    const int raw_index = base + (chunk_size / 2) + 3;
    arr.alloc_chunk(raw_index);
    arr(raw_index)                           = other_than(constant);
    ref[static_cast<std::size_t>(raw_index)] = other_than(constant);
    for (int index = base; index < base + chunk_size; ++index)
    {
        if (index != raw_index)
        {
            arr[index] = constant;
        }
    }
    const bool kept = static_cast<T>(arr[raw_index]) == other_than(constant);
    int        bad  = mismatches<T>(arr, ref);
    // A compression pass must not fold it either.
    arr.shrink_to_fit();
    bad += mismatches<T>(arr, ref);
    return report(type_name<T>(), what, kept && bad == 0, kept ? 1 : 0, bad, raw_index);
}

/// zero_or_value: set_second_value() on an array whose chunks are already compressed to its
/// second value. They hold the address of the old value's read-only block, which the array no
/// longer recognises after the call: left there, the first write into one would fault. They are
/// materialised by the call, read what they read, and take writes. @p to is the new second value
/// (T{}: back to having none).
template <typename T>
int case_redeclare(const char* what, T to)
{
    constexpr int n_chunks = 4;
    constexpr int chunk    = 1;
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    arr.resize(count);
    arr.set_second_value(second_value<T>());
    std::vector<T> ref(static_cast<std::size_t>(count), T{});

    proxy_fill<T>(arr, chunk, chunk + 1, T{}, true);
    proxy_fill<T>(arr, chunk, chunk + 1, second_value<T>(), false);
    arr.shrink_to_fit();
    const int base = chunk * chunk_size;
    for (int index = base; index < base + chunk_size; ++index)
    {
        ref[static_cast<std::size_t>(index)] = second_value<T>();
    }
    int inside  = 0;
    int outside = 0;
    count_written<T>(arr, n_chunks, chunk, chunk + 1, inside, outside);
    if (inside != 0 || outside != 0 || mismatches<T>(arr, ref) != 0)
    {
        return report(type_name<T>(), what, false, inside, outside, -1); // the setup: not this case's subject
    }

    arr.set_second_value(to, false);
    int bad = mismatches<T>(arr, ref); // still reads the old value
    // Writes into the chunk that was compressed to the old second value.
    for (int index = base; index < base + chunk_size; index += 7)
    {
        arr[index]                           = ramp<T>(index);
        ref[static_cast<std::size_t>(index)] = ramp<T>(index);
    }
    bad += mismatches<T>(arr, ref);
    // The old block took none of them: a fresh array at the old value reads it back.
    Arr<T> other(0);
    other.resize(chunk_size);
    other.set_second_value(second_value<T>());
    proxy_fill<T>(other, 0, 1, T{}, true);
    proxy_fill<T>(other, 0, 1, second_value<T>(), false);
    other.shrink_to_fit();
    int other_bad = 0;
    for (int index = 0; index < chunk_size; ++index)
    {
        other_bad += (std::as_const(other)(index) != second_value<T>()) ? 1 : 0;
    }
    return report(type_name<T>(), what, bad == 0 && other_bad == 0, bad, other_bad, 0);
}

/// A class type whose T{} is not all-zero bytes.
struct Seven
{
    int  v                              = 7;
    bool operator==(const Seven&) const = default;
};

/// A fresh buffer holds T{}, not zero bytes, whatever the allocator (the memory of the standard
/// one, CHUNK_STD_ALLOC, comes zeroed: not T{} here). Every element reads T{} before any write,
/// and again around the writes, in every chunk a write touched.
inline int case_nonzero_default()
{
    constexpr int n_chunks = 6;
    Arr<Seven>    arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    arr.resize(count);
    int bad = 0;
    for (int index = 0; index < count; ++index)
    {
        bad += (static_cast<Seven>(std::as_const(arr)[index]).v != 7) ? 1 : 0;
    }
    for (int c = 0; c < n_chunks; c += 2) // chunks 0, 2, 4: one element each, the rest stays T{}
    {
        arr[(c * chunk_size) + 3] = Seven{9};
    }
    for (int index = 0; index < count; ++index)
    {
        const bool written = (index % chunk_size) == 3 && ((index / chunk_size) % 2) == 0;
        bad += (static_cast<Seven>(std::as_const(arr)[index]).v != (written ? 9 : 7)) ? 1 : 0;
    }
    return report("Seven", "nonzero T{}", bad == 0, bad, 0, 0);
}

/// case_redeclare() with the chunks still queued when the value changes: full of the old value,
/// written and not yet folded, in the list of that value -- and another array keeping the value,
/// so that the type-wide pass sweeps the list with a record of it. The pass must not fold them
/// onto the old block after the call (the array does not know it any more): they stay readable
/// and writable. Only a threaded build queues; in a serial one this is the compressed case again.
template <typename T>
int case_redeclare_queued(const char* what, T to)
{
    constexpr int n_chunks = 2;
    Arr<T>        other(0);
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    other.resize(count);
    arr.resize(count);
    other.set_second_value(second_value<T>());
    arr.set_second_value(second_value<T>());
    for (int index = 0; index < count; ++index)
    {
        other[index] = second_value<T>(); // each fills its chunks with the constant: queued, not folded
        arr[index]   = second_value<T>();
    }
    arr.set_second_value(to, false);
    compress_now_and_trim_pools(); // the type-wide pass, over the lists of every value
    std::vector<T> ref(static_cast<std::size_t>(count), second_value<T>());
    int            bad = mismatches<T>(arr, ref);
    for (int index = 0; index < count; index += 7) // writes into the chunks
    {
        arr[index]                           = ramp<T>(index);
        ref[static_cast<std::size_t>(index)] = ramp<T>(index);
    }
    bad += mismatches<T>(arr, ref);
    other[3] = ramp<T>(3); // the array that kept the value still works
    std::vector<T> other_ref(static_cast<std::size_t>(count), second_value<T>());
    other_ref[3] = ramp<T>(3);
    bad += mismatches<T>(other, other_ref);
    return report(type_name<T>(), what, bad == 0, bad, 0, 0);
}

#ifdef _OPENMP
/// The same with the writes still deferred when the value changes: the call sits between the
/// region and finalize_parallel_phase(). The replayed writes must queue the chunk under the
/// array's current value, not under the one they were issued with. Here @p to is written (it
/// queues the chunk), then the old value everywhere: queued in the old value's list, the chunk
/// would be folded onto the old block by that list's pass.
template <typename T>
int case_redeclare_deferred(const char* what, T to)
{
    if constexpr (!test_hooks::force_defer_compiled)
    {
        return 0;
    }
    constexpr int n_chunks = 8;
    Arr<T>        other(0); // keeps the old value registered
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    other.resize(chunk_size);
    arr.resize(count);
    other.set_second_value(second_value<T>());
    arr.set_second_value(second_value<T>());

    const auto saved              = test_hooks::force_defer_every;
    const auto before             = test_hooks::forced_deferrals.load();
    test_hooks::force_defer_every = 1; // every write
    #pragma omp parallel
    {
        begin_phase();
    #pragma omp for schedule(static)
        for (int chunk = 0; chunk < n_chunks; ++chunk)
        {
            const int base = chunk * chunk_size;
            arr[base]      = ramp<T>(base);
            arr[base]      = to;
            for (int offset = 0; offset < chunk_size; ++offset)
            {
                arr[base + offset] = second_value<T>();
            }
        }
    }
    test_hooks::force_defer_every = saved;
    const bool deferred           = test_hooks::forced_deferrals.load() != before;
    arr.set_second_value(to, false);
    end_phase();
    compress_now_and_trim_pools();

    std::vector<T> ref(static_cast<std::size_t>(count), second_value<T>());
    int            bad = mismatches<T>(arr, ref);
    for (int index = 0; index < count; index += 7)
    {
        arr[index]                           = ramp<T>(index);
        ref[static_cast<std::size_t>(index)] = ramp<T>(index);
    }
    bad += mismatches<T>(arr, ref);
    return report(type_name<T>(), what, bad == 0 && deferred, bad, deferred ? 1 : 0, 0);
}
#endif

/// Sink of case_census(): keeps the last census line in the std::string @p user.
inline void keep_census_line(const logging::Record& record, void* user) noexcept
{
    try
    {
        if (record.message.find("chunks compressed") != std::string_view::npos)
        {
            *static_cast<std::string*>(user) = record.message;
        }
    }
    catch (...) // NOSONAR(cpp:S2738): the line stays empty, and the case fails
    {
        // nothing to undo
    }
}

/// The census an array logs when it dies (CHUNK_LOG=compress=info) counts the chunks its two
/// constants can hold: not one constant to a third value (the zero_any probe counts it), but a
/// partial last chunk whose elements below size() are constant, whatever its tail holds.
template <typename T>
int case_census()
{
    std::string line;
    static_cast<void>(logging::configure("compress=info"));
    logging::set_sink(keep_census_line, &line);
    {
        Arr<T>     arr(0);
        const auto chunk_size = static_cast<int>(arr.chunk_size());
        const int  count      = (4 * chunk_size) + (chunk_size / 2);
        arr.resize(count);
        arr.set_second_value(second_value<T>());
        for (int index = 0; index < count; ++index)
        {
            // Chunks 0 and 1: a third value; 2 and the partial 4: the second value; 3: T{}.
            const int chunk = index / chunk_size;
            arr[index]      = chunk < 2 ? static_cast<T>(5) : (chunk == 3 ? T{} : second_value<T>());
        }
    }
    logging::set_sink(nullptr);
    static_cast<void>(logging::configure("compress=warn"));
    const bool ok = line.find("     3/     5 chunks compressed") != std::string::npos &&
                    line.find("[+2 blocks") != std::string::npos;
    if (!ok)
    {
        println("census: {}", line);
    }
    return report(type_name<T>(), "census", ok);
}

/// Chunks filled with the second value fold to it, whatever they held when it was declared.
/// A serial build folds on its counters, which count the elements equal to the current second
/// value: not recounted at the call, they would say "full" of the old value (chunk 0: past the
/// size at the next write, never equal to it again) or miss the elements that already hold the
/// new one (chunk 1). @p from: the value before (T{}: none declared).
template <typename T>
int case_redeclare_refold(const char* what, T from, T to)
{
    constexpr int n_chunks = 3;
    Arr<T>        arr(0);
    const auto    chunk_size = static_cast<int>(arr.chunk_size());
    const int     count      = n_chunks * chunk_size;
    arr.resize(count);
    if (from != T{})
    {
        arr.set_second_value(from, false);
    }
    for (int offset = 0; offset < chunk_size; ++offset)
    {
        arr[offset]                    = from;                                           // chunk 0: the old value
        arr[chunk_size + offset]       = offset < chunk_size / 3 ? to : ramp<T>(offset); // chunk 1: some of the new
        arr[(2 * chunk_size) + offset] = offset < chunk_size / 3 ? from : ramp<T>(offset);
    }
    arr.set_second_value(to, false);
    for (int index = 0; index < count; ++index)
    {
        arr[index] = to;
    }
    if constexpr (build_config::threaded)
    {
        arr.compress(); // queued only: the pass is not run at each write
    }
    const auto           kept = static_cast<int>(arr.written_chunk_count());
    const std::vector<T> ref(static_cast<std::size_t>(count), to);
    const int            bad = mismatches<T>(arr, ref);
    return report(type_name<T>(), what, bad == 0 && kept == 0, bad, kept, 0);
}

/// compress() is a compression pass, not a mere report: chunks written and put back to T{} are
/// folded by the call; none stays materialised.
template <typename T>
int case_compress_call()
{
    Arr<T>     arr(0);
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    const int  count      = 3 * chunk_size;
    arr.resize(count);
    for (int index = 0; index < count; ++index)
    {
        arr[index] = ramp<T>(index + 1);
    }
    for (int index = 0; index < count; ++index)
    {
        arr[index] = T{};
    }
    arr.compress();
    const std::vector<T> ref(static_cast<std::size_t>(count), T{});
    int                  bad = mismatches<T>(arr, ref);
    if (arr.written_chunk_count() != 0)
    {
        ++bad;
    }
    return report(type_name<T>(), "compress()", bad == 0, bad, 0, 0);
}

/// A compound operation that leaves a compressed chunk's constant alone (+= 0, -= 0, |= 0, <<= 1,
/// &= x) writes nothing: the chunk stays compressed. Materialised, it would not be queued: a
/// 0 -> 0 write never is.
template <typename T>
int case_noop_compound()
{
    Arr<T>     arr(0);
    const auto chunk_size = static_cast<int>(arr.chunk_size());
    arr.resize(3 * chunk_size);
    arr[chunk_size + 3] |= static_cast<T>(0);
    arr[2 * chunk_size] <<= 1;
    arr[5] &= static_cast<T>(7);
    arr[chunk_size + 7] += static_cast<T>(0);
    arr[2 * chunk_size + 1] -= static_cast<T>(0);
    int bad = arr.written_chunk_count() != 0 ? 1 : 0;
    arr[chunk_size + 3] |= static_cast<T>(5); // a real change still writes
    bad += static_cast<T>(std::as_const(arr)[chunk_size + 3]) != static_cast<T>(5) ? 1 : 0;
    return report(type_name<T>(), "noop compound", bad == 0, bad, 0, 0);
}

/// A write that changes nothing (T{} over T{}) must leave a compressed chunk compressed: a
/// materialised chunk whose element goes T{} -> T{} is not queued, so no pass would take it.
/// One fresh array per operation; the ones that materialised are named.
template <typename T>
int case_noop_writes()
{
    int        bad   = 0;
    const auto check = [&bad](const char* name, auto&& op, bool queued = false)
    {
        Arr<T>     arr(0);
        const auto chunk_size = static_cast<int>(arr.chunk_size());
        arr.resize(3 * chunk_size);
        Arr<T> other(0);
        other.resize(3 * chunk_size);
        std::vector<T> zeros(static_cast<std::size_t>(chunk_size), T{});
        op(arr, other, zeros, chunk_size);
        if (const auto written = arr.written_chunk_count(); written != 0)
        {
            // Queued: the pass folds it back. shrink_to_fit(), which drains the queues and does
            // not scan the array as compress() does, so that a chunk not queued shows.
            arr.shrink_to_fit();
            const auto kept = arr.written_chunk_count();
            println("[{}/alloc-chunk/{}]   noop write {:<14} materialised {} chunk(s), {} after the pass",
                    variant_name(), type_name<T>(), name, written, kept);
            // zero: nothing may be materialised. The others queue the chunk (a second value may
            // follow), and the pass must fold it.
            if ((chunk_config::use_zero && !queued) || kept != 0)
            {
                ++bad;
            }
        }
    };
    check(
        "1 then T{}",
        [](auto& a, auto&, auto&, int c)
        {
            a[c + 3] = ramp<T>(1);
            a[c + 3] = T{};
        },
        true); // control: queued
    check("= T{}", [](auto& a, auto&, auto&, int c) { a[c + 3] = T{}; });
    check("= other[j]", [](auto& a, auto& o, auto&, int c) { a[c + 3] = o[2 * c + 1]; });
    check("= other[j] (+)", [](auto& a, auto& o, auto&, int c) { a[c + 3] = static_cast<T>(o[2 * c + 1]); });
    if constexpr (!std::is_same_v<T, bool>)
    {
        check("+= 0", [](auto& a, auto&, auto&, int c) { a[c + 3] += T{}; });
    }
    if constexpr (!std::is_same_v<T, bool>)
    {
        check("-= 0", [](auto& a, auto&, auto&, int c) { a[c + 3] -= T{}; });
    }
    if constexpr (!std::is_same_v<T, bool>)
    {
        check("+= other[j]", [](auto& a, auto& o, auto&, int c) { a[c + 3] += o[2 * c + 1]; });
    }
    if constexpr (!std::is_same_v<T, bool>)
    {
        check("-= other[j]", [](auto& a, auto& o, auto&, int c) { a[c + 3] -= o[2 * c + 1]; });
    }
    if constexpr (!std::is_same_v<T, bool>)
    {
        check("*= 1", [](auto& a, auto&, auto&, int c) { a[c + 3] *= static_cast<T>(1); });
    }
    check("fill_range 0", [](auto& a, auto&, auto&, int c) { fill_range(a, c, 2 * c, T{}); });
    check("copy_range 0", [](auto& a, auto&, auto& z, int c) { copy_range(a, c, 2 * c, z.begin()); });
    check("fill part", [](auto& a, auto&, auto&, int c) { fill_range(a, c + 2, c + 9, T{}); });
    if constexpr (!std::is_same_v<T, bool>)
    {
        check("/= 3", [](auto& a, auto&, auto&, int c) { a[c + 3] /= static_cast<T>(3); });
    }
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>)
    {
        check("%= 3", [](auto& a, auto&, auto&, int c) { a[c + 3] %= static_cast<T>(3); });
        check("^= 0", [](auto& a, auto&, auto&, int c) { a[c + 3] ^= static_cast<T>(0); });
        check(">>= 1", [](auto& a, auto&, auto&, int c) { a[c + 3] >>= 1; });
    }
    return report(type_name<T>(), "noop writes", bad == 0, bad, 0, 0);
}

/// An element type so large that a chunk's buffer (16 MiB at 256 elements per chunk) is bigger
/// than the allocation block of Runtime::init(true), 15 MiB: the slabs must grow to hold it.
/// Serial builds only: each rank of a threaded one would map its own.
inline int case_large_element()
{
    if constexpr (!build_config::not_threaded)
    {
        return 0;
    }
    else
    {
        using Large = std::array<double, 8192>;
        Arr<Large> arr(0);
        const auto chunk_size = static_cast<int>(arr.chunk_size());
        arr.resize(chunk_size);
        const auto value = std::make_unique<Large>();
        value->back()    = 3.;
        arr[1]           = *value;
        int bad          = arr.written_chunk_count() == 1 ? 0 : 1;
        for (int index = 0; index < chunk_size; ++index)
        {
            *value = arr[index];
            bad += value->front() == 0. && value->back() == (index == 1 ? 3. : 0.) ? 0 : 1;
        }
        return report("64 KiB", "large element", bad == 0, bad, 0, 0);
    }
}

template <typename T>
int all_cases()
{
    int fails = case_window<T>();
    fails += case_from_constant<T>("first", T{});
    if constexpr (!chunk_config::use_zero)
    {
        fails += case_from_constant<T>("second", second_value<T>());
    }
    fails += case_geometry<T>();
    fails += case_noop_writes<T>();
    if constexpr (chunk_config::use_zero && std::is_integral_v<T> && !std::is_same_v<T, bool>)
    {
        fails += case_noop_compound<T>();
    }
    fails += case_compress_call<T>();
    if constexpr (chunk_config::use_zero_or_value && !std::is_same_v<T, bool>)
    {
        fails += case_redeclare<T>("redeclare", static_cast<T>(9));
        fails += case_redeclare<T>("redeclare T{}", T{});
        fails += case_redeclare_queued<T>("queued", static_cast<T>(9));
        fails += case_redeclare_queued<T>("queued T{}", T{});
        fails += case_census<T>();
        fails += case_redeclare_refold<T>("refold", second_value<T>(), static_cast<T>(9));
        fails += case_redeclare_refold<T>("refold T{}", second_value<T>(), T{});
        fails += case_redeclare_refold<T>("refold 1st", T{}, static_cast<T>(9));
#ifdef _OPENMP
        fails += case_redeclare_deferred<T>("deferred", static_cast<T>(9));
        fails += case_redeclare_deferred<T>("deferred T{}", T{});
#endif
    }
    fails += case_mixed<T>("mixed", T{});
    if constexpr (!chunk_config::use_zero)
    {
        fails += case_mixed<T>("mixed 2nd", second_value<T>());
    }
    return fails;
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    Runtime::init(true);
    int fails = 0;
    fails += all_cases<double>();
    fails += all_cases<int>();
    fails += all_cases<bool>();
    fails += case_nonzero_default();
    fails += case_large_element();
    println("{}", fails ? "alloc_chunk_validation: FAILED" : "alloc_chunk_validation: OK");
    return fails ? 1 : 0;
}

} // namespace validation::alloc_chunk_validation
