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
// Signed zero and NaN payload harness. Variant-agnostic: zero / zero_or_value /
// zero_any by the compile-time macro (CHUNK_VARIANT_ZERO*), like the others.
// ============================================================================
//
// Guards ONE property: an element reads back the exact bits written, for the
// values operator== cannot tell apart. -0.0 == +0.0, so a decision taken with
// == ("this value is already there", "this run is the constant") would skip the
// write of a -0.0 onto a +0.0 and compress a run of -0.0 to the constant +0.0:
// 1/x would go from -inf to +inf, std::signbit and std::atan2 would change. The
// library decides with same_value() (internal/same_value.h): the bits for
// float and double, part by part for std::complex, ValueIdentity<T> for an
// aggregate.
//
// THE CASES (each on double, float, std::complex<double>, and an aggregate of
// three doubles with a ValueIdentity specialisation)
//
//   fresh-element     one -0.0 into a chunk still compressed to +0.0
//   fresh-chunk       a whole chunk of -0.0, written by the team, compressed
//   rewrite-chunk     a materialised chunk rewritten with -0.0, compressed
//   onto-plus-zero    one -0.0 onto a materialised +0.0
//   mixed-run         a chunk of alternating +0.0 / -0.0, compressed
//   fill-range        fill_range and fill_range_mt of -0.0, then compressed
//   copy-range        copy_range of -0.0 over chunks compressed to +0.0, whole
//                     and in part, then compressed
//   second-value      -0.0 declared as the second value (zero_or_value,
//                     zero_any), runs of it and of +0.0 side by side, compressed
//
//   Plus: same_value() itself; a run of one NaN payload compresses and reads back
//   bit for bit; a compound operation on a zero element gives what it gives on a
//   double (0 * -1 is -0.0, 0 / 0 is NaN).
//
//   second-value-keys (zero_or_value, zero_any): two arrays whose second values
//   differ only in the sign of a zero member, each filled with its own, compress
//   entirely -- two keys of ValueLess for zero_or_value. With operator< for the
//   order, the aggregate's two values would be one key, and one of the arrays
//   would keep its buffers: CHUNK_VALUE_IDENTITY writes less(). The same with a
//   long double NaN and 1.0, with an aggregate whose member is NaN, and with a
//   std::array of the aggregate.
//
//   Every case compares each element's bytes with a std::vector reference
//   (memcmp: the property is the bits, not ==), and no uniform chunk may keep a
//   buffer after a compress().
//
// Every static chunk size, at 1 and 8 threads. Exit 0 = every check holds.

#include <algorithm> // std::ranges::copy
#include <array>     // std::array
#include <cmath>     // std::signbit, std::isnan
#include <complex>   // std::complex
#include <cstdint>   // std::uint64_t
#include <cstdlib>   // std::strtol
#include <cstring>   // std::memcmp
#include <format>    // std::format (run_compound_on_zero)
#include <limits>    // std::numeric_limits
#include <utility>   // std::as_const
#include <vector>    // std::vector

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/range_ops.h"             // fill_range, fill_range_mt, copy_range
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/internal/zero_chunk.h"   // release_chunk_pools
#include "chunk/value_identity.h"        // ValueIdentity, CHUNK_VALUE_IDENTITY (the public header)
#include "chunk/internal/same_value.h"   // same_value
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_MAX_THREADS
#include "chunk/print.h"                 // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase / end_phase

namespace validation::signed_zero_validation
{
/// Three doubles: the aggregate case. The defaulted == says {-0.0} == {+0.0};
/// the ValueIdentity specialisation below makes the library tell them apart.
struct Vec3
{
    auto operator<=>(const Vec3&) const = default;

    double x;

    double y;

    double z;
};

/// An aggregate without a ValueIdentity specialisation: its operator== and operator<.
struct Plain
{
    auto operator<=>(const Plain&) const = default;

    double x;
};
} // namespace validation::signed_zero_validation

// The one-line form of the ValueIdentity specialisation (chunk/value_identity.h).
CHUNK_VALUE_IDENTITY(validation::signed_zero_validation::Vec3, x, y, z);

namespace validation::signed_zero_validation
{

using namespace shrink_array;

/// The values of a case for one element type: the negative zero, the
/// positive one, and a non-zero value to materialise chunks with.
template <typename T>
struct Values;
template <>
struct Values<double>
{
    static double neg()
    {
        return -0.0;
    }
    static double pos()
    {
        return 0.0;
    }
    static double other(long i)
    {
        return 1.0 + static_cast<double>(i % 97);
    }
};
template <>
struct Values<float>
{
    static float neg()
    {
        return -0.0f;
    }
    static float pos()
    {
        return 0.0f;
    }
    static float other(long i)
    {
        return 1.0f + static_cast<float>(i % 97);
    }
};
template <>
struct Values<std::complex<double>>
{
    static std::complex<double> neg()
    {
        return {-0.0, -0.0};
    }
    static std::complex<double> pos()
    {
        return {0.0, 0.0};
    }
    static std::complex<double> other(long i)
    {
        return {1.0 + static_cast<double>(i % 97), 0.5};
    }
};
template <>
struct Values<Vec3>
{
    static Vec3 neg()
    {
        return {-0.0, 0.0, -0.0};
    }
    static Vec3 pos()
    {
        return {0.0, 0.0, 0.0};
    }
    static Vec3 other(long i)
    {
        return {1.0 + static_cast<double>(i % 97), 2.0, 3.0};
    }
};

template <typename T>
static bool same_bits(const T& a, const T& b)
{
    if constexpr (std::is_same_v<T, long double>)
    {
        // x87: 10 of the 16 bytes carry the value, the rest is padding a copy need not keep.
        return std::memcmp(&a, &b,
                           internal::value_bytes_v<long double> != 0 ? internal::value_bytes_v<long double>
                                                                     : sizeof(T)) == 0;
    }
    else
    {
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    }
}

/// The uniform chunks compress_all() looked at, and those it left materialised.
static long g_eligible = 0;
static long g_kept     = 0;

/// Compress from the whole team, and count what stays materialised.
template <typename Arr>
static void compress_all(Arr& arr)
{
#pragma omp parallel
    {
        begin_phase();
        arr.compress();
    }
    end_phase();
    g_kept += kept_materialised(arr, g_eligible);
}

/// Every element's bits against the reference; prints the first mismatch.
template <typename T>
static int verify(const char* type_name, const char* label, const Array<T>& arr, const std::vector<T>& ref)
{
    long       bad   = 0;
    long       first = -1;
    const auto n     = static_cast<long>(ref.size());
    for (long i = 0; i < n; ++i)
    {
        const T got = std::as_const(arr)[i];
        if (!same_bits(got, ref[static_cast<std::size_t>(i)]))
        {
            if (first < 0)
            {
                first = i;
            }
            ++bad;
        }
    }
    if (bad != 0)
    {
        const auto csz = static_cast<long>(arr.chunk_size());
        println("[{}/{}/{}] FAIL: {}/{} elements lost their bits, first at i={} (chunk #{}, offset {})", variant_name(),
                type_name, label, bad, n, first, first / csz, first % csz);
        return 1;
    }
    println("[{}/{}/{}] OK", variant_name(), type_name, label);
    return 0;
}

template <typename T>
static int run_type(const char* type_name)
{
    using V   = Values<T>;
    int fails = 0;

    // Four chunks: enough for each case to own whole chunks of the geometry.
    Array<T>   probe(1);
    const auto csz = static_cast<long>(probe.chunk_size());
    probe.clear();
    const long n = 4 * csz;

    // fresh-element: one -0.0 into a chunk still compressed to +0.0.
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n), V::pos());
        arr[csz + 3]                           = V::neg();
        ref[static_cast<std::size_t>(csz + 3)] = V::neg();
        fails += verify(type_name, "fresh-element", arr, ref);
        compress_all(arr);
        fails += verify(type_name, "fresh-element+compress", arr, ref);
        arr.clear();
    }

    // fresh-chunk: a whole chunk of -0.0 written by the team, then compressed.
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n), V::pos());
#pragma omp parallel
        {
            begin_phase();
#pragma omp for
            for (long i = csz; i < 2 * csz; ++i)
            {
                arr[i] = V::neg();
            }
        }
        end_phase();
        for (long i = csz; i < 2 * csz; ++i)
        {
            ref[static_cast<std::size_t>(i)] = V::neg();
        }
        compress_all(arr);
        fails += verify(type_name, "fresh-chunk", arr, ref);
        arr.clear();
    }

    // rewrite-chunk: materialised with non-zero values, one chunk rewritten with
    // -0.0 and one with +0.0 (the one zero has to fold: a +0.0 written into a chunk
    // never materialised allocates nothing), compressed.
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n));
        for (long i = 0; i < n; ++i)
        {
            arr[i]                           = V::other(i);
            ref[static_cast<std::size_t>(i)] = V::other(i);
        }
        for (long i = 2 * csz; i < 3 * csz; ++i)
        {
            arr[i]                           = V::neg();
            ref[static_cast<std::size_t>(i)] = V::neg();
        }
        for (long i = csz; i < 2 * csz; ++i)
        {
            arr[i]                           = V::pos();
            ref[static_cast<std::size_t>(i)] = V::pos();
        }
        compress_all(arr);
        fails += verify(type_name, "rewrite-chunk", arr, ref);
        arr.clear();
    }

    // onto-plus-zero: one -0.0 onto a +0.0 of a materialised chunk.
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n), V::pos());
        for (long i = 0; i < csz; ++i)
        {
            const T v                        = (i % 2 == 0) ? V::pos() : V::other(i);
            arr[i]                           = v;
            ref[static_cast<std::size_t>(i)] = v;
        }
        arr[4] = V::neg();
        ref[4] = V::neg();
        fails += verify(type_name, "onto-plus-zero", arr, ref);
        compress_all(arr);
        fails += verify(type_name, "onto-plus-zero+compress", arr, ref);
        arr.clear();
    }

    // mixed-run: alternating +0.0 / -0.0 over a whole chunk, compressed.
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n), V::pos());
        for (long i = csz; i < 2 * csz; ++i)
        {
            const T v                        = (i % 2 == 0) ? V::pos() : V::neg();
            arr[i]                           = v;
            ref[static_cast<std::size_t>(i)] = v;
        }
        compress_all(arr);
        fails += verify(type_name, "mixed-run", arr, ref);
        arr.clear();
    }

    // fill-range: fill_range over a chunk and a half (a whole chunk and a
    // partial one), fill_range_mt from the team over the next chunks.
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n), V::pos());
        arr[(2 * csz) + 1]                           = V::other(1); // a materialised chunk under the partial fill
        ref[static_cast<std::size_t>((2 * csz) + 1)] = V::other(1);
        fill_range(arr, 0, static_cast<std::size_t>(csz + (csz / 2)), V::neg());
        for (long i = 0; i < csz + (csz / 2); ++i)
        {
            ref[static_cast<std::size_t>(i)] = V::neg();
        }
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 1)
            for (long c = 2; c < 4; ++c)
            {
                fill_range_mt(arr, static_cast<std::size_t>((c * csz) + 2), static_cast<std::size_t>((c + 1) * csz),
                              V::neg());
            }
        }
        end_phase();
        for (long i = (2 * csz) + 2; i < 3 * csz; ++i)
        {
            ref[static_cast<std::size_t>(i)] = V::neg();
        }
        for (long i = (3 * csz) + 2; i < 4 * csz; ++i)
        {
            ref[static_cast<std::size_t>(i)] = V::neg();
        }
        fails += verify(type_name, "fill-range", arr, ref);
        compress_all(arr);
        fails += verify(type_name, "fill-range+compress", arr, ref);
        arr.clear();
    }

    // copy-range: a source of -0.0 over a chunk and a half, compressed to +0.0.
    {
        Array<T>             arr(n);
        std::vector<T>       ref(static_cast<std::size_t>(n), V::pos());
        const auto           count = static_cast<std::size_t>(csz + (csz / 2));
        const std::vector<T> source(count, V::neg());
        copy_range(arr, 0, count, source.begin());
        std::ranges::copy(source, ref.begin());
        fails += verify(type_name, "copy-range", arr, ref);
        compress_all(arr);
        fails += verify(type_name, "copy-range+compress", arr, ref);
        arr.clear();
    }

    // second-value: -0.0 as the second constant (zero_or_value, zero_any), next to runs of +0.0.
    if constexpr (requires(Array<T> a) { a.set_second_value(V::neg()); })
    {
        Array<T>       arr(n);
        std::vector<T> ref(static_cast<std::size_t>(n), V::pos());
        arr.set_second_value(V::neg());
        for (long i = 0; i < n; ++i)
        {
            const T v                        = ((i / csz) % 2 == 1) ? V::neg() : V::other(i);
            arr[i]                           = v;
            ref[static_cast<std::size_t>(i)] = v;
        }
        for (long i = 2 * csz; i < 3 * csz; ++i)
        {
            arr[i]                           = V::pos();
            ref[static_cast<std::size_t>(i)] = V::pos();
        }
        compress_all(arr);
        fails += verify(type_name, "second-value", arr, ref);
        arr[csz + 5]                                 = V::pos(); // a +0.0 into the -0.0 constant chunk
        ref[static_cast<std::size_t>(csz + 5)]       = V::pos();
        arr[(2 * csz) + 5]                           = V::neg(); // a -0.0 into the +0.0 one
        ref[static_cast<std::size_t>((2 * csz) + 5)] = V::neg();
        fails += verify(type_name, "second-value+writes", arr, ref);
        arr.clear();
    }

    return fails;
}

/// second-value-keys: arrays a and b, second values @p sa and @p sb that differ
/// only in the sign of a zero, each filled with its own and compressed: every
/// chunk of both must compress, and read back bit for bit.
template <typename T>
static int run_second_value_keys(const char* type_name, const T& sa, const T& sb, bool a_folds = true)
{
    if constexpr (!requires(Array<T> a, const T& v) { a.set_second_value(v); })
    {
        return 0;
    }
    else
    {
        Array<T>   probe(1);
        const auto csz = static_cast<long>(probe.chunk_size());
        probe.clear();
        const long n = 16 * csz;

        Array<T> a(n);
        Array<T> b(n);
        a.set_second_value(sa);
        b.set_second_value(sb);
        for (long i = 0; i < n; ++i)
        {
            a[i] = sa;
            b[i] = sb;
        }
        compress_all(a);
        compress_all(b);
        long kept_a = 0;
        long kept_b = 0;
        for (long c = 0; c < n / csz; ++c)
        {
            const auto index = static_cast<decltype(a.size())>(c * csz);
            kept_a += a.written(index) ? 1 : 0;
            kept_b += b.written(index) ? 1 : 0;
        }
        int fails = verify(type_name, "second-value-keys a", a, std::vector<T>(static_cast<std::size_t>(n), sa)) +
                    verify(type_name, "second-value-keys b", b, std::vector<T>(static_cast<std::size_t>(n), sb));
        if ((a_folds && kept_a != 0) || kept_b != 0)
        {
            println("[{}/{}] FAIL second-value-keys: {} + {} of {} chunks kept a buffer (two second values "
                    "one key?)",
                    variant_name(), type_name, kept_a, kept_b, n / csz);
            ++fails;
        }
        a.clear();
        b.clear();
        return fails;
    }
}

/// A run of one NaN payload compresses (same bits: the same value) and reads
/// back bit for bit; another payload next to it keeps its own.
static int run_nan()
{
    Array<double> probe(1);
    const auto    csz = static_cast<long>(probe.chunk_size());
    probe.clear();
    const long n = 3 * csz;

    const double qnan  = std::numeric_limits<double>::quiet_NaN();
    const double other = -qnan; // same payload, sign bit set: a different value

    Array<double> arr(n);
    std::vector   ref(static_cast<std::size_t>(n), 0.0);
    // NaNs on purpose: off with the CHUNK_DO_CHECK builds' NaN check, which
    // every write and every checked read would trip. After the constructor,
    // which switches it back on.
    chunk_config::CheckNaN<chunk_config::do_check>::update(false);
    for (long i = csz; i < 2 * csz; ++i)
    {
        arr[i]                           = qnan;
        ref[static_cast<std::size_t>(i)] = qnan;
    }
    arr[(2 * csz) + 7]                           = other;
    ref[static_cast<std::size_t>((2 * csz) + 7)] = other;
    compress_all(arr);
    const int fails = verify("double", "nan-payload", arr, ref);
    arr.clear();
    chunk_config::CheckNaN<chunk_config::do_check>::update(true);
    return fails;
}

/// A compound operation on a zero element gives what it gives on a double:
/// 0 * -1 is -0.0, 0 / 0 and 0 * inf are NaN (skipped as "0 * x is 0", it would
/// leave +0.0). On a zero of a compressed chunk and on a zero of a materialised one.
static int run_compound_on_zero()
{
    Array<double> probe(1);
    const auto    csz = static_cast<long>(probe.chunk_size());
    probe.clear();
    const long n = 2 * csz;

    Array<double> arr(n);
    chunk_config::CheckNaN<chunk_config::do_check>::update(false); // NaNs on purpose (see run_nan)
    arr[csz + 1]     = 2.5;                                        // the second chunk materialised
    const double inf = std::numeric_limits<double>::infinity();

    struct Case
    {
        long        index;
        const char* what;
    };
    int fails = 0;
    for (const Case c : {Case{3, "compressed chunk"}, Case{csz + 3, "materialised chunk"}})
    {
        arr[c.index] = 0.0;
        arr[c.index] *= -1.0;
        const double neg = arr[c.index];
        arr[c.index] /= 0.0; // -0.0 / 0.0
        const double div = arr[c.index];
        arr[c.index]     = 0.0;
        arr[c.index] *= inf;
        const double mul_inf = arr[c.index];
        arr[c.index]         = 0.0;
        arr[c.index] *= 3.0;
        const double kept = arr[c.index];

        const bool ok = neg == 0.0 && std::signbit(neg) && std::isnan(div) && std::isnan(mul_inf) && kept == 0.0 &&
                        !std::signbit(kept);
        println("[{}/double/compound-on-zero, {}] {}", variant_name(), c.what,
                ok ? "OK" : std::format("FAIL: 0*-1={} 0/0={} 0*inf={} 0*3={}", neg, div, mul_inf, kept));
        fails += ok ? 0 : 1;
        arr[c.index] = 0.0;
    }
    arr.clear();
    chunk_config::CheckNaN<chunk_config::do_check>::update(true);
    return fails;
}

int run(int argc, char** argv)
{
    (void)argc;
    (void)argv;
    Runtime::init(true);

    println("=== signed_zero_validation [variant = {}]  threads={} ===", variant_name(), CHUNK_PMP_MAX_THREADS);

    // The predicate itself, before any array.
    int fails = 0;
    if (same_value(-0.0, 0.0) || same_value(-0.0f, 0.0f) || !same_value(-0.0, -0.0) ||
        same_value(std::complex<double>{0.0, -0.0}, std::complex<double>{0.0, 0.0}) ||
        !same_value(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()) ||
        same_value(-0.0L, 0.0L) || !same_value(1.5L, 1.5L) || same_value(Vec3{0.0, -0.0, 0.0}, Vec3{})) [[unlikely]]
    {
        println("[{}/same_value] FAIL: the predicate does not tell the bits apart", variant_name());
        ++fails;
    }

    fails += run_type<double>("double");
    fails += run_type<float>("float");
    fails += run_type<std::complex<double>>("complex<double>");
    fails += run_type<Vec3>("Vec3");
    fails += run_second_value_keys<std::complex<double>>("complex<double>", {1.0, -0.0}, {1.0, 0.0});
    fails += run_second_value_keys<Vec3>("Vec3", Vec3{1.0, -0.0, 2.0}, Vec3{1.0, 0.0, 2.0});
    // A std::array of them: its operator< would make one key of the two.
    fails += run_second_value_keys<std::array<Vec3, 2>>("array<Vec3>", {Vec3{1.0, 0.0, 2.0}, Vec3{3.0, 0.0, 4.0}},
                                                        {Vec3{1.0, 0.0, 2.0}, Vec3{3.0, -0.0, 4.0}});
    // long double: a NaN second value is a key of its own, not equivalent to every other key
    // (as it would be with a < b alone): the array declared after it reads its own value back.
    {
        const long double lnan = std::numeric_limits<long double>::quiet_NaN();
        if (!same_value(lnan, lnan) || same_value(lnan, 1.0L) || same_value(lnan, -lnan) || identity_less(lnan, lnan) ||
            identity_less(lnan, 1.0L) || !identity_less(1.0L, lnan)) [[unlikely]]
        {
            println("[{}/same_value] FAIL: long double NaN is not an equivalence class of its own", variant_name());
            ++fails;
        }
        chunk_config::CheckNaN<chunk_config::do_check>::update(false); // NaNs on purpose, as run_nan()
        fails += run_second_value_keys<long double>("long double NaN", lnan, 1.0L);
        fails += run_second_value_keys<long double>("long double NaN second", 1.0L, lnan);
        // An aggregate with a NaN member: never equal to itself, so never compressed, but a key
        // of its own.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        fails += run_second_value_keys<Plain>("aggregate NaN", Plain{nan}, Plain{1.0}, false);
        fails += run_second_value_keys<std::array<Plain, 2>>("array of aggregates NaN", {Plain{1.0}, Plain{nan}},
                                                             {Plain{1.0}, Plain{2.0}}, false);
    }
    fails += run_nan();
    fails += run_compound_on_zero();
    if (g_kept != 0 || g_eligible == 0)
    {
        println("[{}] FAIL: {} of {} uniform chunks still materialised after compress()", variant_name(), g_kept,
                g_eligible);
        ++fails;
    }

    release_chunk_pools();
    Runtime::shutdown();

    println("\n[{}] {}", variant_name(), fails == 0 ? "=== SIGNED ZERO OK ===" : "=== SIGNED ZERO FAILURES ===");
    return fails == 0 ? 0 : 1; // a count could read as 77 (skipped) or wrap to 0 mod 256
}

} // namespace validation::signed_zero_validation
