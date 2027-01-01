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
// Open element types harness. Variant-agnostic: zero / zero_or_value / zero_any by
// the compile-time macro (CHUNK_VARIANT_ZERO*), like the other harnesses.
// ============================================================================
//
// Guards ONE property: an array of a type the library never heard of -- a
// struct of three doubles, a struct with padding, an enum class, a std::array,
// a 4-byte pair -- behaves like an array of double: every element reads back
// what was written, runs of the first constant (T{}) and of a second value
// compress, a partial rewrite re-materialises, the library tears down.
//
// THE CONTRACT THIS PINS DOWN
//
//   An element type is anything std::vector holds that is also trivially
//   copyable and equality-comparable, with T{} as its first constant: the
//   chunk buffers are raw memory, copied, replaced by a shared constant and
//   compared block-wise, so a type carrying state (std::string, anything with
//   a destructor that matters) is out. The comparison is the library's
//   same_value(): the type's own operator== (member-wise for a defaulted one),
//   part by part for std::array and std::complex, never the raw bytes of a
//   struct: padding is not part of the value. Arithmetic proxies (+=, |=, ++ ...)
//   exist only for the types that have the operators; a struct gets assignment,
//   reads and comparison, which is what this harness uses.
//
// WHAT IT EXERCISES
//
//   Per type: materialise everything with a varied value, overwrite with runs
//   of T{} / second / varied (whole chunks, so the pass sees pure constant
//   blocks), compress() from the whole team, rewrite a quarter, compare every
//   element against a std::vector reference. Phase brackets as in
//   compress_roundtrip_validation.
//
//   No type is declared up front: Runtime::init(bool) alone, and
//   each array registers its element type at its construction -- the first
//   Point3 array after a parallel region has run, a Quad array after a Color
//   one was torn down, and (dyn builds) a type whose first array comes after
//   a second geometry was declared, so the registration replays it.
//
//   Plus: *= and /= on classes whose T{} is not absorbing, or whose value made
//   from 1 is not neutral, against std::vector.
//
//   Plus: push_back(a(i)) and resize(n, a(i)) past the capacity on Point3,
//   a type passed by reference -- the value must be read before resize()
//   (zero and zero_any; zero_or_value is not exercised here).
//
// WHAT IT DOES NOT COVER
//
//   Arithmetic on the element beyond *= and /=, re-chunking of these arrays,
//   geometry sweeps.
//
// Compile OMP or non-OMP, static or dyn, check. Exit 0 = every element of
// every type round-trips and the teardown returned.

#include <array>   // std::array
#include <cstdint> // std::int16_t
#include <cstdlib> // std::strtol
#include <utility> // std::as_const
#include <vector>  // std::vector

#include "chunk/internal/chunk_traits.h"      // forward decls + default IntType = int
#include "chunk/runtime.h"                    // Runtime::init, register_chunk_size
#include "chunk/internal/zero_chunk.h"        // release_chunk_pools
#include "chunk/internal/chunk_size_policy.h" // active_chunk_size, set_active_chunk_size, set_thread_chunk_size
#include "chunk/config.h"                     // chunk_config::use_zero_or_value*, build_config::chunk_dynamic
#include "chunk/internal/pmp_chunk.h"         // CHUNK_PMP_MAX_THREADS
#include "chunk/print.h"                      // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase / end_phase, maybe_set_second_value

namespace validation::open_types_validation
{

using namespace shrink_array;

// ── The types ───────────────────────────────────────────────────────────────

/// Three doubles, no padding: the mesh-point case. The defaulted <=> is what
/// zero_or_value asks of a floating-point struct (it orders second values, see
/// value_less.h); zero and zero_any need == alone.
struct Point3
{
    auto operator<=>(const Point3&) const = default;

    double x;

    double y;

    double z;
};

/// A tag byte then a double: seven bytes of padding inside the value, which
/// a defaulted operator== ignores and a memcmp would not.
struct Padded
{
    auto operator<=>(const Padded&) const = default;

    char   tag;
    double v;
};

/// An enum class: T{} is `none`, comparisons are built in, no arithmetic.
enum class Color : int
{
    none = 0,
    red  = 1,
    blue = 2,
    cyan = 3
};

/// A fixed array: 16 bytes, aggregate, operator== from the standard library.
using Quad = std::array<float, 4>;

/// Two shorts: a 4-byte element, smaller than a double. No operator<: every
/// bit is value (no padding, no floating point), zero_or_value orders it by bytes.
struct Pair16
{
    bool operator==(const Pair16&) const = default;

    std::int16_t a;

    std::int16_t b;
};

/// A residue class with an operator%, as a fixed-point or big-integer type of
/// an application would have: %= on its array does not compile (ElementModulable
/// is integral T only), where it used to compile and leave the element unchanged.
struct Residue
{
    bool operator==(const Residue&) const = default;

    Residue operator%(const Residue& m) const
    {
        return Residue{m.v != 0 ? v % m.v : v};
    }

    int v;
};
/// `arr[0] %= v` compiles (a concept: a plain requires-expression on these
/// non-dependent types would be a hard error instead of false).
template <typename A, typename V>
concept HasModAssign = requires(A& arr, V operand) { arr[0] %= operand; };
static_assert(!HasModAssign<Array<Residue>, Residue>, "%= on a class element: refused at compile time");
static_assert(HasModAssign<Array<int>, int>, "%= on an integer element");

/// A gain with * and / but no conversion from an integer: `a[i] *= g` compiles and runs.
struct Gain
{
    constexpr Gain() = default;

    constexpr Gain(double gain, int /*tag: no conversion from a lone number*/) : g(gain) {}

    auto operator<=>(const Gain&) const = default;

    Gain operator*(const Gain& o) const
    {
        return Gain{g * o.g, 0};
    }

    Gain operator/(const Gain& o) const
    {
        return Gain{g / o.g, 0};
    }

    double g = 0.;
};

/// A factor whose T{} is 1: the first constant does not absorb a product.
struct Factor
{
    auto operator<=>(const Factor&) const = default;

    Factor operator*(const Factor& o) const
    {
        return Factor{g * o.g};
    }

    Factor operator/(const Factor& o) const
    {
        return Factor{g / o.g};
    }

    double g = 1.;
};

/// Member by member * and /, an aggregate: static_cast<Scale3>(1) is {1, 0, 0},
/// which is not the identity of its product.
struct Scale3
{
    auto operator<=>(const Scale3&) const = default;

    Scale3 operator*(const Scale3& o) const
    {
        return Scale3{x * o.x, y * o.y, z * o.z};
    }

    Scale3 operator/(const Scale3& o) const
    {
        return Scale3{x / o.x, y / o.y, z / o.z};
    }

    double x = 0.;
    double y = 0.;
    double z = 0.;
};

/// @brief `*=` then `/=` on every element of an Array<T> -- the first chunk constant, the
///        second materialised around elements still at T{}, the third at @p start --
///        against a std::vector.
/// @return 1 if an element differs, 0 otherwise.
template <typename T>
int class_compound(const char* label, const T& start, const T& factor, const T& divisor)
{
    Array<T>       arr(0);
    const auto     csz = static_cast<int>(arr.chunk_size());
    const int      len = 3 * csz;
    std::vector<T> ref(static_cast<std::size_t>(len));
    arr.resize(len);
#pragma omp parallel
    {
        begin_phase();
#pragma omp for schedule(static)
        for (int i = 0; i < len; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            if (i >= 2 * csz || i == csz)
            {
                arr[i] = start;
                ref[k] = start;
            }
            arr[i] *= factor;
            ref[k] = ref[k] * factor;
            arr[i] /= divisor;
            ref[k] = ref[k] / divisor;
        }
    }
    end_phase();
    int bad = 0;
    for (int i = 0; i < len; ++i)
    {
        bad += (std::as_const(arr)[i] == ref[static_cast<std::size_t>(i)]) ? 0 : 1;
    }
    println("[{}/{}] {}: {} of {} element(s) differ from std::vector", variant_name(), label, bad == 0 ? "OK" : "FAIL",
            bad, len);
    return bad == 0 ? 0 : 1;
}

// A multiple of every geometry the harness is built at: a run is a whole
// number of chunks.
constexpr long run_len = 4096;

template <typename T>
struct Scenario
{
    T second;
    T refill;
    T (*varied)(long index);
};

/**
 * @brief Materialise, pattern, compress, refill a quarter, verify.
 * @return 0 if every element reads back as expected, 1 otherwise.
 */
template <typename T>
static int round_trip(const char* label, long count, const Scenario<T>& sc)
{
    Array<T> arr(count);
    maybe_set_second_value(arr, sc.second);

    std::vector<T> ref(count);

#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            arr[i] = sc.varied(i);
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        ref[i] = sc.varied(i);
    }

#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count; ++i)
        {
            const long run = (i / run_len) % 3;
            if (run == 0)
            {
                arr[i] = T{};
            }
            else if (run == 1)
            {
                arr[i] = sc.second;
            }
        }
    }
    end_phase();
    for (long i = 0; i < count; ++i)
    {
        const long run = (i / run_len) % 3;
        if (run == 0)
        {
            ref[i] = T{};
        }
        else if (run == 1)
        {
            ref[i] = sc.second;
        }
    }

#pragma omp parallel
    {
        begin_phase();
        arr.compress();
    }
    end_phase();

#pragma omp parallel
    {
        begin_phase();
#pragma omp for
        for (long i = 0; i < count / 4; ++i)
        {
            arr[i] = sc.refill;
        }
    }
    end_phase();
    for (long i = 0; i < count / 4; ++i)
    {
        ref[i] = sc.refill;
    }

    long bad   = 0;
    long first = -1;
    for (long i = 0; i < count; ++i)
    {
        const T got = arr[i];
        if (!(got == ref[i]))
        {
            if (first < 0)
            {
                first = i;
            }
            ++bad;
        }
    }

    const auto csz = static_cast<long>(arr.chunk_size());
    if (bad)
    {
        println("[{}/{}] FAIL: {}/{} mismatches, first at i={} (chunk #{}, offset {}, run {})", variant_name(), label,
                bad, count, first, first / csz, first % csz, (first / run_len) % 3);
    }
    else
    {
        println("[{}/{}] OK: {} elements of {} bytes round-trip at chunk_size={}", variant_name(), label, count,
                sizeof(T), csz);
    }

    arr.clear();
    return bad ? 1 : 0;
}

int run(int argc, char** argv)
{
    const long count = argc > 1 ? std::strtol(argv[1], nullptr, 10) : (1L << 19);

    // No type list: each array registers its own element type at its
    // construction (TypeStateRegistry::ensure_manager). The process-wide setup alone.
    Runtime::init(true);

    println("=== open_types_validation [variant = {}]  N={}  threads={} ===", variant_name(), count,
            CHUNK_PMP_MAX_THREADS);

    int fails = 0;

    // A parallel region before any array exists: the runtime's team, and the
    // library's per-rank state that does not depend on a type, are set up
    // before the first registration.
    long warm = 0;
#pragma omp parallel reduction(+ : warm)
    {
        begin_phase();
        warm += 1;
    }
    end_phase();
    println("team of {} before the first array", warm);

    const Scenario<Point3> sp{{1.0, 2.0, 3.0},
                              {-1.0, 0.5, 9.0},
                              [](long i) { return Point3{static_cast<double>(i), static_cast<double>(i % 7), 0.25}; }};
    const Scenario<Padded> sd{{'s', 2.5},
                              {'r', -4.0},
                              [](long i)
                              { return Padded{static_cast<char>('a' + (i % 26)), static_cast<double>(i) * 0.5}; }};
    const Scenario<Color>  sc{Color::red, Color::cyan, [](long i) { return i % 3 == 0 ? Color::blue : Color::cyan; }};
    const Scenario<Quad>   sq{{1.f, 2.f, 3.f, 4.f},
                              {9.f, 8.f, 7.f, 6.f},
                              [](long i) { return Quad{static_cast<float>(i), 0.5f, static_cast<float>(i % 5), 1.f}; }};
    const Scenario<Pair16> s16{
        {7, 7},
        {-3, 3},
        [](long i) { return Pair16{static_cast<std::int16_t>(i % 1000), static_cast<std::int16_t>(i % 13)}; }};

    fails += round_trip<Point3>("Point3", count, sp);
    fails += round_trip<Padded>("Padded", count, sd);
    fails += round_trip<Color>("Color", count, sc);

    // dyn builds: a second geometry declared now, before Quad and Pair16 have
    // ever been seen -- their registration must replay it (register_manager),
    // or an array of theirs at that size would draw from an unprimed pool.
    const unsigned int base_size = active_chunk_size();
    if constexpr (build_config::chunk_dynamic)
    {
        Runtime::register_chunk_size(2 * base_size);
    }

    fails += round_trip<Quad>("Quad", count, sq);
    fails += round_trip<Pair16>("Pair16", count, s16);

    // The vector-like surface on a struct element: emplace_back from the
    // members, reserve/capacity, the (first, last) and {...} constructors, a
    // deep copy. Sequential, as those are.
    {
        int        bad   = 0;
        const auto check = [&](bool ok, const char* what)
        {
            if (!ok)
            {
                ++bad;
                println("[{}/vector-like on structs] FAIL: {}", variant_name(), what);
            }
        };
        Array<Point3> pts;
        pts.reserve(10000);
        check(pts.empty() && pts.capacity() >= 10000, "reserve(10000) on a fresh (empty) array");
        for (int i = 0; i < 10000; ++i)
        {
            pts.emplace_back(static_cast<double>(i), 0.5, static_cast<double>(i % 3));
        }
        bool ok = pts.size() == 10000;
        for (int i = 0; ok && i < 10000; ++i)
        {
            ok = std::as_const(pts)[i] == Point3{static_cast<double>(i), 0.5, static_cast<double>(i % 3)};
        }
        check(ok, "emplace_back from the members, read back");
        // Without reserve(), the capacity must grow geometrically: one resize() per
        // chunk appended would make n push_back()s cost n^2.
        Array<Point3> grown;
        const int     n_pushed  = 100 * static_cast<int>(grown.chunk_size());
        int           n_growths = 0;
        for (int i = 0; i < n_pushed; ++i)
        {
            const auto before = grown.capacity();
            grown.push_back(Point3{static_cast<double>(i), 0.5, 1.});
            n_growths += grown.capacity() != before ? 1 : 0;
        }
        ok = static_cast<int>(grown.size()) == n_pushed && n_growths <= 8;
        for (int i = 0; ok && i < n_pushed; ++i)
        {
            ok = std::as_const(grown)[i] == Point3{static_cast<double>(i), 0.5, 1.};
        }
        check(ok, "push_back over 100 chunks without reserve(): at most 8 growths, read back");
        Array<Point3> cp(pts);
        cp[3] = Point3{-1., -1., -1.};
        check(std::as_const(pts)[3] == Point3{3., 0.5, 0.} && std::as_const(cp)[3] == Point3{-1., -1., -1.},
              "deep copy: a write in the copy leaves the source alone");
        Array<Pair16> cells{Pair16{1, 5}, Pair16{2, 6}, Pair16{}}; // NOSONAR(cpp:S6012): a conditional_t alias, no CTAD
        check(cells.size() == 3 && std::as_const(cells)[1] == Pair16{2, 6} && std::as_const(cells)[2] == Pair16{},
              "initializer-list constructor");
        std::vector   src(500, Pair16{7, 1});
        Array<Pair16> rng(src.begin(), src.end());
        check(rng.size() == 500 && std::as_const(rng)[499] == Pair16{7, 1}, "(first, last) constructor");
        // *= and /= on a class element with no conversion from 1.
        Array<Gain> gains(3 * static_cast<long>(grown.chunk_size()));
        gains[5] = Gain{3., 0};
        gains[5] *= Gain{4., 0};
        gains[6] = Gain{3., 0};
        gains[6] /= Gain{2., 0};
        gains[7] *= Gain{5., 0}; // on a zero
        check(std::as_const(gains)[5] == Gain{12., 0} && std::as_const(gains)[6] == Gain{1.5, 0} &&
                  std::as_const(gains)[7] == Gain{},
              "*= and /= on a class element");
        if (!bad)
        {
            println("[{}/vector-like on structs] OK: reserve, emplace_back, copy, {{...}}, (first, last), *= /=",
                    variant_name());
        }
        fails += bad ? 1 : 0;
        pts.clear();
        cp.clear();
        cells.clear();
        rng.clear();
        gains.clear();
    }

    // *= and /= skip nothing on a class: neither an element at T{}, nor an operand
    // equal to the T made from 1.
    fails += class_compound("*= on a T{} that is 1", Factor{5.}, Factor{3.}, Factor{2.});
    fails += class_compound("*= by {1, 0, 0}", Scale3{5., 6., 7.}, Scale3{1., 0., 0.}, Scale3{2., 2., 2.});
    fails += class_compound("/= by {1, 2, 4}", Scale3{5., 6., 7.}, Scale3{3., 3., 3.}, Scale3{1., 2., 4.});

    // push_back(a(i)) and resize(n, a(i)) past the capacity. a(i) is a reference
    // into chunk i's buffer, and a Point3 (24 bytes) is passed by reference:
    // resize()'s compression pass may release that buffer and the new element's
    // write reuse it, so the value has to be read before either. Under ASan with
    // the standard allocator, a late read is a use-after-free.
    // zero_or_value is skipped here.
    if constexpr (!chunk_config::use_zero_or_value)
    {
        int           bad = 0;
        Array<Point3> al;
        maybe_set_second_value(al, sp.second);
        const auto cs = static_cast<int>(al.chunk_size());
        al.resize(4 * cs);
        for (int i = 0; i < 4 * cs; ++i)
        {
            al[i] = sp.varied(i); // materialised
        }
        while (static_cast<std::size_t>(al.size()) < al.capacity())
        {
            al.push_back(Point3{});
        }
        // Each chunk made constant right before its a(i): still materialised when
        // a(i) is taken (a checked build stops on a(i) of a compressed chunk), a
        // candidate when resize() runs its pass.
        for (int i = 0; i < cs; ++i)
        {
            al[i] = sp.second;
        }
        al.push_back(al(3)); // past the capacity: resize() first
        if (std::as_const(al).back() != sp.second)
        {
            ++bad;
            println("[{}/aliased push_back] FAIL: push_back(a(3)) past the capacity stored another value",
                    variant_name());
        }
        const auto old_size = static_cast<int>(al.size());
        for (int i = cs; i < 2 * cs; ++i)
        {
            al[i] = sp.second;
        }
        al.resize(old_size + (2 * cs), al(cs + 3));
        for (int i = old_size; i < old_size + (2 * cs); ++i)
        {
            if (std::as_const(al)[i] != sp.second)
            {
                ++bad;
                println("[{}/aliased push_back] FAIL: resize(n, a(cs + 3)): [{}] is another value", variant_name(), i);
                break;
            }
        }
        if (!bad)
        {
            println("[{}/aliased push_back] OK: push_back(a(i)) and resize(n, a(i)) past the capacity", variant_name());
        }
        fails += bad ? 1 : 0;
        al.clear();
    }

    if constexpr (build_config::chunk_dynamic)
    {
        // And an array of a late type AT that late geometry.
        set_active_chunk_size(2 * base_size);
        set_thread_chunk_size(2 * base_size);
        fails += round_trip<Pair16>("Pair16@2xsize", count, s16);
        set_active_chunk_size(base_size);
        set_thread_chunk_size(base_size);
    }

    release_chunk_pools();
    Runtime::shutdown();

    println("\n[{}] {}", variant_name(),
            fails == 0 ? "=== OPEN TYPES OK, TEARDOWN OK ===" : "=== OPEN TYPES FAILURES ===");
    return fails == 0 ? 0 : 1; // a count could read as 77 (skipped) or wrap to 0 mod 256
}

} // namespace validation::open_types_validation
