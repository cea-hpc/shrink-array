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
// Over-aligned element types: alignas(32), 64, 128 (not with MSVC), and 192 bytes aligned on
// 64. Variant-agnostic
// (zero / zero_or_value / zero_any, static or dyn).
// ============================================================================
//
// Guards ONE property: every address the library hands out or stores an element
// at is a multiple of the element type's alignment, above what new and malloc
// give (16). A misaligned element is undefined behaviour: an aligned vector
// instruction on it faults, or nothing shows.
//
// What it does, per type, against a std::vector that receives the same writes:
//   - writes through the proxies, from a team, over several phases with chunks
//     that become uniform and are written again: fresh and recycled buffers,
//     deferred writes;
//   - the address of every element of every materialised chunk (a(i), the raw
//     reference), and of the elements a const read or an export gives;
//   - the block that the chunks compressed to T{} share;
//   - a copy, a resize, an assignment between arrays.
//
// Exit status: 0 when every address is aligned and every value right, 1 otherwise.

#include <array>       // std::array (Block)
#include <compare>     // operator<=> (the second value's order)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uintptr_t
#include <type_traits> // std::is_same_v
#include <vector>      // std::vector (the reference)

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/runtime.h"               // Runtime::init
#include "chunk/internal/zero_chunk.h"   // release_chunk_pools
#include "chunk/chunk_exchange.h"        // export_chunk
#include "chunk/print.h"                 // shrink_array::println

#include "validation_harness.h" // run() is called by validation_driver.cpp
#include "validation_variant.h" // Array, variant_name, begin_phase / end_phase, maybe_set_second_value

namespace validation::overaligned_validation
{
using namespace shrink_array;

namespace
{

/// Four doubles aligned on @p Align: Align bytes, for the values below.
template <std::size_t Align>
struct alignas(Align) Wide
{
    auto operator<=>(const Wide&) const = default;

    double x = 0.;
    double y = 0.;
    double z = 0.;
    double w = 0.;
};

/// 192 bytes aligned on 64: a size that is not a power of two.
struct alignas(64) Block
{
    auto operator<=>(const Block&) const = default;

    double                 x = 0.;
    std::array<double, 20> rest{};
};

template <typename T>
T value_of(int number)
{
    const double v = number;
    if constexpr (std::is_same_v<T, Block>)
    {
        T block{.x = v};
        block.rest.back() = v + 1.;
        return block;
    }
    else
    {
        return T{v, v + 1., v + 2., v + 3.};
    }
}

/// What element @p i holds after phase @p phase: runs of T{}, of one value, and varied values.
template <typename T>
T expected(int i, int phase)
{
    switch (((i / 256) + phase) % 4)
    {
        case 0:
            return T{};
        case 1:
            return value_of<T>(7);
        default:
            return value_of<T>((i % 91) + phase + 1);
    }
}

template <typename T>
bool aligned(const T* address)
{
    // Through an integer the compiler cannot fold: it may assume a T* is aligned.
    const volatile auto bits = reinterpret_cast<std::uintptr_t>(address); // NOSONAR(cpp:S3630)
    return bits % alignof(T) == 0;
}

/// @brief The values of @p a, and the address of every materialised element.
/// @return the number of failures.
template <typename T>
int check(Array<T>& a, const std::vector<T>& ref, const char* what)
{
    int wrong        = 0;
    int misaligned   = 0;
    int materialised = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
    {
        const T got = a[static_cast<int>(i)];
        wrong += got == ref[i] ? 0 : 1;
    }
    for (std::size_t c = 0; c < static_cast<std::size_t>(a.chunk_count()); ++c)
    {
        const auto state = export_chunk(a, c);
        if (state.data != nullptr)
        {
            ++materialised;
            misaligned += aligned(state.data) ? 0 : 1;
            const int first = static_cast<int>(c) * a.chunk_size();
            if (state.kind == ChunkKind::materialised)
            {
                misaligned += aligned(&a(first)) ? 0 : 1;
            }
        }
    }
    if (wrong != 0 || misaligned != 0 || materialised == 0)
    {
        println("[{}] alignas({}) {}: {} wrong value(s), {} misaligned address(es), {} chunk(s) with a buffer",
                variant_name(), alignof(T), what, wrong, misaligned, materialised);
        return 1;
    }
    return 0;
}

template <typename T>
int run_type()
{
    const int      count = (256 * 40) + 17;
    int            fails = 0;
    Array<T>       a(count);
    std::vector<T> ref(static_cast<std::size_t>(count));
    maybe_set_second_value(a, value_of<T>(7));
    // The block every chunk compressed to T{} points at: an alignas() weaker than T's own
    // lowers its alignment with Clang, not with GCC.
    if (!aligned(Array<T>::ChunkType::first_value_ptr()))
    {
        println("[{}] alignas({}): the constant block of T{{}} is misaligned", variant_name(), alignof(T));
        ++fails;
    }
    for (int phase = 0; phase < 8; ++phase)
    {
#pragma omp parallel
        {
            begin_phase();
#pragma omp for schedule(static, 7)
            for (int i = 0; i < count; ++i)
            {
                a[i] = expected<T>(i, phase);
            }
        }
        end_phase();
        for (int i = 0; i < count; ++i)
        {
            ref[static_cast<std::size_t>(i)] = expected<T>(i, phase);
        }
        fails += check(a, ref, "after a phase");
        if (phase % 2 == 1)
        {
            a.compress();
            fails += check(a, ref, "after compress()");
        }
    }
    Array<T> b(a);
    fails += check(b, ref, "copy");
    b.resize(count + 700);
    ref.resize(static_cast<std::size_t>(count) + 700);
    b[count + 600]                             = value_of<T>(5);
    ref[static_cast<std::size_t>(count) + 600] = value_of<T>(5);
    fails += check(b, ref, "resize");
    a = b;
    fails += check(a, ref, "assignment");
    println("[{}] alignas({}), {} bytes: {}", variant_name(), alignof(T), sizeof(T), fails == 0 ? "ok" : "FAILED");
    return fails;
}

} // namespace

int run(int /*argc*/, char** /*argv*/)
{
    Runtime::init(true);
    println("=== overaligned_validation [variant = {}] ===", variant_name());
    int fails = 0;
    fails += run_type<Wide<32>>();
    fails += run_type<Wide<64>>();
#ifndef _MSC_VER // a parameter by value aligned on more than 64: refused (C2719)
    fails += run_type<Wide<128>>();
#endif
    fails += run_type<Block>();
    release_chunk_pools();
    Runtime::shutdown();
    println("{}", fails ? "=== OVERALIGNED FAILED ===" : "=== OVERALIGNED OK ===");
    return fails ? 1 : 0;
}

} // namespace validation::overaligned_validation
