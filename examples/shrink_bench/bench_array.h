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

/**
 * @file bench_array.h
 * @brief The array type this build benches, as one alias.
 *
 * Shared by shrink_bench.cpp and the self-check translation unit, which both
 * need the same alias.
 */

#pragma once

#include <cstdint>     // std::uint64_t (bench_mask_hash)
#include <type_traits> // std::conditional_t
#include <vector>      // std::vector<bool>: array_mask in the baseline

#include "baseline_vector.h" // BaselineVector: the std::vector baseline, zeroed in parallel
#include "bench_prelude.h"   // Int, ComplexDouble, chunk_config::

#include "bench_struct.h" // Point3, Cell: the aggregate element types

// The bulk range API: the chunked arrays' overloads (constrained on the
// ChunkedArray concept, so they select nothing in the std::vector build) on
// top of the std::vector fallback they include. Also what drags in the
// zero::Array* definitions the alias below selects between.
#include "chunk/range_ops.h"     // the bulk range API and the zero::Array* definitions (see above)
#include "chunk/bit_array.h"     // array_bool_bits, array_mask: bools packed 8 per byte
#include "chunk/pattern_array.h" // pattern::Array: array_conn in the zero_or_value and zero_any builds

namespace shrink_array
{

// `Int` is the bench's index type (bench_int.h): `int` by default, `long`
// under -DBENCH_INT64. It is handed to the library as `IntType`, so the array
// indexes exactly as wide as the bench computes -- a 64-bit bench on a 32-bit
// array would overflow inside the library instead of inside main().
template <typename T>
using ActiveArray = std::conditional_t<
    chunk_config::use_zero_any,
    zero_any::Array<T, Int>,
    std::conditional_t<chunk_config::use_zero_or_value,
                       zero_or_value::Array<T, Int>,
                       std::conditional_t<chunk_config::use_zero, zero::Array<T, Int>, BaselineVector<T>>>>;


// Runtime chunk size for CHUNK_DYNAMIC builds, seeded into g_active_chunk_size
// by bench_init_library() before init, so every array constructed afterwards
// adopts this geometry by default. Ignored in static builds (geometry fixed by
// static_chunk_size). A power of two or a multiple of 64 in [Runtime::size_min,
// Runtime::size_max].
#ifndef DYN_CHUNK_SIZE
    // Deliberately sub-optimal starting geometry for dynamic builds: 64 is small,
    // so a run visibly exercises the re-chunk path (the advisor grows it). Override
    // at configure time with -DDYN_CHUNK_SIZE=<a valid size in [size_min, size_max]>.
    #define DYN_CHUNK_SIZE 64
#endif
inline constexpr unsigned int chunk_dyn_size = DYN_CHUNK_SIZE;
} // namespace shrink_array

/// @brief Short name for the array type this build benches.
template <typename T>
using Array = shrink_array::ActiveArray<T>;

// ---------------------------------------------------------------------------
// The workload's arrays and the values it fills them with.
//
// Shared state because the bench phases live in their own translation units:
// a phase that writes arr1..array_ulong has to be handed them, and handing them
// over as a struct of REFERENCES keeps the extracted phases ORDINARY FUNCTIONS.
// A template over the array types would be re-instantiated in every caller and
// buy nothing.
// ---------------------------------------------------------------------------

/// @name The second values the workload writes
/// `inline constexpr` so every phase sees the same ones.
/// @{
inline constexpr double second_value_d  = 1.;
inline constexpr double second_value_d0 = 3.5;
inline constexpr double second_value_d1 = 2;
inline constexpr double second_value_d2 = 100;

inline constexpr float second_value_f0 = 1;
inline constexpr float second_value_f1 = 12;

inline constexpr short second_value_s0 = 5;
inline constexpr short second_value_s1 = 7;
inline constexpr short second_value_s2 = 4;

inline constexpr unsigned char second_value_c0 = 3;
inline constexpr unsigned char second_value_c1 = 4;

inline constexpr int           second_value_i       = 1;
inline constexpr int           other_second_value_i = 10;
inline constexpr long          second_value_l       = 1L;
inline constexpr unsigned long second_value_ul      = 1UL;
inline constexpr bool          second_value_b       = true;
inline constexpr ComplexDouble second_value_c       = std::complex<double>(1., 0.);
inline constexpr ComplexDouble other_second_value_c = std::complex<double>(10., 20.);

inline constexpr ComplexDouble zero_complex = std::complex<double>(0., 0.);
/// @}

/// @brief What main() declares array_bool as. A shrink build uses a real
///        Array<bool>; the std::vector baseline uses short, because
///        std::vector<bool>'s proxy is useless here. The asymmetry predates the
///        split -- this alias just names it so BenchArrays can hold a reference.
using BenchBoolArray =
    std::conditional_t<chunk_config::is_shrink_enabled, Array<bool>, shrink_array::BaselineVector<short>>;

/**
 * @brief What main() declares array_bool_bits as: array_bool's twin, written with
 *        the same values at the same places, in a bit-packed container.
 *
 * @details The two bool containers side by side in ONE run, on the same
 *          workload -- memory (chunk filling rate, pools) and write cost:
 *            - zero_or_value builds: BitArray (bit.h), 8 bools per byte in a
 *              materialised chunk, one atomic 64-bit read-modify-write per
 *              write; array_bool stays zero_or_value::Array<bool>, one byte per bool;
 *            - zero / zero_any builds: the variant's Array<bool>, i.e.
 *              array_bool's own type -- BitArray is zero_or_value's machinery;
 *            - the std::vector baseline: std::vector<short>, as array_bool
 *              (std::vector<bool> would race: its element writes are not
 *              atomic, and the phases split the loops anywhere).
 *          Holding what array_bool holds, it is checked against the same
 *          data_array_bool_*.bin references (bench_checks.cpp) and never writes
 *          one of its own. Reads stay on array_bool: the twin changes no value
 *          the workload computes. In a dyn build an BitArray is born
 *          with chunks packed_bit_birth_factor times array_bool's (bit.h); a
 *          static build gives both the same chunk size.
 */
using BenchBoolBitsArray =
    std::conditional_t<chunk_config::use_zero_or_value, shrink_array::BitArray<Int>, BenchBoolArray>;

/// @brief Resolution of array_quant's levels: up to 2 * bench_double_bands + 1 of
///        them (round(sin(.) * bands) / bands), hence of the distinct second
///        values it registers.
///
/// @details Exercises the registry at a scale the other arrays never reach:
///          they each declare one second value, while a quantised field gives
///          every level its own. 200 000 is past the 65 536 a dyn build capped
///          at while each value carried a filled array, and far under the 4 M
///          the value table allows now. A constant rather than a build option
///          on purpose -- the point is to exercise the capacity, not to make it
///          adjustable.
inline constexpr Int bench_double_bands = 200000;

/**
 * @brief array_temp ("temp" for temperature): a temperature field whose
 *        constants are known -- what zero_any::Array(n, CompressOnly{...}) is
 *        for.
 *
 * @details Mostly at the ambient temperature, a few bands at 0 (no material),
 *          a few bands at the preheat temperature, a melt zone at temp_melt.
 *          Each iteration a front sweeps the compute window at a uniform
 *          TRANSIENT value, a new one every iteration (temp_ambient +
 *          temp_front_step * (iter + 1)), behind it the melt zone and a
 *          preheated zone; one iteration in four brings the window back to the
 *          ambient. The same data in every build.
 *
 *          zero_any builds construct it with CompressOnly{temp_ambient,
 *          temp_preheat, temp_melt} (bench_temp_compress_only()): a chunk at
 *          0 or at one of the three is compressed; a chunk at a front value
 *          stays materialised and registers nothing. Without the list (plain
 *          zero_any, CHUNK_BENCH_COMPRESS_ONLY=0), each front value would be a
 *          new second value: one per iteration, held by the chunks it was left
 *          in, compressed then materialised again at the next sweep. The end of
 *          the run reports the distinct values array_temp's compressed chunks
 *          hold and the double second values registered during the compute
 *          loop -- by every Array<double>, the registry being per type
 *          (shrink_bench.cpp, print_temp_report()).
 */
inline constexpr double temp_ambient    = 293.15;  ///< listed: most of the field
inline constexpr double temp_preheat    = 773.15;  ///< listed: the preheated bands and zone
inline constexpr double temp_melt       = 1673.15; ///< listed: the melt zone
inline constexpr double temp_front_step = 0.001;   ///< the front's value moves by this each iteration
/// @brief Elements a sweep writes from its aligned start: the front (half),
///        the melt zone and the preheated zone (an eighth each), a non-uniform
///        patch. A multiple of 1024, its parts too: whole chunks in every geometry.
inline constexpr Int temp_sweep = 8192;

/**
 * @brief What array_mask is: a large bool array of random masks and scattered
 *        flags (bench_phase_mask.cpp), where bools are NOT mostly constant.
 *
 * @details The array a bit-packed container is for, and the one std::vector's
 *          own bit packing is the reference of:
 *            - zero_or_value builds: BitArray (bit.h), 8 bools per byte in a
 *              materialised chunk, and constant chunks at no data cost;
 *            - zero / zero_any builds: the variant's Array<bool>, one byte
 *              per bool -- BitArray is zero_or_value's machinery;
 *            - the std::vector baseline: std::vector<bool>, one bit per bool
 *              and nothing compressed. Its phases write whole 64-element
 *              blocks, one thread per block, so no word of it has two writers.
 */
using BenchMaskArray =
    std::conditional_t<chunk_config::use_zero_or_value,
                       shrink_array::BitArray<Int>,
                       std::conditional_t<chunk_config::is_shrink_enabled, Array<bool>, std::vector<bool>>>;

/**
 * @brief What array_conn is: the connectivity of a hexahedral mesh, the 8 node
 *        numbers of each cell, cell after cell (bench_phase_conn.cpp) -- never
 *        uniform, yet a chunk of whole cells is the chunk before it plus a constant.
 *
 * @details The array pattern::Array is for (docs/algo_pattern.md):
 *            - zero_or_value and zero_any builds: pattern::Array<int>, a member of the
 *              zero_any family that compresses a chunk to a shared motif plus an offset
 *              (it lives in either library: its machinery is zero_any's, header-only);
 *            - zero builds: zero::Array<int>, which compresses nothing of it;
 *            - the std::vector baseline: a vector of int.
 */
using BenchConnArray = std::conditional_t<
    chunk_config::use_zero_any || chunk_config::use_zero_or_value,
    shrink_array::pattern::Array<int, Int>,
    std::conditional_t<chunk_config::use_zero, shrink_array::zero::Array<int, Int>, shrink_array::BaselineVector<int>>>;

/// @brief Cells per row of array_conn's mesh: a multiple of 32, so a chunk of up to
///        2048 elements that divides a row never spans two of them.
inline constexpr Int bench_conn_nx = 256;

/// @brief Elements per row of array_conn: 8 nodes per cell.
inline constexpr Int bench_conn_row = 8 * bench_conn_nx;

/// @brief array_conn's rows are in bench_conn_bands interleaved bands (row % bands):
///        iteration k renumbers band k % bands.
inline constexpr Int bench_conn_bands = 16;

/// @brief Element @p index of array_conn: node (corner + @p rotation) % 8 of cell
///        index / 8, on a mesh of rows of bench_conn_nx cells and one layer;
///        @p layer = (nx + 1) * (rows + 1) is the node offset of the top face.
[[nodiscard]] constexpr int bench_conn_value(Int index, Int layer, Int rotation) noexcept
{
    const Int cell   = index / 8;
    const Int corner = (index % 8 + rotation) % 8;
    const Int i      = cell % bench_conn_nx;
    const Int j      = cell / bench_conn_nx;
    return static_cast<int>((i + (corner & 1)) + ((bench_conn_nx + 1) * (j + ((corner >> 1) & 1))) +
                            (layer * (corner >> 2)));
}

/// @brief The node rotation of row @p row of array_conn after iteration @p iter
///        (-1: the initial fill): 1 when its band has been renumbered an odd
///        number of times.
[[nodiscard]] constexpr Int bench_conn_rotation(Int row, Int iter) noexcept
{
    const Int band = row % bench_conn_bands;
    return iter < band ? 0 : ((iter - band) / bench_conn_bands + 1) % 2;
}

/// @brief Segment of array_mask with one kind of content: whole chunks at every
///        geometry up to 4096, so a constant segment is constant chunks.
inline constexpr Int bench_mask_segment = 4096;

/// @brief Elements per block of the array_mask phases: one 64-bit word of a
///        packed layout, written by one thread.
inline constexpr Int bench_mask_block = 64;

/// @brief A 64-bit mix (splitmix64's finaliser): the deterministic "random"
///        of array_mask -- integers only, so every build computes the same bits.
[[nodiscard]] constexpr std::uint64_t bench_mask_hash(std::uint64_t value) noexcept
{
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/// @brief What a segment of array_mask holds.
enum class BenchMaskKind
{
    all_false, ///< 30 %: a constant chunk -- compressible
    all_true,  ///< 30 %: the other constant -- compressible
    random,    ///< 25 %: a random mask, half the bits set
    scattered  ///< 15 %: scattered flags, ~3 % set
};

// Why 60 % constant. BitArray costs ~16 bytes of header per chunk plus
// S/8 bytes per chunk that is not constant; std::vector<bool> costs S/8 per
// chunk's worth of elements. With a fraction c of constant chunks the ratio is
// 16 / (S/8) + (1 - c): at S = 256, 0.5 + 0.4 = 0.9 of std::vector<bool>
// (break-even at c = 0.5), at S = 1024, 0.125 + 0.4 = 0.53. Past a slab
// allocator's floor (about 512 KiB per thread rank): below a few million
// elements that floor, not the layout, is what a measurement sees.

/// @brief The kind of segment @p seg (fixed for the run).
[[nodiscard]] constexpr BenchMaskKind bench_mask_kind(Int seg) noexcept
{
    const auto hash = bench_mask_hash(static_cast<std::uint64_t>(seg) * 0x51ED27ull) % 100;
    if (hash < 30)
    {
        return BenchMaskKind::all_false;
    }
    if (hash < 60)
    {
        return BenchMaskKind::all_true;
    }
    if (hash < 85)
    {
        return BenchMaskKind::random;
    }
    return BenchMaskKind::scattered;
}

/// @brief The starting value of array_mask[@p index].
[[nodiscard]] constexpr bool bench_mask_initial(Int index) noexcept
{
    const auto hash = bench_mask_hash(static_cast<std::uint64_t>(index));
    switch (bench_mask_kind(index / bench_mask_segment))
    {
        case BenchMaskKind::all_false:
            return false;
        case BenchMaskKind::all_true:
            return true;
        case BenchMaskKind::random:
            return (hash & 1u) != 0;
        case BenchMaskKind::scattered:
            return hash % 32 == 0;
    }
    return false;
}

/**
 * @brief The twenty arrays the workload drives, by reference, plus their
 *        geometry.
 *
 * @note References, not values: the arrays stay owned by main(), which builds
 *       and destroys them. This is a handle onto them, cheap to pass and
 *       impossible to copy by accident.
 * @warning array_bool's and array_bool_bits' types vary by build -- see
 *          BenchBoolArray and BenchBoolBitsArray above.
 */
struct BenchArrays
{
    Array<double>& arr1;
    Array<double>& arr2;
    Array<double>& arr3;
    Array<double>& arr4;
    Array<double>& arr5;

    Array<int>&           array_int;
    BenchBoolArray&       array_bool;
    BenchBoolBitsArray&   array_bool_bits; ///< array_bool's twin, bit-packed in a zero_or_value build
    Array<ComplexDouble>& array_complex;
    Array<float>&         array_float;
    Array<short>&         array_short;
    Array<unsigned char>& array_char;
    Array<long>&          array_long;
    Array<unsigned long>& array_ulong;
    Array<double>&        array_quant; ///< quantised: up to 2 * bench_double_bands + 1 distinct second values
    Array<double>&        array_temp;  ///< a temperature field with known constants (CompressOnly in zero_any)
    Array<Point3>&        array_point; ///< an aggregate element: three doubles (bench_struct.h)
    Array<Cell>&          array_cell;  ///< an aggregate element: a std::int32_t and a float
    BenchMaskArray&
        array_mask; ///< mask_scale * sz bools (--mask_scale, default 1/32): masks and flags (bench_phase_mask.cpp)
    BenchConnArray& array_conn; ///< a mesh connectivity (bench_phase_conn.cpp): about conn_scale * sz ints, whole rows

    Int sz       = 0; ///< element count of the double arrays (others are sz, 2*sz or sz/2)
    Int interval = 0; ///< the workload's stride, get_size_interval()
    /// false under --no_struct: array_point and array_cell are of size 1 and every
    /// phase, check, stat and checksum of theirs is skipped.
    bool with_struct = true;
    /// false under --no_mask: array_mask is of size 1 and its phases, check and
    /// compression are skipped.
    bool with_mask = true;
    /// false under --no_conn: array_conn is of size 1 and its phases, check and
    /// compression are skipped.
    bool with_conn = true;
};
