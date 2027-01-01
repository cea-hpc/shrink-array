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
// The variant a validation harness is built for, and the helpers that depend
// on it: the array type, its name, the phase brackets, the second value.
// ============================================================================
//
// One executable per variant (validation_<variant>_<geometry>): the variant is
// chunk_config::use_zero_any / use_zero_or_value (zero otherwise). A harness
// that needs a different version of one of these -- pattern's variant name, an
// end_phase() that also runs the serial pass -- defines its own in its
// namespace, which hides this one.
// ============================================================================

#pragma once

#include <atomic>      // std::atomic (run_empty_phase)
#include <type_traits> // std::conditional_t, std::is_same_v
#include <utility>     // std::as_const (kept_materialised)

#include "chunk/internal/chunk_traits.h" // forward decls + default IntType = int
#include "chunk/config.h"                // chunk_config::use_zero*, build_config::needs_explicit_phases
#include "chunk/phases.h"                // begin_parallel_phase / finalize_parallel_phase
#include "chunk/internal/same_value.h"   // same_value (kept_materialised)
#include "chunk/zero_any_array.h"        // zero_any::Array
#include "chunk/zero_array.h"            // zero::Array
#include "chunk/zero_or_value_array.h"   // zero_or_value::Array

namespace validation
{

/// @brief The array of the variant this executable is built for.
/// @tparam T the element type.
/// @tparam IntType the index type, if not the library's default (int).
template <typename T, typename... IntType>
using Array = std::conditional_t<shrink_array::chunk_config::use_zero_any,
                                 shrink_array::zero_any::Array<T, IntType...>,
                                 std::conditional_t<shrink_array::chunk_config::use_zero_or_value,
                                                    shrink_array::zero_or_value::Array<T, IntType...>,
                                                    shrink_array::zero::Array<T, IntType...>>>;

/// @brief The name of the variant this executable is built for, for the
///        harnesses' report lines.
constexpr const char* variant_name()
{
    if constexpr (shrink_array::chunk_config::use_zero_any)
    {
        return "zero_any";
    }
    else if constexpr (shrink_array::chunk_config::use_zero_or_value)
    {
        return "zero_or_value";
    }
    else
    {
        return "zero";
    }
}

/// @brief Opens a parallel phase where the program makes the phase calls
///        (build_config::needs_explicit_phases); nothing under OMPT or
///        CHUNK_PHASES=auto, where the library makes them.
inline void begin_phase()
{
    if constexpr (shrink_array::build_config::needs_explicit_phases)
    {
        shrink_array::begin_parallel_phase();
    }
}

/// @brief The pass that CHUNK_AGGRESSIVE_COMPRESSION=1 leaves out between two phases, for a
///        harness about to count the chunks still materialised; nothing in the other mode.
/// @details From outside any region. The writes and the passes inside the regions are the
///          mode's own.
inline void pass_of_aggressive_mode()
{
    if (shrink_array::chunk_config::aggressive_compression())
    {
        shrink_array::compress_all();
    }
}

/// @brief Closes the phase begin_phase() opened (the between-region pass; in a
///        serial build, the drain of zero_any's candidates); nothing under OMPT
///        or CHUNK_PHASES=auto.
inline void end_phase()
{
    if constexpr (shrink_array::build_config::needs_explicit_phases)
    {
        shrink_array::finalize_parallel_phase();
    }
    pass_of_aggressive_mode();
}

/// @brief A phase in which no thread writes the arrays: the pass at its end folds what the
///        caller's serial code queued.
/// @details begin_phase() may be a no-op (under OMPT), and clang removes a parallel
///          region whose body does nothing (-O2): no region, no parallel_end, no pass.
///          The count keeps the region.
inline void run_empty_phase()
{
    static std::atomic<unsigned int> ranks{0};
#pragma omp parallel
    {
        begin_phase();
        ranks.fetch_add(1U, std::memory_order_relaxed);
    }
    end_phase();
}

/// @brief arr.set_second_value(value) where the variant has one
///        (zero_or_value, zero_any); a no-op on zero.
/// @details zero_or_value compresses to the second value only once the array
///          declared one; zero_any needs none.
template <typename Arr, typename Val>
void maybe_set_second_value(Arr& arr, const Val& value)
{
    if constexpr (requires(Arr probe) { probe.set_second_value(value); })
    {
        arr.set_second_value(value);
    }
}

/// @brief The check that a pass did compress: of the whole chunks of @p arr that are
///        uniform at a value the variant folds (zero: T{}; zero_or_value: T{}, the
///        declared second value, either bool; zero_any: any), how many still hold a
///        buffer.
/// @param eligible incremented by the number of such chunks: a caller that compared
///        none has checked nothing.
/// @param second zero_or_value's declared second value, if any.
template <typename A>
long kept_materialised(const A& arr, long& eligible, const typename A::value_type* second = nullptr)
{
    using T     = typename A::value_type;
    using Index = decltype(arr.size());
    using shrink_array::same_value;
    const auto csz  = static_cast<long>(arr.chunk_size());
    const auto n    = static_cast<long>(arr.size());
    long       kept = 0;
    for (long begin = 0; begin + csz <= n; begin += csz)
    {
        const auto at = [&](long i) { return static_cast<T>(std::as_const(arr)[static_cast<Index>(i)]); };
        const T    v  = at(begin);
        long       i  = begin + 1;
        while (i < begin + csz && same_value(at(i), v))
        {
            ++i;
        }
        const bool folds = shrink_array::chunk_config::use_zero_any || same_value(v, T{}) ||
                           (shrink_array::chunk_config::use_zero_or_value &&
                            (std::is_same_v<T, bool> || (second != nullptr && same_value(v, *second))));
        if (i == begin + csz && folds)
        {
            ++eligible;
            kept += arr.written(static_cast<Index>(begin)) ? 1 : 0;
        }
    }
    return kept;
}

} // namespace validation
