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

#pragma once

/**
 * @file churn_counters.h
 * @brief Measurement for the re-chunk model's "churn" term: how many chunks
 *        each phase materialises and releases again, per array.
 *
 * The advisor sees the data at rest, after the compression pass. A write into
 * a constant chunk materialises the whole chunk until the phase-end
 * compression, and its pages stay with the process: a transient proportional
 * to the chunk size. These counters give its per-phase rate
 * (the churn trace of the decider, CHUNK_LOG=rechunk=debug; no decision
 * reads them).
 *
 * phase_ends(): process-wide count of compression phases. Materialisations<T>:
 * per element type, allocation key and rank -- rank-local increments, summed
 * by the reader at a quiescent point. Key 0 (the shared pool) is not counted;
 * only dynamic builds give arrays their own key.
 */

#include <array>   // std::array
#include <atomic>  // std::atomic, std::memory_order
#include <cstdint> // std::int64_t
#include <mutex>   // std::once_flag, std::call_once
#include <vector>  // std::vector

#include "chunk/config.h"             // build_config::chunk_dynamic, needs_explicit_phases
#include "chunk/internal/pmp_chunk.h" // CHUNK_PMP_MAX_THREADS

namespace shrink_array::churn
{

inline std::atomic<std::int64_t> g_phase_ends{0}; ///< compression phases ended (phase_ends())

/// The library counted the end of the region that has just joined; the program's own phase
/// call after it, if any, is the same phase's.
inline std::atomic<bool> g_counted_at_region_end{false};

/// @brief One compression phase ended (called once per parallel phase).
inline void note_phase_end() noexcept
{
    g_phase_ends.fetch_add(1, std::memory_order_relaxed);
}

/// @brief The program ended a phase (finalize_parallel_phase(), or the after_flush of the
///        pair). Counted where the program makes the phase calls; elsewhere the end of the
///        region counts (region_events::region_ends()).
inline void note_program_phase_end() noexcept
{
    if constexpr (build_config::needs_explicit_phases)
    {
        if (!g_counted_at_region_end.exchange(false, std::memory_order_relaxed))
        {
            note_phase_end();
        }
    }
}

/// @brief Compression phases ended so far.
[[nodiscard]] inline std::int64_t phase_ends() noexcept
{
    return g_phase_ends.load(std::memory_order_relaxed);
}

/// @brief Materialisations per (array allocation key, rank), for element type T.
template <typename T>
class Materialisations
{
  private:
    static constexpr unsigned key_slots = 128; ///< key slots per rank (key % key_slots)

  public:
    /// @brief One rank's counters, one per key slot.
    struct alignas(128) RankSlot
    {
        std::array<std::int64_t, key_slots> n; ///< materialisations per key slot
    };

    /// @brief One materialisation of array @p key on rank @p thr (rank-local).
    static void note(int thr, unsigned key) noexcept;

    /// @brief All ranks' materialisations of array @p key (quiescent point).
    [[nodiscard]] static std::int64_t total(unsigned key) noexcept;

  private:
    /// @brief Size slots_ once to CHUNK_PMP_MAX_THREADS entries (at least 1), zero-initialised.
    static void ensure() noexcept;

    static inline std::vector<RankSlot> slots_; ///< one per rank, sized once (ensure)
    static inline std::once_flag        once_;  ///< guards the one sizing of slots_
};

/// @brief Count one materialisation of the array whose allocation key is
///        @p key (dynamic builds; key 0, the shared pool, is not counted).
template <typename T>
void note_materialisation([[maybe_unused]] int thr, [[maybe_unused]] unsigned key) noexcept
{
    if constexpr (build_config::chunk_dynamic)
    {
        if (key != 0)
        {
            Materialisations<T>::note(thr, key);
        }
    }
}

} // namespace shrink_array::churn

#include "chunk/internal/churn_counters_inline.h" // the template bodies
