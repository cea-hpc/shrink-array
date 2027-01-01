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
 * @file rechunk_hysteresis.h
 * @brief What the host and the device re-chunk deciders share (chunk/rechunk_decider.h,
 *        chunk/device/rechunk_decider.h): the default thresholds, the per-array hysteresis
 *        state and its steps, the order of the verdicts and the cap on a coarsening.
 *
 * @details Each decider keeps its own gain gate: the host splits a coarsening's gain into its
 *          exact metadata term and its forecast data term and weighs the rebuild's cost (its
 *          threads), the device gates the sum. What both do the same way is here, once:
 *          - damping: the best size must hold stability_ticks reports in a row;
 *          - cooldown: cooldown_ticks between two moves of one array;
 *          - anti-reversal: no move back to one of the last sizes left within
 *            anti_reversal_ticks (a ring, so a cycle over three sizes is caught too);
 *          - back-off: a settled "no move" spaces the next analysis out, 2, 4, ... ticks;
 *          - the cap: a coarsening goes max_coarsen_factor times the current size at most.
 *          Host code, no allocation.
 */

#include <algorithm> // std::min
#include <array>     // std::array (the visited ring)
#include <cstddef>   // std::size_t

namespace shrink_array::internal
{

/// @brief The thresholds both RechunkPolicy structs start from (DynArray::adapt's deadbands too).
namespace rechunk_defaults
{
inline constexpr int         stability_ticks       = 3;                     ///< reports the best must hold
inline constexpr std::size_t min_gain_bytes        = std::size_t{8} << 20U; ///< absolute deadband, 8 MiB
inline constexpr double      min_gain_frac         = 0.15;                  ///< relative deadband
inline constexpr int         cooldown_ticks        = 5;                     ///< ticks between two moves
inline constexpr int         anti_reversal_ticks   = 30;                    ///< no move back within this
inline constexpr unsigned    max_coarsen_factor    = 4;                     ///< a coarsening step at most
inline constexpr unsigned    coarsen_gain_multiple = 3;                     ///< a coarsening's deadband factor
inline constexpr int         max_backoff_ticks     = 8;                     ///< the longest gap between analyses
} // namespace rechunk_defaults

/// @brief The hysteresis state of one array, as both deciders keep it (ticks: one per call of
///        the caller's advisor, not iterations).
struct RechunkHysteresis
{
    static constexpr int n_visited = 8;           ///< the visited ring: the 16..1024 ladder and headroom
    static constexpr int long_ago  = -1000000000; ///< a tick before any

    unsigned                        last_best = 0;        ///< the best size of the last report
    int                             stable    = 0;        ///< reports in a row with that best
    int                             last_move = long_ago; ///< tick of the last move
    std::array<unsigned, n_visited> visited_size{};       ///< sizes this array left ...
    std::array<int, n_visited>      visited_tick = []     ///< ... and when
    {
        std::array<int, n_visited> ticks{};
        ticks.fill(long_ago);
        return ticks;
    }();
    int visited_head = 0;        ///< next slot of the ring
    int backoff      = 1;        ///< the current gap between two analyses, in ticks
    int next_look    = long_ago; ///< the first tick the array is analysed again

    /// @brief Damping: a report whose best is @p best.
    void see_best(unsigned best) noexcept
    {
        stable    = best == last_best ? stable + 1 : 1;
        last_best = best;
    }

    /// @brief Whether a move at @p tick is within @p cooldown ticks of the last one (0: off).
    [[nodiscard]] bool cooling(int tick, int cooldown) const noexcept
    {
        return cooldown > 0 && tick - last_move < cooldown;
    }

    /// @brief Whether a move to @p size at @p tick returns to a size left within @p window
    ///        ticks (0: off).
    [[nodiscard]] bool returns_to(unsigned size, int tick, int window) const noexcept;

    /// @brief Back-off after a verdict: a @p settled "no move" (already optimal, or a gain under
    ///        the deadband) doubles the gap up to @p max_backoff (<= 1: off); anything else
    ///        looks again at the next tick.
    void space_out(bool settled, int max_backoff, int tick) noexcept
    {
        backoff   = settled && max_backoff > 1 ? std::min(backoff * 2, max_backoff) : 1;
        next_look = tick + backoff;
    }

    /// @brief A move at @p tick from @p from: stability starts again, @p from joins the ring.
    void moved(int tick, unsigned from) noexcept;
};

inline bool RechunkHysteresis::returns_to(unsigned size, int tick, int window) const noexcept
{
    if (window <= 0)
    {
        return false;
    }
    for (std::size_t i = 0; i < n_visited; ++i)
    {
        if (visited_size[i] == size && tick - visited_tick[i] < window)
        {
            return true;
        }
    }
    return false;
}

inline void RechunkHysteresis::moved(int tick, unsigned from) noexcept
{
    last_move                                            = tick;
    stable                                               = 0;
    visited_size[static_cast<std::size_t>(visited_head)] = from;
    visited_tick[static_cast<std::size_t>(visited_head)] = tick;
    visited_head                                         = (visited_head + 1) % n_visited;
}

/// @brief The verdict of one report, in the order both deciders apply: already optimal,
///        cooldown, anti-reversal, under the deadband, not yet stable. nullptr: the move goes
///        ahead.
[[nodiscard]] inline const char*
rechunk_wait_reason(bool optimal, bool cooling, bool reverting, bool below, bool unstable) noexcept
{
    return optimal     ? "already optimal"
           : cooling   ? "cooldown"
           : reverting ? "anti-reversal"
           : below     ? "gain below deadband"
           : unstable  ? "best not yet stable"
                       : nullptr;
}

/// @brief Whether a verdict is a settled "no move", which RechunkHysteresis::space_out backs
///        off from: already optimal, or under the deadband with no other hold.
[[nodiscard]] inline bool rechunk_settled(bool optimal, bool cooling, bool reverting, bool below) noexcept
{
    return optimal || (!cooling && !reverting && below);
}

/// @brief The row of @p table to move to, from row @p cur, the advisor's best being @p best:
///        @p best when fining or staying (the model is exact there); @p cur when @p banned (the
///        host bars coarsening an array after one under-delivered); @p best within
///        @p max_factor x the current size (<= 1: no cap); past it, the least @p mem in (cur,
///        cap], @p cur if none is below it. A large coarsening leans on the least reliable
///        part of the model; a capped step lets the next report measure it at unchanged data.
/// @param table the decider's rows, each with its chunk size (\c size)
/// @param cur the current row
/// @param best the advisor's best row
/// @param max_factor the largest coarsening in one step, as a factor of the current size
/// @param banned the array may not coarsen (the host's ban after an under-delivery)
/// @param mem a row's model memory (the host's mem_bytes, the device's bytes)
/// @return the row to move to
template <typename Table, typename Mem>
[[nodiscard]] int capped_coarsening(const Table& table, int cur, int best, unsigned max_factor, bool banned, Mem mem)
{
    const unsigned cur_size = table[static_cast<std::size_t>(cur)].size;
    const unsigned best_sz  = table[static_cast<std::size_t>(best)].size;
    if (best_sz <= cur_size)
    {
        return best;
    }
    // Before the "no cap" exit: max_coarsen_factor <= 1 switches the cap off, not the ban.
    if (banned)
    {
        return cur;
    }
    if (max_factor <= 1 || best_sz <= cur_size * max_factor)
    {
        return best;
    }
    const unsigned cap      = cur_size * max_factor;
    int            pick     = cur;
    double         best_mem = mem(table[static_cast<std::size_t>(cur)]);
    for (std::size_t i = 0; i < table.size(); ++i)
    {
        if (table[i].size > cur_size && table[i].size <= cap && mem(table[i]) < best_mem)
        {
            best_mem = mem(table[i]);
            pick     = static_cast<int>(i);
        }
    }
    return pick;
}

} // namespace shrink_array::internal
