/*
 * Copyright 2026 CEA (www.cea.fr)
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
 * @file rechunk_decider.h
 * @brief When a device array of dynamic chunk size re-chunks (docs/gpu_design.md 9.3): the
 *        host RechunkDecider's hysteresis for device::DynArray and the facades' DynArray,
 *        from the device ChunkSizeAdvisor's reports.
 * @details DynArray::adapt() re-chunks as soon as one report clears the two deadbands. Called
 *          every few iterations of a loop whose content moves, it follows each report: a size
 *          one tick, back the next. RechunkDecider::consider() keeps, per array (keyed by its
 *          address), what the host decider keeps (chunk/rechunk_decider.h), and moves only
 *          when:
 *          - the best size has held for stability_ticks reports in a row;
 *          - the gain clears the larger of min_gain_bytes and min_gain_frac of the current
 *            model memory, coarsen_gain_multiple times that for a coarsening (the model is
 *            exact when fining, optimistic when coarsening: one differing element keeps the
 *            larger window materialised);
 *          - cooldown_ticks have passed since its last move, and the target is none of the
 *            sizes it left within anti_reversal_ticks (a ring of the last ones: no
 *            oscillation between two sizes, nor over a cycle of three);
 *          - a coarsening goes max_coarsen_factor times the current size at most, the least
 *            memory up to there (the next report measures the step at unchanged data).
 *          A settled "no move" (already the best, or a gain under the deadband) spaces the
 *          array's next analysis out, 2, 4, ... ticks up to max_backoff_ticks: the analysis
 *          reads every materialised chunk, a cost for nothing once the geometry has settled.
 *
 *          Not taken from the host: the metadata/data split of a coarsening's gain and the
 *          rebuild-cost rate (the host's cost model counts CPU threads), the trust ratio that
 *          bars coarsening after one that under-delivered, forced re-chunks and the logging.
 *          Host code, between phases: consider() waits for the analysis and the re-chunk.
 */

#include <algorithm>     // std::min, std::max
#include <array>         // std::array (the visited ring)
#include <chrono>        // std::chrono::steady_clock (analysis and re-chunk times)
#include <cstddef>       // std::size_t
#include <cstdio>        // std::FILE, std::fprintf
#include <string>        // std::string
#include <unordered_map> // std::unordered_map
#include <vector>        // std::vector

#include "chunk/device/rechunk.h" // ChunkSizeReport

namespace shrink_array::device
{

/// @brief RechunkDecider's thresholds: the host RechunkPolicy's defaults.
struct RechunkPolicy
{
    int      stability_ticks       = 3;               ///< the best size holds this many reports
    double   min_gain_bytes        = 8.0 * (1 << 20); ///< absolute deadband (bytes)
    double   min_gain_frac         = 0.15;            ///< relative deadband: of the current model memory
    int      cooldown_ticks        = 5;               ///< ticks between two moves of one array (0: off)
    int      anti_reversal_ticks   = 30;              ///< no move back to a size left within this (0: off)
    unsigned max_coarsen_factor    = 4;               ///< a coarsening step at most (1: no cap)
    unsigned coarsen_gain_multiple = 3;               ///< a coarsening's deadband, this many times the gate
    int      max_backoff_ticks     = 8;               ///< a settled array looked at again after 2, 4, ... (<= 1: off)
    bool     dry_run               = false;           ///< decide and record, never re-chunk; later reports
                                                      ///< judged from the decided size, as if applied
};

/// @brief Per-array hysteresis over the device ChunkSizeAdvisor's reports (see the file).
class RechunkDecider
{
  public:
    /// @brief One decision to re-chunk (applied unless dry_run).
    struct Event
    {
        int         tick;          ///< the tick it was decided at
        std::string name;          ///< the array's name
        unsigned    old_size;      ///< chunk size before
        unsigned    new_size;      ///< chunk size after
        double      mem_before;    ///< model memory at old_size (bytes)
        double      mem_predicted; ///< model memory forecast at new_size (bytes)
        double      seconds;       ///< the re-chunk's wall time (0 under dry_run)
    };

    /// @brief One report's verdict.
    struct Verdict
    {
        bool        act    = false; ///< re-chunk now
        unsigned    from   = 0;     ///< the size judged from (under dry_run: the last one decided)
        unsigned    target = 0;     ///< to this size (the current one when not acting)
        const char* reason = "";    ///< "re-chunk", or why not
    };

    /// @brief With the thresholds @p pol.
    explicit RechunkDecider(const RechunkPolicy& pol = {}) : pol_(pol) {}

    /// @brief Whether array @p key is due for an analysis at @p tick (its back-off elapsed).
    [[nodiscard]] bool due(const void* key, int tick) const;

    /// @brief Feeds the report @p rep of array @p key at @p tick (ticks: one per call of the
    ///        caller's advisor, not iterations). Returns the verdict and updates the history.
    Verdict observe(const void* key, int tick, const ChunkSizeReport& rep);

    /// @brief If @p a is due: its analyze(), observe(), and its rechunk_to() when the verdict
    ///        says so (not under dry_run). @p a: a device::DynArray or a facade's DynArray.
    ///        Returns whether a re-chunk was decided.
    template <typename A>
    bool consider(A& a, int tick, const char* name);

    /// @brief The decisions so far, in order.
    [[nodiscard]] const std::vector<Event>& events() const noexcept
    {
        return events_;
    }

    /// @brief Wall seconds spent in the analyses and in the re-chunks.
    [[nodiscard]] double analysis_seconds() const noexcept
    {
        return analysis_s_;
    }
    [[nodiscard]] double rechunk_seconds() const noexcept
    {
        return rechunk_s_;
    }

    /// @brief Analyses run (an array per call of consider() past its back-off).
    [[nodiscard]] long analyses() const noexcept
    {
        return analyses_;
    }

    /// @brief One line per decision on @p out.
    void print_log(std::FILE* out) const;

  private:
    struct Hist
    {
        static constexpr int            n_visited = 8;
        unsigned                        last_best = 0;
        int                             stable    = 0;
        int                             last_move = -1000000000;
        std::array<unsigned, n_visited> visited_size{};
        std::array<int, n_visited>      visited_tick{-1000000000, -1000000000, -1000000000, -1000000000,
                                                     -1000000000, -1000000000, -1000000000, -1000000000};
        int                             visited_head = 0;
        int                             backoff      = 1;
        int                             next_look    = -1000000000;
        unsigned                        assumed      = 0; ///< under dry_run: the size last decided (0: none)
    };

    [[nodiscard]] int capped_best(const ChunkSizeReport& rep, int cur) const;

    RechunkPolicy                         pol_;
    std::unordered_map<const void*, Hist> hist_;
    std::vector<Event>                    events_;
    double                                analysis_s_ = 0;
    double                                rechunk_s_  = 0;
    long                                  analyses_   = 0;
};

inline bool RechunkDecider::due(const void* key, int tick) const
{
    const auto it = hist_.find(key);
    return it == hist_.end() || tick >= it->second.next_look;
}

/// @details The host decider's capped_best_index: fining is never capped; a coarsening past
///          max_coarsen_factor x the current size takes the least memory in (cur, cap].
inline int RechunkDecider::capped_best(const ChunkSizeReport& rep, int cur) const
{
    const unsigned cur_size = rep.table[static_cast<std::size_t>(cur)].size;
    const unsigned best_sz  = rep.table[static_cast<std::size_t>(rep.best)].size;
    if (best_sz <= cur_size || pol_.max_coarsen_factor <= 1 || best_sz <= cur_size * pol_.max_coarsen_factor)
    {
        return rep.best;
    }
    const unsigned cap  = cur_size * pol_.max_coarsen_factor;
    int            pick = cur;
    double         mem  = rep.table[static_cast<std::size_t>(cur)].bytes;
    for (std::size_t i = 0; i < rep.table.size(); ++i)
    {
        const ChunkSizeEstimate& e = rep.table[i];
        if (e.size > cur_size && e.size <= cap && e.bytes < mem)
        {
            mem  = e.bytes;
            pick = static_cast<int>(i);
        }
    }
    return pick;
}

/// @details The host decider's order of the reasons: already optimal, cooldown,
///          anti-reversal, under the deadband, not yet stable; then the move. Under dry_run, the
///          report is read from the size last decided (the array keeps its own): without it,
///          one decision would come back after every cooldown, the size never moving.
inline RechunkDecider::Verdict RechunkDecider::observe(const void* key, int tick, const ChunkSizeReport& rep)
{
    Verdict v;
    if (rep.best < 0 || rep.cur < 0)
    {
        v.from   = rep.current_size;
        v.target = rep.current_size;
        v.reason = "no report";
        return v;
    }
    Hist& h   = hist_[key];
    int   cur = rep.cur;
    for (std::size_t i = 0; i < rep.table.size() && pol_.dry_run && h.assumed != 0; ++i)
    {
        cur = rep.table[i].size == h.assumed ? static_cast<int>(i) : cur;
    }
    const int                best     = capped_best(rep, cur);
    const ChunkSizeEstimate& cur_e    = rep.table[static_cast<std::size_t>(cur)];
    const ChunkSizeEstimate& best_e   = rep.table[static_cast<std::size_t>(best)];
    const unsigned           cur_size = cur_e.size;
    const unsigned           best_sz  = best_e.size;
    h.stable                          = best_sz == h.last_best ? h.stable + 1 : 1;
    h.last_best                       = best_sz;
    const double gain                 = cur_e.bytes - best_e.bytes;
    double       gate                 = std::max(pol_.min_gain_bytes, pol_.min_gain_frac * cur_e.bytes);
    if (best_sz > cur_size && pol_.coarsen_gain_multiple > 1)
    {
        gate *= pol_.coarsen_gain_multiple;
    }
    bool reverting = false;
    for (int i = 0; i < Hist::n_visited && pol_.anti_reversal_ticks > 0; ++i)
    {
        reverting = reverting || (h.visited_size[static_cast<std::size_t>(i)] == best_sz &&
                                  tick - h.visited_tick[static_cast<std::size_t>(i)] < pol_.anti_reversal_ticks);
    }
    const bool optimal  = best_sz == cur_size;
    const bool cooling  = pol_.cooldown_ticks > 0 && tick - h.last_move < pol_.cooldown_ticks;
    const bool below    = gain < gate;
    const bool unstable = h.stable < pol_.stability_ticks;
    v.from              = cur_size;
    v.target            = cur_size;
    v.act               = !optimal && !cooling && !reverting && !below && !unstable;
    v.reason            = optimal     ? "already optimal"
                          : cooling   ? "cooldown"
                          : reverting ? "anti-reversal"
                          : below     ? "gain below deadband"
                          : unstable  ? "best not yet stable"
                                      : "re-chunk";
    // Back-off: a settled "no move" doubles the gap to the next analysis; anything else
    // (a move, a cooldown, a best still settling, an anti-reversal hold) looks next tick.
    const bool settled =
        optimal || (!cooling && !reverting && below); // the reasons "already optimal", "gain below deadband"
    h.backoff   = settled && pol_.max_backoff_ticks > 1 ? std::min(h.backoff * 2, pol_.max_backoff_ticks) : 1;
    h.next_look = tick + h.backoff;
    if (v.act)
    {
        v.target                                                 = best_sz;
        h.last_move                                              = tick;
        h.stable                                                 = 0;
        h.visited_size[static_cast<std::size_t>(h.visited_head)] = cur_size;
        h.visited_tick[static_cast<std::size_t>(h.visited_head)] = tick;
        h.visited_head                                           = (h.visited_head + 1) % Hist::n_visited;
        h.assumed                                                = pol_.dry_run ? best_sz : 0;
    }
    return v;
}

template <typename A>
bool RechunkDecider::consider(A& a, int tick, const char* name)
{
    const void* key = &a;
    if (!due(key, tick))
    {
        return false;
    }
    const auto            t0  = std::chrono::steady_clock::now();
    const ChunkSizeReport rep = a.analyze();
    const auto            t1  = std::chrono::steady_clock::now();
    analysis_s_ += std::chrono::duration<double>(t1 - t0).count();
    ++analyses_;
    const Verdict v = observe(key, tick, rep);
    if (!v.act)
    {
        return false;
    }
    Event e{tick, name, v.from, v.target, 0., 0., 0.};
    for (const ChunkSizeEstimate& r : rep.table)
    {
        e.mem_before    = r.size == e.old_size ? r.bytes : e.mem_before;
        e.mem_predicted = r.size == e.new_size ? r.bytes : e.mem_predicted;
    }
    if (!pol_.dry_run)
    {
        a.rechunk_to(v.target, rechunk_buffers(rep, v.target));
        e.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        rechunk_s_ += e.seconds;
    }
    events_.push_back(e);
    return true;
}

inline void RechunkDecider::print_log(std::FILE* out) const
{
    for (const Event& e : events_)
    {
        std::fprintf(out, "  tick %4d  %-14s S=%u -> %u  model %.2f -> %.2f MB  %.3f ms%s\n", e.tick, e.name.c_str(),
                     e.old_size, e.new_size, e.mem_before / 1048576.0, e.mem_predicted / 1048576.0, e.seconds * 1e3,
                     pol_.dry_run ? " (dry run)" : "");
    }
}

} // namespace shrink_array::device
