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

// ============================================================================
// Re-chunk decider (adaptive chunk sizing)
// ============================================================================
//
// Consumes a ChunkSizeReport (advisor: predicted best size + memory gain) and a
// rechunk cost estimate, and decides whether a re-chunk is worthwhile;
// consider() then performs it (rechunk_to) unless RechunkPolicy::dry_run asks it only
// to log its verdict.
//
// State is per-array, persists across advisor ticks, and is keyed by a stable
// identifier from the caller (the array's address). Hysteresis, four layers:
//   * Damping (best stable for N ticks): a lone tick whose "best" jumps must not
//     trigger. Acting resets the stability counter.
//   * Deadband (min gain): no ping-pong between near-equivalent sizes.
//   * Anti-reversal: no return to a size left within anti_reversal_ticks.
//   * Cooldown (min ticks between actions): a cheap last-resort frequency floor;
//     0 disables.
//
// Thresholds are fields of RechunkPolicy, and only there: the decider reads no
// environment variable (a program exposes the fields it wants to tune, as
// shrink_bench does with its --rechunk_* options). The rebuild's cost is weighed
// in the gain gates (rechunk_cost_model.h); hysteresis here is about avoiding
// OSCILLATION.

#include <array>         // std::array (Hist's visited ring)
#include <cstddef>       // std::size_t
#include <cstdint>       // std::uint64_t
#include <cstdio>        // std::FILE, stdout
#include <string>        // std::string
#include <unordered_map> // std::unordered_map
#include <vector>        // std::vector

#include "chunk/chunk_size_advisor.h" // ChunkSizeReport

#include "chunk/internal/module_export.h" // SHRINK_ARRAY_EXPORT

namespace shrink_array
{

/// @brief Thresholds of RechunkDecider: stability ticks, gain deadbands, cooldown, caps and dry-run switch.
SHRINK_ARRAY_EXPORT struct RechunkPolicy
{
    int         stability_ticks             = 3;        ///< best must hold this many ticks
    std::size_t min_gain_bytes              = 8u << 20; ///< deadband: ignore gains below 8 MB
    double      min_gain_frac               = 0.15;     ///< also require gain >= this fraction of
                                                        ///< current memory (relative deadband):
                                                        ///< refuses marginal moves on a large
                                                        ///< array, the main thrashing driver.
                                                        ///< 0 disables (absolute deadband only).
    int         cooldown_ticks              = 5;        ///< min ticks between actions (0 = off)
    int         anti_reversal_ticks         = 30;       ///< do not re-chunk back to a size
                                                        ///< left within this many ticks
                                                        ///< (kills 512<->1024 oscillation). 0=off.
    unsigned    max_coarsen_factor          = 4;        ///< cap a coarsening step to this factor x
                                                        ///< cur_size per rechunk; 1 disables (fining
                                                        ///< is never capped). 4 gave the
                                                        ///< lowest end memory. Not higher: the old
                                                        ///< size must stay within the advisor's two
                                                        ///< finer levels, so the next tick measures
                                                        ///< the move at unchanged data and a bad step
                                                        ///< can be seen and reverted.
    std::size_t coarsen_min_meta_gain_bytes = 1u << 20;
    ///< A coarsening must gain at least this much METADATA to be counted at all
    ///< (below it the gain is not measurable); whether it is worth a rebuild is
    ///< coarsen_min_meta_rate's question. Small on purpose: a larger floor makes
    ///< the decision depend on the problem scale. 0 disables.
    double coarsen_min_meta_rate = 250.;
    ///< ... and at least this many MB of metadata per second of rebuild, as
    ///< rechunk_cost_ms() estimates it. Gain and rebuild time both grow with the
    ///< array, so the ratio does not depend on its size. The estimate counts the
    ///< rebuild's threads: fewer make it longer, and the last steps are refused.
    ///< The gains fall geometrically with each coarsening, and the step where they
    ///< stop being worth a rebuild (well below this rate) is also where the data
    ///< forecast stops being trustworthy. 0 disables.
    unsigned coarsen_gain_multiple = 3; ///< coarsening must clear this many times
                                        ///< the normal gain gate: the model is exact
                                        ///< when fining (constant chunks split into
                                        ///< constant children) and optimistic when
                                        ///< coarsening (one differing element keeps
                                        ///< the larger chunk materialised).
                                        ///< 1 = same bar as fining.
    double coarsen_trust_ratio = 0.5;   ///< after a coarsening lands, compare the
                                        ///< measured gain with the predicted one;
                                        ///< below this ratio coarsening is barred
                                        ///< for THIS array from then on (fining
                                        ///< stays). 0 disables the feedback.
    bool   dry_run             = true;  ///< never mutate, only log the verdict
    int    max_backoff_ticks   = 8;     ///< an array whose verdict is a settled "no move"
                                        ///< ("already optimal", "gain below deadband") is
                                        ///< looked at again after 2, 4, ... ticks, up to
                                        ///< this many; any other verdict, or a move, brings
                                        ///< it back to every tick. The analysis scans the
                                        ///< array's data, so once the geometry has settled
                                        ///< it is a fixed cost for nothing (shrink_bench
                                        ///< zero dyn, 64 threads: ~9% of an iteration).
                                        ///< 1 or 0 disables.
    int    advisor_grid_bits   = 2;     ///< the advisor's candidate sizes between the
                                        ///< powers of two (ChunkSizeAdvisor::Options::
                                        ///< grid_bits): the multiples of 64 whose C/64 has
                                        ///< at most this many significant bits; 0: none.
    /// The per-array traces of consider(): the churn line (CHUNK_LOG=rechunk=debug)
    /// and the advisor's full table (CHUNK_LOG=advisor=debug), written at each
    /// tick for every array analysed, or only for the array of this name when
    /// it is not empty (shrink_bench --rechunk_trace_array).
    std::string trace_array{};

    /// @name Forced re-chunks (tests)
    /// Exercise the re-chunk path whatever the advisor says: with force_size != 0,
    /// consider() re-chunks every array it is given to force_size once, from
    /// iteration force_at on, and analyses nothing. Ignored under dry_run.
    /// @{
    unsigned force_size   = 0;     ///< target chunk size; 0: no forced re-chunk
    int      force_at     = 0;     ///< first iteration that forces (a later one re-chunks
                                   ///< POPULATED arrays with pending deferred ops)
    bool     force_toggle = false; ///< re-chunk at EVERY tick, alternating force_size
                                   ///< and force_alt
    unsigned force_alt    = 64;    ///< force_toggle's other size
    /// @}
};

/// @brief Decides, per array, whether a re-chunk is worthwhile from ChunkSizeReport ticks and a RechunkPolicy.
SHRINK_ARRAY_EXPORT class RechunkDecider
{
  public:
    /// One committed re-chunk, for the end-of-run report.
    struct RechunkEvent
    {
        int         iter;          ///< iteration at which it happened
        std::string name;          ///< array name
        unsigned    old_size;      ///< chunk size before the re-chunk (elements)
        unsigned    new_size;      ///< chunk size after the re-chunk (elements)
        double      mem_before;    ///< bytes (model) before the re-chunk
        double      mem_predicted; ///< bytes (model) predicted at the new size
        double      mem_after;     ///< bytes (model) after the re-chunk
        /// Model memory at the OLD size, from the after-tick's analysis (the
        /// advisor evaluates the finer sizes too): mem_after_old - mem_after is
        /// what the move freed at unchanged data. -1 when not available.
        double mem_after_old = -1.;
        /// Wall time of the rechunk_to() call, seconds; -1 when not measured.
        double seconds = -1.;
    };

    /// @brief Store the policy.
    /// @param pol Decision thresholds (copied: constructed once per program,
    ///            and the policy holds a std::string, too big to pass by value).
    explicit RechunkDecider(const RechunkPolicy& pol = {}) : pol_(pol) {}

    /// @brief Table index to act on: rep.best, or a capped coarsening step
    ///        (at most pol_.max_coarsen_factor x cur_size; rep.cur when
    ///        @p banned). Fining is never capped.
    [[nodiscard]] int capped_best_index(const ChunkSizeReport& rep, bool banned = false) const;

    /// @brief Feed one advisor observation for array @p key at logical time
    ///        @p tick. Logs the verdict; true iff it WOULD re-chunk this tick.
    /// @note The state is kept per @p key. consider() knows when another array
    ///       took the address; a caller of observe() that reuses a key for
    ///       another array calls forget() in between.
    bool observe(const void* key, int tick, const ChunkSizeReport& rep, const char* name);

    /// @brief Drop what the decider remembers of the array at @p key (its
    ///        stability count, cooldown, anti-reversal sizes, coarsening ban,
    ///        back-off, and a re-chunk still awaiting its "after" figure):
    ///        the next observation starts afresh. The events already logged
    ///        stay. For an array about to be destroyed, in a program that
    ///        creates many, or one whose contents were replaced.
    void forget(const void* key);

    /// @brief Arrays the decider currently keeps a state for.
    [[nodiscard]] std::size_t tracked() const noexcept
    {
        return hist_.size();
    }

    /// @brief One-call convenience: analyse @p arr, apply the memory +
    ///        hysteresis policy, and re-chunk it when warranted (no-op in
    ///        static builds). True iff a re-chunk was decided this tick and
    ///        done (under dry_run: decided): one rechunk_to() refused is
    ///        neither logged nor measured.
    template <typename T, typename Arr>
    bool consider(Arr& arr, int tick, int iter, const char* name);

    /// @brief Print the per-event table: when, old->new, model memory
    ///        before -> after (measured) and the advisor's prediction.
    void print_rechunk_log(std::FILE* out = stdout) const;

  private:
    struct Hist
    {
        static constexpr int n_visited = 8;

        /// The array this state belongs to (ArrayChunkCore::instance_serial());
        /// 0: not known (state fed through observe() alone).
        std::uint64_t owner = 0;

        unsigned last_best_size   = 0;
        int      stable_count     = 0;
        int      last_action_tick = -1000000000;
        unsigned last_from_size   = 0; // size the last action re-chunked FROM
        // Set once a coarsening on this array under-delivered against its forecast
        // (see coarsen_trust_ratio): further coarsening is refused, fining stays.
        bool coarsen_banned = false;

        // Multi-step anti-reversal: ring of the last sizes this array OCCUPIED, with
        // the tick it left them. Blocks re-chunking back to any of them within
        // anti_reversal_ticks: the last size alone would miss multi-step oscillations.
        std::array<unsigned, n_visited> visited_size{};
        std::array<int, n_visited>      visited_tick = []
        {
            std::array<int, n_visited> ticks{};
            ticks.fill(-1000000000);
            return ticks;
        }();
        int visited_head = 0; // next write slot (ring)
        // The churn trace (rechunk=debug): the previous tick's counters (the baseline
        // is reset when the key changes, i.e. after a re-chunk of this array).
        unsigned     churn_key     = 0;
        std::int64_t churn_creates = -1;
        std::int64_t churn_phases  = 0;
        std::int64_t churn_mat     = 0;
        // Back-off (max_backoff_ticks): the current gap, in ticks, between two
        // analyses of this array, and the first tick it is analysed again.
        int backoff        = 1;
        int next_look_tick = -1000000000;
    };

    /// @brief consider()'s entry: the state under @p key belongs to array
    ///        @p serial. A state left by another array that lived at this
    ///        address (destroyed since) is dropped first, with its pending
    ///        "after" measurement: nothing of it applies to the new array.
    void claim(const void* key, std::uint64_t serial);

    /// @brief memory=info: once per tick, the process's RSS split into the values arena and the rest.
    static void trace_memory(int tick, int iter);

    /// @brief rechunk=debug: the churn line of @p arr, and the baseline for the next tick.
    /// @param traced Whether RechunkPolicy::trace_array selects this array.
    template <typename T, typename Arr>
    void trace_churn(Arr& arr, const ChunkSizeReport& rep, const char* name, bool traced);

    /// @brief Fill the "after" figure of the re-chunk event @p event_idx of the array under @p key from
    ///        this tick's @p rep, and ban coarsening for the array if it freed too little of its forecast.
    void settle_pending_after(const void* key, const ChunkSizeReport& rep, std::size_t event_idx);

    /// What deadband_gate() decided: the gate on the data term, and whether the move clears it.
    struct Gate
    {
        std::size_t data_gate; ///< bytes the total gain has to reach (the absolute or relative gate)
        bool        clears;    ///< the total gain clears it, or a coarsening's exact metadata gain does
    };

    [[nodiscard]] Gate deadband_gate(const ChunkSizeEstimate& cur_e,
                                     bool                     coarsening,
                                     std::size_t              gain_bytes,
                                     double                   gain_meta,
                                     double                   est_cost_ms,
                                     double                   meta_rate) const;
    /// @brief Would a move to @p best_sz return to a size this array occupied within anti_reversal_ticks?
    [[nodiscard]] bool would_revert(const Hist& hist, unsigned best_sz, int tick) const;
    /// @brief Set the gap to this array's next analysis from the verdict of this tick.
    void update_backoff(Hist& hist, bool act, const char* reason, int tick) const;
    /// @brief Start the cooldown and record the size just left, after a decided move.
    void record_move(Hist& hist, int tick, unsigned cur_size, unsigned best_sz) const;

    // `tick` increments once per advisor call (NOT the raw iteration index), so
    // cooldown_ticks compares directly against tick deltas.
    RechunkPolicy                                pol_;
    std::unordered_map<const void*, Hist>        hist_;
    std::vector<RechunkEvent>                    log_;
    std::unordered_map<const void*, std::size_t> pending_after_; // array -> log_ idx awaiting "after"
};

} // namespace shrink_array


#include "chunk/internal/rechunk_decider_inline.h" // the method bodies
