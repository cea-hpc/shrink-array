/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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

// Out-of-line bodies of RechunkDecider (declared in rechunk_decider.h, which
// includes this file after the class). Only the one-liners stay in the class.

#include <algorithm> // std::max
#include <array>     // std::array (the advisor table's title)
#include <chrono>    // std::chrono::steady_clock (each re-chunk's wall time)
#include <cstddef>   // std::size_t
#include <cstdint>   // std::int64_t, std::uint64_t
#include <cstdio>    // std::FILE (print_rechunk_log)
#include <cstring>   // std::strcmp (the settled verdicts)
#include <new>       // std::bad_alloc (a re-chunk given up)
#include <optional>  // std::optional (timed_rechunk)
#include <print>     // std::println (print_rechunk_log)
#include <string>    // std::string

#include "fast_allocators/internal/format_lib.h"      // fmtlib::format_to_n (the advisor table's title)
#include "chunk/rechunk_decider.h"                    // the declarations these bodies belong to
#include "chunk/chunk_size_advisor.h"                 // ChunkSizeAdvisor, ChunkSizeReport
#include "chunk/config.h"                             // build_config::chunk_dynamic, alloc_affinity_min_bytes
#include "chunk/log.h"                                // CHUNK_LOG, logging::enabled
#include "chunk/internal/pmp_chunk.h"                 // CHUNK_PMP_MAX_THREADS (the rebuild's team, for its cost)
#include "chunk/internal/churn_counters.h"            // the churn trace (rechunk=debug)
#include "chunk/internal/array_chunk_rechunk_trace.h" // rss_mib_now (memory=info, per tick)
#include "chunk/internal/values_arena_bytes.h"        // the values arena, if the build has one (memory=info)

namespace shrink_array
{

// Cap a coarsening move to at most pol_.max_coarsen_factor x cur_size per
// rechunk. A large coarsening leans on the least reliable part of the model
// (mat_at extrapolated over many merge levels), so one wrong jump can cost
// memory. A capped step lets the advisor re-evaluate at the intermediate size
// on real chunks and step further only if the gain is real. Fining is
// reliable and never capped. Returns the table index to act on (rep.best when
// no cap applies).
inline int RechunkDecider::capped_best_index(const ChunkSizeReport& rep, bool banned) const
{
    const unsigned max_factor = pol_.max_coarsen_factor;

    if (rep.best < 0 || rep.cur < 0)
    {
        return rep.best;
    }
    const unsigned cur_size = rep.table[static_cast<std::size_t>(rep.cur)].size;
    const unsigned best_sz  = rep.table[static_cast<std::size_t>(rep.best)].size;
    if (best_sz <= cur_size) // fining or same size: reliable, no cap
    {
        return rep.best;
    }
    // Before the "no cap" exit below: max_coarsen_factor <= 1 switches the
    // cap off, not the ban.
    if (banned) // this array already paid for one bad coarsening
    {
        return rep.cur;
    }
    if (max_factor <= 1) // no cap
    {
        return rep.best;
    }
    const unsigned cap_sz = cur_size * max_factor;
    if (best_sz <= cap_sz)
    {
        return rep.best; // within the cap
    }
    // Jump exceeds the cap: pick the min-model-memory size in (cur_size,
    // cap_sz]; if none beats cur, fall back to cur (no move this tick).
    int    pick     = rep.cur;
    double best_mem = rep.table[static_cast<std::size_t>(rep.cur)].mem_bytes;
    for (std::size_t i = 0; i < rep.table.size(); ++i)
    {
        const auto& entry = rep.table[i];
        if (entry.size > cur_size && entry.size <= cap_sz && entry.mem_bytes < best_mem)
        {
            best_mem = entry.mem_bytes;
            pick     = static_cast<int>(i);
        }
    }
    return pick;
}

inline void RechunkDecider::forget(const void* key)
{
    hist_.erase(key);
    pending_after_.erase(key);
}

inline void RechunkDecider::claim(const void* key, std::uint64_t serial)
{
    Hist& hist = hist_[key];
    if (hist.owner != serial)
    {
        if (hist.owner != 0)
        {
            // Another array lived here: its ban, its visited sizes, its
            // back-off and its pending measurement say nothing of this one.
            hist = Hist{};
            pending_after_.erase(key);
        }
        hist.owner = serial;
    }
}

// The deadband a move has to clear: the absolute and relative gates on the total gain, and for a
// coarsening the exact metadata gain's own floor and rate.
inline RechunkDecider::Gate RechunkDecider::deadband_gate(const ChunkSizeEstimate& cur_e,
                                                          bool                     coarsening,
                                                          std::size_t              gain_bytes,
                                                          double                   gain_meta,
                                                          double                   est_cost_ms,
                                                          double                   meta_rate) const
{
    // Gate for the total gain: the larger of the absolute deadband
    // and a fraction of the current memory. On a large array a fixed deadband
    // is cleared by noise; the relative gate stops chasing sub-percent "gains"
    // (thrashing). Coarsening faces a higher bar (model optimism, above).
    // min_gain_bytes = 0 disables the absolute deadband (the feature test of
    // python/bench_runner/phases/rechunk.py does: its shrunk arrays fall under the default).
    const std::size_t min_gain = pol_.min_gain_bytes;

    const auto  rel_gate  = static_cast<std::size_t>(pol_.min_gain_frac * cur_e.mem_bytes);
    std::size_t data_gate = std::max(min_gain, rel_gate);
    if (coarsening && pol_.coarsen_gain_multiple > 1)
    {
        data_gate *= pol_.coarsen_gain_multiple;
    }

    // A coarsening clears the deadband when either holds:
    //   - the total gain clears data_gate;
    //   - the exact metadata term clears its own floor and rate, with the
    //     forecast data term not eating it back (total gain >= the floor).
    // Fining has the first rule only: there gain_meta <= 0 and the data
    // forecast is exact, so the sum is the right thing to gate.
    bool clears = gain_bytes >= data_gate;
    if (coarsening)
    {
        // The metadata branch has its own gates, both required: a floor (is the
        // gain measurable?) and a rate (is it worth a rebuild?). An exact gain
        // too small to pay for its rebuild is still a bad move, and refusing it
        // keeps the decision where the data forecast is sound. 0 disables
        // either (the feature test does: it shrinks its arrays on purpose and
        // still wants the move to fire).
        const std::size_t meta_floor = pol_.coarsen_min_meta_gain_bytes;
        const double      min_rate   = pol_.coarsen_min_meta_rate;
        // A zero-cost estimate (empty array) passes.
        const bool rate_ok = min_rate <= 0. || est_cost_ms <= 0. || meta_rate >= min_rate;
        clears = clears || (gain_meta >= static_cast<double>(meta_floor) && rate_ok && gain_bytes >= meta_floor);
    }
    return Gate{.data_gate = data_gate, .clears = clears};
}

// Multi-step anti-reversal: would this move return to a size occupied within the anti_reversal
// window? Scans the visited ring (the last size alone would miss multi-step cycles).
inline bool RechunkDecider::would_revert(const Hist& hist, unsigned best_sz, int tick) const
{
    if (pol_.anti_reversal_ticks <= 0)
    {
        return false;
    }
    for (int i = 0; i < Hist::n_visited; ++i)
    {
        if (hist.visited_size[i] == best_sz && tick - hist.visited_tick[i] < pol_.anti_reversal_ticks)
        {
            return true;
        }
    }
    return false;
}

// Back-off: a settled "no move" doubles the gap to this array's next analysis (capped); anything
// else -- a move, a cooldown, a best still stabilising, an anti-reversal hold -- looks again at the
// next tick. consider() skips the analysis until next_look_tick.
inline void RechunkDecider::update_backoff(Hist& hist, bool act, const char* reason, int tick) const
{
    const int  backoff_max = pol_.max_backoff_ticks;
    const bool settled =
        !act && (std::strcmp(reason, "already optimal") == 0 || std::strcmp(reason, "gain below deadband") == 0);
    if (settled && backoff_max > 1)
    {
        hist.backoff        = std::min(hist.backoff * 2, backoff_max);
        hist.next_look_tick = tick + hist.backoff;
    }
    else
    {
        hist.backoff        = 1;
        hist.next_look_tick = tick + 1;
    }
}

// A move was decided: the cooldown starts, the best has to re-stabilise, and the size just left
// goes into the visited ring (multi-step anti-reversal).
inline void RechunkDecider::record_move(Hist& hist, int tick, unsigned cur_size, unsigned best_sz) const
{
    hist.last_action_tick                = tick;
    hist.stable_count                    = 0;        // must re-stabilise before next move
    hist.last_from_size                  = cur_size; // remember what we left (single-step)
    hist.visited_size[hist.visited_head] = cur_size;
    hist.visited_tick[hist.visited_head] = tick;
    hist.visited_head                    = (hist.visited_head + 1) % Hist::n_visited;
    hist.last_best_size                  = best_sz;
}

// Feed one advisor observation for array `key` at logical time `tick`.
// Logs the verdict; returns true iff the policy decides to re-chunk this tick
// (consider() then applies it, unless dry-run).
inline bool RechunkDecider::observe(const void* key, int tick, const ChunkSizeReport& rep, const char* name)
{
    if (rep.best < 0 || rep.cur < 0)
    {
        return false;
    }

    const int      eff_best   = capped_best_index(rep, hist_[key].coarsen_banned);
    const auto&    cur_e      = rep.table[static_cast<std::size_t>(rep.cur)];
    const auto&    best_e     = rep.table[static_cast<std::size_t>(eff_best)];
    const unsigned cur_size   = cur_e.size;
    const unsigned best_sz    = best_e.size;
    const double   gain_b     = cur_e.mem_bytes - best_e.mem_bytes;
    const auto     gain_bytes = static_cast<std::size_t>(gain_b > 0. ? gain_b : 0.);
    Hist&          hist       = hist_[key];

    // Damping bookkeeping: is `best` the same as last tick?
    if (best_sz == hist.last_best_size)
    {
        ++hist.stable_count;
    }
    else
    {
        hist.last_best_size = best_sz;
        hist.stable_count   = 1;
    }

    const char* reason = nullptr;
    bool        act    = false;

    // The model has two terms (chunk_size_advisor.h):
    //   mem(S) = n_chunks(S) * meta_bytes  +  U_mat(S) * S * sizeof(T)
    // and they do not deserve the same gate. The metadata term is EXACT and on
    // a coarsening always a gain. The data term is the forecast, and on a
    // coarsening the optimistic one (one differing element keeps a chunk now
    // several times larger materialised).
    //
    // Do not gate a coarsening on the sum with its margin and relative deadband
    // alone: a large exact metadata gain can be refused forever on a big array.
    const bool coarsening = best_sz > cur_size;
    // Expected rebuild cost: gates a coarsening (coarsen_min_meta_rate), and
    // is logged to compare with the rechunk=debug phase times when refitting constants.
    const double est_cost_ms =
        rechunk_cost_ms(cur_e.n_chunks, cur_size, cur_e.mat, rep.elem_bytes, CHUNK_PMP_MAX_THREADS);
    const double gain_meta = static_cast<double>(cur_e.n_chunks - best_e.n_chunks) * rep.meta_bytes;
    const double gain_data = gain_b - gain_meta;
    // MB of metadata per second of estimated rebuild (0 when the estimate is).
    const double meta_rate = est_cost_ms > 0. ? (gain_meta / (1024. * 1024.)) / (est_cost_ms / 1000.) : 0.;

    const Gate gate = deadband_gate(cur_e, coarsening, gain_bytes, gain_meta, est_cost_ms, meta_rate);

    const bool reverting = would_revert(hist, best_sz, tick);

    if (best_sz == cur_size)
    {
        reason = "already optimal";
    }
    else if (pol_.cooldown_ticks > 0 && tick - hist.last_action_tick < pol_.cooldown_ticks)
    {
        reason = "cooldown";
    }
    else if (reverting)
    {
        reason = "anti-reversal"; // would return to a recently-occupied size -> oscillation
    }
    else if (!gate.clears)
    {
        reason = "gain below deadband";
    }
    else if (hist.stable_count < pol_.stability_ticks)
    {
        reason = "best not yet stable";
    }
    else
    {
        act    = true;
        reason = "RE-CHUNK";
    }

    update_backoff(hist, act, reason, tick);

    // rechunk=info: the moves (python/bench_runner reads the [APPLIED] ones);
    // rechunk=debug: the verdicts that wait as well.
    if (act)
    {
        const bool dry = pol_.dry_run;
        CHUNK_LOG(info, rechunk,
                  "decide {}: {} S={} -> S'={} (gain {:.1f} MB = meta {:.1f} + data {:.1f}, stable {} ticks, est. cost "
                  "{:.0f} ms, {:.0f} MB/s, chunks {} mat {}){}",
                  name, dry ? "[dry-run] would re-chunk" : "re-chunk", cur_size, best_sz, gain_b / (1024. * 1024.),
                  gain_meta / (1024. * 1024.), gain_data / (1024. * 1024.), hist.stable_count, est_cost_ms, meta_rate,
                  static_cast<long long>(cur_e.n_chunks), static_cast<long long>(cur_e.mat), dry ? "" : " [APPLIED]");

        record_move(hist, tick, cur_size, best_sz);
        // consider() re-chunks the array, unless dry-run.
    }
    else
    {
        if (logging::enabled(logging::Channel::rechunk, logging::Level::debug))
        {
            char       next[48] = "";
            const auto res =
                fast_alloc::fmtlib::format_to_n(next, sizeof(next) - 1, ", next look in {} ticks", hist.backoff);
            *res.out = '\0';
            CHUNK_LOG(
                debug, rechunk,
                "decide {}: wait ({}) S={} best={} gain {:.1f} MB (meta {:.1f} + data {:.1f}; cur {:.1f} MB, data "
                "gate {:.1f} MB, est. cost {:.0f} ms, {:.0f} MB/s){}",
                name, reason, cur_size, best_sz, gain_b / (1024. * 1024.), gain_meta / (1024. * 1024.),
                gain_data / (1024. * 1024.), cur_e.mem_bytes / (1024. * 1024.),
                static_cast<double>(gate.data_gate) / (1024. * 1024.), est_cost_ms, meta_rate,
                std::string_view{hist.backoff > 1 ? next : ""});
        }
    }
    return act;
}

/// @brief memory=info: the last tick printed -- one variable for
///        every consider<T, Arr> instantiation (a function-local static in the
///        template would print once per element type).
inline int& rechunk_memtrace_last_tick() noexcept
{
    static int last_tick = -1000000000;
    return last_tick;
}

/// @brief try_rechunk_to() for the decider: a refused size is said; nobody asked for this
///        re-chunk, so one that lacks memory is given up with a warning, the array as it was
///        (its chunk_size() tells).
/// @return false when the array refused @p new_size.
template <typename Arr>
bool rechunk_or_give_up(Arr& arr, unsigned new_size, const char* name)
{
    try
    {
        if (const auto done = arr.try_rechunk_to(new_size); !done)
        {
            CHUNK_LOG(warn, rechunk, "{}: re-chunk {} -> {} refused: {}", name, arr.chunk_size(), new_size,
                      to_string(done.error()));
            return false;
        }
    }
    catch (const std::bad_alloc&)
    {
        CHUNK_LOG(warn, rechunk, "{}: re-chunk {} -> {} given up, out of memory", name, arr.chunk_size(), new_size);
    }
    return true;
}

/// @brief rechunk_or_give_up(), timed.
/// @return The wall time in seconds, or nullopt if the array is not at @p new_size afterwards
///         (rechunk_to() refused and said why, or the memory ran out): no event to record.
template <typename Arr>
std::optional<double> timed_rechunk(Arr& arr, unsigned new_size, const char* name)
{
    const auto t0 = std::chrono::steady_clock::now();
    if (!rechunk_or_give_up(arr, new_size, name))
    {
        return std::nullopt;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (arr.chunk_size() != new_size) [[unlikely]]
    {
        return std::nullopt;
    }
    return secs;
}

inline void RechunkDecider::trace_memory(int tick, int iter)
{
    // memory=info: once per tick, the process
    // memory split into the chunk value arena (resident pages, mincore)
    // and the rest. MiB, like the re-chunk's "rss" line (rss_mib_now), so
    // the two traces add up.
    int& last_mem_tick = rechunk_memtrace_last_tick();
    if (tick == last_mem_tick || !logging::enabled(logging::Channel::memory, logging::Level::info))
    {
        return;
    }
    last_mem_tick = tick;
    // Exact (smaps_rollup): statm can lag by gigabytes.
    const std::int64_t rss_mb = internal::rss_mib_now();
    if constexpr (build_config::use_std_alloc)
    {
        CHUNK_LOG(info, memory, "tick {} iter {}: rss {} MB (std-alloc: no values arena)", tick, iter, rss_mb);
    }
    else
    {
        // values_arena_bytes.h: no fast_alloc name here, so this
        // branch compiles in a std-alloc build too.
        const internal::ArenaBytes va     = internal::values_arena_bytes().value_or(internal::ArenaBytes{});
        const auto                 res_mb = static_cast<std::int64_t>(static_cast<double>(va.resident) / 1048576.);
        CHUNK_LOG(info, memory,
                  "tick {} iter {}: rss {} MB = values arena {} MB + other {} MB   (arena mapped {} MB, "
                  "slabs handed out {} MB)",
                  tick, iter, rss_mb, res_mb, rss_mb - res_mb,
                  static_cast<std::int64_t>(static_cast<double>(va.mapped) / 1048576.),
                  static_cast<std::int64_t>(static_cast<double>(va.live) / 1048576.));
    }
}

template <typename T, typename Arr>
void RechunkDecider::trace_churn(Arr& arr, const ChunkSizeReport& rep, const char* name, bool traced)
{
    // CHUNK_LOG=rechunk=debug: the per-phase transient the snapshot above
    // cannot see (churn_counters.h).
    if (!traced || rep.cur < 0 || !logging::enabled(logging::Channel::rechunk, logging::Level::debug))
    {
        return;
    }
    Hist&              hist     = hist_[&arr];
    const unsigned     key      = arr.alloc_key();
    const std::int64_t creates  = churn::Materialisations<T>::total(key);
    const std::int64_t phases   = churn::phase_ends();
    const auto         mat_now  = static_cast<std::int64_t>(rep.table[static_cast<std::size_t>(rep.cur)].mat);
    const unsigned     cur_size = rep.current_size;
    if (key != 0 && hist.churn_creates >= 0 && key == hist.churn_key)
    {
        const std::int64_t d_creates = creates - hist.churn_creates;
        const std::int64_t d_phases  = (phases - hist.churn_phases) > 0 ? (phases - hist.churn_phases) : 1;
        const std::int64_t growth    = mat_now - hist.churn_mat;
        const double       transient =
            static_cast<double>(d_creates - (growth > 0 ? growth : 0)) / static_cast<double>(d_phases);
        const double mb_s   = transient * cur_size * sizeof(T) / 1e6;
        const double mb_64s = transient * 64. * sizeof(T) / 1e6; // same chunk count at 64
        CHUNK_LOG(debug, rechunk,
                  "churn {} S={}: {} materialisations over {} phases since the last tick ({:.0f}/phase), "
                  "resident materialised {} -> {}: transient ~{:.0f} chunks/phase = {:.1f} MB at S={}; at "
                  "S=64: {:.1f} MB if scattered, {:.1f} MB if grouped",
                  name, cur_size, d_creates, d_phases, static_cast<double>(d_creates) / d_phases, hist.churn_mat,
                  mat_now, transient, mb_s, cur_size, mb_64s, mb_s);
    }
    else if (key == 0)
    {
        // churn_counters.h counts per allocation key and leaves the
        // shared pool out: there it would print "baseline" at every
        // tick and measure nothing.
        CHUNK_LOG(debug, rechunk,
                  "churn {} S={}: not counted -- the array allocates from the shared pool (key 0: its "
                  "metadata is under CHUNK_ALLOC_AFFINITY_MIN_BYTES = {} MiB, or it has not been "
                  "re-chunked yet), whose materialisations are not told apart per array",
                  name, cur_size, build_config::alloc_affinity_min_bytes >> 20U);
    }
    else
    {
        CHUNK_LOG(debug, rechunk, "churn {} S={}: baseline (key {})", name, cur_size, key);
    }
    hist.churn_key     = key;
    hist.churn_creates = creates;
    hist.churn_phases  = phases;
    hist.churn_mat     = mat_now;
}

inline void RechunkDecider::settle_pending_after(const void* key, const ChunkSizeReport& rep, std::size_t event_idx)
{
    if (rep.cur < 0)
    {
        return;
    }
    RechunkEvent& ev = log_[event_idx];
    ev.mem_after     = rep.table[static_cast<std::size_t>(rep.cur)].mem_bytes;
    // The OLD size evaluated on the SAME data: the drift-free
    // reference. mem_before is one advisor period older and the data
    // may have moved since, which alone can make a correct forecast
    // look wrong and ban coarsening.
    for (const auto& row : rep.table)
    {
        if (row.size == ev.old_size)
        {
            ev.mem_after_old = row.mem_bytes;
        }
    }

    // Outcome feedback: compare what the move freed with what it
    // promised. A coarsening delivering materially less means the
    // model is wrong about THIS array's data: stop coarsening it.
    // Fining is untouched: its model is exact.
    if (pol_.coarsen_trust_ratio > 0. && ev.new_size > ev.old_size)
    {
        const double predicted = ev.mem_before - ev.mem_predicted;
        // Drift-free when the table had the old size, else the
        // before/after difference.
        const double measured = ev.mem_after_old >= 0. ? ev.mem_after_old - ev.mem_after : ev.mem_before - ev.mem_after;
        if (predicted > 0. && measured < pol_.coarsen_trust_ratio * predicted)
        {
            hist_[key].coarsen_banned = true;
            CHUNK_LOG(info, rechunk,
                      "learn {}: coarsening {} -> {} freed {:.1f} MB of the {:.1f} MB predicted -- "
                      "coarsening disabled for this array",
                      ev.name, ev.old_size, ev.new_size, measured / 1e6, predicted / 1e6);
        }
    }
}

template <typename T, typename Arr>
bool RechunkDecider::consider(Arr& arr, int tick, int iter, const char* name)
{
    if constexpr (!build_config::chunk_dynamic)
    {
        (void)arr;
        (void)tick;
        (void)iter;
        (void)name;
        return false;
    }
    else
    {
        // Forced re-chunk (RechunkPolicy::force_size, tests): every array to
        // force_size once, bypassing the advisor and the policy, to exercise
        // the rechunk path; force_toggle alternates with force_alt at every tick.
        if (pol_.force_size != 0u && !pol_.dry_run && iter >= pol_.force_at)
        {
            const unsigned cur_sz = arr.chunk_size();
            if (const unsigned tgt = pol_.force_toggle && cur_sz == pol_.force_size ? pol_.force_alt : pol_.force_size;
                cur_sz != tgt)
            {
                CHUNK_LOG(info, rechunk, "force {}: {} -> {}", name, cur_sz, tgt);
                const std::optional<double> done = timed_rechunk(arr, tgt, name);
                if (!done.has_value()) [[unlikely]]
                {
                    // rechunk_to() refused (it said why): no event to log.
                    CHUNK_LOG(info, rechunk, "force {}: {} -> {} not done, geometry kept", name, cur_sz, tgt);
                    return false;
                }
                const double secs = *done;
                CHUNK_LOG(info, rechunk, "done {}: {} -> {} in {:.0f} ms", name, cur_sz, tgt, 1e3 * secs);
                // Logged for print_rechunk_log(); mem figures 0 (not measured).
                log_.emplace_back(RechunkEvent{iter, std::string(name), cur_sz, tgt, 0.0, 0.0, 0.0});
                log_.back().seconds = secs;
                return true;
            }
            return false;
        }

        trace_memory(tick, iter);

        claim(&arr, arr.instance_serial());

        // Back-off (RechunkPolicy::max_backoff_ticks): an array whose last
        // verdict was a settled "no move" is not analysed again before its
        // next_look_tick -- the analysis scans the array. Never while a
        // re-chunk of it still awaits its "after" measurement.
        if (const auto hist = hist_.find(&arr);
            hist != hist_.end() && tick < hist->second.next_look_tick && !pending_after_.contains(&arr))
        {
            return false;
        }

        typename ChunkSizeAdvisor<T>::Options opt;
        opt.grid_bits              = pol_.advisor_grid_bits;
        const ChunkSizeReport& rep = ChunkSizeAdvisor<T>::analyze(arr, opt);

        // The per-array traces: every array, or only RechunkPolicy::trace_array.
        const bool traced = pol_.trace_array.empty() || pol_.trace_array == name;

        trace_churn<T>(arr, rep, name, traced);

        // CHUNK_LOG=advisor=debug: the whole table this tick's decision is
        // taken from -- the finer rows too.
        {
            if (traced && logging::enabled(logging::Channel::advisor, logging::Level::debug))
            {
                std::array<char, 96> title{};
                const auto           written = fast_alloc::fmtlib::format_to_n(title.data(), title.size() - 1,
                                                                               "{} tick {} iter {}", name, tick, iter);
                *written.out                 = '\0';
                ChunkSizeAdvisor<T>::log(rep, title.data());
            }
        }

        // Fill a PRIOR re-chunk's "after" figure now, once the geometry has
        // settled. Measuring right after rechunk_to would see the not-yet-
        // compressed chunks and report a memory INCREASE.
        if (const auto it = pending_after_.find(&arr); it != pending_after_.end())
        {
            settle_pending_after(&arr, rep, it->second);
            pending_after_.erase(it);
        }

        const bool act = observe(&arr, tick, rep, name);
        if (act && !pol_.dry_run && rep.best >= 0)
        {
            const int      eff_best      = capped_best_index(rep, hist_[&arr].coarsen_banned);
            const auto&    cur_e         = rep.table[static_cast<std::size_t>(rep.cur)];
            const auto&    best_e        = rep.table[static_cast<std::size_t>(eff_best)];
            const double   mem_before    = cur_e.mem_bytes;  // model mem at OLD geometry
            const double   mem_predicted = best_e.mem_bytes; // advisor's PREDICTION
            const unsigned old_sz        = cur_e.size;
            const unsigned new_sz        = best_e.size;

            const std::optional<double> done = timed_rechunk(arr, new_sz, name);
            if (!done.has_value()) [[unlikely]]
            {
                // rechunk_to() refused (it said why): no event, no "after"
                // measurement -- one would read no gain and ban coarsening.
                CHUNK_LOG(info, rechunk, "not done {}: S={} -> S'={}, geometry kept", name, old_sz, new_sz);
                return false;
            }
            const double secs = *done;
            // rechunk=info: the measured time, next to decide()'s estimate.
            CHUNK_LOG(info, rechunk, "done {}: S={} -> S'={} in {:.0f} ms", name, old_sz, new_sz, 1e3 * secs);

            // "after" is measured at the NEXT tick; seed it with the prediction
            // for a run that ends before then.
            log_.emplace_back(
                RechunkEvent{iter, std::string(name), old_sz, new_sz, mem_before, mem_predicted, mem_predicted});
            log_.back().seconds  = secs;
            pending_after_[&arr] = log_.size() - 1;
        }
        return act;
    }
}

// Print the per-event table: when, old->new, and the model memory
// before -> after (measured), with the advisor's prediction for comparison.
inline void RechunkDecider::print_rechunk_log(std::FILE* out) const
{
    double total_s = 0.;
    for (const RechunkEvent& event : log_)
    {
        total_s += event.seconds > 0. ? event.seconds : 0.;
    }
    std::println(out, "Re-chunks performed: {} ({:.2f} s)", log_.size(), total_s);
    for (const RechunkEvent& event : log_)
    {
        const double d_meas = event.mem_before - event.mem_after;
        const double ms     = event.seconds >= 0. ? event.seconds * 1e3 : -1.;
        if (event.mem_after_old >= 0.)
        {
            std::println(out,
                         "  iter {:<6} {:<12} S {:5} -> {:<5}   mem {:7.1f} -> {:7.1f} MB "
                         "(freed {:6.1f} MB, {:6.1f} at unchanged data; advisor predicted {:6.1f}) in {:5.0f} ms",
                         event.iter, event.name, event.old_size, event.new_size, event.mem_before / 1e6,
                         event.mem_after / 1e6, d_meas / 1e6, (event.mem_after_old - event.mem_after) / 1e6,
                         (event.mem_before - event.mem_predicted) / 1e6, ms);
        }
        else
        {
            std::println(out,
                         "  iter {:<6} {:<12} S {:5} -> {:<5}   mem {:7.1f} -> {:7.1f} MB "
                         "(freed {:6.1f} MB; advisor predicted {:6.1f}) in {:5.0f} ms",
                         event.iter, event.name, event.old_size, event.new_size, event.mem_before / 1e6,
                         event.mem_after / 1e6, d_meas / 1e6, (event.mem_before - event.mem_predicted) / 1e6, ms);
        }
    }
}

} // namespace shrink_array
