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
 * @file block_pass_precheck.h
 * @brief make_block_compression's early-out BEFORE it claims its candidates.
 *
 * A block pass marks every candidate of the rank's list (ChunkBase::steal_mark),
 * then opens the window with compression_mgr.start(), whose first check is
 * "is any thread flushing its deferred writes?". When it is, start() declines
 * and the pass unmarks every candidate -- and the rank's next write, its list
 * still above the threshold, does it all again: two stores per candidate into
 * Chunk objects other threads read, millions of times per run: on a
 * two-socket machine, several times slower.
 *
 * block_pass_yields_to_flush() asks start()'s first question first: one seq_cst
 * load of the flush counter. start() still asks it too (and again after its
 * writer wait), so a flush beginning after this check is caught there.
 *
 * claim_candidates() is the whole claim the three block passes (zero, zero_any,
 * zero_or_value) make before their scan: this check, the marks, start(), and in
 * check builds the commit of the marks.
 */

#include "chunk/config.h"                              // build_config::threaded, build_config::any_check
#include "chunk/internal/chunk_stats.h"                // inc_chunk_gate_start*
#include "chunk/internal/invariant_check.h"            // CHUNK_INVARIANT_FAILED
#include "chunk/internal/write_compress_sync_policy.h" // any_thread_flushing

#include <tuple> // std::get

namespace shrink_array
{

/**
 * @brief Would compression_mgr.start() decline right now because a flush is in
 *        progress? If so, count it as start() would, and tell the caller to
 *        return before marking anything.
 * @tparam ProxyT the proxy whose WriteCompressSyncPolicy start() consults
 * @tparam ChunkT the chunk type the gate counters are kept for
 * @param max_thr rank bound passed on to any_thread_flushing()
 */
template <typename ProxyT, typename ChunkT>
[[nodiscard]] inline bool block_pass_yields_to_flush([[maybe_unused]] int max_thr) noexcept
{
    if constexpr (!build_config::threaded)
    {
        return false;
    }
    else
    {
        if (!WriteCompressSyncPolicy<ProxyT>::any_thread_flushing(max_thr))
        {
            return false;
        }
        // What a declined start() counts: an attempt, yielded to a flush.
        inc_chunk_gate_start<ChunkT>();
        inc_chunk_gate_start_flush_yield<ChunkT>();
        return true;
    }
}

/**
 * @brief Claim every candidate of a rank's list for a block pass: mark them,
 *        then open the window with compression_mgr.start().
 * @details In this order, which the pass/writer handshake rests on:
 *          1. block_pass_yields_to_flush(): a flush in progress, nothing marked;
 *          2. ChunkBase::steal_mark() on every candidate, BEFORE start(), whose
 *             heavy barrier publishes the marks to the writers;
 *          3. start(); if it declines, every mark goes down again;
 *          4. check builds: ChunkBase::steal_commit() on every candidate (the
 *             window is shut; store_value()'s guard tests the commit).
 *          The pass then releases each mark as it is done with the chunk, and
 *          all of them at the end. The caller keeps its own entry condition and
 *          its geometry (zero_or_value restores the ambient chunk size on false).
 * @tparam ProxyT the proxy whose compression_mgr.start<ProxyT>() opens the window
 * @tparam ChunkT the chunk type the gate counters are kept for
 * @param candidates the rank's list: entries whose std::get<0> is a chunk pointer, null skipped
 * @param sz how many entries of @p candidates the pass handles
 * @param trigger proxy of the write that triggered the pass, not null
 * @param max_thr rank bound passed on to block_pass_yields_to_flush()
 * @return true: every candidate is claimed and the window open; false: nothing
 *         is marked and the pass must return.
 */
template <typename ProxyT, typename ChunkT, typename Candidates, typename TriggerT>
[[nodiscard]] bool claim_candidates(Candidates& candidates, int sz, TriggerT* trigger, int max_thr) noexcept
{
    const auto each_chunk = [&candidates, sz](auto&& op)
    {
        for (int k = 0; k < sz; ++k)
        {
            if (auto* const chunk_t = std::get<0>(candidates[k]))
            {
                op(chunk_t);
            }
        }
    };

    if (block_pass_yields_to_flush<ProxyT, ChunkT>(max_thr))
    {
        return false;
    }
    each_chunk([](auto* chunk_t) { chunk_t->steal_mark(); });
    if (!trigger->compression_mgr.template start<ProxyT>())
    {
        each_chunk([](auto* chunk_t) { chunk_t->steal_unmark(); });
        return false;
    }
    if constexpr (build_config::any_check)
    {
        each_chunk([](auto* chunk_t) { chunk_t->steal_commit(); });
    }
    return true;
}

/**
 * @brief Check builds: trip if a flush is in progress while a compressor runs
 *        OUTSIDE CompressionManager::start().
 * @details The zero::Proxy replay bodies (zero_proxy_inline.h, `*_async`) rely on no
 *          compressor changing `values` during a flush drain; see "The zero::Proxy
 *          replay bodies" there. The compressors that bypass start() are safe
 *          only where no drain can run; this turns a violation into a
 *          CHUNK_INVARIANT_FAILED instead of a silently lost write. A
 *          tripwire, not a lock: a flush announced after the check is not seen.
 * @tparam ProxyT the proxy whose WriteCompressSyncPolicy the drains announce on
 * @param where caller, for the message
 */
template <typename ProxyT>
void check_no_flush_outside_start([[maybe_unused]] const char* where) noexcept
{
    if constexpr (build_config::threaded && build_config::any_check)
    {
        if (WriteCompressSyncPolicy<ProxyT>::any_thread_flushing(0)) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("{}: compresses outside CompressionManager::start() while a deferred-op flush is in "
                                   "progress; a zero::Proxy replay storing into this chunk would be lost "
                                   "(zero_proxy_inline.h)",
                                   where);
        }
    }
}

} // namespace shrink_array
