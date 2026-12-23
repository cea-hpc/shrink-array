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

#pragma once

// Body of flush_pending_deferred_ops(). Split from
// array_chunk_parallel_common.h so the declaration stays light enough to be
// included next to the container declarations, while the compression manager
// only reaches the files that define the arrays' bodies.
#include "chunk/internal/array_chunk_parallel_common.h" // ParallelSupportCommon, the class these bodies belong to
#include "chunk/internal/compression_manager.h"         // CompressionManager<> in flush_pending_deferred_ops
#include "chunk/config.h"                   // build_config::any_check, chunk_config::use_fast_block_compression
#include "chunk/internal/pmp_chunk.h"       // CHUNK_PMP_RANK_BOUND, CHUNK_PMP_IN_PARALLEL_REGION
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED, CHUNK_CHECK_FAILED

namespace shrink_array
{

/**
 * @brief Refuse a public make_block_compression() inside a region.
 * @details Without a proxy the pass takes no writer handshake (steal_mark /
 *          start) and no reader grace period, so it would compress chunks other
 *          threads are writing or reading. The writers' own passes
 *          (perform_compression) compress in the region.
 * @return true if the caller is in a region: an invariant failure in check
 *         builds, an error in the log otherwise, and the caller runs no pass.
 */
[[nodiscard]] inline bool block_pass_refused_in_region()
{
    if (CHUNK_PMP_IN_PARALLEL_REGION)
    {
        CHUNK_CHECK_FAILED(compress,
                           "make_block_compression() called inside a parallel region: a sequential point, call it "
                           "after the region");
        return true;
    }
    return false;
}

template <typename Derived>
void ParallelSupportCommon<Derived>::flush_pending_deferred_ops(bool force, bool own_rank_only)
{
    if constexpr (chunk_config::use_fast_block_compression)
    {
        // Name CompressionManager<value_type, ChunkType> directly rather than via
        // ChunkType::CompressionManagerType: that alias is public on zero_or_value but
        // private on zero_any. Both name the same type; this form avoids the
        // access check on the alias.
        using CM = CompressionManager<value_type, ChunkType>;
        // force: drain every rank regardless of the pending counter. For what
        // frees or replaces the chunks (clear, resize, swap, rechunk_to()): an op left
        // on such a chunk would outlive it and be replayed against a recycled
        // address, of the wrong size after a re-chunk. Do not gate this path on the
        // counter: it can read 0 while ops are still queued.
        //
        // ONE drain per rank, not one per chunk: flush_chunk_all_ranks() pays
        // its fixed cost (announce_flush() counter + seq_cst fence, the
        // hard-compressor wait, every rank's shard lock and a find()) BEFORE
        // knowing whether the chunk holds anything -- per chunk, millions of
        // lock round trips for chunks almost all empty (dirty bits are sticky).
        // flush_deferred(r) announces once and walks rank r's chunk set, which
        // holds exactly the chunks with ops queued. It also drains the other
        // arrays of this (T, chunk type): their ops are applied earlier, still
        // in order.
        if (own_rank_only)
        {
            // An array of the calling thread's own, torn down in a region: its
            // deferred writes are all on this rank. The other ranks' queues are
            // theirs to drain.
            static_cast<void>(CM::flush_deferred(CHUNK_PMP_THREAD_RANK));
        }
        else if (force || CM::any_pending_ops())
        {
            const int max_thr = CHUNK_PMP_RANK_BOUND;
            for (int r = 0; r < max_thr; ++r)
            {
                static_cast<void>(CM::flush_deferred(r));
            }

            // Check builds: after a forced drain at a quiescent point (no
            // region, so no writer enqueues meanwhile), every rank's counter
            // must read 0 -- anything else is counter drift.
            if constexpr (build_config::any_check)
            {
                if (force && !CHUNK_PMP_IN_PARALLEL_REGION)
                {
                    for (int r = 0; r < max_thr; ++r)
                    {
                        if (const auto left = CM::pending_ops_rank(r); left != 0) [[unlikely]]
                        {
                            CHUNK_INVARIANT_FAILED("flush_pending_deferred_ops(force): rank {} still counts {} pending "
                                                   "op(s) after its drain, outside any region (counter drift)",
                                                   r, left);
                        }
                    }
                }
            }
        }
    }
}

} // namespace shrink_array
