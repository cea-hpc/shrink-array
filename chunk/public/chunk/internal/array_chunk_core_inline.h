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
#include <atomic>  // std::memory_order_relaxed
#include <cstddef> // std::size_t

#include "chunk/internal/array_chunk_core.h" // the class these bodies belong to
#include "chunk/internal/pmp_chunk.h"        // CHUNK_PMP_IN_PARALLEL_REGION, CHUNK_PMP_LEVEL, CHUNK_PMP_THREAD_RANK
#include "chunk/internal/array_users.h"      // ArrayUsers (teardown_on_own_rank)
#include "chunk/config.h"                    // build_config::threaded
#include "chunk/internal/read_reclaim.h"     // wait_for_readers (await_chunk_readers)

namespace shrink_array
{

// ---------------------------------------------------------------------------
// shrink_array::ArrayChunkCore<ChunkT>
// ---------------------------------------------------------------------------

template <typename ChunkT>
[[nodiscard]] bool ArrayChunkCore<ChunkT>::teardown_on_own_rank([[maybe_unused]] int array_id) noexcept
{
    if constexpr (build_config::threaded)
    {
        // CHUNK_PMP_LEVEL as well: a region of one thread is inactive, and
        // omp_in_parallel() is false inside it. Taken for a sequential point, the
        // teardown of a work array there would run the pass over every type's
        // lists that clear() runs at one -- a walk that empties them without
        // compressing (apply = false), losing what every array had queued in
        // the region.
        const bool in_region = CHUNK_PMP_IN_PARALLEL_REGION || CHUNK_PMP_LEVEL > 0;
        return in_region && internal::ArrayUsers<ChunkT>::only(array_id, CHUNK_PMP_THREAD_RANK);
    }
    else
    {
        return false;
    }
}

template <typename ChunkT>
void ArrayChunkCore<ChunkT>::await_chunk_readers() const noexcept
{
    if constexpr (read_reclaim::enabled)
    {
        if (!chunk_list_.empty() && CHUNK_PMP_IN_PARALLEL_REGION)
        {
            read_reclaim::wait_for_readers();
        }
    }
}

template <typename ChunkT>
void ArrayChunkCore<ChunkT>::assign_alloc_key([[maybe_unused]] int chunk_count)
{
    if constexpr (build_config::alloc_affinity_min_bytes == 0 || !build_config::chunk_dynamic ||
                  !build_config::use_fast_alloc || !build_config::threaded)
    {
        return;
    }
    // An array built inside a region shares the pool: registering an allocator
    // set writes tables the other threads' allocations are reading.
    if (chunk_count <= 0 || CHUNK_PMP_IN_PARALLEL_REGION)
    {
        return;
    }
    // Lazy affinity: only the storage a re-chunk builds takes its own set (an array
    // already keyed keeps its key). A set costs one partly-filled slab per (rank, size),
    // for a benefit -- whole slabs emptied by the NEXT re-chunk -- that only a
    // re-chunked array collects.
    if (alloc_key_ == 0 && !internal::g_eager && !internal::g_building_rechunk_storage)
    {
        return;
    }
    if (const std::size_t meta_bytes = static_cast<std::size_t>(chunk_count) * sizeof(ChunkType);
        meta_bytes < build_config::alloc_affinity_min_bytes)
    {
        return;
    }
    const unsigned int key = (alloc_key_ != 0) ? alloc_key_ : next_alloc_key_.fetch_add(1, std::memory_order_relaxed);
    // Keep the key ONLY if the manager built its allocator set: a key with no registered
    // set makes route_omp_dynamic_alloc look it up in vain at every allocation, then
    // take the shared set (key 0) of that size.
    alloc_key_ = ManagerType::register_alloc_key(key, size_policy_.size(), chunk_count) ? key : 0u;
}

template <typename ChunkT>
void ArrayChunkCore<ChunkT>::release_chunk_list()
{
    await_chunk_readers();
    chunk_list_.clear();
}

template <typename ChunkT>
void ArrayChunkCore<ChunkT>::drain_own_reuse_list(bool retire) noexcept
{
    if (alloc_key_ == 0)
    {
        return;
    }
    if (CHUNK_PMP_IN_PARALLEL_REGION)
    {
        // Neither the drain (its own region) nor the retire here: the set is left for
        // the next retire at a sequential point.
        if (retire)
        {
            ManagerType::retire_alloc_key_later(alloc_key_, size_policy_.size());
        }
        return;
    }
    ManagerType::drain_reuse_list_for_size(size_policy_.size());
    if (retire)
    {
        ManagerType::retire_alloc_key(alloc_key_, size_policy_.size());
    }
}

} // namespace shrink_array
