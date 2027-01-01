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
 * @file type_state_inline.h
 * @brief Out-of-line bodies of TypeState, the per-(variant, element type)
 *        state behind every array: what crosses its bases -- the single
 *        compression sweep, the budgets computed from the chunk counters, the
 *        keyed allocator sets.
 *
 * @see reuse_pools_inline.h, compress_candidates_inline.h and
 *      type_state_policies_inline.h for the bodies of its bases.
 * @see type_state_registry.h for the registry that drives every manager at once.
 */

#include <algorithm>   // std::find, std::max
#include <cstdint>     // std::uint64_t
#include <tuple>       // std::tuple
#include <type_traits> // std::conditional_t
#include <atomic>      // std::memory_order_relaxed
#include <vector>      // std::erase, std::erase_if

#include "chunk/internal/type_state.h"              // the declarations these bodies belong to
#include "chunk/config.h"                           // build_config, chunk_config
#include "chunk/log.h"                              // CHUNK_LOG
#include "chunk/internal/cold_path_lock.h"          // ColdPathLock, cold_path_mutex
#include "chunk/internal/pmp_chunk.h"               // CHUNK_PMP_*
#include "chunk/internal/zero_chunk.h"              // Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_or_value_chunk.h"     // zero_or_value::Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_any_chunk.h"          // zero_any::Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_chunk_def.h"          // zero::ChunkDef
#include "chunk/internal/zero_or_value_chunk_def.h" // zero_or_value::ChunkDef
#include "chunk/internal/zero_any_chunk_def.h"      // zero_any::ChunkDef
#include "chunk/internal/concept_chunk.h"           // IsChunk, IsZeroOrValue, IsZeroAnyFamily
#include "chunk/internal/global_stats_chunk_list.h" // GlobalStatsChunkList
#include "chunk/internal/type_name.h"               // type_name<T>
#include "chunk/internal/singleton.h"               // Singleton

namespace shrink_array
{
/// @brief zero_or_value: snapshot the second-value lists the sweep drains.
template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::sweep_prepare()
{
    if constexpr (chunk_config::use_fast_block_compression && IsZeroOrValue<ChunkT, T> && is_not_bool)
    {
        const auto array_infos = zero_or_value::Proxy<T>::array_registry->all_array_infos();
        sweep_array_infos_.assign(array_infos.begin(), array_infos.end());
    }
}

/// @brief Rank @p thr's share of run_compress_pass().
template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::sweep_rank([[maybe_unused]] int thr, [[maybe_unused]] bool apply)
{
    if constexpr (chunk_config::use_fast_block_compression)
    {
        if constexpr (!chunk_config::write_marking)
        {
            Candidates::list_materialised(thr, CHUNK_PMP_NUM_THREADS);
        }
        if constexpr (IsZeroOrValue<ChunkT, T>)
        {
            if constexpr (is_not_bool)
            {
                for (const auto* array_info : sweep_array_infos_)
                {
                    ChunkT<T>::compress_sweep_rank(thr, *array_info, apply);
                }
            }
            else
            {
                ChunkT<T>::compress_sweep_rank_bool(thr, apply);
            }
        }
        else if constexpr (IsZeroAnyFamily<ChunkT, T>)
        {
            ChunkT<T>::compress_sweep_rank(thr, apply);
        }
        else
        {
            ChunkT<T>::compress_sweep_rank(thr); // Chunk: always compresses
        }
    }
}

/// @brief Every variant sweeps the ranks past the team: the pass's team can be smaller than
///        the writers' (omp_set_num_threads(), a num_threads() clause, TBB tasks started late),
///        and their candidates, flagged queued, are in no other list.
template <template <typename> typename ChunkT, typename T>
bool TypeState<ChunkT, T>::sweep_mops_up([[maybe_unused]] bool apply) const
{
    if constexpr (chunk_config::use_fast_block_compression)
    {
        if constexpr (IsZeroOrValue<ChunkT, T>)
        {
            return true;
        }
        else if constexpr (IsZeroAnyFamily<ChunkT, T>)
        {
            return ChunkT<T>::compress_sweep_mops_up(apply);
        }
        else
        {
            return true; // Chunk: as its compress_queued()
        }
    }
    return false;
}

/**
 * @brief Release this type's allocation blocks.
 * @note Serial builds only. In threaded builds the per-thread allocators own the
 *       blocks and are torn down through their own path, so the body is empty
 *       there.
 */
template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::destroy_block_chunk()
{
    // allocator_data is declared in every build (chunk_base.h) and is a dependent name, so the
    // discarded branch is never instantiated. std-alloc: destroy() is a no-op.
    if constexpr (build_config::not_threaded)
    {
        ChunkT<T>::allocator_data->destroy();
    }
}

template <template <typename> typename ChunkT, typename T>
bool TypeState<ChunkT, T>::register_alloc_key([[maybe_unused]] unsigned int key,
                                              [[maybe_unused]] unsigned int size,
                                              [[maybe_unused]] int          chunk_count)
{
    if constexpr (build_config::chunk_dynamic && build_config::use_fast_alloc && build_config::threaded)
    {
        // Without a slab budget there is nothing to build the keyed allocator
        // set from. Report the failure: the caller must NOT keep the key, or
        // every allocation of that array would route to a set that does not
        // exist and fall back to the legacy single allocator.
        if (key == 0 || registered_block_size_ == 0)
        {
            return false;
        }
        // The per-rank sets are sized for every rank that may ever run (the
        // capacity); the budget is shared by the team that runs now.
        const int capacity = CHUNK_PMP_THREAD_CAPACITY;
        const int max_thr  = CHUNK_PMP_MAX_THREADS;
        // In use again (clear(), then resize(): the array keeps its key).
        std::erase(*keys_to_retire_, Pools::keyed_index(key, size));
        ChunkT<T>::register_chunk_size(size, capacity, registered_block_size_, key);
        Pools::register_free_list_key(key, size, capacity);
        // The array's own share per rank; the global budget uses total_chunk_create.
        Pools::set_max_parked_buffers(key, static_cast<int>(chunk_count / (Pools::reuse_share_div() * max_thr)));
        CHUNK_LOG(debug, affinity, "key={} size={} chunk_count={} budget={} threads={}", key, size, chunk_count,
                  Pools::get_max_parked_buffers(key), max_thr);
        return true;
    }
    else
    {
        return false;
    }
}

template <template <typename> typename ChunkT, typename T>
bool TypeState<ChunkT, T>::try_retire_alloc_key([[maybe_unused]] unsigned int key, [[maybe_unused]] unsigned int size)
{
    if constexpr (build_config::chunk_dynamic && build_config::use_fast_alloc && build_config::threaded)
    {
        if (!Pools::keyed_lists_empty(key, size) || !ChunkT<T>::keyed_set_idle(key, size))
        {
            return false;
        }
        Pools::unregister_free_list_key(key, size);
        ChunkT<T>::unregister_keyed_set(key, size);
        CHUNK_LOG(debug, affinity, "key={} size={} retired, {} set(s) left", key, size, Pools::keyed_set_count());
    }
    return true;
}

template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::retire_alloc_key([[maybe_unused]] unsigned int key, [[maybe_unused]] unsigned int size)
{
    if constexpr (build_config::chunk_dynamic && build_config::use_fast_alloc && build_config::threaded)
    {
        if (key == 0)
        {
            return;
        }
        const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
        std::erase_if(*keys_to_retire_,
                      [](std::uint64_t kept)
                      {
                          return try_retire_alloc_key(static_cast<unsigned int>(kept >> 32U),
                                                      static_cast<unsigned int>(kept & 0xffffffffU));
                      });
        if (const auto index = Pools::keyed_index(key, size);
            !try_retire_alloc_key(key, size) &&
            std::find(keys_to_retire_->begin(), keys_to_retire_->end(), index) == keys_to_retire_->end())
        {
            keys_to_retire_->push_back(index);
        }
    }
}

template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::retire_alloc_key_later([[maybe_unused]] unsigned int key, [[maybe_unused]] unsigned int size)
{
    if constexpr (build_config::chunk_dynamic && build_config::use_fast_alloc && build_config::threaded)
    {
        if (key == 0)
        {
            return;
        }
        const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
        if (const auto index = Pools::keyed_index(key, size);
            std::find(keys_to_retire_->begin(), keys_to_retire_->end(), index) == keys_to_retire_->end())
        {
            keys_to_retire_->push_back(index);
        }
    }
}

// compute_max_parked_buffers (documented in type_state.h): derives ReusePools' reuse
// budget from the number of chunks alive, so a program with more of them keeps
// proportionally more buffers parked for reuse.
template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::compute_max_parked_buffers()
{
    // zero_any::ChunkDef's reuse constants serve every variant (zero_any_chunk_def.h).
    const auto budget = static_cast<int>(total_chunk_create / (Pools::reuse_share_div() * CHUNK_PMP_MAX_THREADS));
    Pools::max_parked_buffers.store(std::max(budget, zero_any::ChunkDef::min_parked_buffers),
                                    std::memory_order_relaxed);
}

// compute_size_max_number_of_chunk_to_check_compress (documented in
// type_state.h): sets the threshold past which a rank's candidate list is
// flagged dangerous -- the szm that ProxyBase::should_trigger_compression
// compares against.
template <template <typename> typename ChunkT, typename T>
void TypeState<ChunkT, T>::compute_size_max_number_of_chunk_to_check_compress()
{
    // Take the tuning constants from THIS manager's own variant: they differ a great deal
    // (see ChunkDef / zero_or_value::ChunkDef / zero_any::ChunkDef). The value is divided by the thread count, so at
    // high thread counts the floor IS the threshold. Another variant's higher floor means a
    // rank's list almost never reaches it: compression almost never runs during execution and
    // every materialisation allocates afresh.
    using VariantDef =
        std::conditional_t<IsZeroAnyFamily<ChunkT, T>, zero_any::ChunkDef,
                           std::conditional_t<IsZeroOrValue<ChunkT, T>, zero_or_value::ChunkDef, zero::ChunkDef>>;

    auto threshold = static_cast<int>(total_chunk_create /
                                      (VariantDef::factor_div_chunk_count_for_compress * CHUNK_PMP_MAX_THREADS));
    threshold      = std::max(threshold, VariantDef::size_min_list_chunk_to_check_compress);

    Candidates::set_size_max_number_of_chunk_to_check_compress(threshold);
    const size_t element_size = sizeof(std::tuple<ChunkT<T>*, int, int>);

    // A line of the memory report: given up without memory, resize() and the
    // destructors call this once the array has changed. get_ref() too: the first call allocates.
    try
    {
        Singleton<GlobalStatsChunkList>::get_ref().record(type_name<ChunkT<T>>(), total_chunk_create, threshold,
                                                          element_size);
    }
    catch (const std::bad_alloc&) // NOLINT(bugprone-empty-catch): see above
    {
        // a line of the memory report lost, the array unchanged
    }
}

} // namespace shrink_array
