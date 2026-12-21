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
 * @file compress_candidates_inline.h
 * @brief Out-of-line bodies of CompressCandidates, the compression-candidate
 *        lists of one (variant, element type). Included by type_state.h
 *        once TypeState is complete.
 *
 * Almost every body here has the same shape: an `if constexpr` ladder on which
 * chunk variant ChunkT is. That is not incidental — the three variants keep
 * their candidates in genuinely different containers:
 *  - **Chunk** : one list per rank;
 *  - **zero_or_value**: a map per rank, KEYED BY SECOND VALUE, so anything that walks
 *    the candidates has to iterate the array's registered second values first
 *    (and `bool`, whose second value is always `true`, takes a separate branch);
 *  - **zero_any**: one list per rank again, since its second value is per chunk.
 *
 * @warning have_candidates() must mirror compress_pass()'s dispatch EXACTLY.
 *          They are the predicate and the action of the same decision: if the
 *          predicate reports "nothing to compress" for a variant the action
 *          would have handled, the between-phase pass never runs for it and all
 *          of its compression falls on the opportunistic in-loop path.
 */

#include <algorithm> // std::ranges
#include <tuple>     // std::get
#include <utility>   // std::pair, std::cmp_less

#include "chunk/internal/compress_candidates.h" // the declarations these bodies belong to
#include "chunk/config.h"                       // build_config, chunk_config
#include "chunk/internal/pmp_chunk.h"           // CHUNK_PMP_*
#include "chunk/internal/zero_chunk.h"          // Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_or_value_chunk.h" // zero_or_value::Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/zero_any_chunk.h"      // zero_any::Chunk<T>: the ChunkT<T>:: calls
#include "chunk/internal/concept_chunk.h"       // IsChunk, IsZeroOrValue, IsZeroAnyFamily

namespace shrink_array
{
/**
 * @brief Compress every compressible chunk of this type, ignoring the candidate lists.
 *
 * The unconditional sweep: it does not ask whether anything was queued, it runs
 * the variant's block compression directly. Used where the caller wants the
 * memory back now rather than at the next phase boundary.
 *
 * @note zero and zero_any take a proxy argument (null here: no write triggered
 *       this), zero_or_value does not — hence the three-way `if constexpr`.
 */
template <template <typename> typename ChunkT, typename T>
void CompressCandidates<ChunkT, T>::force_compress()
{
    // The calling thread's rank, in or out of a region: no region is opened.
    const int thr = CHUNK_PMP_THREAD_RANK;

    if constexpr (chunk_config::use_fast_block_compression && IsChunk<ChunkT, T>)
    {
        ChunkT<T>::make_block_compression(thr, nullptr);
    }

    if constexpr (IsZeroAnyFamily<ChunkT, T>)
    {
        ChunkT<T>::make_block_compression(thr, nullptr);
    }
    else if constexpr (chunk_config::use_fast_block_compression && IsZeroOrValue<ChunkT, T>)
    {
        ChunkT<T>::make_block_compression(thr);
    }
}

/**
 * @brief Sizes this type's compression-candidate containers to the current team.
 *
 * Which containers exist depends on the variant (see the file header): a plain
 * per-rank list for zero and zero_any, plus the per-second-value map for
 * zero_or_value. A list keeps its capacity across the passes' clear(), so nothing
 * pre-reserves it.
 */
template <template <typename> typename ChunkT, typename T>
void CompressCandidates<ChunkT, T>::resize_lists()
{
    const int nthr = CHUNK_PMP_THREAD_CAPACITY; // every rank that may run, as the manager's max_thr

    // --- Standard Chunk case ---
    if constexpr (chunk_config::use_fast_block_compression && IsChunk<ChunkT, T>)
    {
        // Resize the list of chunks potentially needing compression
        zero_candidates_thr.resize(nthr);
    }

    // --- Complex types (zero_or_value/zero_any) multi-threading logic ---
    if constexpr (build_config::threaded)
    {
        // Specific to zero_or_value: Dual-value compression with static maps
        if constexpr (IsZeroOrValue<ChunkT, T>)
        {
            zero_or_value_candidates_map_thr.resize(nthr);
            zero_or_value_candidates_thr.resize(nthr);
        }

        // Specific to zero_any: Per-chunk secondary value compression
        if constexpr (IsZeroAnyFamily<ChunkT, T>)
        {
            zero_any_candidates_thr.resize(nthr);
        }
    }
}

/**
 * @brief Is there anything queued for compression for this type?
 *
 * Cheap gate for the callers that would otherwise open a parallel region for
 * nothing. For zero_or_value it has to ask once per registered second value, since
 * that is what keys the candidate map.
 *
 * @param n_thr   Number of per-rank lists to examine.
 * @return True as soon as one list holds a candidate.
 *
 * @warning This predicate and run_compress_pass() must agree
 *          branch for branch — see the @warning in the file header.
 */
template <template <typename> typename ChunkT, typename T>
bool CompressCandidates<ChunkT, T>::have_candidates(int n_thr)
{
    // The lists are empty between the passes: a pass fills its own (list_materialised()).
    if constexpr (!chunk_config::write_marking)
    {
        bool has_array = false;
        ChunkTraits<ChunkT<T>>::ProxyType::array_registry->for_each_key([&has_array](ArrayKey<ChunkT<T>> arr)
                                                                        { has_array = has_array || arr != nullptr; });
        return has_array;
    }
    // Mirror run_compress_pass's dispatch exactly (zero_or_value is handled
    // whenever use_fast_block_compression is on, GNU included, not only under OMPT): see the
    // file header's @warning.
    if constexpr (chunk_config::use_fast_block_compression)
    {
        if constexpr (IsZeroOrValue<ChunkT, T>)
        {
            if constexpr (is_not_bool)
            {
                const auto& registry         = *zero_or_value::Proxy<T>::array_registry;
                const auto& v_all_second_val = registry.get_all_second_value();
                return std::ranges::any_of(v_all_second_val, [n_thr](const auto& second_value)
                                           { return ChunkT<T>::has_queued(second_value, n_thr); });
            }
            else
            {
                return ChunkT<T>::has_queued_bool(n_thr);
            }
        }
        else
        {
            return ChunkT<T>::has_queued(n_thr);
        }
    }

    return false;
}

/**
 * @brief How many chunks wait in the first @p n_thr per-rank lists.
 * @param n_thr Number of per-rank lists to count.
 * @return The number of queued chunks; 0 in a serial build, which has no per-rank list.
 * @pre No thread is writing: the lists' sizes are read plainly.
 */
template <template <typename> typename ChunkT, typename T>
std::size_t CompressCandidates<ChunkT, T>::count_candidates([[maybe_unused]] int n_thr)
{
    std::size_t count = 0;
    if constexpr (build_config::threaded)
    {
        const auto add = [&count, n_thr](const auto& lists)
        {
            const std::size_t ranks = std::min(static_cast<std::size_t>(n_thr), lists.size());
            for (std::size_t rank = 0; rank < ranks; ++rank)
            {
                count += lists[rank].size();
            }
        };
        if constexpr (IsZeroOrValue<ChunkT, T>)
        {
            const std::size_t ranks =
                std::min(static_cast<std::size_t>(n_thr), zero_or_value_candidates_map_thr.size());
            for (std::size_t rank = 0; rank < ranks; ++rank)
            {
                for (const auto& [second_value, list] : zero_or_value_candidates_map_thr[rank])
                {
                    count += list ? list->size() : 0;
                }
            }
            add(zero_or_value_candidates_thr);
        }
        else if constexpr (IsZeroAnyFamily<ChunkT, T>)
        {
            add(zero_any_candidates_thr);
        }
        else
        {
            add(zero_candidates_thr);
        }
    }
    return count;
}

/**
 * @brief The lists of a pass in a build whose writes queue nothing (write_marking false).
 *
 * @details Taken from the arrays themselves, so no path that gives a chunk its buffer, or
 *          empties the lists, can leave one out. Rank @p thr takes the chunks a static schedule
 *          over the array gives it: mostly those it wrote, and whose buffers came from its pool.
 *
 * @param thr   The calling thread's rank, in a team of @p n_thr.
 * @param n_thr The team's size; a rank past it (the mop-up of the ranks) lists nothing.
 * @pre No thread is writing, and no array is created or destroyed: a sequential point.
 */
template <template <typename> typename ChunkT, typename T>
void CompressCandidates<ChunkT, T>::list_materialised([[maybe_unused]] int thr, [[maybe_unused]] int n_thr)
{
    if constexpr (build_config::threaded && chunk_config::use_fast_block_compression)
    {
        using ProxyT = ChunkTraits<ChunkT<T>>::ProxyType;
        if (thr < 0 || thr >= n_thr)
        {
            return;
        }
        const auto list_of = [thr](const auto lists)
        { return std::cmp_less(thr, lists->size()) ? &(*lists)[thr] : nullptr; };
        const auto take = [thr, n_thr](ArrayKey<ChunkT<T>> arr, auto* list)
        {
            const int        array_id = ProxyT::array_registry->get_array_id(arr);
            const long long  n_chunk  = arr->chunk_count();
            const auto       first    = static_cast<int>(n_chunk * thr / n_thr);
            const auto       last     = static_cast<int>(n_chunk * (thr + 1) / n_thr);
            const ChunkElems elems{arr->chunk_size(), arr->size_cell()};
            for (int j = first; j < last; ++j)
            {
                // The registry's key is const; the arrays it names are the program's, writable.
                auto& chunk = const_cast<ChunkT<T>&>(arr->chunk_ref(static_cast<std::size_t>(j))); // NOSONAR(cpp:S859)
                bool  has_buffer = false;
                if constexpr (requires { chunk.owns_live_buffer(); })
                {
                    has_buffer = chunk.owns_live_buffer(); // zero_or_value
                }
                else
                {
                    has_buffer = chunk.written();
                }
                if (has_buffer && ProxyT::try_queue_chunk(array_id, j))
                {
                    push_candidate(*list, &chunk, j, array_id, elems);
                }
            }
        };
        ProxyT::array_registry->for_each_key(
            [&](ArrayKey<ChunkT<T>> arr)
            {
                if (arr == nullptr)
                {
                    return;
                }
                if constexpr (IsZeroOrValue<ChunkT, T> && is_not_bool)
                {
                    if (std::cmp_greater_equal(thr, zero_or_value_candidates_map_thr.size()))
                    {
                        return;
                    }
                    auto&      by_value = zero_or_value_candidates_map_thr[thr];
                    const auto it = by_value.find(ProxyT::array_registry->get_info_second_value(arr).second_value);
                    if (it != by_value.end() && it->second != nullptr) // none: no second value declared
                    {
                        take(arr, it->second.get());
                    }
                }
                else if constexpr (IsZeroOrValue<ChunkT, T>)
                {
                    if (auto* const list = list_of(&zero_or_value_candidates_thr))
                    {
                        take(arr, list);
                    }
                }
                else if constexpr (IsZeroAnyFamily<ChunkT, T>)
                {
                    if (auto* const list = list_of(&zero_any_candidates_thr))
                    {
                        take(arr, list);
                    }
                }
                else if (auto* const list = list_of(&zero_candidates_thr))
                {
                    take(arr, list);
                }
            });
    }
}

/**
 * @brief Drain this type's compression-candidate backlog.
 *
 * The action whose predicate is has_candidates(). zero_or_value is
 * driven once per registered second value; the other variants have a single
 * entry point.
 *
 * @param apply true: compress the candidates found constant; false: walk the
 *        lists without compressing (the dying array's purge).
 */
template <template <typename> typename ChunkT, typename T>
void CompressCandidates<ChunkT, T>::compress_pass([[maybe_unused]] bool apply)
{
    if constexpr (chunk_config::use_fast_block_compression)
    {
        if constexpr (IsZeroOrValue<ChunkT, T>)
        {
            if constexpr (is_not_bool)
            {
                const auto& registry  = *zero_or_value::Proxy<T>::array_registry;
                const auto& all_infos = registry.all_array_infos();
                for (const auto& array_info : all_infos)
                {
                    ChunkT<T>::compress_queued(*array_info, apply);
                }
            }
            else
            {
                ChunkT<T>::compress_queued_bool(apply);
            }
        }
        else
        {
            ChunkT<T>::compress_queued(apply);
        }
    }
}

template <template <typename> class ChunkT, typename T>
auto& CompressCandidates<ChunkT, T>::get_zero_any_candidates([[maybe_unused]] int thr) noexcept
{
    if constexpr (build_config::threaded)
    {
        return zero_any_candidates_thr[thr];
    }
    else
    {
        return zero_any_candidates;
    }
}

template <template <typename> class ChunkT, typename T>
[[nodiscard]] bool CompressCandidates<ChunkT, T>::is_zero_any_candidates_empty() noexcept
{
    if constexpr (build_config::threaded)
    {
        return zero_any_candidates_thr.empty();
    }
    else
    {
        return zero_any_candidates.empty();
    }
}

template <template <typename> class ChunkT, typename T>
[[nodiscard]] std::pair<int, int> CompressCandidates<ChunkT, T>::removal_ranks(int nthr, bool own_rank_only) noexcept
{
    if (own_rank_only)
    {
        const int rank = CHUNK_PMP_THREAD_RANK;
        return {rank, rank < nthr ? rank + 1 : rank};
    }
    return {0, nthr};
}

template <template <typename> class ChunkT, typename T>
void CompressCandidates<ChunkT, T>::remove_from_zero_any_candidates_by_ptr_range(
    const void*           lo,
    const void*           hi,
    [[maybe_unused]] bool own_rank_only) noexcept
{
    const auto in_range = [lo, hi](const auto& tup)
    {
        const auto* ptr = static_cast<const void*>(std::get<0>(tup));
        return ptr >= lo && ptr < hi;
    };
    if constexpr (build_config::threaded)
    {
        const auto [first, last] = removal_ranks(static_cast<int>(zero_any_candidates_thr.size()), own_rank_only);
        for (int thr = first; thr < last; ++thr)
        {
            std::erase_if(zero_any_candidates_thr[thr], in_range);
        }
    }
    else
    {
        std::erase_if(zero_any_candidates, in_range);
    }
}

template <template <typename> class ChunkT, typename T>
void CompressCandidates<ChunkT, T>::remove_from_zero_any_candidates_by_array_id(
    int                   array_id,
    [[maybe_unused]] bool own_rank_only) noexcept
{
    if constexpr (build_config::threaded)
    {
        const auto [first, last] = removal_ranks(static_cast<int>(zero_any_candidates_thr.size()), own_rank_only);
        for (int thr = first; thr < last; ++thr)
        {
            erase_candidates_of_array(zero_any_candidates_thr[thr], array_id);
        }
    }
    else
    {
        erase_candidates_of_array(zero_any_candidates, array_id);
    }
}

template <template <typename> class ChunkT, typename T>
void CompressCandidates<ChunkT, T>::remove_from_zero_or_value_candidates_by_array_id(
    [[maybe_unused]] int  array_id,
    [[maybe_unused]] bool own_rank_only) noexcept
{
    if constexpr (build_config::threaded)
    {
        const auto [first, last] =
            removal_ranks(static_cast<int>(zero_or_value_candidates_map_thr.size()), own_rank_only);
        for (int thr = first; thr < last; ++thr)
        {
            for (const auto& kv : zero_or_value_candidates_map_thr[thr])
            {
                const auto& sp = kv.second;
                if (!sp)
                {
                    continue;
                }
                erase_candidates_of_array(*sp, array_id);
            }
        }
    }
}

template <template <typename> class ChunkT, typename T>
void CompressCandidates<ChunkT, T>::remove_from_zero_candidates_by_array_id(
    int                   array_id,
    [[maybe_unused]] bool own_rank_only) noexcept
{
    if constexpr (build_config::threaded)
    {
        const auto [first, last] = removal_ranks(static_cast<int>(zero_candidates_thr.size()), own_rank_only);
        for (int thr = first; thr < last; ++thr)
        {
            erase_candidates_of_array(zero_candidates_thr[thr], array_id);
        }
    }
    else
    {
        erase_candidates_of_array(zero_candidates, array_id);
    }
}

} // namespace shrink_array
