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

#include <cstddef> // std::size_t, std::ptrdiff_t
#include <vector>  // std::vector (the per-rank reuse lists)

#include "chunk/internal/pmp_chunk.h"  // CHUNK_PMP_RANK_BOUND
#include "chunk/internal/zero_chunk.h" // self-contained: TypeState, the variants' managers

// Function templates over the per-thread reuse lists, instantiated only by the
// threaded builds' manager (TypeStateParallelImpl<..., true>); every list access is a
// dependent name, so no preprocessor guard is needed.
//
// Callers instantiate from these definitions. If one sees only the forward
// declaration in type_state_policies.h, include this header in
// type_state_policies_inline.h -- do not
// add a hand-maintained explicit instantiation list.

namespace shrink_array
{
/// @brief The ranks whose free-block lists the load balancing reads: those
///        get_reuse_list(int) can address at the ambient geometry, at most
///        CHUNK_PMP_RANK_BOUND.
/// @tparam Pools The variant's manager (TypeState<ChunkT, T>).
template <typename Pools>
int balanced_ranks()
{
    const int bound = CHUNK_PMP_RANK_BOUND; // the ranks that may hold a free list
    const int slots = Pools::reuse_list_ranks();
    return slots < bound ? slots : bound;
}

/// @brief Whether the per-rank free-block lists of ChunkT<T> are unbalanced.
/// @tparam ChunkT The variant's chunk (its TypeState holds the lists).
/// @tparam T Element type.
/// @return true when the lists hold at least as many blocks as balanced_ranks() counts ranks -- below that
///         load_balance_reuse_lists() does nothing -- and some rank's list size lies outside [0.9, 1.1] times
///         the size the balance would give it: the mean, plus the remainder of the division on rank 0.
template <template <typename> class ChunkT, typename T>
bool need_load_balance_reuse_lists()
{
    using Pools       = TypeState<ChunkT, T>;
    const int max_thr = balanced_ranks<Pools>();

    int lg = 0;
    for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
    {
        lg += static_cast<int>(Pools::get_reuse_list(thr_rank).size());
    }

    if (lg < max_thr || max_thr == 0) // nothing load_balance_reuse_lists() would move; also lg == 0
    {
        return false;
    }

    const int rest = lg % max_thr; // rank 0 keeps it (load_balance_reuse_lists())
    lg /= max_thr;

    for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
    {
        const auto sz     = static_cast<int>(Pools::get_reuse_list(thr_rank).size());
        const int  target = thr_rank == 0 ? lg + rest : lg;
        if (sz < 0.9 * target || sz > 1.1 * target)
        {
            return true;
        }
    }

    return false;
}

/// @brief Even out the per-rank free-block lists of ChunkT<T>: blocks past the mean size are moved from the
///        longer lists to the shorter ones. Does nothing when the total is below the rank count.
/// @tparam ChunkT The variant's chunk (its TypeState holds the lists).
/// @tparam T Element type.
/// @details Reads and writes only the ranks balanced_ranks() counts: a variant
///          whose lists are per size, or that never parks in the legacy store,
///          has fewer slots there than CHUNK_PMP_RANK_BOUND, and indexing
///          past them is out of bounds.
template <template <typename> class ChunkT, typename T>
void load_balance_reuse_lists()
{
    using Pools       = TypeState<ChunkT, T>;
    const int max_thr = balanced_ranks<Pools>();

    int lg = 0;
    for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
    {
        lg += static_cast<int>(Pools::get_reuse_list(thr_rank).size());
    }

    if (lg < max_thr || max_thr == 0) // also covers lg == 0
    {
        return;
    }

    lg /= max_thr;

    std::vector<T*> ll;

    for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
    {
        auto&      lbf = Pools::get_reuse_list(thr_rank);
        const auto sz  = static_cast<int>(lbf.size());
        if (sz > lg)
        {
            ll.insert(ll.end(), lbf.begin() + lg, lbf.end());
            lbf.resize(lg);
        }
    }

    for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
    {
        auto&      lbf = Pools::get_reuse_list(thr_rank);
        const auto sz  = static_cast<int>(lbf.size());
        if (sz < lg)
        {
            // lg is the floor of the mean: the surplus always covers the deficits.
            const auto take = static_cast<std::size_t>(lg - sz);
            lbf.insert(lbf.end(), ll.end() - static_cast<std::ptrdiff_t>(take), ll.end());
            ll.resize(ll.size() - take);
        }
    }

    // The remainder of the division: rank 0 keeps it.
    auto& first = Pools::get_reuse_list(0);
    first.insert(first.end(), ll.begin(), ll.end());
}

} // namespace shrink_array
