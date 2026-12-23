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

// Out-of-line bodies of the re-chunk hooks of zero::Array and zero_any::Array
// (RechunkHooks<Derived, true>). Included at the end of zero_array.h and of
// zero_any_array.h, after the class, so `self` (deducing this) is a complete
// Derived and so the manager include stays out of the container declaration itself.
#include <tuple>   // std::get on candidate tuples
#include <utility> // std::swap

#include "chunk/internal/array_chunk_rechunk_hooks.h" // RechunkHooks, the class these bodies belong to
#include "chunk/internal/type_state.h"                // ManagerType — candidate store + reuse free-lists
#include "chunk/config.h"                       // build_config::threaded, chunk_config::use_fast_block_compression
#include "chunk/internal/pmp_chunk.h"           // get_thr_rank_fast
#include "chunk/internal/chunk_size_policy.h"   // set_thread_chunk_size
#include "chunk/internal/array_users.h"         // ArrayUsers::mark_shared (the identity swap)
#include "chunk/internal/block_pass_precheck.h" // check_no_flush_outside_start

namespace shrink_array
{

template <typename Derived>
void RechunkHooks<Derived, true>::rechunk_drop_candidates(this Derived& self)
{
    // COMPRESS them first: a candidate dropped here would stay materialised
    // through the rebuild and never be re-queued. compress() is guarded against
    // an already-compressed chunk (zero: the zero sentinel); each entry carries its
    // own element count. See RechunkSupport::rechunk_to for why the drop happens
    // at the owning geometry. Their "queued" flags are cleared with them: a
    // re-chunk that succeeds leaves this flag row to tmp, which dies; one that
    // gives up (std::bad_alloc) keeps it, and a chunk left flagged in no list
    // would never be queued again.
    if constexpr (chunk_config::use_fast_block_compression)
    {
        int array_id = 0;
        if constexpr (is_zero_any_family)
        {
            array_id = self.array_id_; // 2A keys its candidates by the array_id MEMBER
        }
        else
        {
            // zero only: this pass bypasses CompressionManager::start(), and zero's
            // replay bodies rely on no compressor changing `values` during a flush
            // drain (see check_no_flush_outside_start, zero_proxy_inline.h).
            check_no_flush_outside_start<ProxyType>("RechunkHooks::rechunk_drop_candidates");
            array_id = ProxyType::array_registry->get_array_id(self.registry_key());
        }
        const int thr = get_thr_rank_fast();
        shrink_array::set_thread_chunk_size(self.size_policy_.size());
        const auto compress_list = [&](auto& list)
        {
            for (auto& tup : list)
            {
                if (std::get<2>(tup) == array_id)
                {
                    if constexpr (is_zero_any_family)
                    {
                        std::get<0>(tup)->compress(thr, std::get<1>(tup), array_id, /*apply=*/true, std::get<3>(tup));
                    }
                    else
                    {
                        std::get<0>(tup)->compress(thr, std::get<3>(tup).count());
                    }
                    ProxyType::clear_candidate_flag(array_id, std::get<1>(tup));
                }
            }
        };
        if constexpr (build_config::threaded)
        {
            for (auto& list : candidate_lists_thr())
            {
                compress_list(list);
            }
        }
        else
        {
            compress_list(candidate_list());
        }
        remove_candidates_of_array(array_id);
    }
}

template <typename Derived>
bool RechunkHooks<Derived, true>::rechunk_swap_identity(this Derived& self, Derived& tmp)
{
    // array_id is set in pre_create_hook and indexes the per-array metadata, so
    // swap the member AND make the registry agree (get_array_id(registry_key())
    // -> the new row).
    // The candidates queued before the exchange carry the other array's array_id:
    // neither is a one-rank array any more, as far as a teardown can tell.
    internal::ArrayUsers<typename Derived::ChunkType>::mark_shared(self.array_id_);
    internal::ArrayUsers<typename Derived::ChunkType>::mark_shared(tmp.array_id_);
    using std::swap;
    swap(self.array_id_, tmp.array_id_);
    return ProxyType::array_registry->swap_keys(self.registry_key(), tmp.registry_key());
}

// ---------------------------------------------------------------------------
// shrink_array::RechunkHooks<Derived, true>
// ---------------------------------------------------------------------------

template <typename Derived>
[[nodiscard]] auto& RechunkHooks<Derived, true>::candidate_lists_thr() noexcept
{
    if constexpr (is_zero_any_family)
    {
        return ManagerType::zero_any_candidates_thr;
    }
    else
    {
        return ManagerType::zero_candidates_thr;
    }
}

template <typename Derived>
[[nodiscard]] auto& RechunkHooks<Derived, true>::candidate_list() noexcept
{
    if constexpr (is_zero_any_family)
    {
        return ManagerType::zero_any_candidates;
    }
    else
    {
        return ManagerType::zero_candidates;
    }
}

template <typename Derived>
void RechunkHooks<Derived, true>::remove_candidates_of_array(int array_id) noexcept
{
    if constexpr (is_zero_any_family)
    {
        ManagerType::remove_from_zero_any_candidates_by_array_id(array_id);
    }
    else
    {
        ManagerType::remove_from_zero_candidates_by_array_id(array_id);
    }
}

} // namespace shrink_array
