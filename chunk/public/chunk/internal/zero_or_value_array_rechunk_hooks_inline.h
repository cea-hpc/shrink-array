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

// Bodies of zero_or_value::RechunkHooks<Derived, true>. Included at the end of zero_or_value_array.h:
// self() needs a complete Derived, and the manager include stays out of the class.
#include <tuple> // std::get on candidate tuples

#include "chunk/internal/zero_or_value_array_rechunk_hooks.h" // zero_or_value::RechunkHooks, the class these bodies belong to
#include "chunk/internal/type_state.h"                        // ManagerType — candidate store + reuse free-lists
#include "chunk/config.h"                     // build_config::threaded, chunk_config::use_fast_block_compression
#include "chunk/internal/pmp_chunk.h"         // get_thr_rank_fast
#include "chunk/internal/chunk_size_policy.h" // set_thread_chunk_size
#include "chunk/internal/array_users.h"       // ArrayUsers::mark_shared (the identity swap)
#include "chunk/internal/in_t.h"              // InT<value_type>: the captured state
#include "chunk/internal/same_value.h"        // same_value

namespace shrink_array
{

template <typename Derived>
void zero_or_value::RechunkHooks<Derived, true>::rechunk_drop_candidates(this Derived& self)
{
    // array_id from the registry, never the member. The drop happens at the
    // owning geometry (see RechunkSupport::rechunk_to). COMPRESS the candidates
    // first (see RechunkHooks): a dropped one would stay materialised and never
    // be re-queued. bool has no second value and is only dropped. Their "queued"
    // flags are cleared in both cases (see RechunkHooks: a re-chunk that gives up
    // keeps this flag row).
    if constexpr (chunk_config::use_fast_block_compression)
    {
        const int array_id = ProxyType::array_registry->get_array_id(self.registry_key());
        if constexpr (build_config::threaded)
        {
            for (const auto& per_rank : ManagerType::zero_or_value_candidates_map_thr)
            {
                for (const auto& kv : per_rank)
                {
                    if (!kv.second)
                    {
                        continue;
                    }
                    for (const auto& tup : *kv.second)
                    {
                        if (std::get<2>(tup) == array_id)
                        {
                            ProxyType::clear_candidate_flag(array_id, std::get<1>(tup));
                        }
                    }
                }
            }
        }
        if constexpr (Derived::is_not_bool && build_config::threaded)
        {
            const auto array_info = self.get_info_second_value();
            const int  thr        = get_thr_rank_fast();
            shrink_array::set_thread_chunk_size(self.size_policy_.size());
            for (const auto& per_rank : ManagerType::zero_or_value_candidates_map_thr)
            {
                for (const auto& kv : per_rank)
                {
                    if (!kv.second)
                    {
                        continue;
                    }
                    for (auto& tup : *kv.second)
                    {
                        if (std::get<2>(tup) == array_id)
                        {
                            std::get<0>(tup)->compress(thr, array_info, /*apply=*/true,
                                                       std::get<3>(tup).at(std::get<1>(tup)));
                        }
                    }
                }
            }
        }
        ManagerType::remove_from_zero_or_value_candidates_by_array_id(array_id);
    }
}

template <typename Derived>
zero_or_value::RechunkHooks<Derived, true>::value_type
zero_or_value::RechunkHooks<Derived, true>::rechunk_capture_state(this const Derived& self)
{
    // The array-level second value; bool's is re-established by create().
    if constexpr (Derived::is_not_bool)
    {
        return self.second_value();
    }
    else
    {
        return value_type{};
    }
}

template <typename Derived>
void zero_or_value::RechunkHooks<Derived, true>::rechunk_seed_fresh(this Derived& self, InT<value_type> state)
{
    // On the FRESH array before refill. Not value_type{}: that is already its
    // state, and re-declaring it would make a degenerate second_value == first_value buffer.
    if constexpr (Derived::is_not_bool)
    {
        if (!same_value(state, value_type{}))
        {
            self.set_second_value(state, false);
        }
    }
    else
    {
        (void)state;
    }
}

template <typename Derived>
bool zero_or_value::RechunkHooks<Derived, true>::rechunk_swap_identity(this Derived& self, Derived& tmp)
{
    // The array_id, second_index_ and array_info MEMBERS are NOT swapped: the
    // identity comes from array_registry, and the mirrors are re-read in
    // rechunk_reown_after_swap().
    // As RechunkHooks::rechunk_swap_identity(): a teardown must not take them for
    // one-rank arrays.
    internal::ArrayUsers<typename Derived::ChunkType>::mark_shared(
        ProxyType::array_registry->get_array_id(self.registry_key()));
    internal::ArrayUsers<typename Derived::ChunkType>::mark_shared(
        ProxyType::array_registry->get_array_id(tmp.registry_key()));
    return ProxyType::array_registry->swap_entries(self.registry_key(), tmp.registry_key());
}

template <typename Derived>
void zero_or_value::RechunkHooks<Derived, true>::rechunk_reown_after_swap(this Derived&   self,
                                                                          Derived&        tmp,
                                                                          InT<value_type> state)
{
    // Take tmp's registration of `state`: copy its (value, second_index) into this
    // array's mirror (tmp ran set_second_value, this array's mirror predates
    // it). array_info_map_ holds its own record of the value, so re-registering
    // it is only a refresh. Only when the fresh array registered a value
    // (state != value_type{}).
    if constexpr (chunk_config::use_fast_block_compression)
    {
        if constexpr (Derived::is_not_bool)
        {
            if (!same_value(state, value_type{}))
            {
                self.array_info_   = tmp.array_info_; // tmp's is valid (set_second_value ran)
                self.second_index_ = tmp.second_index_;
                ProxyType::array_registry->insert(state, &self.array_info_);
            }
        }
    }
    else
    {
        (void)state;
    }

    // Write proxies are armed with the array_info member's address: re-read both
    // mirrors from the swapped registry (tmp's teardown uses it too). All build
    // modes, bool included.
    self.sync_registry_mirror();
    tmp.sync_registry_mirror();
}

} // namespace shrink_array
