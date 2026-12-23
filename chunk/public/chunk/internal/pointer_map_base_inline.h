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
#include <exception> // std::exception (erase)
#include <utility>   // std::swap

#include "chunk/internal/invariant_check.h"  // CHUNK_INVARIANT_FAILED
#include "chunk/internal/pointer_map_base.h" // the class these bodies belong to

namespace shrink_array
{

// ---------------------------------------------------------------------------
// shrink_array::PointerMapBase<KeyT, Payload>
// ---------------------------------------------------------------------------

template <typename KeyT, typename Payload>
void PointerMapBase<KeyT, Payload>::erase(Key key) noexcept
{
    const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
    // As zero_any::PointerMap::erase(): ankerl's erase may throw, a destructor calls this.
    try
    {
        entries_.erase(key);
    }
    catch (const std::exception& e)
    {
        CHUNK_INVARIANT_FAILED("[PointerMapBase erase] failed: {} (this={} key={})", e.what(), this, key);
    }
}

template <typename KeyT, typename Payload>
bool PointerMapBase<KeyT, Payload>::swap_entries(Key key_a, Key key_b) noexcept
{
    const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
    Payload* const                    pa = find_payload(key_a);
    Payload* const                    pb = find_payload(key_b);
    if (pa == nullptr || pb == nullptr)
    {
        return false;
    }
    std::swap(*pa, *pb);
    return true;
}

} // namespace shrink_array
