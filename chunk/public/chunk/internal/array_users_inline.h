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
#include "chunk/internal/array_users.h" // the class these bodies belong to

namespace shrink_array
{

// ---------------------------------------------------------------------------
// shrink_array::ArrayUsers<ChunkT>
// ---------------------------------------------------------------------------

template <typename ChunkT>
void internal::ArrayUsers<ChunkT>::note(int array_id, int rank) noexcept
{
    if (array_id < 0) [[unlikely]]
    {
        return;
    }
    auto&     users = table[static_cast<std::size_t>(array_id)];
    const int mine  = rank + 1;
    int       seen  = users.load(std::memory_order_relaxed);
    if (seen == mine || seen == several) [[likely]]
    {
        return;
    }
    if (seen == none && users.compare_exchange_strong(seen, mine, std::memory_order_relaxed))
    {
        return;
    }
    if (seen != mine)
    {
        users.store(several, std::memory_order_relaxed);
    }
}

template <typename ChunkT>
[[nodiscard]] bool internal::ArrayUsers<ChunkT>::only(int array_id, int rank) noexcept
{
    if (array_id < 0 || static_cast<std::size_t>(array_id) >= table.size())
    {
        return false;
    }
    const int seen = table[static_cast<std::size_t>(array_id)].load(std::memory_order_relaxed);
    return seen == none || seen == rank + 1;
}

} // namespace shrink_array
