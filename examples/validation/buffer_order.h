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

// ============================================================================
// The order in which an array written again gets its buffers back.
// ============================================================================
//
// The reuse list is a stack: what gives buffers back (a compression pass, a
// teardown) does so last chunk first, so that the next sequential writes take
// them in the order the chunks had them. Given back first to last they come
// back reversed, and a sequential read then takes up to 2.7 times longer
// (no wrong value: only the addresses tell).
// ============================================================================

#pragma once

#include <cstddef>       // std::size_t
#include <unordered_map> // std::unordered_map (the chunk a buffer belonged to)
#include <vector>        // std::vector

#include "chunk/config.h" // build_config::use_std_alloc

namespace validation
{

/// @brief The addresses of the buffers of the first @p chunks chunks of @p arr, in chunk order.
template <typename Arr>
[[nodiscard]] std::vector<const void*> chunk_buffers(const Arr& arr, long chunks)
{
    std::vector<const void*> buffers;
    buffers.reserve(static_cast<std::size_t>(chunks));
    for (long c = 0; c < chunks; ++c)
    {
        buffers.push_back(arr.get_chunk_list()[static_cast<std::size_t>(c)].values_load());
    }
    return buffers;
}

/// @brief What became of the pairs of neighbouring chunks.
struct BufferOrder
{
    long kept     = 0; ///< pairs whose buffers were neighbours before, in the same order
    long reversed = 0; ///< ... in the opposite order
};

/// @brief Compare the buffers of the same chunks before they were given back and after.
/// @details A pass takes a batch of chunks: two batches may swap, which breaks one pair each.
[[nodiscard]] inline BufferOrder compare_buffer_order(const std::vector<const void*>& before,
                                                      const std::vector<const void*>& after)
{
    std::unordered_map<const void*, long> chunk_of;
    for (std::size_t c = 0; c < before.size(); ++c)
    {
        chunk_of.emplace(before[c], static_cast<long>(c));
    }
    BufferOrder order;
    for (std::size_t c = 1; c < after.size(); ++c)
    {
        const auto left  = chunk_of.find(after[c - 1]);
        const auto right = chunk_of.find(after[c]);
        if (left == chunk_of.end() || right == chunk_of.end())
        {
            continue; // a new buffer
        }
        order.kept += right->second == left->second + 1 ? 1 : 0;
        order.reversed += right->second == left->second - 1 ? 1 : 0;
    }
    return order;
}

/// @brief Whether a compression pass parks the buffers it gives back on the reuse list.
/// @details With the standard allocator it frees them: malloc then decides which buffer comes next
///          (glibc: the depth of its tcache alone changes the order), so there is no order to
///          require. A teardown parks them whatever the allocator.
inline constexpr bool pass_parks_buffers = !shrink_array::build_config::use_std_alloc;

/// @brief Whether the buffers came back in the order they were in, over @p pairs pairs of neighbours.
/// @details One pair in ten may be lost (two batches). For buffers the reuse list served only, see
///          pass_parks_buffers.
[[nodiscard]] inline bool buffers_in_order(const BufferOrder& order, long pairs)
{
    return order.kept >= pairs * 9 / 10;
}

} // namespace validation
