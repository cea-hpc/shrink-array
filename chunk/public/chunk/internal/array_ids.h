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

// The array_id of every array of a chunk type: what the per-array tables are
// indexed by.
//
// A constructor takes one, the destructor gives it back, and the next array
// built takes it again: the tables are as long as the largest number of arrays
// alive at once, not as the number ever built (28 bytes per array for zero, 92
// for zero_any, kept for good by a program building work arrays in a loop).
//
// The id goes with the storage: swap(), a move and rechunk_to() exchange both,
// so each destructor gives back the id the array holds then. It is given back
// last (ArrayChunkBase::retire_identity()), when nothing carries it any more:
// clear() has replayed the array's deferred writes and removed its candidates
// (they point into its chunks, so they could not outlive it before either).

#include <algorithm> // std::max
#include <cstddef>   // std::size_t
#include <vector>    // std::vector

#include "chunk/config.h"            // build_config::any_check
#include "chunk/internal/immortal.h" // Immortal: statics safe for global arrays

namespace shrink_array::internal
{

/// @brief The array_ids of the arrays of chunk type @p ChunkT.
/// @tparam ChunkT The chunk type: a tag only, one sequence per type, shared by
///         the arrays of every index type.
/// @note Every member but count() is called under the cold-path lock.
template <typename ChunkT>
class ArrayIds
{
  public:
    /// @brief An id no live array has: one given back, else the next new one.
    /// @details Check builds take the one given back the longest ago, so that
    ///          a stale id stays invalid for as long as possible.
    [[nodiscard]] static int take()
    {
        if (!free_ids.empty())
        {
            const auto it = build_config::any_check ? free_ids.begin() : free_ids.end() - 1;
            const int  id = *it;
            free_ids.erase(it);
            return id;
        }
        // Room for every id, here: give_back() runs in a destructor and must not allocate.
        const auto needed = static_cast<std::size_t>(count_) + 1;
        if (free_ids.capacity() < needed)
        {
            free_ids.reserve(std::max<std::size_t>(16, 2 * needed));
        }
        return count_++;
    }

    /// @brief Array @p array_id is gone: the next one may take its id.
    /// @pre Nothing refers to @p array_id any more.
    static void give_back(int array_id) noexcept
    {
        free_ids.push_back(array_id); // within the capacity take() reserved
    }

    /// @brief How many ids exist, taken or free: the length of the per-array tables.
    [[nodiscard]] static int count() noexcept
    {
        return count_;
    }

  private:
    static inline int                                  count_{0};
    static inline constinit Immortal<std::vector<int>> free_ids_storage_{};
    static std::vector<int>&                           free_ids; // defined below the class (nvc++)
};

// The reference, out of the class for nvc++ (chunk/internal/immortal.h).
template <typename ChunkT>
std::vector<int>& ArrayIds<ChunkT>::free_ids = ArrayIds<ChunkT>::free_ids_storage_.value;

} // namespace shrink_array::internal
