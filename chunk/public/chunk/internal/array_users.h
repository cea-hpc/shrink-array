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

// Which ranks hold something of an array in their own per-rank structures.
//
// A rank holds a pointer to an array's chunks in two places: its candidate
// list (a chunk it queued for compression) and its queue of deferred writes.
// An array's teardown must leave none behind. At a sequential point it walks
// every rank's structures. Inside a region it cannot: the other ranks are
// appending to theirs. But an array built by a thread of the region and used
// by that thread alone -- a work array -- is in that thread's structures only,
// and its teardown needs no other.
//
// This table records, per array (array_id), whether that is the case: no rank
// yet, one rank, or several. A rank notes itself when it queues a chunk of the
// array (the first time only: a relaxed load afterwards) and when it defers a
// write to it. A re-chunk, which exchanges identities with its temporary array,
// marks both shared: their candidates may carry the other's array_id. (swap()
// and the moves need no mark: the id travels with the storage.)
//
// The teardown reads it (only()): inside a region, an array that only the
// calling rank has used takes the own-rank path; any other takes the
// sequential-point path.
//
// That path, inside a region, is legal only while the rest of the team leaves
// the arrays alone (`omp single`, the others at its barrier): it erases from
// every rank's candidate list, a std::vector its rank appends to with no lock.
// Check builds arm SharedTeardown for its duration, and note() stops the program
// when another rank queues a chunk or defers a write of the type meanwhile. Only
// an overlap that happens is seen: no message does not prove the program right.

#include <atomic>  // std::atomic
#include <cstddef> // std::size_t

#include "chunk/config.h"                   // build_config::any_check
#include "chunk/internal/immortal.h"        // Immortal: statics safe for global arrays
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED
#include "chunk/internal/pmp_chunk.h"       // CHUNK_PMP_IN_PARALLEL_REGION, CHUNK_PMP_THREAD_RANK
#include "chunk/internal/stable_table.h"    // StableTable: read while another thread registers an array

namespace shrink_array::internal
{

/// @brief Per array of chunk type @p ChunkT: the ranks that queued one of its
///        chunks or deferred a write to it.
/// @tparam ChunkT The chunk type (one array_id sequence per chunk type). A tag
///         only, unused in the body: every member is static, so it gives each
///         chunk type its own table, and array n of one type never shares a
///         row with array n of another.
template <typename ChunkT>
class ArrayUsers
{
  public:
    /// @brief Make room for @p array_count arrays.
    /// @pre The caller holds the cold-path lock.
    static void resize(int array_count)
    {
        table.resize(static_cast<std::size_t>(array_count));
    }

    /// @brief Rank @p rank queues a chunk of array @p array_id, or defers a write to it.
    static void note(int array_id, int rank) noexcept;

    /// @brief Mark array @p array_id as used by several ranks, whatever was noted.
    static void mark_shared(int array_id) noexcept
    {
        if (array_id >= 0 && static_cast<std::size_t>(array_id) < table.size())
        {
            table[static_cast<std::size_t>(array_id)].store(several, std::memory_order_relaxed);
        }
    }

    /// @brief Array @p array_id is destroyed: the next array to take its id starts with no rank.
    /// @details Left at `several`, a work array would lose the own-rank teardown.
    static void forget(int array_id) noexcept
    {
        table[static_cast<std::size_t>(array_id)].store(none, std::memory_order_relaxed);
    }

    /// @brief Has no rank other than @p rank queued a chunk of array @p array_id
    ///        or deferred a write to it?
    [[nodiscard]] static bool only(int array_id, int rank) noexcept;

    /// @brief Check builds: marks, for a scope, the teardown inside a region of an array that
    ///        other ranks have used too (it walks every rank's structures). See note().
    class SharedTeardown
    {
      public:
        /// @param own_rank the teardown touches the calling rank's structures only: nothing to mark.
        explicit SharedTeardown([[maybe_unused]] bool own_rank) noexcept;
        SharedTeardown(const SharedTeardown&)            = delete;
        SharedTeardown& operator=(const SharedTeardown&) = delete;
        SharedTeardown(SharedTeardown&&)                 = delete;
        SharedTeardown& operator=(SharedTeardown&&)      = delete;
        ~SharedTeardown()
        {
            if (armed_)
            {
                shared_teardown.store(none, std::memory_order_release);
            }
        }

      private:
        bool armed_ = false; ///< this scope set the mark
    };

  private:
    static constexpr int none    = 0;  ///< no rank yet (a row's initial value)
    static constexpr int several = -1; ///< more than one rank; a single rank r is r + 1

    /// The rank (r + 1) inside a SharedTeardown scope, or none.
    static inline constinit std::atomic<int> shared_teardown{0};

    static inline constinit Immortal<StableTable<std::atomic<int>>> table_storage_{};
    static StableTable<std::atomic<int>>&                           table; // defined below the class (nvc++)
};

// The reference, out of the class for nvc++ (chunk/internal/immortal.h).
template <typename ChunkT>
StableTable<std::atomic<int>>& ArrayUsers<ChunkT>::table = ArrayUsers<ChunkT>::table_storage_.value;

} // namespace shrink_array::internal

#include "chunk/internal/array_users_inline.h" // the template bodies
