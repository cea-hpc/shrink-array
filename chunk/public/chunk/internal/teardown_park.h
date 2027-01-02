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

/**
 * @file teardown_park.h
 * @brief The park step of a threaded teardown (clear_core() of zero::Array,
 *        zero_or_value::Array and zero_any::ArrayImpl): the team parks the
 *        buffers of the array's live chunks into the reuse lists.
 */

#pragma once

#include <algorithm>   // std::max
#include <cstdint>     // std::int64_t
#include <memory>      // std::uninitialized_fill_n
#include <type_traits> // std::remove_reference_t
#include <vector>      // std::vector

#include "chunk/internal/pmp_chunk.h"             // pmp::Team/Options/nowait, get_size_max_array_omp, CHUNK_PMP_*
#include "chunk/internal/chunk_stats.h"           // inc_chunk_teardown_clear, add_chunk_released
#include "chunk/internal/pool_ledger.h"           // CHUNK_LEDGER_PARK
#include "chunk/internal/chunk_size_policy.h"     // thread_chunk_size, set_thread_chunk_size
#include "chunk/internal/parallel_storage_init.h" // MappedAllocator
#include "chunk/config.h"                         // chunk_config::stats

namespace shrink_array::internal
{

/// @brief What park_live_chunks() leaves in a buffer it parks.
enum class ParkedBuffer
{
    as_is,      ///< the chunk's values, untouched
    zero_filled ///< every element T{} (zero::Array)
};

/// @brief Below this many chunks, a teardown parks on the calling thread alone.
/// @details Waking the team costs more than parking a few hundred buffers: an
///          array of 257 chunks, created and destroyed 2,000 times by a serial
///          program, spends 0.28 to 0.5 s in its teardowns at 20 threads (about
///          80 futex calls each; 0.8 s with OMP_WAIT_POLICY=active), 0.008 s at
///          1 thread. The same bound as a teardown's census and audit loops.
inline constexpr int teardown_team_min_chunks = 500;

/// @brief The team a teardown's park step runs on: the whole team for a large
///        array, the calling thread alone (a region of one, which wakes no
///        thread) for a small one or inside a caller's region.
[[nodiscard]] inline pmp::Options teardown_team_options(int chunk_count)
{
    return pmp::Options{.use_team = !CHUNK_PMP_IN_PARALLEL_REGION && chunk_count > teardown_team_min_chunks};
}

/**
 * @brief Where a thread releasing an array, or its share of one, parks each buffer.
 * @details A rank pops its own reuse list only: a buffer parked on another list than its next
 *          user's is allocated anew, and a loop of constructions and destructions grows without
 *          bound. The right list is the one of the rank that owns the buffer's slab.
 *          - One thread for the whole range, outside a region, OpenMP builds: nobody else runs,
 *            the buffer goes to that list (std-alloc: nobody owns it, the rank a static loop
 *            gives the chunk).
 *          - Otherwise a rank touches its own list only (the std backend's application threads
 *            may be running outside a region). The buffers parked away from home are counted, and
 *            the first phase end past the reuse budget moves them (ReusePools::rehome_parked()).
 * @tparam Chunk the chunk type.
 * @tparam T the element type.
 */
template <typename Chunk, typename T>
class BufferParker
{
  public:
    /// @param alone      this thread releases the whole range.
    /// @param chunk_size the array's chunk size, and the ambient one on this thread.
    /// @param expected   the buffers about to be parked, if known: a list too short grows once.
    BufferParker(bool alone, unsigned int chunk_size, std::size_t expected = 0)
        : own_(&Chunk::Manager::get_reuse_list_for_size(CHUNK_PMP_THREAD_RANK, chunk_size))
        , any_list_(alone && build_config::use_openmp && !CHUNK_PMP_IN_PARALLEL_REGION)
        , rank_(CHUNK_PMP_THREAD_RANK)
        , chunk_size_(chunk_size)
    {
        if (const std::size_t needed = own_->size() + expected; needed > own_->capacity())
        {
            own_->reserve(std::max(needed, 2 * own_->capacity()));
        }
    }
    BufferParker(const BufferParker&)            = delete ("a scope: it counts and publishes its parked buffers once");
    BufferParker& operator=(const BufferParker&) = delete ("a scope: it counts and publishes its parked buffers once");
    BufferParker(BufferParker&&)                 = delete ("a scope: it counts and publishes its parked buffers once");
    BufferParker& operator=(BufferParker&&)      = delete ("a scope: it counts and publishes its parked buffers once");
    /// @brief Hand the count of the misplaced buffers over.
    ~BufferParker()
    {
        if constexpr (!build_config::use_fast_alloc)
        {
            // No owner to compare with: a list over the budget is worth a look at the balance.
            misplaced_ = any_list_ ? 0 : static_cast<std::int64_t>(own_->size());
        }
        Chunk::Manager::note_misplaced(misplaced_);
    }

    /// @brief Park @p values, the buffer of chunk @p index of a range of @p count chunks.
    void park(T* values, int index, int count)
    {
        int home = rank_;
        if constexpr (build_config::use_fast_alloc)
        {
            const auto* const slab = Chunk::get_chunk_allocator(rank_).slab_of(values);
            if (slab != nullptr && slab->owner_rank >= 0)
            {
                home = slab->owner_rank;
            }
        }
        else if (any_list_)
        {
            home = static_cast<int>(static_cast<long long>(index) * CHUNK_PMP_MAX_THREADS / std::max(count, 1));
        }
        if (home == rank_)
        {
            own_->push_back(values);
        }
        else if (any_list_)
        {
            Chunk::Manager::get_reuse_list_for_size(home, chunk_size_).push_back(values);
        }
        else
        {
            own_->push_back(values);
            ++misplaced_;
        }
    }

  private:
    Chunk::Manager::ReuseList* own_;           ///< this rank's list at the array's geometry
    bool                       any_list_;      ///< no other thread runs: any rank's list may be touched
    int                        rank_;          ///< this thread's rank
    unsigned int               chunk_size_;    ///< the array's chunk size
    std::int64_t               misplaced_ = 0; ///< buffers parked here that another rank owns
};

/**
 * @brief Run by every thread of @p team: park the buffers of the live chunks of
 *        a static share of @p chunk_list into this rank's reuse list, then
 *        neutralise those chunks.
 * @details The list is the one of the ARRAY's geometry (@p chunk_size), not the
 *          ambient one, which may be another size mid-rechunk: a size-A buffer
 *          filed under list[B] would be popped and memset at B later, and
 *          overflow. Each buffer goes LIVE -> parked in the ledger (or a later
 *          pop of it is an illegal b_pop). Its chunk is neutralised right after:
 *          still materialised on the parked buffer, a residual compression
 *          candidate would free the SAME buffer again (a double free under
 *          std-alloc); neutralised, every compress path short-circuits.
 *          The share is a for_static(..., nowait): no barrier at the end.
 * @tparam T the element type.
 * @tparam fill what the parked buffer holds (ParkedBuffer).
 * @param team the team of the teardown region.
 * @param chunk_list the array's chunks.
 * @param chunk_count the number of live entries of @p chunk_list.
 * @param chunk_size the array's chunk size (elements per buffer).
 * @param is_live `bool(const Chunk&)`: the chunk owns a buffer to park.
 * @param neutralise `void(Chunk&)`: leave the chunk constant, owning nothing.
 */
template <typename T, ParkedBuffer fill = ParkedBuffer::as_is, typename ChunkList, typename IsLive, typename Neutralise>
void park_live_chunks(pmp::Team&   team,
                      ChunkList&   chunk_list,
                      int          chunk_count,
                      unsigned int chunk_size,
                      IsLive&&     is_live,
                      Neutralise&& neutralise)
{
    using Chunk = std::remove_reference_t<decltype(chunk_list[0])>;

    // One thread takes the whole range: reserved at once, and mapped when it is large. Grown by
    // doubling, the heap would keep the smaller blocks resident, on every rank that ran a `single`.
    const bool                                   alone = CHUNK_PMP_NUM_THREADS == 1;
    std::vector<Chunk*, MappedAllocator<Chunk*>> live;
    live.reserve(static_cast<std::size_t>(alone ? chunk_count : get_size_max_array_omp(chunk_count)));

    team.for_static<int>(
        0, chunk_count,
        [&](int j)
        {
            if (is_live(chunk_list[j]))
            {
                if constexpr (chunk_config::stats)
                {
                    inc_chunk_teardown_clear<Chunk>();
                    // Released below without a compression: out of the live figures.
                    add_chunk_released<Chunk>(1, chunk_buffer_bytes<Chunk, T>(chunk_size));
                }
                live.push_back(&chunk_list[j]);
            }
        },
        pmp::nowait);

    if (live.empty())
    {
        return;
    }
    // The parker looks for slabs at the ambient geometry.
    [[maybe_unused]] const unsigned int ambient = thread_chunk_size();
    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(chunk_size);
    }
    {
        BufferParker<Chunk, T> parker(alone, chunk_size, live.size());
        // Last chunk first: the reuse list is a stack, the next array then takes the buffers in
        // the order this one had them. Parked first to last they came back reversed, and a
        // sequential read of the new array missed the prefetcher at every chunk (1.8 against
        // 0.64 ns an element, Ryzen 9900X).
        for (auto it = live.rbegin(); it != live.rend(); ++it)
        {
            Chunk* const chunk  = *it;
            T* const     values = chunk->values_;
            if constexpr (fill == ParkedBuffer::zero_filled)
            {
                std::uninitialized_fill_n(values, chunk_size, T{});
            }
            CHUNK_LEDGER_PARK(values, "clear_core.teardown_park");
            parker.park(values, static_cast<int>(chunk - &chunk_list[0]), chunk_count);
            neutralise(*chunk);
        }
    }
    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(ambient);
    }
}

/**
 * @brief Once the array's buffers are parked: put them back on the lists of the ranks that will
 *        take them, if a team parked them outside any region (ReusePools::rehome_after_release()).
 * @param own_team the release was large enough for a team of its own. One thread alone parks
 *        each buffer in its place (OpenMP), or beside the std backend's other application threads.
 */
template <typename Chunk>
void rehome_after_team(bool own_team) noexcept
{
    if constexpr (build_config::threaded)
    {
        if (own_team && !CHUNK_PMP_IN_PARALLEL_REGION)
        {
            Chunk::Manager::rehome_after_release();
        }
    }
}

} // namespace shrink_array::internal
