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
#include <atomic>  // std::memory_order_release
#include <ranges>  // std::views::reverse (the clears, last chunk first)
#include <cstddef> // std::size_t
#include <cstdint> // std::uint64_t
#include <utility> // std::pair

#include "chunk/internal/pattern_chunk.h"   // the class these bodies belong to
#include "chunk/internal/chunk_traits.h"    // ChunkTraits<Chunk>::ProxyType
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED
#include "chunk/internal/read_reclaim.h"    // read_reclaim::in_pass_scope, wait_for_readers (the motif passes)
#include "chunk/config.h"                   // build_config::threaded, chunk_dynamic
#include "chunk/internal/chunk_stats.h"     // add_chunk_bytes_freed, inc_chunk_compress

namespace shrink_array
{

// ---------------------------------------------------------------------------
// shrink_array::pattern::Chunk<T>
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] std::pair<const T*, T> pattern::Chunk<T>::find_motif(ChunkElems size)
{
    std::vector<T>& scratch = motif_scratch();
    const auto      count   = static_cast<std::size_t>(size.count());
    scratch.resize(count);
    this->read_block(0, static_cast<int>(count), scratch.data());
    const T offset = scratch[0];
    for (auto& elem : scratch)
    {
        elem = wrapping_sub(elem, offset);
    }
    const std::uint64_t h = MotifRegion<T>::hash(scratch.data(), count);
    return {MotifRegion<T>::find_or_admit(scratch.data(), count, h, MotifRegion<T>::sighting_tag(this)), offset};
}

template <typename T>
void pattern::Chunk<T>::classify_motif(int chunk_index, int array_id, ChunkElems size)
{
    if (const auto [motif, offset] = find_motif(size); motif != nullptr)
    {
        motif_candidates().emplace_back(this, motif, offset, chunk_index, array_id, size);
    }
}

template <typename T>
void pattern::Chunk<T>::compress_to_motif(int thr, int chunk_index, int array_id, ChunkElems size)
{
    using ProxyT = ChunkTraits<Chunk>::ProxyType;
    if (const auto [motif, offset] = find_motif(size); motif != nullptr)
    {
        // The geometry pin is the caller's (compress_rank_queue()).
        const SecondValueRef<T> slot = ProxyT::BaseSpec::get_array_second_value(array_id, chunk_index);
        // Inside a region: the readers of an earlier motif state first (compress_motif_candidates()).
        if (read_reclaim::in_pass_scope())
        {
            read_reclaim::wait_for_readers();
        }
        block_clear_motif(&ProxyT::const_slots[array_id][chunk_index], slot, motif, offset, thr);
    }
}

template <typename T>
void pattern::Chunk<T>::compress_motif_candidates(int thr)
{
    auto& candidates = motif_candidates();
    using ProxyT     = ChunkTraits<Chunk>::ProxyType;
    // A pass inside a region (PassScope): other threads may be reading. A reader may still
    // hold the motif pointer of an earlier state of a candidate, loaded before the chunk was
    // materialised; since then another pass may have rewritten the slot (a constant: its
    // second value) and still be in its own grace period, which PassScope waits out only in
    // its destructor, after the claims are released. Switching the pointer back to that motif
    // would let the reader's re-check (motif_offset()) pass with the constant's slot: motif[j]
    // plus a value that was never an offset of it. So the readers in flight end first, once
    // for the batch: every candidate is materialised and claimed now, and a reader that loads
    // its motif pointer after this sees the slot the batch writes (docs/algo_pattern.md,
    // section 6; formal/motif_offset.c, TWO_PASSES).
    if (!candidates.empty() && read_reclaim::in_pass_scope())
    {
        read_reclaim::wait_for_readers();
    }
    // Last chunk first: the next writes take the buffers in order (park_live_chunks()).
    for (const auto& [chunk, motif, offset, chunk_index, array_id, size] : std::views::reverse(candidates))
    {
        // Per-chunk geometry pin, as make_block_compression() for the constants: the
        // buffer goes back to the pool of ITS size (dynamic builds).
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(size.count());
        }
        const SecondValueRef<T> slot = ProxyT::BaseSpec::get_array_second_value(array_id, chunk_index);
        chunk->block_clear_motif(&ProxyT::const_slots[array_id][chunk_index], slot, motif, offset, thr);
        chunk->steal_unmark();
    }
    candidates.clear();
}

template <typename T>
void pattern::Chunk<T>::block_clear_motif(ConstSlot*        const_slot,
                                          SecondValueRef<T> slot,
                                          const T*          motif,
                                          T                 offset,
                                          int               thr_rank)
{
    std::atomic_ref<T>(*slot.slot).store(offset, std::memory_order_release);
    *const_slot = ConstSlot::motif;
    inc_chunk_compress<Chunk>();
    add_chunk_bytes_freed<Chunk>(chunk_buffer_bytes<Chunk, T>(shrink_array::alloc_chunk_count()));
    if constexpr (build_config::threaded)
    {
        T* const old = this->try_mark_const_and_get_old(1, const_cast<T*>(motif)); // NOSONAR(cpp:S859)
        if (old == nullptr) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("block_clear_motif: the CAS from the buffer to the motif failed on a claimed "
                                   "chunk ({})",
                                   static_cast<const void*>(this));
        }
        this->free_block_to_pool(thr_rank, old);
    }
    else
    {
        T* const old  = this->values_;
        this->values_ = const_cast<T*>(motif); // NOSONAR(cpp:S859)
        this->free_values(old);
    }
}

} // namespace shrink_array
