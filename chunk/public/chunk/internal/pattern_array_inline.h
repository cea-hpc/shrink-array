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

#include <vector>  // std::vector (reclaim_motifs' marks)
#include <cstddef> // std::size_t
#include <cstdint> // std::uint32_t, std::uint8_t

#include "chunk/pattern_array.h"         // the class these bodies belong to
#include "chunk/internal/motif_region.h" // pattern::MotifRegion (install_motif)
#include "chunk/internal/const_slot.h"   // ConstSlot::motif (install_motif)
#include "chunk/internal/pmp_chunk.h"    // CHUNK_PMP_IN_PARALLEL_REGION (the reclaims' refusal)

namespace shrink_array
{

// ---------------------------------------------------------------------------
// shrink_array::pattern::Array<T, IntType>
// ---------------------------------------------------------------------------

template <ArrayChunkElement T, typename IntType>
pattern::Array<T, IntType>& pattern::Array<T, IntType>::operator=(Array&& other) noexcept
{
    if (this != &other)
    {
        this->clear();
        this->swap_storage_and_identity(other);
    }
    return *this;
}

template <ArrayChunkElement T, typename IntType>
bool pattern::Array<T, IntType>::install_motif(int chunk_index, const T* elems)
{
    using ChunkT = typename Array::ChunkType; // GCC needs typename: ChunkType is a dependent base's
    auto& chunk  = this->chunk_list_[static_cast<std::size_t>(chunk_index)];
    if (!chunk.is_first_value())
    {
        return false;
    }
    const auto     count = static_cast<std::size_t>(this->chunk_size());
    std::vector<T> motif(count);
    for (std::size_t j = 0; j < count; ++j)
    {
        motif[j] = ChunkT::wrapping_sub(elems[j], elems[0]);
    }
    const T* const entry = MotifRegion<T>::find_or_register(motif.data(), count);
    if (entry == nullptr)
    {
        // The region refused it (no segment left for this size: MotifStats::full). Stored, the
        // null would be read as a buffer of the chunk's own: a fault at the first access.
        return false;
    }
    // The offset first, then the pointer: the order of the compression to come.
    Array::ProxyType::BaseSpec::set(this->array_id_, chunk_index, elems[0]);
    // The type, as block_clear_motif() sets it: left at `first`, a path that rebuilds a
    // constant chunk from its type (init_values_const_val()) would make this chunk the
    // first value, where a motif refuses to be rebuilt.
    Array::ProxyType::const_slots[this->array_id_][chunk_index] = ConstSlot::motif;
    // Never written through: a motif chunk materialises first.
    chunk.values_store(const_cast<T*>(entry)); // NOSONAR(cpp:S859)
    return true;
}

template <ArrayChunkElement T, typename IntType>
std::size_t pattern::Array<T, IntType>::reclaim_second_values()
{
    const std::size_t freed = zero_any::ArrayImpl<Array>::reclaim_second_values();
    if (!CHUNK_PMP_IN_PARALLEL_REGION)
    {
        (void)reclaim_motifs();
    }
    return freed;
}

template <ArrayChunkElement T, typename IntType>
std::size_t pattern::Array<T, IntType>::reclaim_motifs()
{
    using ChunkT = typename Array::ChunkType; // GCC needs typename: ChunkType is a dependent base's
    if (CHUNK_PMP_IN_PARALLEL_REGION)
    {
        // A sequential point (MotifRegion::reclaim_unmarked()): inside a region another
        // thread may write or compress a chunk of a pattern::Array<T> while the mark runs,
        // and a motif missed by the mark would be handed to another. Refused and counted,
        // as zero_any's reclaim_second_values() does (MotifStats::refused_parallel).
        MotifRegion<T>::note_refused_parallel();
        return 0;
    }
    std::vector<std::uint8_t> referenced(MotifRegion<T>::ids_carved() + 1, 0);
    Array::ProxyType::array_registry->for_each_key(
        [&referenced](ArrayKey<ChunkT> arr)
        {
            if (arr == nullptr)
            {
                return;
            }
            const int nc = arr->chunk_count();
            for (int j = 0; j < nc; ++j)
            {
                const std::uint32_t id =
                    MotifRegion<T>::id_of(arr->chunk_ref(static_cast<std::size_t>(j)).values_load());
                if (id != 0 && id < referenced.size())
                {
                    referenced[id] = 1;
                }
            }
        });
    return MotifRegion<T>::reclaim_unmarked(referenced);
}

} // namespace shrink_array
