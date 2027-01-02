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

/**
 * @file compress.h
 * @brief The compression pass of a device array (docs/gpu_design.md, section 7): a
 *        materialised chunk whose elements are all one value (same_value) takes that value
 *        as its constant and gives its buffer back to the arena (in the zero variant, only
 *        when that value is T{}; in zero_or_value, when it is T{} or the second value).
 *
 * @details Stage 1, experimental (see chunk_desc.h), from the prototype's compress_warp: one
 *          warp per chunk, grid-stride over the chunks, each lane reading S / warp_size
 *          elements, a ballot deciding. Measured there: 10 GB in 2.9 to 4.1 ms on the GH200
 *          and the MI300A when every chunk folds back (S = 1024: 85% and 102% of the stream
 *          read).
 *
 *          A kernel of its own role (docs/gpu_design.md, section 3): no write kernel runs with
 *          it, so it reads the buffers and writes the descriptors with plain accesses, and it
 *          gives back after DeviceArena::normalise() with no take() meanwhile. The fresh
 *          buffers must be settled before it (Array::compress does so).
 *
 *          Only the elements below n are compared: the tail of the last chunk is never read
 *          (it holds the constant of an earlier materialisation, not necessarily the current
 *          one).
 */

#include <cstdint> // std::int64_t

#include "chunk/device/arena.h"        // ArenaRef
#include "chunk/device/atomics.h"      // fetch_add
#include "chunk/device/chunk_desc.h"   // ChunkDesc, Variant, folds_to, zero_value
#include "chunk/device/packed.h"       // unit_t, units_v, elem_load, unit_of, valid_bits
#include "chunk/device/warp.h"         // ballot, full_warp, lane_id
#include "chunk/internal/same_value.h" // same_value

namespace shrink_array::device::kernels
{

/// @brief What a compression pass counts: the chunks folded back, and those of them whose
///        buffer a phase since the previous pass published (Writer::born).
struct FoldCounts
{
    unsigned long long folded    = 0;
    unsigned long long transient = 0;
};

/// @brief The pass over the chunks [@p c_begin, @p c_end): @p counts receives the chunks
///        folded back and, of them, those @p born marks (a bit per chunk, cleared for every
///        materialised chunk the pass sees; nullptr: not counted). Blocks of a multiple of
///        warp_size threads: every lane of a warp takes the same chunks. @p second:
///        zero_or_value's second value (folds_to), ignored by the other variants; @p only:
///        zero_any's CompressOnly list, ignored by the other variants.
template <typename T, unsigned int S, Variant V>
__global__ void compress_chunks(ChunkDesc<T, V>*                        desc,
                                std::int64_t                            n,
                                ArenaRef<unit_t<T>, slot_units_v<T, S>> arena,
                                T                                       second,
                                FoldOnly<T>                             only,
                                FoldCounts*                             counts,
                                unsigned*                               born,
                                std::int64_t                            c_begin,
                                std::int64_t                            c_end)
{
    const int          lane  = lane_id();
    const std::int64_t warps = static_cast<std::int64_t>(gridDim.x) * (blockDim.x / warp_size);
    const std::int64_t first = (blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x) / warp_size;
    unsigned long long mine  = 0;
    unsigned long long young = 0;
    for (std::int64_t c = c_begin + first; c < c_end; c += warps)
    {
        ChunkDesc<T, V>& d   = desc[c];
        unit_t<T>* const buf = d.buf;
        if (buf == nullptr)
        {
            continue; // uniform per warp
        }
        const std::int64_t valid = (c + 1) * S <= n ? S : n - c * S;
        // zero: the chunk folds only to T{}, so every element is compared with it.
        const T head = V == Variant::zero ? zero_value<T>() : elem_load<T>(buf, 0);
        // zero_or_value: a head that is neither value cannot fold (every lane read it);
        // zero_any: nor one outside the CompressOnly list.
        bool uniform = folds_to<V>(head, second, only);
        if constexpr (is_packed_bit_v<T>)
        {
            // A word per lane, the bits below n only.
            const unsigned head_word = unit_of(head);
            const auto     v         = static_cast<unsigned int>(valid);
            for (unsigned int u = static_cast<unsigned int>(lane); u * 32U < v && uniform; u += warp_size)
            {
                const unsigned m = valid_bits<T>(u, v);
                uniform          = ((buf[u] ^ head_word) & m) == 0;
            }
        }
        else
        {
            for (std::int64_t k = lane; k < valid && uniform; k += warp_size)
            {
                uniform = same_value(buf[k], head);
            }
        }
        const bool folds = ballot(full_warp, !uniform) == 0;
        if constexpr (zero_filled_v<T, S, V>)
        {
            // Back to the arena as zero bytes: the whole buffer for a nonzero constant, else
            // only the tail past n of the last chunk (never compared, whatever was there).
            if (folds)
            {
                const bool         zero = same_value(head, zero_value<T>());
                const std::int64_t from = zero ? valid : 0;
                for (std::int64_t k = from + lane; k < static_cast<std::int64_t>(S); k += warp_size)
                {
                    buf[k] = T{};
                }
            }
        }
        if (lane == 0)
        {
            const unsigned bit = 1U << (c & 31);
            const bool     was = born != nullptr && (fetch_and(born + (c >> 5), ~bit) & bit) != 0;
            if (folds)
            {
                if constexpr (V != Variant::zero)
                {
                    d.constant = head;
                }
                d.buf = nullptr;
                arena.give_back(buf);
                ++mine;
                young += was ? 1 : 0;
            }
        }
    }
    if (lane == 0 && mine != 0)
    {
        fetch_add(&counts->folded, mine);
        if (young != 0)
        {
            fetch_add(&counts->transient, young);
        }
    }
}

} // namespace shrink_array::device::kernels
