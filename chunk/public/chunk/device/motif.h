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

/**
 * @file motif.h
 * @brief The pattern variant's compression pass (docs/gpu_design.md 8.4): a materialised chunk
 *        that is one value folds back to it, as in zero_any; one that is a known motif plus an
 *        offset becomes a motif chunk (no buffer); the others are recorded as candidates, from
 *        which the host admits the motifs at least two chunks share.
 *
 * @details Stage 4, experimental (see chunk_desc.h). A motif is normalised: element e of a chunk
 *          is motif[e] + offset with motif[0] = 0, so the offset is the chunk's element 0 and
 *          motif[e] = chunk[e] - chunk[0] (wrapping, on the unsigned type of the same width).
 *          The array keeps a table of motifs on the device (Array::max_motifs entries of S
 *          elements) and their hashes; a pass compares a chunk with the entries of its hash only,
 *          element by element (a collision costs a comparison, never a wrong value).
 *
 *          Admission (Array::compress_end): the candidates of a pass, (chunk, hash), are copied
 *          to the host and grouped by hash; a hash that two chunks or more share is admitted --
 *          the CPU's rule, "a motif is admitted at its second occurrence, by another chunk"
 *          (algo_pattern.md 3) -- its first chunk normalised into the table (make_motif), then
 *          the chunks of the admitted hashes compared again (apply_motifs). A connectivity
 *          written once is compressed by the pass that follows it. A chunk seen alone stays a
 *          candidate and is hashed again at the next pass (a full read of the chunk: the cost of
 *          the pattern variant on data without motifs, which zero_any's scan stops early on).
 *
 *          Kernels of their own role, between phases, as compress_chunks: plain accesses.
 */

#include <cstdint>     // std::int64_t, std::uint64_t
#include <type_traits> // std::make_unsigned_t

#include "chunk/device/arena.h"        // ArenaRef
#include "chunk/device/atomics.h"      // fetch_add
#include "chunk/device/chunk_desc.h"   // ChunkDesc, Variant
#include "chunk/device/warp.h"         // ballot, full_warp, lane_id, shuffle, warp_size
#include "chunk/internal/same_value.h" // same_value

namespace shrink_array::device
{

/// @brief The motif table as a kernel sees it: @p count entries of S elements, their hashes.
template <typename T>
struct MotifTable
{
    const T*                  motifs = nullptr; ///< entry k: motifs[k * S, (k + 1) * S)
    const unsigned long long* hashes = nullptr;
    int                       count  = 0;
};

/// @brief Where the pass records the chunks that are no known motif: (chunk, hash) pairs.
struct MotifCandidates
{
    std::int64_t*       chunk    = nullptr;
    unsigned long long* hash     = nullptr;
    unsigned long long* count    = nullptr; ///< past capacity: the extra ones are not recorded
    unsigned long long  capacity = 0;
};

namespace motif_detail
{

/// @brief Element e of a chunk normalised against its element 0: chunk[e] - chunk[0], wrapping.
template <typename T>
[[nodiscard]] __device__ inline T normalised(T value, T head) noexcept
{
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(value) - static_cast<U>(head)));
}

/// @brief SplitMix64's finaliser: a mix of @p x where every input bit moves every output bit.
[[nodiscard]] __device__ inline unsigned long long mix64(unsigned long long x) noexcept
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/// @brief The hash of a normalised chunk, the same on every lane of the warp: the sum over e of
///        mix64(normalised[e] + e * golden) -- order-sensitive through e, summed by a butterfly.
template <typename T, unsigned int S>
[[nodiscard]] __device__ unsigned long long motif_hash(const T* buf, T head, int lane) noexcept
{
    using U                = std::make_unsigned_t<T>;
    unsigned long long sum = 0;
    for (unsigned int e = static_cast<unsigned int>(lane); e < S; e += warp_size)
    {
        const auto v = static_cast<unsigned long long>(static_cast<U>(normalised(buf[e], head)));
        sum += mix64(v + static_cast<unsigned long long>(e) * 0x9e3779b97f4a7c15ULL);
    }
    for (int off = warp_size / 2; off > 0; off /= 2)
    {
        sum += shuffle(full_warp, sum, lane ^ off);
    }
    return sum;
}

/// @brief Whether the chunk at @p buf is entry @p motif plus its element 0 (every lane calls it).
template <typename T, unsigned int S>
[[nodiscard]] __device__ bool matches(const T* buf, T head, const T* motif, int lane) noexcept
{
    bool same = true;
    for (unsigned int e = static_cast<unsigned int>(lane); e < S && same; e += warp_size)
    {
        same = same_value(normalised(buf[e], head), motif[e]);
    }
    return ballot(full_warp, !same) == 0;
}

/// @brief The table entry chunk @p buf matches, or nullptr: the entries of hash @p h compared.
template <typename T, unsigned int S>
[[nodiscard]] __device__ const T*
find_motif(const T* buf, T head, unsigned long long h, const MotifTable<T>& table, int lane) noexcept
{
    for (int k = 0; k < table.count; ++k)
    {
        if (table.hashes[k] == h)
        {
            const T* const motif = table.motifs + static_cast<std::int64_t>(k) * S;
            if (matches<T, S>(buf, head, motif, lane))
            {
                return motif;
            }
        }
    }
    return nullptr;
}

/// @brief Chunk @p d becomes a motif chunk of @p motif and offset @p head; its buffer goes back
///        to the arena. Lane 0 only.
template <typename T, unsigned int S>
__device__ void to_motif(ChunkDesc<T, Variant::pattern>& d, T* buf, const T* motif, T head, const ArenaRef<T, S>& arena) noexcept
{
    d.constant = head;
    d.motif    = motif;
    d.buf      = nullptr;
    arena.give_back(buf);
}

} // namespace motif_detail

namespace kernels
{

/**
 * @brief The pattern variant's pass: one warp per chunk, grid-stride, as compress_chunks. A
 *        uniform materialised chunk folds back to its value (its motif cleared); a whole one
 *        that matches a table entry becomes a motif chunk; any other whole one is a candidate.
 *        @p folded: chunks that gave their buffer back, either way. The last chunk, partial,
 *        only folds (its tail holds an earlier pre-fill).
 */
template <typename T, unsigned int S>
__global__ void compress_pattern(ChunkDesc<T, Variant::pattern>* desc,
                                 std::int64_t                    n,
                                 ArenaRef<T, S>                  arena,
                                 MotifTable<T>                   table,
                                 MotifCandidates                 cand,
                                 unsigned long long*             folded)
{
    const std::int64_t n_chunks = (n + S - 1) / S;
    const int          lane     = lane_id();
    const std::int64_t warps    = static_cast<std::int64_t>(gridDim.x) * (blockDim.x / warp_size);
    const std::int64_t first    = (blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x) / warp_size;
    unsigned long long mine     = 0;
    for (std::int64_t c = first; c < n_chunks; c += warps)
    {
        ChunkDesc<T, Variant::pattern>& d   = desc[c];
        T* const                        buf = d.buf;
        if (buf == nullptr)
        {
            continue; // uniform per warp
        }
        const std::int64_t valid   = (c + 1) * S <= n ? S : n - c * S;
        const T            head    = buf[0];
        bool               uniform = true;
        for (std::int64_t k = lane; k < valid && uniform; k += warp_size)
        {
            uniform = same_value(buf[k], head);
        }
        if (ballot(full_warp, !uniform) == 0)
        {
            if (lane == 0)
            {
                d.constant = head;
                d.motif    = nullptr;
                d.buf      = nullptr;
                arena.give_back(buf);
                ++mine;
            }
            continue;
        }
        if (valid != S)
        {
            continue;
        }
        const unsigned long long h     = motif_detail::motif_hash<T, S>(buf, head, lane);
        const T* const           motif = motif_detail::find_motif<T, S>(buf, head, h, table, lane);
        if (lane == 0)
        {
            if (motif != nullptr)
            {
                motif_detail::to_motif(d, buf, motif, head, arena);
                ++mine;
            }
            else
            {
                const unsigned long long k = fetch_add(cand.count, 1ULL);
                if (k < cand.capacity)
                {
                    cand.chunk[k] = c;
                    cand.hash[k]  = h;
                }
            }
        }
    }
    if (lane == 0 && mine != 0)
    {
        fetch_add(folded, mine);
    }
}

/// @brief Table entry @p out: chunk @p c normalised (its buffer, materialised and whole). One block.
template <typename T, unsigned int S>
__global__ void make_motif(const ChunkDesc<T, Variant::pattern>* desc, std::int64_t c, T* out)
{
    const T* const buf  = desc[c].buf;
    const T        head = buf[0];
    for (unsigned int e = threadIdx.x; e < S; e += blockDim.x)
    {
        out[e] = motif_detail::normalised(buf[e], head);
    }
}

/// @brief The chunks of @p chunks (candidates of admitted hashes) that match a table entry
///        become motif chunks: one warp per chunk. @p folded: those that did.
template <typename T, unsigned int S>
__global__ void apply_motifs(ChunkDesc<T, Variant::pattern>* desc,
                             ArenaRef<T, S>                  arena,
                             MotifTable<T>                   table,
                             const std::int64_t*             chunks,
                             const unsigned long long*       hashes,
                             unsigned long long              count,
                             unsigned long long*             folded)
{
    const int                lane  = lane_id();
    const unsigned long long warps = static_cast<unsigned long long>(gridDim.x) * (blockDim.x / warp_size);
    const unsigned long long first =
        (blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x) / warp_size;
    unsigned long long mine = 0;
    for (unsigned long long k = first; k < count; k += warps)
    {
        ChunkDesc<T, Variant::pattern>& d   = desc[chunks[k]];
        T* const                        buf = d.buf;
        const T                         head  = buf[0];
        const T* const                  motif = motif_detail::find_motif<T, S>(buf, head, hashes[k], table, lane);
        if (lane == 0 && motif != nullptr)
        {
            motif_detail::to_motif(d, buf, motif, head, arena);
            ++mine;
        }
    }
    if (lane == 0 && mine != 0)
    {
        fetch_add(folded, mine);
    }
}

} // namespace kernels

} // namespace shrink_array::device
