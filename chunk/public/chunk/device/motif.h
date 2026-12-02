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
 *        offset becomes a motif chunk (no buffer); the others go into a set of hashes on the
 *        device, and a hash two chunks share is recorded once, for the host to admit.
 *
 * @details Stage 4, experimental (see chunk_desc.h). A motif is normalised: element e of a chunk
 *          is motif[e] + offset with motif[0] = 0, so the offset is the chunk's element 0 and
 *          motif[e] = chunk[e] - chunk[0] (wrapping, on the unsigned type of the same width).
 *          The array keeps a table of motifs on the device (Array::max_motifs entries of S
 *          elements) and their hashes; a pass compares a chunk with the entries of its hash only,
 *          element by element (a collision costs a comparison, never a wrong value).
 *
 *          Admission (Array::compress_end): a chunk that no table entry matches inserts its hash
 *          into the pass's set (open addressing, linear probing, MotifRepeats); the chunk that
 *          finds its hash there already records (chunk, hash) once per hash -- the CPU's rule,
 *          "a motif is admitted at its second occurrence, by another chunk" (algo_pattern.md 3).
 *          The host reads the count of those repeats, and only when there are some, the
 *          repeats themselves (one per shape: a few); each new hash is admitted (make_motif
 *          normalises its chunk into the table), then the pass runs again and matches every
 *          chunk against the new entries. A connectivity written once is compressed by the
 *          compress() that follows it, in two passes. On data without motifs a pass costs one
 *          read of every whole materialised chunk (the hash: about the bandwidth of the device)
 *          and one atomic per chunk, and the host copies one counter: the host's sort of every
 *          candidate the prototype first had cost more than the pass (GH200, 2^20 chunks of
 *          random ints: 5.7 ms against zero_any's 0.23). A set too full for a hash (past
 *          repeat_probes slots) leaves it out: its chunks wait for the next pass.
 *
 *          Kernels of their own role, between phases, as compress_chunks: plain accesses.
 */

#include <cstdint>     // std::int64_t, std::uint64_t
#include <type_traits> // std::make_unsigned_t

#include "chunk/device/arena.h"        // ArenaRef
#include "chunk/device/atomics.h"      // cas, fetch_add, load
#include "chunk/device/chunk_desc.h"   // ChunkDesc, Variant
#include "chunk/device/packed.h"       // slot_units_v
#include "chunk/device/warp.h"         // ballot, full_warp, lane_id, shuffle, warp_size
#include "chunk/internal/same_value.h" // same_value
#include "chunk/internal/wrapping.h"   // internal::wrapping_sub (normalised)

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

/// @brief The pass's set of hashes, and the chunks whose hash an earlier chunk of the pass had
///        (one per hash): (chunk, hash) pairs.
struct MotifRepeats
{
    /// The set: a power of two of slots, zeroed before the pass; a slot holds a hash with its
    /// bit 0 cleared (0 stays empty), its bit 0 set once that hash's repeat is recorded.
    unsigned long long* seen      = nullptr;
    unsigned long long  seen_mask = 0; ///< slots - 1
    std::int64_t*       chunk     = nullptr;
    unsigned long long* hash      = nullptr;
    unsigned long long* count     = nullptr; ///< past capacity: the extra ones are not recorded
    unsigned long long  capacity  = 0;
};

/// Slots a hash probes in MotifRepeats::seen before it is left out of the pass.
inline constexpr int repeat_probes = 32;

namespace motif_detail
{

/// @brief Element e of a chunk normalised against its element 0: chunk[e] - chunk[0], wrapping.
template <typename T>
[[nodiscard]] __device__ inline T normalised(T value, T head) noexcept
{
    return internal::wrapping_sub(value, head);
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
__device__ void
to_motif(ChunkDesc<T, Variant::pattern>& d, T* buf, const T* motif, T head, const ArenaRef<T, S>& arena) noexcept
{
    d.constant = head;
    d.motif    = motif;
    d.buf      = nullptr;
    arena.give_back(buf);
}

/// @brief Hash @p h of chunk @p c into the pass's set: records (c, h) if another chunk of the
///        pass had it first and no chunk has recorded it yet. Lane 0 only.
__device__ inline void note_shape(const MotifRepeats& rep, std::int64_t c, unsigned long long h) noexcept
{
    const unsigned long long key  = (h & ~1ULL) != 0 ? h & ~1ULL : 2ULL;
    unsigned long long       slot = key & rep.seen_mask;
    for (int probe = 0; probe < repeat_probes; ++probe, slot = (slot + 1) & rep.seen_mask)
    {
        // A load first: the chunks of one shape (a connectivity: every chunk) all reach the
        // same slot, and a CAS each serialised them there (MI300A, 2^20 chunks: 18 ms).
        unsigned long long found = load(&rep.seen[slot]);
        if (found == (key | 1ULL))
        {
            return; // recorded already
        }
        if (found == 0)
        {
            found = cas(&rep.seen[slot], 0ULL, key);
        }
        if (found == 0)
        {
            return; // the first of its shape in this pass
        }
        if ((found & ~1ULL) != key)
        {
            continue;
        }
        // A repeat: the first one to set bit 0 records it.
        while ((found & 1ULL) == 0)
        {
            const unsigned long long now = cas(&rep.seen[slot], found, found | 1ULL);
            if (now == found)
            {
                const unsigned long long k = fetch_add(rep.count, 1ULL);
                if (k < rep.capacity)
                {
                    rep.chunk[k] = c;
                    rep.hash[k]  = h;
                }
                return;
            }
            found = now;
        }
        return; // recorded already
    }
}

} // namespace motif_detail

namespace kernels
{

/**
 * @brief The pattern variant's pass: one warp per chunk, grid-stride, as compress_chunks. A
 *        uniform materialised chunk folds back to its value (its motif cleared); a whole one
 *        that matches a table entry becomes a motif chunk; any other whole one goes into the
 *        set of hashes (note_shape).
 *        @p folded: chunks that gave their buffer back, either way. The last chunk, partial,
 *        only folds (its tail holds an earlier pre-fill).
 */
template <typename T, unsigned int S>
__global__ void compress_pattern(ChunkDesc<T, Variant::pattern>* desc,
                                 std::int64_t                    n,
                                 ArenaRef<T, slot_units_v<T, S>> arena,
                                 MotifTable<T>                   table,
                                 MotifRepeats                    rep,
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
                motif_detail::note_shape(rep, c, h);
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

/// @brief The hashes of the table's first @p count entries (Array::assign: motifs that came
///        from a state): one warp per entry, as the pass hashes a chunk (an entry is normalised).
template <typename T, unsigned int S>
__global__ void hash_motifs(const T* motifs, int count, unsigned long long* hashes)
{
    const int k = static_cast<int>(blockIdx.x);
    if (k >= count)
    {
        return; // uniform per warp (one warp per block)
    }
    const unsigned long long h =
        motif_detail::motif_hash<T, S>(motifs + static_cast<std::int64_t>(k) * S, T{}, lane_id());
    if (lane_id() == 0)
    {
        hashes[k] = h;
    }
}

} // namespace kernels

} // namespace shrink_array::device
