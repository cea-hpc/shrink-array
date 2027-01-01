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
 * @file block_write.h
 * @brief The chunk-aligned write (docs/gpu_design.md, 7.3 mitigation 2, and
 *        docs/gpu_journal.md, "relaxed publication"): a block of threads writes a(i) = f(i) over a part of one
 *        chunk, with no device-scope acquire or release.
 *
 * @details Stage 1, experimental (see chunk_desc.h), from the prototype
 *          (gpu/proto/zero_any_device.h, block_write_relaxed). Measured there: first write
 *          1.83x a flat write on the GH200, 3.4x on the MI300A (S = 1024), against 2.2x and
 *          15x with the acquire/release publication.
 *
 *          Writer::write, called by every thread of a block for chunk c and [lo, hi):
 *          - The descriptor is loaded relaxed. A buffer of an earlier kernel (settled) was
 *            ordered by the kernel boundary: the block writes into it.
 *          - A compressed chunk: the block votes; if every value written is the constant,
 *            nothing happens. Otherwise it takes a buffer from the arena. A block that
 *            covers the whole chunk fills it (values, constant elsewhere) and publishes it
 *            by a relaxed CAS. A part of the chunk: it publishes the unfilled buffer tagged
 *            fresh, then writes its elements only.
 *          - A fresh buffer (published by another block of the same kernel, or of an earlier
 *            one not settled yet): the block writes its elements and sets their bits in the
 *            buffer's `written` bitmap, behind its elements in the arena slot (packed.h,
 *            mark_units_v; Bit: the chunk's words of a table), one relaxed atomic or per 32
 *            elements. A compressed chunk holds no bits: an array of 2^27 doubles saved
 *            16 MB at the end of kokkos_shrink_bench (zero_any, S = 1024).
 *          - Writer::assign over a chunk whose constant is zero bytes (zero_filled_v): the arena's
 *            free buffers are kept of zero bytes, so the buffer it publishes (zeroed_tag) reads
 *            the constant wherever nothing was written, and its writes set no bit -- unless the
 *            chunk appended in the phase (replay_appends needs to see a write after an append).
 *          - After the kernel, settle_fresh puts the constant where no bit is set, clears the
 *            bitmap and removes the tag. Read kernels never see a tag.
 *
 *          The blocks of one kernel write disjoint elements (the caller's contract: no
 *          element written twice in a kernel), so nothing has to order one block's stores
 *          before another's; the kernel boundary orders them for the readers.
 *
 *          Arena exhausted: the block writes nothing in that chunk and records its span; the
 *          host grows the arena and writes the span again with the same f (Array::finish:
 *          f must be a function of i, the same in both passes). A lost CAS (two blocks on
 *          one compressed chunk) parks the loser's buffer in its warp's spare slot, which the
 *          warp's next materialisation reuses (the one it evicts goes to a lost list); the
 *          host gives both back.
 *
 *          Writer::assign, from any thread (docs/gpu_assign.md): the same fresh buffers and
 *          bitmap, one element at a time, no vote, no wait; the arena exhausted, the value goes
 *          to the append-buffer, which Array::finish() replays (the last append of each
 *          element, unless a direct write came after it).
 */

#include <bit>     // std::countr_zero (Writer::log2_s)
#include <cstdint> // std::int64_t
#include <cstdlib> // std::abort (Writer::assign / load called on the host)

#include "chunk/device/arena.h"   // ArenaRef
#include "chunk/device/atomics.h" // backoff, cas_ptr, exchange_ptr, fetch_add, fetch_or, load, load_ptr
#include "chunk/device/packed.h" // unit_t, units_v, mark_units_v, slot_units_v, elem_load, elem_store, warp_store, unit_of
#include "chunk/device/chunk_desc.h" // ChunkDesc, Variant, constant_of, unwritten_of, folds_to, busy_mark, is_fresh, tag_fresh, untag
#include "chunk/device/warp.h" // ballot, group_by_key, lane_id, global_warp_id, active_lanes, shuffle_ptr, sync_lanes
#include "chunk/internal/host_device.h" // CHUNK_HD
#include "chunk/internal/same_value.h"  // same_value

namespace shrink_array::device
{

/// @brief A part [lo, hi) of chunk c that a block could not write (arena exhausted), in one
///        word: the failed-span list holds two per chunk, 8 bytes each instead of 24.
///        Writer::span_of() packs it and Writer::span_bounds() unpacks it: lo - c * S and
///        hi - lo - 1 in log2(S) bits each, c in the 64 - 2 log2(S) bits above (2^32 chunks
///        at S = 65536, 2^54 at S = 32).
struct Span
{
    unsigned long long word;
};

/// @brief The device-side counters of the write path, read back by the host.
struct WriteCounters
{
    unsigned long long n_lost;     ///< entries of the lost list (past its capacity: an error)
    unsigned long long n_failed;   ///< entries of the failed-span list (past its capacity: spans lost)
    unsigned long long cas_lost;   ///< publications that lost their CAS
    unsigned long long n_append;   ///< entries of the append-buffer (past its capacity: writes lost)
    unsigned long long claim_wait; ///< assign() calls that waited for another thread's claim
    unsigned long long claim_spin; ///< waits given up at the bound (the write was appended)
    /// Fresh buffers the phase published, their chunks in Writer::fresh_list (past its capacity:
    /// the settle scans every chunk). finish() settles only when nonzero.
    unsigned long long fresh;
};

/// Polls of a claimed descriptor before an assign() gives up and appends (docs/gpu_assign.md
/// 3.3): far beyond a claim's duration (three device-scope atomics, no pre-fill); what it
/// bounds is a claim held by a lane of the same AMD wavefront on a divergent path, which cannot
/// progress while this lane polls. 2^14 polls (about 1 ms) gave up on 0.3% of the waits on the
/// MI300A, where those atomics are slow: 2^16, the prototype's bound.
inline constexpr unsigned int claim_spin_max = 1U << 16;

/**
 * @brief What a write kernel gets of an array: trivially copyable, passed by value.
 * @tparam T element type, trivially copyable
 * @tparam S chunk size, a power of two, a multiple of 32
 * @tparam V the variant (chunk_desc.h)
 */
template <typename T, unsigned int S, Variant V = Variant::zero_any>
struct Writer
{
    static_assert(S >= 32 && (S & (S - 1)) == 0, "Writer: S is a power of two, 32 at least");
    static_assert(S <= (1U << 20), "Writer: S at most 2^20 (a Span keeps 24 bits for the chunk)");

    /// Words of the `written` bitmap per chunk.
    static constexpr unsigned int words = S / 32;

    /// Words per chunk of the Array's `written` table: Bit only (packed.h, mark_units_v);
    /// the other types keep a buffer's bits behind its elements (bits_of).
    static constexpr unsigned int table_words = mark_units_v<T, S> == 0 ? words : 0;

    /// log2(S): the bits of a Span's offset and length.
    static constexpr unsigned int log2_s = static_cast<unsigned int>(std::countr_zero(S));

    /// @brief The Span of [@p lo, @p hi) in chunk @p c: c * S <= lo < hi <= (c + 1) * S.
    [[nodiscard]] __host__ __device__ static Span span_of(std::int64_t c, std::int64_t lo, std::int64_t hi) noexcept
    {
        const auto off = static_cast<unsigned long long>(lo - (c * S));
        const auto len = static_cast<unsigned long long>(hi - lo - 1);
        return Span{(static_cast<unsigned long long>(c) << (2 * log2_s)) | (off << log2_s) | len};
    }

    /// @brief The chunk and the bounds a Span of span_of() holds.
    __host__ __device__ static void span_bounds(Span s, std::int64_t& c, std::int64_t& lo, std::int64_t& hi) noexcept
    {
        constexpr unsigned long long mask = S - 1ULL;
        c                                 = static_cast<std::int64_t>(s.word >> (2 * log2_s));
        lo                                = (c * S) + static_cast<std::int64_t>((s.word >> log2_s) & mask);
        hi                                = lo + static_cast<std::int64_t>(s.word & mask) + 1;
    }

    /// @brief Words of `appended` for @p chunks chunks (one at least).
    [[nodiscard]] __host__ __device__ static constexpr std::size_t note_words(std::size_t chunks) noexcept
    {
        return (chunks + 15) / 16 + 1;
    }

    /// @brief The largest count of failed spans an append_index entry holds above @p index_bits bits.
    [[nodiscard]] __host__ __device__ static constexpr unsigned long long max_spans(unsigned index_bits) noexcept
    {
        return index_bits >= 63 ? 0 : index_bits <= 31 ? 0xFFFFFFFFULL : (1ULL << (63 - index_bits)) - 1;
    }

    /// The unit of a buffer (packed.h): T, or a word of 32 elements for Bit.
    using P = unit_t<T>;

    /// @brief The `written` bits of chunk @p c, whose buffer (untagged) is @p p: behind its
    ///        elements, or for Bit the chunk's words of the table.
    [[nodiscard]] __host__ __device__ unsigned* bits_of(std::int64_t c, P* p) const noexcept
    {
        if constexpr (table_words != 0)
        {
            (void)p;
            return written + (c * words);
        }
        else
        {
            (void)c;
            return reinterpret_cast<unsigned*>(p + units_v<T, S>);
        }
    }

    ChunkDesc<T, V>*                desc = nullptr;
    std::int64_t                    n    = 0;
    ArenaRef<P, slot_units_v<T, S>> arena{};
    unsigned*          written = nullptr; ///< Bit: words per chunk, one bit per element (table_words); else unused
    P**                lost    = nullptr; ///< buffers of lost CAS
    unsigned long long lost_capacity   = 0;
    Span*              failed          = nullptr; ///< spans not written (arena exhausted)
    unsigned long long failed_capacity = 0;
    WriteCounters*     counters        = nullptr;
    P**                spare           = nullptr; ///< a parked buffer per slot (slot: the warp, see park)
    unsigned long long spare_slots     = 0;       ///< a power of two
    std::int64_t*      append_index    = nullptr; ///< append-buffer: element indices (append())
    T*                 append_value    = nullptr; ///< append-buffer: values
    unsigned long long append_capacity = 0;
    unsigned           index_bits      = 63;      ///< of an append_index entry: the index, the failed spans above
    std::int64_t*      fresh_list      = nullptr; ///< the chunks of the fresh publications, in order
    unsigned long long fresh_capacity  = 0;
    /// Two bits per chunk (chunk_notes()): an element of it was appended in this phase
    /// (note_append, set before the entry), a span of it failed (note_failed); cleared by the
    /// replay and before the spans are written again. Only those chunks append their constant
    /// and mark every write; only the first kind looks the append-buffer up (load_device).
    unsigned*                 appended    = nullptr;
    static constexpr unsigned note_append = 1U;
    static constexpr unsigned note_failed = 2U;
    /// A bit per chunk set when settle publishes its fresh buffer, read and cleared by the
    /// compression pass: the chunks a compress() folds back right after the phases that
    /// materialised them (Array::transient_chunks). nullptr: not followed (pattern).
    unsigned* born = nullptr;
    /// zero_or_value: the array's second value (T{} while none is declared), the only value
    /// other than T{} a whole-chunk write folds to (fold_whole); the other variants ignore it.
    T second{};
    /// zero_any: the array's CompressOnly list (FoldOnly, in device memory), the values other
    /// than T{} a whole-chunk write folds to; list nullptr: any. The other variants ignore it.
    FoldOnly<T> only{};

    /**
     * @brief a(i) = v, from any thread of a write kernel (docs/gpu_assign.md): no
     *        device-scope acquire or release, no wait. A buffer of an earlier kernel: a
     *        store. A compressed chunk: nothing if v is its constant, else a buffer published
     *        empty and tagged fresh by a relaxed CAS. A fresh buffer: the element, then its bit
     *        in `written`. The arena exhausted: the append-buffer, replayed by
     *        Array::finish().
     * @details CHUNK_HD so that a `__host__ __device__` lambda (KOKKOS_LAMBDA) calls it; its
     *          body exists in device code only, a host call aborts. Not a branch inside the
     *          caller's lambda: a lambda whose device body differs from its host one under
     *          KOKKOS_IF_ON_DEVICE failed to launch (Kokkos 5.3, nvcc 13.1: "invalid resource
     *          handle").
     */
    CHUNK_HD void assign(std::int64_t i, T v) const noexcept;

    /// @brief a(i) in a write kernel (for `a(i) += v`): the constant of a compressed chunk, an
    ///        unwritten element of a fresh buffer included. What this thread wrote, or a thread
    ///        of its block before a __syncthreads(), it reads back -- an append included: once
    ///        the arena has run out in the kernel, an element that would read the constant is
    ///        looked up in the append-buffer first, from its end (slow, until finish()).
    [[nodiscard]] CHUNK_HD T load(std::int64_t i) const noexcept;

    /**
     * @brief a(i) = f(i) for every i of [@p lo, @p hi), a part of chunk @p c; called by every
     *        thread of a block of @p BLOCK threads. f: `T operator()(std::int64_t) const`.
     * @details S % BLOCK == 0 and BLOCK % warp_size == 0. Uses shared memory and
     *          __syncthreads: a block calls it with the same (c, lo, hi).
     */
    template <int BLOCK, typename F>
    __device__ void write(std::int64_t c, std::int64_t lo, std::int64_t hi, const F& f) const noexcept;

  private:
    template <int BLOCK>
    [[nodiscard]] __device__ bool
    fold_whole(ChunkDesc<T, V>& d, std::int64_t base, std::int64_t valid_hi, const T* new_vals) const noexcept;
    __device__ void            assign_device(std::int64_t i, T v) const noexcept;
    [[nodiscard]] __device__ T load_device(std::int64_t i) const noexcept;
    template <int BLOCK>
    __device__ void
    write_marked(P* buf, std::int64_t c, std::int64_t lo, std::int64_t hi, const T* new_vals) const noexcept;
    template <int BLOCK>
    __device__ void
    write_plain(P* buf, std::int64_t c, std::int64_t lo, std::int64_t hi, const T* new_vals) const noexcept;
    __device__ P**                    spare_slot() const noexcept;
    __device__ P*                     take_buffer(std::int64_t c) const noexcept;
    __device__ void                   park(P* buf) const noexcept;
    __device__ void                   fail(std::int64_t c, std::int64_t lo, std::int64_t hi) const noexcept;
    __device__ P*                     publish(std::int64_t c, ChunkDesc<T, V>& d) const noexcept;
    __device__ P*                     wait_claim(ChunkDesc<T, V>& d, P* found) const noexcept;
    __device__ P*                     materialise_grouped(std::int64_t c, ChunkDesc<T, V>& d, P* seen) const noexcept;
    __device__ void                   append(std::int64_t i, T v) const noexcept;
    __device__ void                   mark_written(std::int64_t c, P* p, unsigned int e) const noexcept;
    __device__ void                   note_fresh(std::int64_t c) const noexcept;
    [[nodiscard]] __device__ T        appended_or(std::int64_t i, T otherwise) const noexcept;
    __device__ void                   note(std::int64_t c, unsigned what) const noexcept;
    [[nodiscard]] __device__ unsigned chunk_notes(std::int64_t c) const noexcept;
};

namespace kernels
{

/// @brief a(i) = f(i) for i in [lo, hi): one block per chunk, grid-stride over the chunks.
template <int BLOCK, typename T, unsigned int S, Variant V, typename F>
__global__ void __launch_bounds__(BLOCK) for_each_chunk(Writer<T, S, V> w, std::int64_t lo, std::int64_t hi, F f)
{
    const std::int64_t first = lo / S;
    const std::int64_t last  = (hi + S - 1) / S;
    for (std::int64_t c = first + blockIdx.x; c < last; c += gridDim.x)
    {
        const std::int64_t clo = c * S > lo ? c * S : lo;
        const std::int64_t chi = (c + 1) * S < hi ? (c + 1) * S : hi;
        w.template write<BLOCK>(c, clo, chi, f);
    }
}

/// @brief The spans of @p spans written again (after the arena grew): one block per span.
template <int BLOCK, typename T, unsigned int S, Variant V, typename F>
__global__ void __launch_bounds__(BLOCK) rewrite_spans(Writer<T, S, V> w, const Span* spans, unsigned long long n, F f)
{
    for (unsigned long long k = blockIdx.x; k < n; k += gridDim.x)
    {
        std::int64_t c  = 0;
        std::int64_t lo = 0;
        std::int64_t hi = 0;
        Writer<T, S, V>::span_bounds(spans[k], c, lo, hi);
        w.template write<BLOCK>(c, lo, hi, f);
    }
}

/// @brief Chunk @p c, if its buffer is fresh: the constant where no bit is set, the bitmap
///        cleared, the tag removed. Every lane of a warp calls it with the same c.
template <typename T, unsigned int S, Variant V>
__device__ void settle_chunk(const Writer<T, S, V>& w, std::int64_t c, int lane)
{
    using P              = unit_t<T>;
    ChunkDesc<T, V>& d   = w.desc[c];
    P* const         buf = d.buf;
    if (!is_fresh(buf))
    {
        return; // uniform per warp
    }
    P* const        p        = untag(buf);
    const T         constant = constant_of(d);
    unsigned* const bits     = w.bits_of(c, p);
    if (is_zeroed(buf))
    {
        // Zero bytes where nothing was written: the constant already (uniform per warp).
    }
    else if constexpr (is_packed_bit_v<T>)
    {
        // A word of the buffer per word of the bitmap: the written bits kept, the constant elsewhere.
        const unsigned fill = unit_of(constant);
        for (unsigned int u = static_cast<unsigned int>(lane); u < units_v<T, S>; u += warp_size)
        {
            p[u] = (p[u] & bits[u]) | (fill & ~bits[u]);
        }
    }
    else
    {
        for (unsigned int e = static_cast<unsigned int>(lane); e < S; e += warp_size)
        {
            if (((bits[e >> 5] >> (e & 31)) & 1U) == 0)
            {
                if constexpr (V == Variant::pattern)
                {
                    p[e] = unwritten_of(d, e); // a motif chunk's element (its motif stays in d until the pass)
                }
                else
                {
                    p[e] = constant;
                }
            }
        }
    }
    sync_lanes(full_warp); // every lane has read the bitmap
    for (unsigned int k = static_cast<unsigned int>(lane); k < Writer<T, S, V>::words; k += warp_size)
    {
        bits[k] = 0;
    }
    if (lane == 0)
    {
        d.buf = p;
        if (w.born != nullptr)
        {
            (void)fetch_or(w.born + (c >> 5), 1U << (c & 31));
        }
    }
}

/// @brief Every fresh buffer of the array, found by a scan of the descriptors: one warp per
///        chunk, grid-stride (the fresh list overflowed, or the count is not known here).
template <typename T, unsigned int S, Variant V>
__global__ void settle_fresh(Writer<T, S, V> w, std::int64_t n_chunks)
{
    const int          lane  = lane_id();
    const std::int64_t warps = static_cast<std::int64_t>(gridDim.x) * (blockDim.x / warp_size);
    const std::int64_t first = (blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x) / warp_size;
    for (std::int64_t c = first; c < n_chunks; c += warps)
    {
        settle_chunk(w, c, lane);
    }
}

/// @brief The fresh buffers of the fresh list's first @p count entries: one warp per entry.
template <typename T, unsigned int S, Variant V>
__global__ void settle_listed(Writer<T, S, V> w, unsigned long long count)
{
    const int                lane  = lane_id();
    const unsigned long long warps = static_cast<unsigned long long>(gridDim.x) * (blockDim.x / warp_size);
    const unsigned long long first =
        (blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x) / warp_size;
    for (unsigned long long k = first; k < count; k += warps)
    {
        settle_chunk(w, w.fresh_list[k], lane);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        // The list emptied for the next phase, here and not by a memset after the launch (a
        // blocking call of about 13 us on the MI300A, five per phase of kokkos_shrink_bench).
        // No note_fresh() runs in this kernel; the next phase's kernels come after it.
        w.counters->fresh = 0;
    }
}

/// @brief Arrays whose fresh lists settle_listed_all settles in one launch (finish_all()).
inline constexpr int settle_batch_max = 16;

/// @brief Where each array's entries start in settle_listed_all's sequence of warps:
///        first[j] for array j, first[n] the total.
struct SettleBatch
{
    unsigned long long first[settle_batch_max + 1];
};

/// @brief settle_listed for several arrays (@p w, one Writer each) in one launch: the
///        entries of array j are warps [batch.first[j], batch.first[j + 1]) of the sequence;
///        an array with no entry is left alone (its fresh count included).
template <typename... W>
__global__ void settle_listed_all(SettleBatch batch, W... w)
{
    constexpr int            n     = static_cast<int>(sizeof...(W));
    const int                lane  = lane_id();
    const unsigned long long warps = static_cast<unsigned long long>(gridDim.x) * (blockDim.x / warp_size);
    const unsigned long long first =
        (blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x) / warp_size;
    for (unsigned long long k = first; k < batch.first[n]; k += warps)
    {
        int j = 0;
        // Array j's entry k - first[j]: the fold visits each Writer, the one whose range holds k settles.
        (
            [&]
            {
                if (k >= batch.first[j] && k < batch.first[j + 1])
                {
                    settle_chunk(w, w.fresh_list[k - batch.first[j]], lane);
                }
                ++j;
            }(),
            ...);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        int j = 0;
        (
            [&]
            {
                if (batch.first[j + 1] != batch.first[j])
                {
                    w.counters->fresh = 0; // as settle_listed: the list emptied for the next phase
                }
                ++j;
            }(),
            ...);
    }
}

/// @brief The lost list and the spare slots back to the arena (after DeviceArena::normalise()).
template <typename T, unsigned int S, Variant V>
__global__ void reclaim_lost(Writer<T, S, V> w, unsigned long long n)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    const unsigned long long first  = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
    // Written by a block before its publication was lost: back to zero bytes first.
    for (unsigned long long k = first; k < n; k += stride)
    {
        if constexpr (zero_filled_v<T, S, V>)
        {
            clear_elements(w.lost[k], 0, S);
        }
        w.arena.give_back(w.lost[k]);
    }
    for (unsigned long long k = first; k < w.spare_slots; k += stride)
    {
        if (w.spare[k] != nullptr)
        {
            if constexpr (zero_filled_v<T, S, V>)
            {
                clear_elements(w.spare[k], 0, S);
            }
            w.arena.give_back(w.spare[k]);
            w.spare[k] = nullptr;
        }
    }
}

/// @brief Entries [0, @p n) of the append-buffer back to index -1 (no entry). A template: a
///        kernel defined in a header (a plain __global__ cannot be inline).
template <typename Index>
__global__ void reset_append(Index* index, unsigned long long n)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < n;
         k += stride)
    {
        index[k] = -1;
    }
}

// ---------------------------------------------------------------------------
// The append-buffer deduplicated on the device (Array::replay_appends): for each element, its
// last append (the highest entry: one thread's appends are in its program order). The entries
// are bucketed by chunk (a count, an exclusive scan, a scatter of their positions), then one
// block a chunk keeps, in shared memory, the highest entry of each element, and sets the index
// of every other entry to -1. No sort, and no copy to the host.

/// @brief The largest chunk deduplicated on the device: its block keeps a 32-bit entry per
///        element in shared memory (32 KiB). Past it, the host sorts (Array::replay_appends).
inline constexpr unsigned int dedup_max_chunk = 8192;

/// @brief Entries [0, @p m) of the append-buffer counted by chunk into @p count.
template <unsigned int S>
__global__ void count_appends(const std::int64_t* index, unsigned long long m, unsigned* count)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < m;
         k += stride)
    {
        fetch_add(&count[index[k] / S], 1U);
    }
}

/// @brief @p start = the exclusive scan of @p count over @p n entries, and start[n] the total.
///        One block: each thread sums a contiguous run, thread 0 scans the block's sums. For the
///        chunk counts only (10^5 to 10^6 entries): a few hundred microseconds.
template <int BLOCK>
__global__ void exclusive_scan(const unsigned* count, unsigned* start, std::int64_t n)
{
    __shared__ unsigned sums[BLOCK];
    const auto          t   = static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t  per = (n + BLOCK - 1) / BLOCK;
    const std::int64_t  lo  = t * per < n ? t * per : n;
    const std::int64_t  hi  = lo + per < n ? lo + per : n;
    unsigned            s   = 0;
    for (std::int64_t c = lo; c < hi; ++c)
    {
        s += count[c];
    }
    sums[t] = s;
    __syncthreads();
    if (t == 0)
    {
        unsigned run = 0;
        for (int j = 0; j < BLOCK; ++j)
        {
            const unsigned v = sums[j];
            sums[j]          = run;
            run += v;
        }
        start[n] = run;
    }
    __syncthreads();
    unsigned run = sums[t];
    for (std::int64_t c = lo; c < hi; ++c)
    {
        const unsigned v = count[c];
        start[c]         = run;
        run += v;
    }
}

/// @brief Entry k's position written into its chunk's bucket of @p bucket, [start[c],
///        start[c + 1]); @p cursor zeroed before (the count of count_appends, cleared).
template <unsigned int S>
__global__ void bucket_appends(const std::int64_t* index,
                               unsigned long long  m,
                               const unsigned*     start,
                               unsigned*           cursor,
                               unsigned*           bucket)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < m;
         k += stride)
    {
        const std::int64_t c                         = index[k] / S;
        bucket[start[c] + fetch_add(&cursor[c], 1U)] = static_cast<unsigned>(k);
    }
}

/// @brief One block a chunk with appends: the highest entry of each element kept (in shared
///        memory, entry + 1, 0 for none), the index of every other entry of the chunk set to -1.
///        @p kept counts the entries left: one per element appended.
template <unsigned int S>
__global__ void dedup_appends(std::int64_t*       index,
                              const unsigned*     start,
                              const unsigned*     bucket,
                              std::int64_t        n_chunks,
                              unsigned long long* kept)
{
    static_assert(S <= dedup_max_chunk, "dedup_appends: a 32-bit entry per element in shared memory");
    __shared__ unsigned last[S];
    unsigned long long  mine = 0;
    for (std::int64_t c = blockIdx.x; c < n_chunks; c += gridDim.x)
    {
        const unsigned lo = start[c];
        const unsigned hi = start[c + 1];
        if (lo == hi)
        {
            continue; // the same for the whole block
        }
        for (unsigned e = threadIdx.x; e < S; e += blockDim.x)
        {
            last[e] = 0;
        }
        __syncthreads();
        const std::int64_t base = c * S;
        for (unsigned j = lo + threadIdx.x; j < hi; j += blockDim.x)
        {
            const unsigned k = bucket[j];
            atomicMax(&last[index[k] - base], k + 1); // shared memory: the block's own
        }
        __syncthreads();
        for (unsigned j = lo + threadIdx.x; j < hi; j += blockDim.x)
        {
            const unsigned k = bucket[j];
            if (last[index[k] - base] == k + 1)
            {
                ++mine;
            }
            else
            {
                index[k] = -1; // a later append of the same element
            }
        }
        __syncthreads(); // every thread has read last[] before the next chunk clears it
    }
    fetch_add(kept, mine);
}

/// @brief The entries left by dedup_appends (index >= 0) copied to [0, kept) of @p out_index and
///        @p out_value, in any order (one entry per element).
template <typename T>
__global__ void compact_appends(const std::int64_t* index,
                                const T*            value,
                                unsigned long long  m,
                                std::int64_t*       out_index,
                                T*                  out_value,
                                unsigned long long* cursor)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < m;
         k += stride)
    {
        const std::int64_t i = index[k];
        if (i >= 0)
        {
            const unsigned long long p = fetch_add(cursor, 1ULL);
            out_index[p]               = i;
            out_value[p]               = value[k];
        }
    }
}

/// @brief The replay of an append-buffer (docs/gpu_assign.md 3.4), deduplicated (the last
///        append of each element): an entry whose element is marked in a fresh
///        buffer is skipped, a direct write came after it. Before settle_fresh.
template <typename T, unsigned int S, Variant V>
__global__ void replay_appends(Writer<T, S, V> w, const std::int64_t* index, const T* value, unsigned long long n)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < n;
         k += stride)
    {
        const std::int64_t i   = index[k];
        const std::int64_t c   = i / S;
        const auto         e   = static_cast<unsigned int>(i % S);
        auto* const        buf = load_ptr(&w.desc[c].buf); // not const: bits_of
        if (is_fresh(buf) && ((load(w.bits_of(c, untag(buf)) + (e >> 5)) >> (e & 31)) & 1U) != 0)
        {
            continue;
        }
        w.assign(i, value[k]);
    }
}

// ---------------------------------------------------------------------------
// The assign() calls that came after a failed span (Array::keep_late): finish(f) writes the span
// after the replay, then these again. Before the replay, which sets bits of its own.

/// @brief The @p n failed spans linked by chunk: @p head per chunk and @p next per span, a span's
///        number + 1, 0 for none.
template <typename T, unsigned int S, Variant V>
__global__ void link_spans(Writer<T, S, V> w, unsigned long long n, unsigned* head, unsigned* next)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < n;
         k += stride)
    {
        std::int64_t c  = 0;
        std::int64_t lo = 0;
        std::int64_t hi = 0;
        Writer<T, S, V>::span_bounds(w.failed[k], c, lo, hi);
        next[k] = atomicExch(&head[c], static_cast<unsigned>(k) + 1U);
    }
}

/// @brief Entries [0, @p m) of the append-buffer reduced to their indices (Writer::append packs
///        the failed spans above them); those counts in @p spans unless nullptr.
template <typename Index>
__global__ void unpack_appends(Index* index, unsigned long long m, unsigned index_bits, unsigned* spans)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < m;
         k += stride)
    {
        const std::int64_t e = index[k];
        index[k]             = e & ((std::int64_t{1} << index_bits) - 1);
        if (spans != nullptr)
        {
            spans[k] = static_cast<unsigned>(e >> index_bits);
        }
    }
}

/// @brief Entries [0, @p m) of the deduplicated append-buffer whose element a failed span holds,
///        appended after the last such span (@p before: the spans failed before each entry), and not written directly
///        since (its bit: late_writes): counted in @p cursor, and copied to @p out_index and @p out_value unless
///        nullptr.
template <typename T, unsigned int S, Variant V>
__global__ void late_appends(Writer<T, S, V>     w,
                             unsigned long long  m,
                             const unsigned*     before,
                             const unsigned*     head,
                             const unsigned*     next,
                             std::int64_t*       out_index,
                             T*                  out_value,
                             unsigned long long* cursor)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < m;
         k += stride)
    {
        const std::int64_t i = w.append_index[k];
        if (i < 0)
        {
            continue; // a later append of the same element
        }
        bool covered = false;
        bool after   = true;
        for (unsigned s = head[i / S]; s != 0; s = next[s - 1])
        {
            std::int64_t c  = 0;
            std::int64_t lo = 0;
            std::int64_t hi = 0;
            Writer<T, S, V>::span_bounds(w.failed[s - 1], c, lo, hi);
            if (i >= lo && i < hi)
            {
                covered = true;
                after   = after && s <= before[k]; // span s - 1
            }
        }
        if (!covered || !after)
        {
            continue;
        }
        auto* const buf = load_ptr(&w.desc[i / S].buf);
        const auto  e   = static_cast<unsigned int>(i % S);
        if (is_fresh(buf) && ((load(w.bits_of(i / S, untag(buf)) + (e >> 5)) >> (e & 31)) & 1U) != 0)
        {
            continue;
        }
        const unsigned long long p = fetch_add(cursor, 1ULL);
        if (out_index != nullptr)
        {
            out_index[p] = i;
            out_value[p] = w.append_value[k];
        }
    }
}

/// @brief The elements of the @p n failed spans whose bit is set: written directly since, the
///        chunk having got a buffer after the failure (a chunk with one fails no span). Counted
///        and copied as late_appends. One block per span.
template <typename T, unsigned int S, Variant V>
__global__ void
late_writes(Writer<T, S, V> w, unsigned long long n, std::int64_t* out_index, T* out_value, unsigned long long* cursor)
{
    for (unsigned long long k = blockIdx.x; k < n; k += gridDim.x)
    {
        std::int64_t c  = 0;
        std::int64_t lo = 0;
        std::int64_t hi = 0;
        Writer<T, S, V>::span_bounds(w.failed[k], c, lo, hi);
        auto* const buf = load_ptr(&w.desc[c].buf);
        if (!is_fresh(buf))
        {
            continue;
        }
        for (std::int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x)
        {
            const auto e = static_cast<unsigned int>(i % S);
            if (((load(w.bits_of(c, untag(buf)) + (e >> 5)) >> (e & 31)) & 1U) == 0)
            {
                continue;
            }
            const unsigned long long p = fetch_add(cursor, 1ULL);
            if (out_index != nullptr)
            {
                out_index[p] = i;
                out_value[p] = elem_load<T>(untag(buf), e);
            }
        }
    }
}

} // namespace kernels

// ---------------------------------------------------------------------------
// Writer

template <typename T, unsigned int S, Variant V>
template <int BLOCK, typename F>
__device__ void Writer<T, S, V>::write(std::int64_t c, std::int64_t lo, std::int64_t hi, const F& f) const noexcept
{
    static_assert(S % BLOCK == 0 && BLOCK % warp_size == 0, "Writer::write: BLOCK divides S, a multiple of the warp");
    constexpr int       per_thread = static_cast<int>(S) / BLOCK; // elements per thread
    __shared__ P*       s_buf;
    __shared__ unsigned s_notes; // chunk_notes(), one answer for the block
    ChunkDesc<T, V>&    d    = desc[c];
    const std::int64_t  base = c * S;
    const int           t    = static_cast<int>(threadIdx.x);

    __syncthreads(); // every thread has read s_buf of the previous call
    if (t == 0)
    {
        s_notes = chunk_notes(c); // with the descriptor's load, as in assign_device
        // An assign() claim of the same kernel: wait for its publication, as assign() does.
        P* seen = load_ptr(&d.buf);
        for (unsigned int spins = 0; seen == busy_mark<P>() && spins < claim_spin_max; ++spins)
        {
            backoff();
            seen = load_ptr(&d.buf);
        }
        s_buf = seen;
    }
    __syncthreads();
    P* const buf = s_buf;
    if (buf == busy_mark<P>())
    {
        if (t == 0)
        {
            fail(c, lo, hi); // written again by finish(f)
        }
        return;
    }
    T new_vals[per_thread];
    for (int j = 0; j < per_thread; ++j)
    {
        const std::int64_t i = base + t + j * BLOCK;
        new_vals[j]          = i >= lo && i < hi ? f(i) : unwritten_of(d, static_cast<unsigned int>(t + j * BLOCK));
    }
    if (buf != nullptr)
    {
        if (is_fresh(buf))
        {
            write_marked<BLOCK>(untag(buf), c, lo, hi, new_vals); // another block's, this kernel or unsettled
        }
        else
        {
            write_plain<BLOCK>(buf, c, lo, hi, new_vals); // an earlier kernel's
        }
        return;
    }
    // Compressed, and an element of it appended by an earlier kernel of the phase: the replay
    // would put that older value over this write, unless it finds the element's bit. So neither
    // a vote nor a fold (no bit to set), and a fresh buffer even for the whole chunk: every
    // element written is marked below, or the span fails, written by finish(f) after the replay.
    const unsigned notes   = s_notes;
    const bool     app     = (notes & note_append) != 0;
    bool           differs = app;
    for (int j = 0; j < per_thread; ++j)
    {
        differs = differs || !same_value(new_vals[j], unwritten_of(d, static_cast<unsigned int>(t + j * BLOCK)));
    }
    if (__syncthreads_or(differs ? 1 : 0) == 0)
    {
        return;
    }
    const std::int64_t valid_hi = base + S < n ? base + S : n;
    bool               whole    = !app && lo <= base && hi >= valid_hi;
    if constexpr (V != Variant::zero)
    {
        if (whole && fold_whole<BLOCK>(d, base, valid_hi, new_vals))
        {
            return; // the chunk reads its new value, no buffer (docs/gpu_design.md 7.3)
        }
    }
    // A span of the chunk failed: a fresh buffer too, so that the writes after this one set bits.
    whole = whole && notes == 0;
    if (t == 0)
    {
        s_buf = take_buffer(c);
    }
    __syncthreads();
    P* const mine = s_buf;
    if (mine == nullptr)
    {
        if (t == 0)
        {
            fail(c, lo, hi);
        }
        return;
    }
    if (whole)
    {
        for (int j = 0; j < per_thread; ++j)
        {
            warp_store<T>(mine, static_cast<unsigned int>(t + j * BLOCK), new_vals[j],
                          true); // values, the constant past n
        }
    }
    __syncthreads(); // every thread has read s_buf
    if (t == 0)
    {
        P* const published = whole ? mine : tag_fresh(mine);
        P* const found     = cas_ptr(&d.buf, static_cast<P*>(nullptr), published);
        if (found != nullptr)
        {
            fetch_add(&counters->cas_lost, 1ULL);
            park(mine);
        }
        else if (!whole)
        {
            note_fresh(c);
        }
        s_buf = found != nullptr ? found : published;
    }
    __syncthreads();
    P* const winner = s_buf;
    if (winner == mine)
    {
        return; // the whole chunk, written
    }
    if (winner == busy_mark<P>())
    {
        if (t == 0)
        {
            fail(c, lo, hi); // an assign() claimed it meanwhile: written again by finish(f)
        }
        return;
    }
    if (is_fresh(winner))
    {
        write_marked<BLOCK>(untag(winner), c, lo, hi, new_vals);
    }
    else
    {
        write_plain<BLOCK>(winner, c, lo, hi, new_vals); // a whole-chunk writer overlapped: outside the contract
    }
}

/**
 * @details zero_any and zero_or_value, a compressed chunk the block writes whole (every
 *          element below n): if its new values are one value (zero_or_value: T{} or the second
 *          value, folds_to), the chunk takes it as its constant and no buffer -- the
 *          vote before materialising of docs/gpu_design.md 7.3, to a new value and not only to
 *          the chunk's own. Without it a write of constants by bands (kokkos_shrink_bench's
 *          init, shrink_bench's fill) materialised every chunk it changed, and the arena kept
 *          that peak (MI300A, 5 x 8 GiB: 20 GB of arena for 1.5 GB held after compress()).
 *          The constant is changed under the claim (busy_mark()), as assign() materialises: a
 *          claim or a publication of the same kernel found there instead makes it false, and
 *          the caller materialises as before. Every thread of the block calls it.
 */
template <typename T, unsigned int S, Variant V>
template <int BLOCK>
[[nodiscard]] __device__ bool Writer<T, S, V>::fold_whole(ChunkDesc<T, V>& d,
                                                          std::int64_t     base,
                                                          std::int64_t     valid_hi,
                                                          const T*         new_vals) const noexcept
{
    constexpr int per_thread = static_cast<int>(S) / BLOCK;
    // Raw storage: a __shared__ T may not have a constructor (std::complex); T is trivially copyable.
    // alignas first: clang 18 -x cuda refuses it after __shared__ (a GNU attribute).
    alignas(T) __shared__ unsigned char s_value[sizeof(T)];
    __shared__ int                      s_folded;
    T&                                  value = *reinterpret_cast<T*>(s_value);
    const int                           t     = static_cast<int>(threadIdx.x);
    if (t == 0)
    {
        value = new_vals[0]; // element base: whole, so base >= lo
    }
    __syncthreads();
    bool other = false;
    for (int j = 0; j < per_thread; ++j)
    {
        other = other || (base + t + j * BLOCK < valid_hi && !same_value(new_vals[j], value));
    }
    if (__syncthreads_or(other ? 1 : 0) != 0 || !folds_to<V>(value, second, only))
    {
        return false; // value is shared: the whole block returns
    }
    if (t == 0)
    {
        s_folded = 0;
        if (cas_ptr(&d.buf, static_cast<P*>(nullptr), busy_mark<P>()) == nullptr)
        {
            d.constant = value;
            if constexpr (V == Variant::pattern)
            {
                d.motif = nullptr; // a constant now, no longer a motif chunk
            }
            (void)exchange_ptr(&d.buf, static_cast<P*>(nullptr));
            s_folded = 1;
        }
    }
    __syncthreads();
    return s_folded != 0;
}

/// @details The 32 lanes of a warp, or half a wavefront, write 32 consecutive elements
///          (BLOCK is a multiple of the warp size): one atomic or per 32 elements.
template <typename T, unsigned int S, Variant V>
template <int BLOCK>
__device__ void Writer<T, S, V>::write_marked(P*           buf,
                                              std::int64_t c,
                                              std::int64_t lo,
                                              std::int64_t hi,
                                              const T*     new_vals) const noexcept
{
    constexpr int      per_thread = static_cast<int>(S) / BLOCK;
    const std::int64_t base       = c * S;
    const int          t          = static_cast<int>(threadIdx.x);
    const int          lane       = lane_id();
    // Every lane of the warp is here (the whole block calls it, BLOCK a multiple of the warp
    // size): the full mask, not active_lanes(), which f's divergence before the call could
    // narrow and drop the bits of the lanes it leaves out.
    const LaneMask warp = full_warp;
    for (int j = 0; j < per_thread; ++j)
    {
        const int          e        = t + j * BLOCK;
        const std::int64_t i        = base + e;
        const bool         in_range = i >= lo && i < hi;
        warp_store<T>(buf, static_cast<unsigned int>(e), new_vals[j], in_range);
        const LaneMask m = ballot(warp, in_range);
        if ((lane & 31) == 0)
        {
            const auto bits = static_cast<unsigned>(m >> lane);
            if (bits != 0)
            {
                fetch_or(bits_of(c, buf) + static_cast<unsigned>(e >> 5), bits);
            }
        }
    }
}

template <typename T, unsigned int S, Variant V>
template <int BLOCK>
__device__ void
Writer<T, S, V>::write_plain(P* buf, std::int64_t c, std::int64_t lo, std::int64_t hi, const T* new_vals) const noexcept
{
    constexpr int      per_thread = static_cast<int>(S) / BLOCK;
    const std::int64_t base       = c * S;
    for (int j = 0; j < per_thread; ++j)
    {
        const int e = static_cast<int>(threadIdx.x) + j * BLOCK;
        warp_store<T>(buf, static_cast<unsigned int>(e), new_vals[j], base + e >= lo && base + e < hi);
    }
}

/// @details The warp's slot: the buffer of a lost publication waits there for the warp's next
///          materialisation. Two warps sharing a slot only exchange atomically.
template <typename T, unsigned int S, Variant V>
__device__ typename Writer<T, S, V>::P** Writer<T, S, V>::spare_slot() const noexcept
{
    return spare + (global_warp_id() & (spare_slots - 1)); // any block shape: a caller's kernel
}

/// @brief A buffer for chunk @p c: one from the arena, else the warp's spare one once the arena
///        is exhausted; nullptr when neither has one.
/// @details The arena first: the spare slot is almost always empty, and trying it first cost
///          every materialisation one more device-scope atomic (MI300A, 8 GiB: the first
///          chunk-aligned write +13% / +7% at S = 256 / 1024 against 407674ad5). The parked
///          buffers go back to the arena at Array::finish() anyway.
template <typename T, unsigned int S, Variant V>
__device__ typename Writer<T, S, V>::P* Writer<T, S, V>::take_buffer(std::int64_t c) const noexcept
{
    P* const mine = arena.take(c);
    return mine != nullptr || spare_slots == 0 ? mine : exchange_ptr(spare_slot(), static_cast<P*>(nullptr));
}

/// @brief The buffer of a lost publication into the warp's spare slot; the one it evicts, if
///        any, to the lost list. Both go back to the arena at Array::finish().
template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::park(P* buf) const noexcept
{
    P* const evicted = spare_slots != 0 ? exchange_ptr(spare_slot(), buf) : buf;
    if (evicted == nullptr)
    {
        return;
    }
    const unsigned long long k = fetch_add(&counters->n_lost, 1ULL);
    if (k < lost_capacity)
    {
        lost[k] = evicted;
    }
}

/// @details The claim's winner takes a buffer from the arena (not the spare slot: one atomic
///          less before the publication, which every other writer of the chunk waits for) and
///          publishes it empty, tagged fresh, by a relaxed exchange -- or releases the claim
///          when the arena is exhausted. Returns what it published (nullptr: the caller appends).
template <typename T, unsigned int S, Variant V>
__device__ typename Writer<T, S, V>::P* Writer<T, S, V>::publish(std::int64_t c, ChunkDesc<T, V>& d) const noexcept
{
    P* const mine = arena.take(c);
    P*       publ = nullptr;
    if (mine != nullptr)
    {
        // An arena buffer is zero bytes there: over a constant of zero bytes, no `written` bit.
        bool zeroed = false;
        if constexpr (zero_filled_v<T, S, V>)
        {
            zeroed = same_value(constant_of(d), zero_value<T>());
        }
        publ = zeroed ? tag_zeroed(mine) : tag_fresh(mine);
    }
    (void)exchange_ptr(&d.buf, publ);
    if (publ != nullptr)
    {
        note_fresh(c); // after the publication: no waiter waits for it
    }
    return publ;
}

/// @details Polls the descriptor (relaxed loads, a short pause) while another thread's claim
///          holds it, up to claim_spin_max. Returns the chunk's buffer (fresh-tagged, or
///          untagged from a whole-chunk Writer::write), or nullptr: the claim was released
///          (arena exhausted) or the wait given up; the caller appends.
template <typename T, unsigned int S, Variant V>
__device__ typename Writer<T, S, V>::P* Writer<T, S, V>::wait_claim(ChunkDesc<T, V>& d, P* found) const noexcept
{
    if (found != busy_mark<P>())
    {
        return found;
    }
    fetch_add(&counters->claim_wait, 1ULL);
    for (unsigned int spins = 0; found == busy_mark<P>(); ++spins)
    {
        if (spins == claim_spin_max)
        {
            fetch_add(&counters->claim_spin, 1ULL);
            return nullptr;
        }
        backoff();
        found = load_ptr(&d.buf);
    }
    return found;
}

/**
 * @details The claim first, the buffer after (docs/gpu_assign.md 3.3).
 *
 *          HIP: aggregated per wavefront. The active lanes that need chunk @p c elect a leader,
 *          and the others get its result by a shuffle (a grid-stride first write: one claim or
 *          one wait per wavefront instead of one per lane). Three phases, as the prototype
 *          learned: every leader tries its claim (a relaxed CAS from nullptr to busy_mark());
 *          the winners publish; only then do the others wait. The lanes of a wavefront run in
 *          lockstep: a leader waiting in the same call as a winner would hold back that
 *          winner's publication, and every writer of its chunk behind it (the MI300A gave up
 *          waits that way). In lockstep the active mask is exactly the lanes of this call.
 *
 *          CUDA: per lane, no warp collective. Under independent thread scheduling (Volta and
 *          later) the lanes that reach assign() need not be converged: the lanes on a
 *          materialised chunk write and go on to their next grid-stride iteration while their
 *          neighbours are still in this call. The grouped version hung there on every run
 *          (RTX A1000, device_assign_validation step 1b: scattered writes into materialised
 *          and compressed chunks mixed): two subsets of one warp, with __activemask() masks
 *          naming each other, waited for each other, one in a __syncwarp, the other in a
 *          shuffle. Per lane, the claim's CAS still elects one writer per chunk, the winner
 *          publishes without waiting for anything, and a waiter polls only the descriptor:
 *          with independent thread scheduling the winner progresses even when the waiter is a
 *          lane of its own warp.
 *
 *          What the grouping saved is kept without a collective: the first active lane claims
 *          first, and the other lanes, in a block after it, load the descriptor again and
 *          claim only a chunk still compressed. On a grid-stride first write the warp makes
 *          one CAS instead of 32 on one address (RTX A1000, device_bench 0.5 GiB: 30 ms per
 *          lane, 22-23 ms with the hint, as with the grouping). active_lanes() is only a hint
 *          there: no sync depends on it, and a wrong one costs a CAS, not a wait.
 *
 *          @p seen: what this lane loaded (nullptr or busy_mark()).
 */
template <typename T, unsigned int S, Variant V>
__device__ typename Writer<T, S, V>::P*
Writer<T, S, V>::materialise_grouped(std::int64_t c, ChunkDesc<T, V>& d, P* seen) const noexcept
{
#if defined(CHUNK_DEVICE_HIP)
    const LaneMask active = active_lanes();
    LaneMask       group  = 0;
    int            leader = 0;
    group_by_key(c, active, group, leader);
    const bool lead  = lane_id() == leader;
    P*         found = seen;
    bool       won   = false;
    if (lead && seen == nullptr)
    {
        found = cas_ptr(&d.buf, static_cast<P*>(nullptr), busy_mark<P>());
        won   = found == nullptr;
    }
    P* got = nullptr;
    if (won)
    {
        got = publish(c, d);
    }
    sync_lanes(active); // every claim of this call published before any lane waits
    if (lead && !won)
    {
        got = wait_claim(d, found);
    }
    return shuffle_ptr(active, got, leader);
#else
    // A hint only, never a collective's mask: the first active lane claims first, the others
    // look again after it (the second block runs once the first has reconverged) and claim
    // only a chunk still compressed -- one CAS per warp on a grid-stride first write instead
    // of one per lane. A wrong hint costs a CAS, never a wait on another lane.
    const bool first = lane_id() == first_lane(active_lanes());
    P*         found = seen;
    bool       won   = false;
    if (first && seen == nullptr)
    {
        found = cas_ptr(&d.buf, static_cast<P*>(nullptr), busy_mark<P>());
        won   = found == nullptr;
    }
    if (!first && seen == nullptr)
    {
        found = load_ptr(&d.buf);
        if (found == nullptr)
        {
            found = cas_ptr(&d.buf, static_cast<P*>(nullptr), busy_mark<P>());
            won   = found == nullptr;
        }
    }
    P* got = nullptr;
    if (won)
    {
        got = publish(c, d);
    }
    if (!won)
    {
        if (found == busy_mark<P>())
        {
            found = load_ptr(&d.buf); // a lane of this warp may have just published it
        }
        got = wait_claim(d, found);
    }
    return got;
#endif
}

/// @details Chunk @p c, just published fresh, into the fresh list: settle() then visits the
///          listed chunks only, not every chunk of the array (a scan of a million descriptors
///          and its launch, per array and per phase, on the MI300A's 2^30 elements). Past the
///          list's capacity -- the arena's buffers, which a phase cannot publish more of -- the
///          count alone goes on and the settle scans.
template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::note_fresh(std::int64_t c) const noexcept
{
    const unsigned long long k = fetch_add(&counters->fresh, 1ULL);
    if (k < fresh_capacity)
    {
        fresh_list[k] = c;
    }
}

/// @details The chunk's `appended` bit first, then the entry: this thread's later assigns and
///          loads of the chunk see the bit (one address), and so do the other threads after a
///          __syncthreads() or a kernel boundary, as for the entry itself.
template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::append(std::int64_t i, T v) const noexcept
{
    note(i / S, note_append);
    const unsigned long long k = fetch_add(&counters->n_append, 1ULL);
    if (k < append_capacity)
    {
        // The spans failed so far above the index: the kernels of a phase run one after the other
        // and write an element once each, so a failed span of this element came before this append
        // if its number is below that count, after it otherwise (Array::keep_late).
        const unsigned long long spans = device::load(&counters->n_failed);
        const unsigned long long most  = max_spans(index_bits);
        append_index[k]                = i | static_cast<std::int64_t>((spans < most ? spans : most) << index_bits);
        append_value[k]                = v;
    }
}

template <typename T, unsigned int S, Variant V>
CHUNK_HD void Writer<T, S, V>::assign(std::int64_t i, T v) const noexcept
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    assign_device(i, v);
#else
    (void)i;
    (void)v;
    std::abort(); // a host thread: the write path runs in device kernels only
#endif
}

template <typename T, unsigned int S, Variant V>
CHUNK_HD T Writer<T, S, V>::load(std::int64_t i) const noexcept
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return load_device(i);
#else
    (void)i;
    std::abort(); // a host thread: the write path runs in device kernels only
#endif
}

/// @details Element @p e of fresh chunk @p c written: its bit in the chunk's `written`
///          bitmap, which settle() reads after the phase (the kernel's end orders the two).
///
///          HIP: one atomic per 32-bit word of the bitmap and per wavefront. The lanes that set
///          bits of one word -- a grid-stride rewrite: 64 consecutive elements, two or three
///          words -- elect their lowest lane, which ORs the group's bits in one fetch_or; 32
///          ballots, uniform over the wavefront, give each group its bits exactly. In lockstep
///          the active lanes are exactly this call's (no lane is elsewhere), so these
///          collectives are safe there; at most four groups are formed, the lanes past them
///          (scattered writes: a word each) OR their own bit as before. The MI300A's
///          device-scope atomics cross its XCDs: a window of 10^7 elements rewritten by
///          assign() took 634 us against 50 us flat, one fetch_or per element (rocprofv3,
///          kokkos_shrink_bench, an arena of half the chunks).
///
///          CUDA: one fetch_or per element. The lanes that reach assign() need not be converged
///          under independent thread scheduling, and a collective over __activemask()'s lanes
///          deadlocked there (materialise_grouped).
template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::mark_written(std::int64_t c, P* p, unsigned int e) const noexcept
{
    unsigned* const    word = bits_of(c, p) + (e >> 5);
    const unsigned int bit  = 1U << (e & 31);
#if defined(CHUNK_DEVICE_HIP)
    const auto     w       = reinterpret_cast<unsigned long long>(word); // the lanes grouped by word
    const LaneMask active  = active_lanes();
    const int      lane    = lane_id();
    LaneMask       pending = active;
    LaneMask       group   = 0;
    int            leader  = -1;
    for (int round = 0; round < 4 && pending != 0; ++round) // pending: the same on every lane
    {
        const int      l  = first_lane(pending);
        const auto     lw = shuffle(active, w, l);
        const LaneMask g  = ballot(active, ((pending >> lane) & 1U) != 0 && w == lw);
        if (((g >> lane) & 1U) != 0)
        {
            group  = g;
            leader = l;
        }
        pending &= ~g;
    }
    unsigned int bits = 0;
    for (unsigned int b = 0; b < 32; ++b) // uniform: every active lane takes part
    {
        const LaneMask m = ballot(active, (e & 31) == b);
        bits |= (m & group) != 0 ? 1U << b : 0U;
    }
    if (leader < 0)
    {
        fetch_or(word, bit); // past the four groups: its own bit
    }
    else if (lane == leader)
    {
        fetch_or(word, bits);
    }
#else
    fetch_or(word, bit);
#endif
}

template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::assign_device(std::int64_t i, T v) const noexcept
{
    const std::int64_t c = i / S;
    const auto         e = static_cast<unsigned int>(i % S);
    // The chunk's `appended` bit, loaded with the descriptor (two independent loads: one round
    // trip): what it must show is this thread's own earlier appends, done before this call. A
    // load after the descriptor's, on the way to the write, cost what the `written` bit it
    // spares a zero-byte buffer costs (T1000, kokkos_shrink_bench: writes around the window
    // +1 to +2 us per kernel).
    // A failed span of the chunk counts as an append: finish(f) writes it last, unless this
    // write leaves a trace, its bit or an entry (Array::keep_late).
    const bool       app = chunk_notes(c) != 0;
    ChunkDesc<T, V>& d   = desc[c];
    P*               buf = load_ptr(&d.buf);
    if (buf == nullptr || buf == busy_mark<P>())
    {
        if (same_value(v, unwritten_of(d, e)))
        {
            // 1. The constant onto its chunk (pattern: the element a motif chunk already reads): nothing (a claimed chunk still reads it) -- unless
            //    the chunk appended in this phase: an earlier append of this element by this
            //    thread (its own bit, so seen here) would win at the replay. The constant is
            //    appended after it, the last append wins (kokkos_shrink_bench, MI300A:
            //    `a2 = .5; a2 = 1.0` on chunks of 1.0, the arena exhausted, wrong checksums from
            //    run to run). Not the phase's append count: one wait given up made every write of
            //    a constant append, millions on windows of 10^7 elements (GH200: the append-buffer
            //    overflowed, the rewrite 591x flat).
            if (app)
            {
                append(i, v);
            }
            return;
        }
        buf = materialise_grouped(c, d, buf); // 2.
        if (buf == nullptr)
        {
            append(i, v);
            return;
        }
    }
    if (is_fresh(buf))
    {
        elem_store<T>(untag(buf), e, v); // 3. the element, then its bit
        // A zero-byte buffer over a zero constant reads right without it -- unless the chunk
        // appended: replay_appends must see that this write came after an append of the same
        // element (this thread's own appends, the only ones of this element: its bit is seen).
        if (!is_zeroed(buf) || app)
        {
            mark_written(c, untag(buf), e);
        }
        return;
    }
    elem_store<T>(buf, e, v); // 4. a buffer of an earlier kernel
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] __device__ T Writer<T, S, V>::load_device(std::int64_t i) const noexcept
{
    const std::int64_t     c   = i / S;
    const auto             e   = static_cast<unsigned int>(i % S);
    const bool             app = (chunk_notes(c) & note_append) != 0; // with the descriptor's load, as in assign_device
    const ChunkDesc<T, V>& d   = desc[c];
    P* const               buf = load_ptr(&d.buf);
    if (buf == nullptr || buf == busy_mark<P>())
    {
        // claimed: no element written yet but appends, only in a chunk that appended
        return app ? appended_or(i, unwritten_of(d, e)) : unwritten_of(d, e);
    }
    if (is_zeroed(buf))
    {
        // The buffer reads right where nothing was written (zero bytes, the constant), and where
        // a write set no bit; only an append not written over since is elsewhere.
        const T here = elem_load<T>(untag(buf), e);
        if (!app)
        {
            return here;
        }
        const bool set = ((device::load(bits_of(c, untag(buf)) + (e >> 5)) >> (e & 31)) & 1U) != 0;
        return set ? here : appended_or(i, here);
    }
    if (is_fresh(buf))
    {
        // device::load: the member load(i) hides the atomic load inside the class.
        const bool set = ((device::load(bits_of(c, untag(buf)) + (e >> 5)) >> (e & 31)) & 1U) != 0;
        return set ? elem_load<T>(untag(buf), e) : app ? appended_or(i, unwritten_of(d, e)) : unwritten_of(d, e);
    }
    return elem_load<T>(buf, e); // a buffer of an earlier kernel: no append to its chunk in this one
}

/// @details The append-buffer's unused entries hold index -1 (Array resets them after each
///          replay), so an entry being written by another thread reads as no entry or as its
///          new index, never as an earlier phase's.
template <typename T, unsigned int S, Variant V>
[[nodiscard]] __device__ T Writer<T, S, V>::appended_or(std::int64_t i, T otherwise) const noexcept
{
    const std::int64_t       mask = (std::int64_t{1} << index_bits) - 1; // past size(): never an unused entry's
    const unsigned long long n    = device::load(&counters->n_append);
    for (unsigned long long k = n < append_capacity ? n : append_capacity; k > 0; --k)
    {
        if ((append_index[k - 1] & mask) == i)
        {
            return append_value[k - 1];
        }
    }
    return otherwise;
}

/// @brief What happened to chunk @p c in this phase: note_append, note_failed, both or 0.
template <typename T, unsigned int S, Variant V>
[[nodiscard]] __device__ unsigned Writer<T, S, V>::chunk_notes(std::int64_t c) const noexcept
{
    return (device::load(&appended[c >> 4]) >> (2 * (c & 15))) & 3U;
}

/// @brief Adds @p what to chunk_notes(@p c).
template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::note(std::int64_t c, unsigned what) const noexcept
{
    fetch_or(&appended[c >> 4], what << (2 * (c & 15)));
}

template <typename T, unsigned int S, Variant V>
__device__ void Writer<T, S, V>::fail(std::int64_t c, std::int64_t lo, std::int64_t hi) const noexcept
{
    if (hi <= lo)
    {
        return; // nothing to write again (and no length to pack)
    }
    note(c, note_failed);
    const unsigned long long k = fetch_add(&counters->n_failed, 1ULL);
    if (k < failed_capacity)
    {
        failed[k] = span_of(c, lo, hi);
    }
}

} // namespace shrink_array::device
