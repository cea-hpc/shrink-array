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
 * @file arena.h
 * @brief The buffers of a device array (docs/gpu_design.md, 6.3 and 9.1): arenas of
 *        buffers of S elements, each split into n_shards shards with their own bump and
 *        free-stack segment, taken by write kernels and given back by the compression pass.
 *
 * @details Stage 1, experimental (see chunk_desc.h), from the prototype
 *          (gpu/proto/zero_any_device.h), where sharding the counters took the folds at
 *          S = 256 from 36% to 62% of the stream bandwidth on the GH200.
 *
 *          - A write kernel takes (ArenaRef::take): in each arena, the newest first, the
 *            chunk's home shard (its index modulo n_shards) and then the next ones that the
 *            arena's mask still marks; in a shard its free stack, else its bump. Pops only:
 *            no ABA guard (6.3).
 *          - The mask (ArenaDesc::avail, a bit per shard): a take that finds a shard empty
 *            clears its bit, a give back sets it, a growth sets the new arena's. In a write
 *            kernel nothing is given back, so a cleared bit is a shard really empty until the
 *            next compression pass; a set bit may be stale (one look, then cleared). Without
 *            it a take past an empty home shard looked at the shards one by one, two
 *            dependent loads each: 29 on average in kokkos_shrink_bench (T1000, small
 *            arenas), the publication of a chunk and every writer waiting for it behind.
 *          - The second mask (ArenaDesc::stacked(), beside the first on its line): bit s, the
 *            free-stack segment of shard s may hold a buffer. A give back sets it, a failed pop
 *            clears it, a growth leaves the new arena's clear. A take loads its word with the
 *            avail word and pops only where it is set: a grown arena bumps without a failed pop
 *            first, one device-scope atomic less on the way to every publication.
 *          - The shards are interleaved: buffer i of an arena is shard i % n_shards's
 *            (i / n_shards)-th, and entry j of shard s's free-stack segment is the arena's
 *            s + n_shards * j-th. A larger arena only lengthens every shard, nothing moves:
 *            the layout an arena that grows in place needs (a virtual range mapped piece by
 *            piece). Contiguous blocks of n / n_shards made the shard of a buffer depend on n.
 *          - The compression pass gives back (ArenaRef::give_back): a buffer goes to the
 *            shard of its address, so a segment never overflows. Pushes only, after
 *            DeviceArena::normalise() (the failed pops of a write kernel leave a top below
 *            zero and a bump past the shard's length).
 *          - Between phases the host grows (DeviceArena::grow): a new arena, the old buffers
 *            do not move, the descriptors that point into them stay valid.
 *          - A large array in device memory has one arena, a virtual range that grows in place
 *            (VmRange): a growth maps the range's next piece and lengthens every shard, so take()
 *            sees one arena of thick shards whatever the growth, as an arena made whole at once
 *            (kokkos_shrink_bench zero_any 2^27 from 1/64, large windows: 289 ms against 335 on
 *            the GH200, 625 against 721 on the MI300A; the window rewrite at the level of the
 *            whole arena). Chosen at construction (DeviceArena::DeviceArena): Memory::device,
 *            the API there, and an array of at least vm_min_granules granules, so that the
 *            granule a mapping rounds up to stays a small share (an array of 8 MiB would take
 *            a quarter more). CHUNK_VM_ARENA=0 in the environment keeps the arenas, =1 takes
 *            the range for any array the arena is told the size of. Past its reservation the
 *            range stops growing: the next growths add arenas behind it.
 *          - Between phases the host gives back to the device the arenas none of whose buffers
 *            is in use (DeviceArena::release_free, after a compression pass), keeping a reserve
 *            of free buffers in the others: the arenas only grew, and an array whose chunks
 *            folded back held their buffers until its end (kokkos_shrink_bench, MI300A: 0.47 GB
 *            free against 1.51 GB in use, zero_any; 3.1 GB against 19.2 GB, zero). The range
 *            gives back its newest pieces none of whose buffers is in use, the same way.
 *          - shrink_to_fit() compacts a range first (DeviceArena::compact_in_place): the
 *            buffers in use past a cut are copied to free ones below it, their descriptors
 *            repointed, and the pieces past the cut unmapped, so that an Array(n)'s first
 *            arena, the flat array's memory, goes back with a chunk in use at its end. The
 *            range is mapped in pieces of a 32nd of its reservation for that.
 *
 *          A write kernel and the compression pass never run together (one role per kernel,
 *          docs/gpu_design.md, section 3): the kernel boundary orders a push before the pop
 *          that reads it, and the atomics are relaxed (atomics.h).
 */

#include <algorithm> // std::stable_sort
#if defined(CHUNK_EXP_ARENA_STATS)
    #include <chrono> // std::chrono::steady_clock (the range's host counters)
#endif
#include <atomic>      // std::atomic_ref (take_host)
#include <cstddef>     // std::size_t
#include <cstdlib>     // std::getenv (CHUNK_VM_ARENA)
#include <cstring>     // std::memcpy, std::memset (a host phase's growth)
#include <numeric>     // std::iota
#include <stdexcept>   // std::runtime_error
#include <type_traits> // std::is_trivially_copyable_v
#include <utility>     // std::move
#include <vector>      // std::vector

#include "chunk/device/atomics.h" // fetch_add, fetch_and, fetch_or, fetch_max, load
#include "chunk/device/backend.h" // allocate, release, zero, copy, synchronize, concurrent_managed_access, VmRange
#include "chunk/internal/host_device.h" // CHUNK_HD

namespace shrink_array::device
{

/// Shards per arena: as many bumps and free-stack tops, on as many cache lines.
inline constexpr int n_shards = 128;

/// Words of an arena's mask of shards (ArenaDesc::avail).
inline constexpr int mask_words = n_shards / 32;
static_assert(2 * mask_words <= 32, "the two masks share one 32-word line");

/// Most arenas a DeviceArena may have (grow() adds one).
inline constexpr int max_arenas = 64;

/// Granules (VmRange::granularity(), 2 MiB) an array's buffers reach at least, one per chunk,
/// for its arena to be a virtual range: what a mapping rounds up to, a granule at most, stays
/// under 1/64 of them.
inline constexpr unsigned long long vm_min_granules = 64;

#if defined(CHUNK_EXP_ARENA_STATS)
// Diagnostic only (arena fragmentation): counters of every take() of the translation unit.
// 0 takes, 1 arenas visited, 2 shards tried, 3 pops, 4 pops failed, 5 bumps, 6 bumps failed,
// 7 takes that found nothing, 8 arenas whose mask was empty at their load;
// 16 + b: takes that visited b-bucket arenas; 24 + b: takes with b-bucket arenas present
// (buckets 1, 2, 3-4, 5-8, 9-16, 17-32, 33+).
static __device__ unsigned long long g_take_stats[32];
__device__ inline int                stats_bucket(int n) noexcept
{
    int b = 0;
    for (int lim = 1; b < 6 && n > lim; lim *= 2)
    {
        ++b;
    }
    return b;
}
template <int N>
__global__ void read_take_stats(unsigned long long* out)
{
    for (int i = static_cast<int>(threadIdx.x); i < N; i += static_cast<int>(blockDim.x))
    {
        out[i]          = g_take_stats[i];
        g_take_stats[i] = 0;
    }
}
/// Host: the 32 counters since the last call, then zeroed.
inline void take_stats(unsigned long long (&host)[32])
{
    const DeviceBuffer<unsigned long long> d(32);
    read_take_stats<32><<<1, 32>>>(d.get());
    synchronize();
    copy(host, d.get(), 32);
}
/// Host: arenas created and freed (every DeviceArena), the most alive at once.
inline long long g_arenas_grown = 0, g_arenas_freed = 0, g_arenas_live_max = 0;
/// Host: growths of a virtual range in place (each a piece mapped), its pieces given back.
inline long long g_range_grown = 0, g_range_pieces_freed = 0;
/// Host: a virtual range's growths and give-backs, every array. 0 growths, 1 their ns (the
/// mapping, the zeroing and the normalisation, synchronised), 2 bytes they mapped, 3 growths
/// that mapped again bytes given back before (under the range's high-water mark), 4 those
/// bytes, 5 release_free() calls on a range, 6 their ns (the count of the buffers in use
/// included), 7 calls that gave pieces back, 8 bytes given back; inside the calls past the
/// reserve test, ns of: 9 the copies to the host, 10 the host loops, 11 the copies back,
/// 12 the unmapping.
inline long long g_range_h[13] = {};
/// Host: ns since @p t0, added to g_range_h[@p i]; @p t0 moves to now.
inline void range_lap(int i, std::chrono::steady_clock::time_point& t0)
{
    const auto now = std::chrono::steady_clock::now();
    g_range_h[i] += std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0).count();
    t0 = now;
}
    #define CHUNK_TS(i, v) (void)fetch_add(&g_take_stats[(i)], static_cast<unsigned long long>(v))
#else
    #define CHUNK_TS(i, v) ((void)0)
#endif

/// @brief One shard's counters, alone on a 128-byte line.
struct alignas(128) Shard
{
    long long          top;  ///< entries of the shard's free-stack segment (below 0 after failed pops)
    unsigned long long bump; ///< next never-used buffer of the shard (past its length: exhausted)
};

/// @brief One arena as kernels see it: n buffers of S elements from @p base.
template <typename T, unsigned int S>
struct ArenaDesc
{
    T*                 base;
    unsigned long long n;            ///< buffers
    unsigned long long stack_offset; ///< first free-stack entry of this arena (n entries from it)
    Shard*             shards;       ///< n_shards counters
    unsigned*          avail;        ///< mask_words words: bit s, shard s may hold a buffer
                                     ///< (bumped or stacked); then mask_words words: bit s,
                                     ///< shard s's free-stack segment may hold one (stacked())

    /// @brief The mask of the shards whose free-stack segment may hold a buffer: set by
    ///        give_back(), cleared by a take() that found the segment empty. A grown arena's
    ///        is empty: its take()s bump without a failed pop first.
    [[nodiscard]] CHUNK_HD unsigned* stacked() const noexcept
    {
        return avail + mask_words;
    }

    /// @brief Buffers of shard @p s: the shards are interleaved, buffer i is shard i % n_shards's
    ///        (i / n_shards)-th, so that a larger n lengthens every shard and moves nothing.
    [[nodiscard]] CHUNK_HD unsigned long long shard_len(int s) const noexcept
    {
        const auto first = static_cast<unsigned long long>(s);
        return first >= n ? 0 : (n - first + n_shards - 1) / n_shards;
    }

    /// @brief Buffer @p b of shard @p s.
    [[nodiscard]] CHUNK_HD T* buffer(unsigned long long s, unsigned long long b) const noexcept
    {
        return base + (s + n_shards * b) * S;
    }

    /// @brief The shard of @p buf, one of this arena's buffers.
    [[nodiscard]] CHUNK_HD unsigned long long shard_of(const T* buf) const noexcept
    {
        return static_cast<unsigned long long>(buf - base) / S % n_shards;
    }

    /// @brief Entry @p j of shard @p s's free-stack segment, interleaved as the buffers: the
    ///        arena's n entries from stack_offset hold every segment, whatever n.
    [[nodiscard]] CHUNK_HD unsigned long long stack_slot(unsigned long long s, unsigned long long j) const noexcept
    {
        return stack_offset + s + n_shards * j;
    }

    /// @brief Whether @p buf is one of this arena's buffers.
    [[nodiscard]] CHUNK_HD bool owns(const T* buf) const noexcept
    {
        return buf >= base && buf < base + n * S;
    }
};

/// @brief What a kernel gets of the arenas: trivially copyable, passed by value.
template <typename T, unsigned int S>
struct ArenaRef
{
    const ArenaDesc<T, S>* arenas     = nullptr; ///< n_arenas descriptors, the newest last
    int                    n_arenas   = 0;
    T**                    free_stack = nullptr; ///< one segment per shard of every arena

    /// @brief A buffer for chunk @p home, or nullptr when every arena is exhausted. Write
    ///        kernels only. Its contents are whatever its last owner left (zero bytes in an
    ///        arena of zero_fill: every giver back clears it first).
    [[nodiscard]] __device__ T* take(long long home) const noexcept;

    /// @brief A buffer from shard @p s of arena @p ar, or nullptr: the shard is empty.
    ///        @p stack_bits: the word of ar.stacked() that holds s's bit, loaded by the caller
    ///        with the avail word (no round trip of its own): a clear bit skips the pop.
    [[nodiscard]] __device__ T* take_from(const ArenaDesc<T, S>& ar, int s, unsigned stack_bits) const noexcept;

    /// @brief @p buf back to the free-stack segment of its shard. The compression pass
    ///        only, after DeviceArena::normalise(); no take() runs meanwhile.
    __device__ void give_back(T* buf) const noexcept;
};

/**
 * @brief The host side: owns the arenas, their shards and the free stack; hands ref() to
 *        kernels.
 * @tparam T element type, trivially copyable
 * @tparam S buffer size in elements (the chunk size)
 */
template <typename T, unsigned int S>
class DeviceArena
{
    static_assert(std::is_trivially_copyable_v<T>, "DeviceArena: buffers of trivially copyable elements");

  public:
    /// @brief A first arena of @p n_buffers buffers (none if 0: take() returns nullptr), its
    ///        buffers and bookkeeping in @p where memory (shared: take_host(), give_back_host()).
    ///        @p zero_fill: every arena's buffers of zero bytes when it is added (zero_filled_v;
    ///        the givers back keep them so). @p max_buffers: the buffers the array may hold at
    ///        once, one per chunk (0: unknown). Known, in device memory and of vm_min_granules
    ///        granules at least, the arena is one virtual range of twice that, which grows in
    ///        place (VmRange; CHUNK_VM_ARENA); its buffers() then round up to the granule.
    explicit DeviceArena(unsigned long long n_buffers,
                         Memory             where       = Memory::device,
                         bool               zero_fill   = false,
                         unsigned long long max_buffers = 0);
    ~DeviceArena();
    DeviceArena(const DeviceArena&)            = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&&)                 = delete;
    DeviceArena& operator=(DeviceArena&&)      = delete;

    /// @brief For a kernel; valid until the next grow().
    [[nodiscard]] ArenaRef<T, S> ref() const noexcept
    {
        return ref_;
    }

    /// @brief The arenas replaced by one virtual range for @p max_buffers buffers at most, as the
    ///        constructor makes it, holding as many buffers as before at least: for an array
    ///        built empty, which learns its size at its first resize(). Nothing is done, and
    ///        the arenas stay, unless every buffer is free, the range is worth it (the
    ///        constructor's rule) and the device grants the addresses. Between phases. Waits.
    /// @return in_place().
    /// @throws what grow() throws; the arena is then empty (no buffer), and still grows.
    bool move_in_place(unsigned long long max_buffers);

    /// @brief A new arena of @p more buffers, tried first by take(); in a virtual range, @p more
    ///        buffers at least mapped at its end (rounded up to the granule). Between phases, or in
    ///        a host phase with @p host_phase true: the device idle, no take_host() meanwhile,
    ///        other host threads on the descriptors and buffers.
    void grow(unsigned long long more, bool host_phase = false);

    /// @brief Whether the first arena is a virtual range that grows in place (see the
    ///        constructor). Once it is full, arenas follow it: arenas() > 1. False once a first
    ///        growth larger than the range made the first arena an ordinary one (bases_ owns it).
    [[nodiscard]] bool in_place() const noexcept
    {
        return vm_.base() != nullptr && (bases_.empty() || bases_.front().get() == nullptr);
    }

    /// @brief Every shard's top back to >= 0 and bump clamped to its length (a kernel):
    ///        before a kernel that gives back. Asynchronous.
    void normalise();

    /// @brief Buffers in every arena.
    [[nodiscard]] unsigned long long buffers() const noexcept
    {
        return total_;
    }

    /// @brief Bytes of the bookkeeping, the buffers apart: the arenas' descriptors and counts
    ///        (max_arenas slots), each arena's shards and masks, the free stack.
    [[nodiscard]] std::size_t table_bytes() const noexcept
    {
        return static_cast<std::size_t>(max_arenas) * (sizeof(ArenaDesc<T, S>) + sizeof(unsigned long long)) +
               descs_.size() * (static_cast<std::size_t>(n_shards) * sizeof(Shard) + 32 * sizeof(unsigned)) +
               static_cast<std::size_t>(total_) * sizeof(T*);
    }

    /// @brief Arenas so far.
    [[nodiscard]] int arenas() const noexcept
    {
        return ref_.n_arenas;
    }

    /// @brief Buffers taken and not given back (normalises, waits for the device): one kernel,
    ///        one copy, whatever the number of arenas.
    [[nodiscard]] unsigned long long in_use();

    /// @brief Frees the arenas none of whose buffers is in use, the largest first, while the
    ///        others keep free buffers for an eighth of those in use (the growth step: the next
    ///        phase does not grow again at once), and @p keep at least, and one arena is left.
    ///        Between phases, after the give backs; the free stack is compacted. Waits.
    ///        In a virtual range: its newest pieces, none of whose buffers is in use, on the
    ///        same terms (the first piece is kept).
    ///        Returns the buffers freed; with @p in_use_after, the buffers in use, counted
    ///        (also with one arena), which spares the caller an in_use() after it.
    unsigned long long release_free(unsigned long long keep = 0, unsigned long long* in_use_after = nullptr);

    /**
     * @brief release_free() of a virtual range that moves the buffers in use first: those past
     *        the cut are copied into free buffers before it, @p descs repointed, and the range
     *        cut at a piece's start, the first piece included, so that the free buffers past
     *        an eighth of those in use, and @p keep at least, go back to the device.
     * @details For an array whose first arena was a buffer per chunk (Array(n)): its buffers in
     *          use sit anywhere in the range, and release_free() gives back only past the last
     *          of them. Between phases, after the give backs: @p descs the only pointers into
     *          the arena (no spare slot, no lost list). Waits. Not in_place(), or more than one
     *          arena: release_free(@p keep, @p in_use_after).
     * @tparam Desc a chunk descriptor with a `buf` member, a buffer of the arena or not
     * @param descs        @p n_descs descriptors, on the device
     * @param n_descs      their number
     * @param keep         the free buffers left at least
     * @param in_use_after if not null, receives the buffers in use, as release_free()
     * @return the buffers given back
     */
    template <typename Desc>
    unsigned long long compact_in_place(Desc*               descs,
                                        long long           n_descs,
                                        unsigned long long  keep         = 0,
                                        unsigned long long* in_use_after = nullptr);

    /// @brief Where the buffers and the bookkeeping live.
    [[nodiscard]] Memory memory() const noexcept
    {
        return where_;
    }

    /// @brief take() on the host: a buffer for chunk @p home, or nullptr when every arena is
    ///        exhausted. Shared memory only, in a host phase (no kernel on the arena); host
    ///        threads take at once, lock-free, but not while grow() or give_back_host() runs.
    [[nodiscard]] T* take_host(long long home);

    /// @brief give_back() on the host: one caller, no take_host() meanwhile (a host phase's
    ///        end); normalise_host() first.
    void give_back_host(T* buf);

    /// @brief normalise() on the host: every shard's top back to >= 0, its bump clamped to its
    ///        length. One caller, no take_host() meanwhile.
    void normalise_host();

  private:
    /// @brief The virtual range of the first arena (in_place()) longer by @p more buffers;
    ///        false, nothing changed, when it would pass the reservation.
    bool grow_in_place(unsigned long long more);

    /// @brief release_free() of the one arena of a virtual range: its newest pieces.
    unsigned long long release_in_place(unsigned long long keep, unsigned long long* in_use_after);

    /// @brief The free stack able to hold @p entries (the old ones kept at their offsets), copied
    ///        by the host if @p by_host.
    void fit_stack(unsigned long long entries, bool by_host = false);

    /// @brief The virtual range of an arena of @p n_buffers, @p max_buffers at most; empty: none.
    [[nodiscard]] VmRange range_for(unsigned long long n_buffers, unsigned long long max_buffers) const;

    VmRange vm_; ///< the first arena's addresses, if in_place()
#if defined(CHUNK_EXP_ARENA_STATS)
    std::size_t vm_high_ = 0; ///< the most vm_ has had mapped (g_range_h[3], [4])
#endif
    unsigned long long stack_cap_ = 0; ///< entries the free stack holds
    // Owners, declared after vm_: given back before it unmaps. ref_ and descs_ hold views.
    std::vector<DeviceBuffer<T>>        bases_; ///< empty for the range (vm_ holds it)
    std::vector<DeviceBuffer<Shard>>    shards_;
    std::vector<DeviceBuffer<unsigned>> masks_;
    std::vector<ArenaDesc<T, S>>        descs_;
    DeviceBuffer<T*>                    free_stack_;   ///< ref_.free_stack
    DeviceBuffer<ArenaDesc<T, S>>       d_descs_;      ///< max_arenas slots on the device
    DeviceBuffer<unsigned long long>    d_used_;       ///< max_arenas counts (count_used)
    DeviceBuffer<unsigned char>         d_mark_;       ///< release_in_place(): a byte per buffer
    unsigned long long                  mark_cap_ = 0; ///< bytes of d_mark_

    /// @brief Normalises and counts the buffers in use in each arena: one kernel, one wait,
    ///        one copy of n_arenas counts.
    [[nodiscard]] std::vector<unsigned long long> count_used();
    unsigned long long                            total_ = 0;
    ArenaRef<T, S>                                ref_{};
    Memory                                        where_     = Memory::device;
    bool                                          zero_fill_ = false;
};

namespace kernels
{

/// @brief normalise_shards, then the buffers in use in each arena into @p used: one block,
///        one thread per shard of every arena; @p used zeroed first by the block. One launch
///        in place of the normalisation, a memset and a count (DeviceArena::count_used).
template <typename T, unsigned int S>
__global__ void normalise_count(ArenaRef<T, S> r, unsigned long long* used)
{
    for (int a = static_cast<int>(threadIdx.x); a < r.n_arenas; a += static_cast<int>(blockDim.x))
    {
        used[a] = 0;
    }
    __syncthreads();
    for (int a = 0; a < r.n_arenas; ++a)
    {
        const ArenaDesc<T, S>& ar = r.arenas[a];
        unsigned long long     n  = 0;
        for (int s = static_cast<int>(threadIdx.x); s < n_shards; s += static_cast<int>(blockDim.x))
        {
            Shard&                   sh  = ar.shards[s];
            const unsigned long long len = ar.shard_len(s);
            sh.top                       = sh.top < 0 ? 0 : sh.top;
            sh.bump                      = sh.bump > len ? len : sh.bump;
            n += sh.bump - static_cast<unsigned long long>(sh.top);
        }
        if (n != 0)
        {
            (void)fetch_add(&used[a], n);
        }
    }
}

/// @brief release_in_place(), step 1: the buffers the free stack holds marked in @p mark (one
///        byte per buffer of @p ar, zeroed before). One block per shard.
template <typename T, unsigned int S>
__global__ void mark_stacked(ArenaDesc<T, S> ar, T* const* stack, unsigned char* mark)
{
    const auto      s   = static_cast<unsigned long long>(blockIdx.x);
    const long long top = ar.shards[s].top; // normalised: >= 0
    for (long long j = static_cast<long long>(threadIdx.x); j < top; j += static_cast<long long>(blockDim.x))
    {
        const T* const e = stack[ar.stack_slot(s, static_cast<unsigned long long>(j))];
        mark[static_cast<unsigned long long>(e - ar.base) / S] = 1;
    }
}

/// @brief release_in_place(), step 2: into @p end, past the last buffer of @p ar in use (bumped,
///        not marked). Any grid.
template <typename T, unsigned int S>
__global__ void used_end(ArenaDesc<T, S> ar, const unsigned char* mark, unsigned long long* end)
{
    unsigned long long last   = 0;
    const auto         stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < ar.n; i += stride)
    {
        if (i / n_shards < ar.shards[i % n_shards].bump && mark[i] == 0)
        {
            last = i + 1; // i grows: the thread's last
        }
    }
    if (last != 0)
    {
        (void)fetch_max(end, last);
    }
}

/// Threads of the blocks of release_in_place()'s kernels.
inline constexpr unsigned cut_block = 256;

/// @brief release_in_place(), step 3: @p cut, the arena at its new length; each shard's segment
///        keeps its entries below cut.n, in order, in place (an entry moves only down), and its
///        bump is clamped. One block per shard, cut_block threads.
template <typename T, unsigned int S>
__global__ void cut_stack(ArenaDesc<T, S> cut, T** stack)
{
    __shared__ unsigned scan[cut_block];
    const auto          s   = static_cast<unsigned long long>(blockIdx.x);
    Shard&              sh  = cut.shards[s];
    const long long     top = sh.top;
    unsigned long long  k   = 0; // entries kept so far, the same in every thread
    for (long long j0 = 0; j0 < top; j0 += cut_block)
    {
        const long long j    = j0 + static_cast<long long>(threadIdx.x);
        T*              e    = nullptr;
        unsigned        keep = 0;
        if (j < top)
        {
            e    = stack[cut.stack_slot(s, static_cast<unsigned long long>(j))];
            keep = static_cast<unsigned long long>(e - cut.base) / S < cut.n ? 1U : 0U;
        }
        scan[threadIdx.x] = keep;
        __syncthreads(); // every entry of the round read before any is written
        for (unsigned d = 1; d < cut_block; d <<= 1U)
        {
            const unsigned v = threadIdx.x >= d ? scan[threadIdx.x - d] : 0U;
            __syncthreads();
            scan[threadIdx.x] += v;
            __syncthreads();
        }
        const unsigned at   = scan[threadIdx.x]; // inclusive
        const unsigned kept = scan[cut_block - 1];
        if (keep != 0)
        {
            stack[cut.stack_slot(s, k + at - 1)] = e; // k + at - 1 <= j
        }
        __syncthreads(); // scan reused
        k += kept;
    }
    if (threadIdx.x == 0)
    {
        const unsigned long long len = cut.shard_len(static_cast<int>(s));
        sh.top                       = static_cast<long long>(k);
        sh.bump                      = sh.bump > len ? len : sh.bump;
    }
}

/// @brief compact_in_place(), step 2: the buffers of @p ar below @p cut that are free (never
///        bumped, or marked as stacked in @p mark) listed into @p list, their count in
///        @p count (zeroed before). In no order. Any grid.
template <typename T, unsigned int S>
__global__ void list_free_below(ArenaDesc<T, S>      ar,
                                unsigned long long   cut,
                                const unsigned char* mark,
                                unsigned long long*  list,
                                unsigned long long*  count)
{
    const auto stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < cut; i += stride)
    {
        if (i / n_shards >= ar.shards[i % n_shards].bump || mark[i] != 0)
        {
            list[fetch_add(count, 1ULL)] = i;
        }
    }
}

/// @brief compact_in_place(), step 3: each descriptor of @p descs whose buffer is one of @p ar's
///        at or past @p cut takes the next free buffer of @p list (its index in @p taken) and
///        records the move (from, to) in @p moves; past @p limit entries of @p list, it keeps
///        its buffer (@p taken still counts it). Any grid.
template <typename Desc, typename T, unsigned int S>
__global__ void relocate_descs(Desc*                     descs,
                               long long                 n_descs,
                               ArenaDesc<T, S>           ar,
                               unsigned long long        cut,
                               const unsigned long long* list,
                               unsigned long long        limit,
                               unsigned long long*       taken,
                               unsigned long long*       moves)
{
    const auto stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (auto c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; c < n_descs; c += stride)
    {
        T* const buf = descs[c].buf;
        if (buf == nullptr || !ar.owns(buf))
        {
            continue;
        }
        const auto from = static_cast<unsigned long long>(buf - ar.base) / S;
        if (from < cut)
        {
            continue;
        }
        const unsigned long long k = fetch_add(taken, 1ULL);
        if (k >= limit)
        {
            continue;
        }
        const unsigned long long to = list[k];
        moves[2 * k]                = from;
        moves[2 * k + 1]            = to;
        descs[c].buf                = ar.base + to * S;
    }
}

/// @brief compact_in_place(), step 4: the buffers of @p moves copied, one block per move.
template <typename T, unsigned int S>
__global__ void copy_moves(T* base, const unsigned long long* moves, unsigned long long n_moves)
{
    for (auto k = static_cast<unsigned long long>(blockIdx.x); k < n_moves; k += gridDim.x)
    {
        const T* const from = base + moves[2 * k] * S;
        T* const       to   = base + moves[2 * k + 1] * S;
        for (unsigned u = threadIdx.x; u < S; u += blockDim.x)
        {
            to[u] = from[u];
        }
    }
}

/// @brief compact_in_place(), step 5: @p ar at its new length @p ar.n, every buffer bumped, the
///        free ones (@p list from @p first to @p last) back on their shards' free-stack
///        segments; then step 6 (shards_stack_tops) sets the tops. @p tops: n_shards counts,
///        zeroed before. Any grid.
template <typename T, unsigned int S>
__global__ void restack_free(ArenaDesc<T, S>           ar,
                             T**                       stack,
                             const unsigned long long* list,
                             unsigned long long        first,
                             unsigned long long        last,
                             unsigned long long*       tops)
{
    const auto stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    for (auto k = first + static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x; k < last; k += stride)
    {
        const unsigned long long i                         = list[k];
        const unsigned long long s                         = i % n_shards;
        stack[ar.stack_slot(s, fetch_add(&tops[s], 1ULL))] = ar.base + i * S;
    }
}

/// @brief compact_in_place(), step 6: each shard of @p ar every buffer bumped, @p tops entries
///        stacked; both masks set (a stale bit costs a look). One thread per shard.
template <typename T, unsigned int S>
__global__ void set_shards_compacted(ArenaDesc<T, S> ar, const unsigned long long* tops)
{
    for (int s = static_cast<int>(threadIdx.x); s < n_shards; s += static_cast<int>(blockDim.x))
    {
        Shard& sh = ar.shards[s];
        sh.top    = static_cast<long long>(tops[s]);
        sh.bump   = ar.shard_len(s);
    }
    for (int w = static_cast<int>(threadIdx.x); w < 2 * mask_words; w += static_cast<int>(blockDim.x))
    {
        ar.avail[w] = ~0U;
    }
}

/// @brief DeviceArena::normalise(): one thread per shard of every arena.
template <typename T, unsigned int S>
__global__ void normalise_shards(ArenaRef<T, S> r)
{
    for (int a = 0; a < r.n_arenas; ++a)
    {
        const ArenaDesc<T, S>& ar = r.arenas[a];
        for (int s = static_cast<int>(threadIdx.x); s < n_shards; s += static_cast<int>(blockDim.x))
        {
            Shard&                   sh  = ar.shards[s];
            const unsigned long long len = ar.shard_len(s);
            sh.top                       = sh.top < 0 ? 0 : sh.top;
            sh.bump                      = sh.bump > len ? len : sh.bump;
        }
    }
}

} // namespace kernels

// ---------------------------------------------------------------------------
// ArenaRef

/**
 * @details Per arena, the newest first: its two masks loaded at once (2 x mask_words words on
 *          one line, independent loads: one round trip), then the home shard if marked, then
 *          the next marked shards circularly, from these copies. A shard found empty clears
 *          its bit in the copy and in the arena. Before, the home shard's word was loaded,
 *          then each word of the scan again, one round trip after the other, on the way to
 *          the publication every writer of the chunk waits for. The copies are only indexed
 *          through word_at() and clear_bit(), unrolled selects: a word index known at run time
 *          only would put them in local memory, a stack round trip on that same path.
 */
template <typename T, unsigned int S>
[[nodiscard]] __device__ T* ArenaRef<T, S>::take(long long home) const noexcept
{
    // Word i of v, as a select over the constant indices.
    const auto word_at = [](const unsigned (&v)[mask_words], int i) noexcept
    {
        unsigned r = v[0];
#pragma unroll
        for (int w = 1; w < mask_words; ++w)
        {
            if (i == w)
            {
                r = v[w];
            }
        }
        return r;
    };
    // Bit s of v cleared, likewise.
    const auto clear_bit = [](unsigned (&v)[mask_words], int s) noexcept
    {
#pragma unroll
        for (int w = 0; w < mask_words; ++w)
        {
            if (s / 32 == w)
            {
                v[w] &= ~(1U << (s % 32));
            }
        }
    };
    const int s0 = static_cast<int>(static_cast<unsigned long long>(home) % n_shards);
#if defined(CHUNK_EXP_ARENA_STATS)
    int        visited = 0;
    int        tried   = 0;
    const auto done    = [&](bool found) noexcept
    {
        CHUNK_TS(0, 1);
        CHUNK_TS(1, visited);
        CHUNK_TS(2, tried);
        if (!found)
        {
            CHUNK_TS(7, 1);
        }
        CHUNK_TS(16 + stats_bucket(visited), 1);
        CHUNK_TS(24 + stats_bucket(n_arenas), 1);
    };
#endif
    for (int a = n_arenas - 1; a >= 0; --a)
    {
        const ArenaDesc<T, S>& ar = arenas[a];
#if defined(CHUNK_EXP_ARENA_STATS)
        ++visited;
#endif
        unsigned av[mask_words];
        unsigned st[mask_words];
#pragma unroll
        for (int w = 0; w < mask_words; ++w)
        {
            av[w] = load(&ar.avail[w]);
            st[w] = load(&ar.stacked()[w]);
        }
        int s = s0;
        for (int tries = 0; tries < n_shards; ++tries)
        {
            // The first marked shard from s, circularly (s's own word last for its low bits).
            int next = -1;
            for (int k = 0; k <= mask_words && next < 0; ++k)
            {
                const int word = (s / 32 + k) % mask_words;
                unsigned  bits = word_at(av, word);
                if (k == 0)
                {
                    bits &= ~0U << (s % 32);
                }
                if (bits != 0)
                {
                    next = word * 32 + __ffs(static_cast<int>(bits)) - 1;
                }
            }
            if (next < 0)
            {
#if defined(CHUNK_EXP_ARENA_STATS)
                if (tries == 0)
                {
                    CHUNK_TS(8, 1);
                }
#endif
                break; // the arena's mask is empty
            }
            s = next;
#if defined(CHUNK_EXP_ARENA_STATS)
            ++tried;
#endif
            if (T* const b = take_from(ar, s, word_at(st, s / 32)); b != nullptr)
            {
#if defined(CHUNK_EXP_ARENA_STATS)
                done(true);
#endif
                return b;
            }
            clear_bit(av, s);
            (void)fetch_and(&ar.avail[s / 32], ~(1U << (s % 32)));
        }
    }
#if defined(CHUNK_EXP_ARENA_STATS)
    done(false);
#endif
    return nullptr;
}

template <typename T, unsigned int S>
[[nodiscard]] __device__ T*
ArenaRef<T, S>::take_from(const ArenaDesc<T, S>& ar, int s, unsigned stack_bits) const noexcept
{
    Shard&                   sh  = ar.shards[s];
    const unsigned long long len = ar.shard_len(s);
    if ((stack_bits >> (s % 32) & 1U) != 0)
    {
        const long long top = fetch_add(&sh.top, -1LL) - 1;
        CHUNK_TS(3, 1);
        CHUNK_TS(4, top < 0 ? 1 : 0);
        if (top >= 0)
        {
            return free_stack[ar.stack_slot(static_cast<unsigned long long>(s), static_cast<unsigned long long>(top))];
        }
        // Nothing is pushed while a phase takes: the segment stays empty until the next pass.
        (void)fetch_and(&ar.stacked()[s / 32], ~(1U << (s % 32)));
    }
    const unsigned long long b = fetch_add(&sh.bump, 1ULL);
    CHUNK_TS(5, 1);
    CHUNK_TS(6, b < len ? 0 : 1);
    if (b < len)
    {
        return ar.buffer(static_cast<unsigned long long>(s), b);
    }
    return nullptr;
}

template <typename T, unsigned int S>
__device__ void ArenaRef<T, S>::give_back(T* buf) const noexcept
{
    for (int a = 0; a < n_arenas; ++a)
    {
        const ArenaDesc<T, S>& ar = arenas[a];
        if (ar.owns(buf))
        {
            const unsigned long long s                                         = ar.shard_of(buf);
            const long long          top                                       = fetch_add(&ar.shards[s].top, 1LL);
            free_stack[ar.stack_slot(s, static_cast<unsigned long long>(top))] = buf;
            // The mask is 4 words: every buffer a pass gives back went through an atomic on
            // them (MI300A, a connectivity's 2^20 chunks into motifs). The pass only pushes,
            // so a bit it sees set stays set until its end: a load first.
            const unsigned int bit     = 1U << (s % 32);
            unsigned* const    avail   = &ar.avail[s / 32];
            unsigned* const    stacked = &ar.stacked()[s / 32];
            if ((load(avail) & bit) == 0)
            {
                (void)fetch_or(avail, bit);
            }
            if ((load(stacked) & bit) == 0)
            {
                (void)fetch_or(stacked, bit);
            }
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// DeviceArena

namespace detail
{

/// @brief CHUNK_VM_ARENA: 0 (the arenas), 1 (a virtual range for any array of known size), -1
///        unset or empty (the size decides). Read once.
[[nodiscard]] inline int vm_arena_env() noexcept
{
    static const int v = []
    {
        const char* e = std::getenv("CHUNK_VM_ARENA");
        return e == nullptr || *e == '\0' ? -1 : (*e == '0' ? 0 : 1);
    }();
    return v;
}

/// @brief zero(), by the host if @p by_host (managed memory, the device idle).
template <typename U>
void zero_by(U* p, std::size_t n, bool by_host)
{
    static_assert(std::is_trivially_copyable_v<U>);
    if (by_host)
    {
        std::memset(static_cast<void*>(p), 0, n * sizeof(U));
        return;
    }
    zero(p, n);
}

/// @brief copy(), by the host if @p by_host (both sides host readable, the device idle).
template <typename U>
void copy_by(U* dst, const U* src, std::size_t n, bool by_host)
{
    static_assert(std::is_trivially_copyable_v<U>);
    if (by_host)
    {
        std::memcpy(static_cast<void*>(dst), static_cast<const void*>(src), n * sizeof(U));
        return;
    }
    copy(dst, src, n);
}

} // namespace detail

/// @details The range reserves twice @p max_buffers: an array holds more than a buffer per chunk
///          for a while (spare slots, the lost list, a resize()), and addresses cost nothing
///          (128 TiB). A range that cannot be had leaves the arenas, silently.
template <typename T, unsigned int S>
DeviceArena<T, S>::DeviceArena(unsigned long long n_buffers,
                               Memory             where,
                               bool               zero_fill,
                               unsigned long long max_buffers)
    : where_(where), zero_fill_(zero_fill)
{
    d_descs_    = DeviceBuffer<ArenaDesc<T, S>>(max_arenas, where_);
    d_used_     = DeviceBuffer<unsigned long long>(max_arenas);
    ref_.arenas = d_descs_.get();
    vm_         = range_for(n_buffers, max_buffers);
    grow(n_buffers);
}

/// @details A range of twice the most buffers, in device memory, where the device has the API,
///          CHUNK_VM_ARENA is not 0 and the buffers make vm_min_granules granules at least (or
///          CHUNK_VM_ARENA is 1); an empty one otherwise, or when the device refuses the addresses.
template <typename T, unsigned int S>
VmRange DeviceArena<T, S>::range_for(unsigned long long n_buffers, unsigned long long max_buffers) const
{
    const int env = detail::vm_arena_env();
    if (where_ == Memory::device && max_buffers > 0 && env != 0)
    {
        const std::size_t        gran = VmRange::granularity();
        const std::size_t        slot = static_cast<std::size_t>(S) * sizeof(T);
        const unsigned long long most = max_buffers > n_buffers ? max_buffers : n_buffers;
        if (gran != 0 && (env == 1 || static_cast<std::size_t>(most) * slot >= vm_min_granules * gran))
        {
            try
            {
                return VmRange(2 * static_cast<std::size_t>(most) * slot);
            }
            catch (const std::runtime_error&)
            {
                // the arenas
            }
        }
    }
    return VmRange{};
}

/// @details The range first: without it nothing changes. Then the arenas go (no buffer of
///          theirs is in use; the free stack keeps its room, its entries are dead with total_
///          at 0) and the range grows to their count, as a new arena's first growth.
template <typename T, unsigned int S>
bool DeviceArena<T, S>::move_in_place(unsigned long long max_buffers)
{
    if (in_place() || in_use() != 0)
    {
        return in_place();
    }
    VmRange range = range_for(total_, max_buffers);
    if (range.reserved() == 0)
    {
        return false;
    }
    synchronize();
    const unsigned long long held = total_;
    descs_.clear();
    bases_.clear();
    shards_.clear();
    masks_.clear();
    total_        = 0;
    ref_.n_arenas = 0;
    vm_           = std::move(range);
    grow(held);
    return in_place();
}

/// @details The owners give their blocks back, then vm_ (declared before them) waits for the
///          device, unmaps and frees the addresses.
template <typename T, unsigned int S>
DeviceArena<T, S>::~DeviceArena() = default;

/// @details The free stack grows with the arenas: the old segments are copied at the same
///          offsets (they may hold buffers given back), the new arena's segment follows.
///          In a host phase on a GPU without concurrent managed access the host zeroes and copies
///          the new blocks itself: a device memset or copy of one managed block takes every
///          managed page away from the host, and the threads writing elsewhere fault.
template <typename T, unsigned int S>
void DeviceArena<T, S>::grow(unsigned long long more, bool host_phase)
{
    if (more == 0)
    {
        return;
    }
    if (in_place() && descs_.size() <= 1 && grow_in_place(more))
    {
        return;
    }
    if (descs_.size() >= static_cast<std::size_t>(max_arenas))
    {
        throw std::runtime_error("shrink_array::device::DeviceArena::grow: more than max_arenas arenas");
    }
    const bool by_host = host_phase && where_ == Memory::shared && !concurrent_managed_access();
    // The four lists grow together or not at all: room first, so that no push_back below throws
    // once the memory is allocated; the owners give it back if a step throws.
    bases_.reserve(bases_.size() + 1);
    shards_.reserve(shards_.size() + 1);
    masks_.reserve(masks_.size() + 1);
    descs_.reserve(descs_.size() + 1);
    DeviceBuffer<T> base(static_cast<std::size_t>(more) * S, where_);
    if (zero_fill_)
    {
        // stream-ordered before any kernel that takes
        detail::zero_by(base.get(), static_cast<std::size_t>(more) * S, by_host);
    }
    DeviceBuffer<Shard> shards(n_shards, where_);
    detail::zero_by(shards.get(), n_shards, by_host);
    // 32 words: the avail mask (n_shards bits) alone on its 128-byte line
    std::vector<unsigned> mask(32, 0U);
    for (int s = 0; s < n_shards; ++s)
    {
        if (static_cast<unsigned long long>(s) < more)
        {
            mask[static_cast<std::size_t>(s / 32)] |= 1U << (s % 32);
        }
    }
    DeviceBuffer<unsigned> avail(mask.size(), where_);
    detail::copy_by(avail.get(), mask.data(), mask.size(), by_host);
    fit_stack(total_ + more, by_host);
    descs_.push_back(ArenaDesc<T, S>{base.get(), more, total_, shards.get(), avail.get()});
    bases_.push_back(std::move(base));
    shards_.push_back(std::move(shards));
    masks_.push_back(std::move(avail));
    total_ += more;
    detail::copy_by(d_descs_.get(), descs_.data(), descs_.size(), by_host);
    ref_.n_arenas = static_cast<int>(descs_.size());
    if (where_ == Memory::shared && !by_host)
    {
        // A host phase grows then takes at once (Array::host_take): take_host() reads the new
        // shards and the free stack fit_stack() copied on the host. The memsets and the
        // device-to-device copy are asynchronous to the host: done before it reads.
        synchronize();
    }
#if defined(CHUNK_EXP_ARENA_STATS)
    ++g_arenas_grown;
    g_arenas_live_max = std::max(g_arenas_live_max, g_arenas_grown - g_arenas_freed);
#endif
}

template <typename T, unsigned int S>
void DeviceArena<T, S>::fit_stack(unsigned long long entries, bool by_host)
{
    if (entries <= stack_cap_)
    {
        return;
    }
    DeviceBuffer<T*> stack(static_cast<std::size_t>(entries), where_);
    if (free_stack_.get() != nullptr)
    {
        detail::copy_by(stack.get(), free_stack_.get(), static_cast<std::size_t>(total_), by_host);
    }
    free_stack_     = std::move(stack);
    ref_.free_stack = free_stack_.get();
    stack_cap_      = entries;
}

template <typename T, unsigned int S>
void DeviceArena<T, S>::normalise()
{
    if (ref_.n_arenas > 0)
    {
        kernels::normalise_shards<<<1, n_shards>>>(ref_);
    }
}

template <typename T, unsigned int S>
[[nodiscard]] std::vector<unsigned long long> DeviceArena<T, S>::count_used()
{
    const int                       n = ref_.n_arenas;
    std::vector<unsigned long long> used(static_cast<std::size_t>(n), 0);
    if (n > 0)
    {
        kernels::normalise_count<<<1, n_shards>>>(ref_, d_used_.get());
        synchronize();
        copy(used.data(), d_used_.get(), used.size());
    }
    return used;
}

/// @details One copy of the arenas' counts: the shards were copied one arena after the other,
///          a copy and a wait each (an array grown by small steps, 20 arenas and more: in_use()
///          4x the cost with one arena; kokkos_shrink_bench zero_any 2^27, arenas from 1/64,
///          197 ms of the loop on the GH200, 260 on the MI300A, against 54 and 71).
template <typename T, unsigned int S>
[[nodiscard]] unsigned long long DeviceArena<T, S>::in_use()
{
    unsigned long long used = 0;
    for (const unsigned long long u : count_used())
    {
        used += u;
    }
    return used;
}

/// @details The use of each arena counted on the device (one kernel, one copy of n_arenas
///          counts). An arena of no buffer in use has every buffer in its free stack or never
///          bumped: no descriptor, lost list or spare slot points into it (they are given back
///          before: Array::finish, Array::compress). The kept arenas' free-stack segments move
///          to new offsets: entries are buffer addresses, which do not move.
template <typename T, unsigned int S>
unsigned long long DeviceArena<T, S>::release_free(unsigned long long keep, unsigned long long* in_use_after)
{
    const int n = ref_.n_arenas;
    if (in_place() && n == 1)
    {
#if defined(CHUNK_EXP_ARENA_STATS)
        const auto               t0     = std::chrono::steady_clock::now();
        const std::size_t        before = vm_.mapped();
        const unsigned long long r      = release_in_place(keep, in_use_after);
        g_range_h[5] += 1;
        g_range_h[6] +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        if (vm_.mapped() < before)
        {
            g_range_h[7] += 1;
            g_range_h[8] += static_cast<long long>(before - vm_.mapped());
        }
        return r;
#else
        return release_in_place(keep, in_use_after);
#endif
    }
    if (n <= 1 && in_use_after == nullptr)
    {
        return 0;
    }
    const std::vector<unsigned long long> used   = count_used();
    unsigned long long                    in_use = 0;
    for (const unsigned long long u : used)
    {
        in_use += u;
    }
    if (in_use_after != nullptr)
    {
        *in_use_after = in_use; // the freed arenas held none
    }
    if (n <= 1)
    {
        return 0;
    }
    const unsigned long long reserve   = in_use / 8 > keep ? in_use / 8 : keep;
    unsigned long long       free_left = total_ - in_use;
    std::vector<int>         order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y)
                     { return descs_[static_cast<std::size_t>(x)].n > descs_[static_cast<std::size_t>(y)].n; });
    std::vector<bool>  drop(static_cast<std::size_t>(n), false);
    int                kept  = n;
    unsigned long long freed = 0;
    for (const int a : order)
    {
        const unsigned long long len = descs_[static_cast<std::size_t>(a)].n;
        // The range stays (bases_ nullptr): the arenas behind it go first, then it grows again.
        if (used[static_cast<std::size_t>(a)] == 0 && kept > 1 && free_left - len >= reserve &&
            bases_[static_cast<std::size_t>(a)].get() != nullptr)
        {
            drop[static_cast<std::size_t>(a)] = true;
            --kept;
            free_left -= len;
            freed += len;
        }
    }
    if (freed == 0)
    {
        return 0;
    }
    DeviceBuffer<T*>                    stack(static_cast<std::size_t>(total_ - freed), where_);
    unsigned long long                  offset = 0;
    std::vector<DeviceBuffer<T>>        bases;
    std::vector<DeviceBuffer<Shard>>    shards;
    std::vector<DeviceBuffer<unsigned>> masks;
    std::vector<ArenaDesc<T, S>>        descs;
    // Room first: once an owner moves out of bases_, nothing below throws.
    bases.reserve(static_cast<std::size_t>(kept));
    shards.reserve(static_cast<std::size_t>(kept));
    masks.reserve(static_cast<std::size_t>(kept));
    descs.reserve(static_cast<std::size_t>(kept));
    for (std::size_t a = 0; a < static_cast<std::size_t>(n); ++a) // the copies, which may throw, first
    {
        if (!drop[a])
        {
            copy(stack.get() + offset, ref_.free_stack + descs_[a].stack_offset, static_cast<std::size_t>(descs_[a].n));
            offset += descs_[a].n;
        }
    }
    offset = 0;
    for (std::size_t a = 0; a < static_cast<std::size_t>(n); ++a)
    {
        if (drop[a])
        {
#if defined(CHUNK_EXP_ARENA_STATS)
            ++g_arenas_freed;
#endif
            bases_[a].reset();
            shards_[a].reset();
            masks_[a].reset();
            continue;
        }
        ArenaDesc<T, S> d = descs_[a];
        d.stack_offset    = offset;
        offset += d.n;
        bases.push_back(std::move(bases_[a]));
        shards.push_back(std::move(shards_[a]));
        masks.push_back(std::move(masks_[a]));
        descs.push_back(d);
    }
    free_stack_     = std::move(stack);
    ref_.free_stack = free_stack_.get(); // never the stack just given back
    bases_          = std::move(bases);
    shards_         = std::move(shards);
    masks_          = std::move(masks);
    descs_          = std::move(descs);
    total_ -= freed;
    stack_cap_ = total_;
    copy(d_descs_.get(), descs_.data(), descs_.size());
    ref_.n_arenas = static_cast<int>(descs_.size());
    return freed;
}

/// @details The interleaved shards: a larger n lengthens every shard, their bumps go on, the
///          free-stack entries keep their places. The buffers are those the mapped bytes hold
///          whole, the granule's tail included.
template <typename T, unsigned int S>
bool DeviceArena<T, S>::grow_in_place(unsigned long long more)
{
    const std::size_t        slot  = static_cast<std::size_t>(S) * sizeof(T);
    const unsigned long long old_n = total_;
    const std::size_t        need  = static_cast<std::size_t>(old_n + more) * slot;
    if (need > vm_.reserved())
    {
        return false;
    }
#if defined(CHUNK_EXP_ARENA_STATS)
    const auto        t0     = std::chrono::steady_clock::now();
    const std::size_t before = vm_.mapped();
#endif
    // In pieces of a 32nd of the reservation at most (a 16th of the array): a piece goes back
    // to the device whole (VmRange::unmap_to), so an Array(n), whose first growth maps the flat
    // array's memory at once, can give back most of it (compact_in_place). A failure unmaps the
    // pieces mapped here: nothing changed.
    const std::size_t gran    = vm_.granule();
    const std::size_t step    = (vm_.reserved() / 32 + gran - 1) / gran * gran;
    const std::size_t old_map = vm_.mapped();
    try
    {
        while (vm_.mapped() < need)
        {
            vm_.map_to(need - vm_.mapped() > step ? vm_.mapped() + step : need);
        }
    }
    catch (...)
    {
        (void)vm_.unmap_to(old_map);
        throw;
    }
#if defined(CHUNK_EXP_ARENA_STATS)
    const std::size_t again = (vm_high_ > before ? (vm_.mapped() < vm_high_ ? vm_.mapped() : vm_high_) - before : 0);
    g_range_h[2] += static_cast<long long>(vm_.mapped() - before);
    if (again > 0)
    {
        g_range_h[3] += 1;
        g_range_h[4] += static_cast<long long>(again);
    }
    vm_high_ = vm_.mapped() > vm_high_ ? vm_.mapped() : vm_high_;
#endif
    const auto new_n = static_cast<unsigned long long>(vm_.mapped() / slot);
    T* const   base  = static_cast<T*>(vm_.base());
    if (zero_fill_)
    {
        // From the old end: a buffer that straddled a piece given back has its head there.
        zero(base + old_n * S, static_cast<std::size_t>(new_n - old_n) * S);
    }
    if (descs_.empty())
    {
        DeviceBuffer<Shard> shards(n_shards, where_);
        zero(shards.get(), n_shards);
        DeviceBuffer<unsigned> masks(32, where_);
        zero(masks.get(), 32);
        bases_.reserve(1);
        shards_.reserve(1);
        masks_.reserve(1);
        descs_.reserve(1);
        descs_.push_back(ArenaDesc<T, S>{base, 0, 0, shards.get(), masks.get()});
        bases_.emplace_back(); // empty: vm_ frees the range
        shards_.push_back(std::move(shards));
        masks_.push_back(std::move(masks));
    }
    else
    {
        normalise(); // the bumps a phase overran back to the old lengths, before n grows
        synchronize();
    }
    // Every shard of the longer arena may hold a buffer: its avail bit set (a stale bit costs a
    // look); the stacked bits stay.
    std::vector<unsigned> mask(32, 0U);
    copy(mask.data(), masks_[0].get(), mask.size());
    for (int s = 0; s < n_shards; ++s)
    {
        if (static_cast<unsigned long long>(s) < new_n)
        {
            mask[static_cast<std::size_t>(s / 32)] |= 1U << (s % 32);
        }
    }
    copy(masks_[0].get(), mask.data(), mask.size());
    fit_stack(new_n);
    descs_[0].n = new_n;
    total_      = new_n;
    copy(d_descs_.get(), descs_.data(), 1);
    ref_.n_arenas = 1;
#if defined(CHUNK_EXP_ARENA_STATS)
    ++g_range_grown;
    synchronize(); // the zeroing in the time
    g_range_h[0] += 1;
    g_range_h[1] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
#endif
    return true;
}

/// @details The newest pieces past the first go while the free buffers left keep the reserve,
///          as release_free() drops arenas; the buffers a piece holds whole or in part go with
///          it. Then, on the device (kernels::mark_stacked, used_end, cut_stack): the buffers
///          of those pieces in use (bumped and not stacked) put the cut back past them; the cut
///          made, each shard's segment keeps its entries before it, in order, in place, and its
///          bump is clamped. Nothing is
///          read when the reserve forbids it, the common case (the bench's 2242 passes freed no
///          arena): one count, as with arenas.
template <typename T, unsigned int S>
unsigned long long DeviceArena<T, S>::release_in_place(unsigned long long keep, unsigned long long* in_use_after)
{
    const unsigned long long in_use = count_used()[0];
    if (in_use_after != nullptr)
    {
        *in_use_after = in_use;
    }
    const std::size_t        slot    = static_cast<std::size_t>(S) * sizeof(T);
    const unsigned long long n       = total_;
    const unsigned long long reserve = in_use / 8 > keep ? in_use / 8 : keep;
    const auto               cut_at  = [&](std::size_t q)
    { return q < vm_.pieces() ? static_cast<unsigned long long>(vm_.piece_begin(q) / slot) : n; };
    unsigned long long free_left = n - in_use;
    std::size_t        q         = vm_.pieces(); // the pieces from q on go
    while (q > 1)
    {
        const unsigned long long len = cut_at(q) - cut_at(q - 1);
        if (free_left < len || free_left - len < reserve)
        {
            break;
        }
        free_left -= len;
        --q;
    }
    if (q == vm_.pieces())
    {
        return 0;
    }
#if defined(CHUNK_EXP_ARENA_STATS)
    auto lap = std::chrono::steady_clock::now();
#endif
    // On the device: the buffers in use mark where the cut can be (the stack never comes to
    // the host: a copy of n pointers was 96 ms of a 630 ms loop on the MI300A).
    const ArenaDesc<T, S>& ar = descs_[0];
    if (mark_cap_ < n)
    {
        d_mark_   = DeviceBuffer<unsigned char>(static_cast<std::size_t>(n));
        mark_cap_ = n;
    }
    zero(d_mark_.get(), static_cast<std::size_t>(n));
    zero(d_used_.get(), 1);
    kernels::mark_stacked<<<n_shards, kernels::cut_block>>>(ar, ref_.free_stack, d_mark_.get());
    const auto     need = static_cast<unsigned>((n + kernels::cut_block - 1) / kernels::cut_block);
    const unsigned grid = need < 1024U ? need : 1024U;
    kernels::used_end<<<grid, kernels::cut_block>>>(ar, d_mark_.get(), d_used_.get());
    synchronize();
    unsigned long long used_end = 0; // past the last buffer in use
    copy(&used_end, d_used_.get(), 1);
#if defined(CHUNK_EXP_ARENA_STATS)
    range_lap(9, lap);
#endif
    while (q < vm_.pieces() && cut_at(q) < used_end)
    {
        ++q;
    }
    if (q == vm_.pieces())
    {
        return 0;
    }
    const unsigned long long new_n = cut_at(q);
    ArenaDesc<T, S>          cut   = ar;
    cut.n                          = new_n;
    kernels::cut_stack<<<n_shards, kernels::cut_block>>>(cut, ref_.free_stack);
#if defined(CHUNK_EXP_ARENA_STATS)
    range_lap(10, lap);
#endif
    descs_[0].n = new_n;
    total_      = new_n;
    copy(d_descs_.get(), descs_.data(), 1);
    synchronize(); // the cut done before the pieces go
#if defined(CHUNK_EXP_ARENA_STATS)
    synchronize();
    range_lap(11, lap);
    g_range_pieces_freed += static_cast<long long>(vm_.pieces() - q);
#endif
    (void)vm_.unmap_to(vm_.piece_begin(q));
#if defined(CHUNK_EXP_ARENA_STATS)
    synchronize();
    range_lap(12, lap);
#endif
    return n - new_n;
}

/// @details The cut: the first piece's start, past the first, at which an eighth of the buffers
///          in use, and @p keep, still fit before it with every buffer in use. Then, on the
///          device: the free buffers before the cut listed (kernels::mark_stacked,
///          list_free_below), each descriptor whose buffer is past it given the next of them
///          (relocate_descs) and its buffer copied (copy_moves), the arena at its new length with
///          every buffer bumped and the free ones stacked again (restack_free,
///          set_shards_compacted); then the pieces past the cut unmapped. One count, one wait
///          and one copy of a count when nothing can go, as release_in_place(). Nothing is
///          touched when the buffers in use and the descriptors disagree.
template <typename T, unsigned int S>
template <typename Desc>
unsigned long long DeviceArena<T, S>::compact_in_place(Desc*               descs,
                                                       long long           n_descs,
                                                       unsigned long long  keep,
                                                       unsigned long long* in_use_after)
{
    if (!in_place() || ref_.n_arenas != 1)
    {
        return release_free(keep, in_use_after);
    }
    const unsigned long long in_use = count_used()[0];
    if (in_use_after != nullptr)
    {
        *in_use_after = in_use;
    }
    const std::size_t        slot    = static_cast<std::size_t>(S) * sizeof(T);
    const unsigned long long n       = total_;
    const unsigned long long reserve = in_use / 8 > keep ? in_use / 8 : keep;
    const unsigned long long need    = in_use + reserve;
    const auto               cut_at  = [&](std::size_t q)
    { return q < vm_.pieces() ? static_cast<unsigned long long>(vm_.piece_begin(q) / slot) : n; };
    std::size_t q = vm_.pieces(); // the pieces from q on go
    while (q > 1 && cut_at(q - 1) >= need)
    {
        --q;
    }
    if (q == vm_.pieces())
    {
        return 0;
    }
    const unsigned long long cut     = cut_at(q);
    const ArenaDesc<T, S>&   ar      = descs_[0];
    const auto               grid_of = [](unsigned long long items)
    {
        const unsigned long long b = (items + kernels::cut_block - 1) / kernels::cut_block;
        return static_cast<unsigned>(b < 1 ? 1 : (b > 1024 ? 1024 : b));
    };

    // The free buffers before the cut.
    if (mark_cap_ < n)
    {
        d_mark_   = DeviceBuffer<unsigned char>(static_cast<std::size_t>(n));
        mark_cap_ = n;
    }
    zero(d_mark_.get(), static_cast<std::size_t>(n));
    const DeviceBuffer<unsigned long long> list(static_cast<std::size_t>(cut));
    const DeviceBuffer<unsigned long long> count(2); // the free ones listed, the ones taken
    zero(count.get(), 2);
    kernels::mark_stacked<<<n_shards, kernels::cut_block>>>(ar, ref_.free_stack, d_mark_.get());
    kernels::list_free_below<<<grid_of(cut), kernels::cut_block>>>(ar, cut, d_mark_.get(), list.get(), count.get());
    synchronize();
    unsigned long long n_free = 0;
    copy(&n_free, count.get(), 1);
    const unsigned long long below  = cut - n_free; // in use before the cut
    const unsigned long long movers = in_use > below ? in_use - below : 0;
    // The descriptors that name a buffer at or past the cut, counted before any is repointed
    // (relocate_descs with no entry to take). Counts that disagree -- a buffer in use that no
    // descriptor names, a parked or lost one of a phase not finished, or the reverse -- or more
    // to move than free buffers before the cut: no cut, and nothing touched. Repointing first
    // and finding out after left every free buffer past the cut out of the stacks for good,
    // counted in use (one unnamed buffer past the cut: 4095 buffers of 5120 lost).
    kernels::relocate_descs<Desc, T, S><<<grid_of(static_cast<unsigned long long>(n_descs)), kernels::cut_block>>>(
        descs, n_descs, ar, cut, list.get(), 0, count.get() + 1, nullptr);
    synchronize();
    unsigned long long named = 0;
    copy(&named, count.get() + 1, 1);
    if (movers > n_free || named != movers)
    {
        return 0;
    }
    // The buffers in use past the cut into free ones before it, their descriptors repointed.
    unsigned long long                     moved = 0;
    const DeviceBuffer<unsigned long long> moves(2 * static_cast<std::size_t>(movers > 0 ? movers : 1));
    zero(count.get() + 1, 1);
    kernels::relocate_descs<Desc, T, S><<<grid_of(static_cast<unsigned long long>(n_descs)), kernels::cut_block>>>(
        descs, n_descs, ar, cut, list.get(), movers, count.get() + 1, moves.get());
    synchronize();
    copy(&moved, count.get() + 1, 1);
    if (moved > 0)
    {
        kernels::copy_moves<T, S>
            <<<static_cast<unsigned>(moved < 65535 ? moved : 65535), kernels::cut_block>>>(ar.base, moves.get(), moved);
    }
    ArenaDesc<T, S> shaped = ar;
    shaped.n               = cut;
    const DeviceBuffer<unsigned long long> tops(n_shards);
    zero(tops.get(), n_shards);
    if (n_free > moved)
    {
        kernels::restack_free<<<grid_of(n_free - moved), kernels::cut_block>>>(shaped, ref_.free_stack, list.get(),
                                                                               moved, n_free, tops.get());
    }
    kernels::set_shards_compacted<<<1, n_shards>>>(shaped, tops.get());
    descs_[0].n = shaped.n;
    total_      = shaped.n;
    copy(d_descs_.get(), descs_.data(), 1);
    synchronize(); // the copies and the new stacks done before the pieces go
    (void)vm_.unmap_to(vm_.piece_begin(q));
    return n - cut;
}

/// @details The device's take() on the host: the newest arena first, the home shard then the
///          next ones; a pop of the shard's free stack (fetch_sub of its top), else a bump
///          (fetch_add), through std::atomic_ref -- the host threads take at once, no lock. A
///          load first skips an exhausted shard without an atomic on its line. As on the
///          device, nothing is pushed while the phase takes (give_back_host() is for its end):
///          the pops of a segment are distinct entries; a pop of an empty segment leaves top
///          below 0, a bump past the shard leaves bump beyond its length -- normalise_host()
///          brings them back.
template <typename T, unsigned int S>
[[nodiscard]] T* DeviceArena<T, S>::take_host(long long home)
{
    const int s0 = static_cast<int>(static_cast<unsigned long long>(home) % n_shards);
    for (std::size_t a = descs_.size(); a-- > 0;)
    {
        const ArenaDesc<T, S>& ar = descs_[a];
        for (int k = 0; k < n_shards; ++k)
        {
            const int                           s   = (s0 + k) % n_shards;
            Shard&                              sh  = ar.shards[s];
            const unsigned long long            len = ar.shard_len(s);
            std::atomic_ref<long long>          top(sh.top);
            std::atomic_ref<unsigned long long> bump(sh.bump);
            if (top.load(std::memory_order_relaxed) > 0)
            {
                const long long t = top.fetch_sub(1, std::memory_order_acq_rel) - 1;
                if (t >= 0)
                {
                    return ref_.free_stack[ar.stack_slot(static_cast<unsigned long long>(s),
                                                         static_cast<unsigned long long>(t))];
                }
            }
            if (bump.load(std::memory_order_relaxed) < len)
            {
                const unsigned long long b = bump.fetch_add(1, std::memory_order_relaxed);
                if (b < len)
                {
                    return ar.buffer(static_cast<unsigned long long>(s), b);
                }
            }
        }
    }
    return nullptr;
}

template <typename T, unsigned int S>
void DeviceArena<T, S>::normalise_host()
{
    for (const ArenaDesc<T, S>& ar : descs_)
    {
        for (int s = 0; s < n_shards; ++s)
        {
            Shard&                   sh  = ar.shards[s];
            const unsigned long long len = ar.shard_len(s);
            sh.top                       = sh.top < 0 ? 0 : sh.top;
            sh.bump                      = sh.bump > len ? len : sh.bump;
        }
    }
}

template <typename T, unsigned int S>
void DeviceArena<T, S>::give_back_host(T* buf)
{
    for (const ArenaDesc<T, S>& ar : descs_)
    {
        if (ar.owns(buf))
        {
            const unsigned long long s                                                 = ar.shard_of(buf);
            Shard&                   sh                                                = ar.shards[s];
            ref_.free_stack[ar.stack_slot(s, static_cast<unsigned long long>(sh.top))] = buf;
            ++sh.top;
            ar.avail[s / 32] |= 1U << (s % 32);
            ar.stacked()[s / 32] |= 1U << (s % 32);
            return;
        }
    }
}

} // namespace shrink_array::device
