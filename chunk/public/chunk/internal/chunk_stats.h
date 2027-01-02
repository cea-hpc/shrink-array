/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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
 * @file chunk_stats.h
 * @brief Instrumentation counters (-DCHUNK_STATS). OFF by default: every
 *        increment/query below then compiles to nothing.
 *
 * Design:
 *   - Per variant: counters are indexed by \<ChunkType\>\::stat_variant (0 zero,
 *     1 zero_or_value, 2 zero_any); the end-of-run report shows one block each.
 *   - Per thread: each thread bumps its own cache-line aligned slot (indexed by
 *     rank): no atomics, no false sharing. Summed once, at display time.
 *   - Increments are templated on the chunk type: inc_chunk_read<C>() routes to
 *     g_chunk_stats[C::stat_variant][rank].
 */

#include <algorithm>   // std::min (reduce_chunk_stats)
#include <array>       // std::array
#include <bit>         // std::bit_cast (ChunkCounters::operator+=)
#include <chrono>      // g_chunk_stats_t0, the rates Runtime::chunk_stats() prints
#include <cstdint>     // std::int64_t
#include <map>         // std::map
#include <mutex>       // std::mutex, std::scoped_lock
#include <concepts>    // ChunkStatsZeroComparable
#include <cstddef>     // std::size_t
#include <string_view> // chunk_variant_name
#include <type_traits> // std::has_unique_object_representations_v

#include "chunk/internal/pmp_chunk.h"    // get_thr_rank_fast / CHUNK_PMP_RANK_BOUND
#include "chunk/config.h"                // build_config::chunk_dynamic
#include "chunk/internal/abi_settings.h" // CHUNK_STATS_MAX_THR
#include "chunk/internal/same_value.h"   // same_value

namespace shrink_array
{

/// @brief Number of chunk variants tracked: zero (0), zero_or_value (1), zero_any (2).
inline constexpr int chunk_stats_n_variant = 3;

// Threads are bounded by CHUNK_STATS_MAX_THR (internal/abi_settings.h): a plain static table.

/// @brief Display name for each variant, indexed by stat_variant.
inline constexpr std::array<std::string_view, chunk_stats_n_variant> chunk_variant_name = {"zero", "zero_or_value",
                                                                                           "zero_any"};

/// @brief Bytes of a value buffer of @p n_elems elements of chunk type @p C, as allocated
///        (C::storage_units: whole words for a packed Bit chunk). Every release must count
///        the same bytes, or the live figure (alloc + reused - freed) drifts.
template <typename C, typename T>
[[nodiscard]] constexpr std::int64_t chunk_buffer_bytes(std::size_t n_elems) noexcept
{
    return static_cast<std::int64_t>(sizeof(T) * C::storage_units(n_elems));
}

/**
 * @brief The event counters. Members of type std::int64_t only: operator+= adds them all
 *        without naming them, so a new counter is written here and in its increment.
 */
struct ChunkCounters
{
    std::int64_t alloc           = 0;
    std::int64_t write           = 0;
    std::int64_t read            = 0; ///< reads served from a materialised buffer
    std::int64_t read_const      = 0; ///< reads served straight from the constant (compressed chunk)
    std::int64_t read_sync       = 0; ///< accesses that had to enter the slow sync path
    std::int64_t read_sync_cross = 0; ///< of those, the ones needing the cross-rank walk
    std::int64_t dirty_gate      = 0; ///< accesses on a chunk whose dirty bit is set: the precise gate is tested
    std::int64_t dirty_open      = 0; ///< of those, the gate open: the (sticky) bit outlived the chunk's deferred ops
    std::int64_t create          = 0;
    std::int64_t list            = 0;
    std::int64_t bytes_alloc     = 0; ///< bytes from FRESH allocations (alloc events)
    std::int64_t bytes_reused    = 0; ///< bytes handed out from the reuse list (list events)
    std::int64_t bytes_freed     = 0; ///< bytes returned by a real compression (compress events)
    std::int64_t teardown_clear  = 0; ///< chunks released by the teardown sweep (NOT a compression)
    /// buffers released without a compression (a re-chunk's old storage, teardown
    /// sweeps, a buffer that lost the install CAS); their bytes are in bytes_freed too,
    /// so the live figures (alloc + reused - freed, create - compress - released) stay
    /// right across re-chunks
    std::int64_t released = 0;
    /// chunks found at the constant when the array is destroyed (born-compressed +
    /// real compressions; see print_compression_stats)
    std::int64_t still_compressed_at_exit = 0;
    std::int64_t compress                 = 0; ///< successful compressions (a block was released)
    std::int64_t release_park             = 0; ///< compress breakdown: buffers parked by compress_and_release
    std::int64_t release_pool             = 0; ///< compress breakdown: buffers returned via free_block_to_pool
    std::int64_t release_free             = 0; ///< compress breakdown: buffers freed via free_values
    std::int64_t compress_attempt         = 0; ///< chunks scanned as compression candidates
    std::int64_t mark_ok                  = 0; ///< writes that newly marked a chunk as candidate (CAS 0->1)
    std::int64_t mark_refused             = 0; ///< writes refused because the chunk was ALREADY flagged
    std::int64_t scan_read                = 0; ///< element reads done BY those scans (not application reads)
    std::int64_t rechunk                  = 0; ///< rechunk_to() operations (geometry changes)
    std::int64_t rechunk_rebuilt          = 0; ///< new chunks actually rebuilt by those rechunks
    std::int64_t rechunk_skipped          = 0; ///< new chunks left compressed (nothing to rebuild)
    /// Write/compress handshake, the rare side. A gate_start past its first flush check and
    /// a gate_flush each run one heavy_barrier() (a membarrier() in an asymmetric phase); a
    /// gate_driver runs none.
    std::int64_t gate_start             = 0; ///< CompressionManager::start() entered
    std::int64_t gate_start_flush_yield = 0; ///< ... of which yielded to a flush (either check)
    std::int64_t gate_start_yield_late =
        0; ///< ... of those, at the re-check AFTER the writer wait (hard held, writers deferred for nothing)
    std::int64_t gate_start_deferred = 0; ///< ... of which gave up after the writer-wait budget
    /// start()'s writer window, timed: the writer-flag scans (any_thread_writing*,
    /// O(ranks)) within the whole wait, i.e. what a cheaper scan could save.
    std::int64_t gate_scan        = 0; ///< writer-flag scans start() made
    std::int64_t gate_scan_ns     = 0; ///< ... nanoseconds inside them
    std::int64_t gate_window_ns   = 0; ///< nanoseconds start() spent in its writer window (scans, pauses, yields)
    std::int64_t gate_flush       = 0; ///< announce_flush() calls (flush_deferred, flush_chunk_all_ranks)
    std::int64_t gate_deferred    = 0; ///< writes deferred (enqueue_deferred_write): a compressor was in flight
    std::int64_t gate_wait        = 0; ///< wait_out_compressor() calls (a writer found the gate shut)
    std::int64_t gate_mark_hit    = 0; ///< ... of which because ITS chunk was marked by a compressor's pass
    std::int64_t gate_wait_yields = 0; ///< ... yields spent there (one per 1000 pauses)
    std::int64_t gate_driver      = 0; ///< run_slow_path() drivers (a writer sent to the slow path)

    /// @brief Add every counter of @p other.
    ChunkCounters& operator+=(const ChunkCounters& other) noexcept
    {
        using Values = std::array<std::int64_t, sizeof(ChunkCounters) / sizeof(std::int64_t)>;
        static_assert(std::has_unique_object_representations_v<ChunkCounters>);
        auto       sum = std::bit_cast<Values>(*this);
        const auto add = std::bit_cast<Values>(other);
        for (std::size_t i = 0; i < sum.size(); ++i)
        {
            sum[i] += add[i];
        }
        return *this = std::bit_cast<ChunkCounters>(sum);
    }
};

/// @brief One (variant, thread) slot of counters, on cache lines of its own.
struct alignas(64) ChunkStatsThr : ChunkCounters
{
};

#if CHUNK_OPT_STATS
/// @brief Program start, for the per-second rates Runtime::chunk_stats() shows
///        next to the gate counters. Static init: as early as the counters.
inline const std::chrono::steady_clock::time_point g_chunk_stats_t0 = std::chrono::steady_clock::now();
#endif

/// @brief [variant][thread] counter table. Defined once in chunk_std.cpp, in a CHUNK_STATS
///        build only: the other builds never name it outside a discarded statement.
extern std::array<std::array<ChunkStatsThr, CHUNK_STATS_MAX_THR>, chunk_stats_n_variant> g_chunk_stats;

/// @brief A rank at or past CHUNK_STATS_MAX_THR counts in rank 0's slot, which two threads then
///        write with no synchronisation: the counts are approximate from there. Says so once,
///        on stderr. Defined in chunk_std.cpp, in a CHUNK_STATS build only.
void note_stats_rank_beyond_table(int rank) noexcept;

/**
 * @brief Current thread's counter slot for the variant of a chunk type.
 * @tparam C Chunk type (selects the variant, C::stat_variant).
 * @return Reference to this thread's slot. Bounds-guarded: a rank past the
 *         table falls back to slot 0 rather than corrupting memory.
 *
 * Uses the cached rank (get_thr_rank_fast): an increment runs on every read and
 * write, and the raw CHUNK_PMP_THREAD_RANK call is a noticeable share of a stats
 * build's cost.
 */
template <typename C>
[[nodiscard]] ChunkStatsThr& chunk_stats_slot() noexcept
{
    int rank = get_thr_rank_fast();
    if (rank < 0 || rank >= CHUNK_STATS_MAX_THR) [[unlikely]]
    {
        if (rank >= CHUNK_STATS_MAX_THR)
        {
            note_stats_rank_beyond_table(rank);
        }
        rank = 0;
    }
    return g_chunk_stats[C::stat_variant][rank];
}

/**
 * @brief Add @p n to one counter of the current thread. Nothing without CHUNK_STATS.
 * @details always_inline: the increments sit on every read and write, and must stay free
 *          in a Debug build too.
 * @tparam C       Chunk type (selects the variant slot).
 * @tparam Counter The counter, e.g. &ChunkCounters::read.
 */
template <typename C, std::int64_t ChunkCounters::* Counter>
[[gnu::always_inline]] inline void bump_chunk_stat([[maybe_unused]] std::int64_t n = 1) noexcept
{
    if constexpr (chunk_config::stats)
    {
        chunk_stats_slot<C>().*Counter += n;
    }
}

// ---- increments (templated on the chunk type; no atomics) ------------------

/// @brief Count one fresh allocation.
template <typename C>
void inc_chunk_alloc() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::alloc>();
}
/// @brief Count one read served from a materialised buffer.
template <typename C>
void inc_chunk_read() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::read>();
}
/// @brief Count one read served straight from the constant (compressed chunk).
template <typename C>
void inc_chunk_read_const() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::read_const>();
}
/// @brief Count one access that had to enter the slow sync path.
template <typename C>
void inc_chunk_read_sync() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::read_sync>();
}
/// @brief Count one of those slow-sync accesses that needed the cross-rank walk.
template <typename C>
void inc_chunk_read_sync_cross() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::read_sync_cross>();
}
/// @brief Count one access on a dirty chunk (ArrayChunkBase::sync_chunk); @p open:
///        its precise gate let it through, nothing pending to wait for.
template <typename C>
void inc_chunk_dirty_gate(bool open) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::dirty_gate>();
    bump_chunk_stat<C, &ChunkCounters::dirty_open>(open ? 1 : 0);
}
/// @brief Count one chunk creation.
template <typename C>
void inc_chunk_create() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::create>();
}
/// @brief Count one block handed out from the reuse list.
template <typename C>
void inc_chunk_list() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::list>();
}
/// @brief Add @p bytes bytes from a fresh allocation (alloc event).
/// @param bytes Bytes allocated.
template <typename C>
void add_chunk_bytes_alloc(std::int64_t bytes) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::bytes_alloc>(bytes);
}
/// @brief Add @p bytes bytes handed out from the reuse list (list event).
/// @param bytes Bytes reused.
template <typename C>
void add_chunk_bytes_reused(std::int64_t bytes) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::bytes_reused>(bytes);
}
/// @brief Add @p bytes bytes returned by a real compression (compress event).
/// @param bytes Bytes freed.
template <typename C>
void add_chunk_bytes_freed(std::int64_t bytes) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::bytes_freed>(bytes);
}
/// @brief Count one chunk released by the teardown sweep (NOT a compression).
template <typename C>
void inc_chunk_teardown_clear() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::teardown_clear>();
}
/// @brief Count @p n buffers released WITHOUT a compression, @p bytes in all.
/// @param n     Buffers released.
/// @param bytes Their total size in bytes.
template <typename C>
void add_chunk_released(std::int64_t n, std::int64_t bytes) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::released>(n);
    bump_chunk_stat<C, &ChunkCounters::bytes_freed>(bytes);
}
/// @brief Add `n_items` chunks found at the constant when the array is destroyed.
/// @param n_items Number of still-compressed chunks found.
template <typename C>
void add_chunk_still_compressed_at_exit(std::int64_t n_items) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::still_compressed_at_exit>(n_items);
}
/// @brief Count one successful compression (a block was released).
template <typename C>
void inc_chunk_compress() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::compress>();
}
/// @brief Compress breakdown: count one buffer parked by compress_and_release.
template <typename C>
void inc_chunk_release_park() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::release_park>();
}
/// @brief Compress breakdown: count one buffer returned via free_block_to_pool.
template <typename C>
void inc_chunk_release_pool() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::release_pool>();
}
/// @brief Compress breakdown: count one buffer freed via free_values.
template <typename C>
void inc_chunk_release_free() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::release_free>();
}
/// @brief Count one chunk scanned as a compression candidate.
template <typename C>
void inc_chunk_compress_attempt() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::compress_attempt>();
}
/// @brief Count one write that newly marked a chunk as a candidate (CAS 0->1).
template <typename C>
void inc_chunk_mark_ok() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::mark_ok>();
}
/// @brief Count one write refused because the chunk was ALREADY flagged.
template <typename C>
void inc_chunk_mark_refused() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::mark_refused>();
}
/// @brief Count one CompressionManager::start() entered.
template <typename C>
void inc_chunk_gate_start() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_start>();
}
/// @brief Count one start() that yielded to a flush.
template <typename C>
void inc_chunk_gate_start_flush_yield() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_start_flush_yield>();
}
/// @brief Count one start() that yielded at the re-check, after the writer wait.
template <typename C>
void inc_chunk_gate_start_yield_late() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_start_yield_late>();
}
/// @brief Count one start() that gave up after the writer-wait budget.
template <typename C>
void inc_chunk_gate_start_deferred() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_start_deferred>();
}
/// @brief Count one writer-flag scan of start(), of @p ns nanoseconds.
template <typename C>
void add_chunk_gate_scan(std::int64_t ns) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_scan>();
    bump_chunk_stat<C, &ChunkCounters::gate_scan_ns>(ns);
}
/// @brief Add @p ns nanoseconds of start()'s writer window.
template <typename C>
void add_chunk_gate_window(std::int64_t ns) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_window_ns>(ns);
}
/// @brief Count one announce_flush().
template <typename C>
void inc_chunk_gate_flush() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_flush>();
}
/// @brief Count one run_slow_path() driver.
template <typename C>
void inc_chunk_gate_driver() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_driver>();
}
/// @brief Count one write deferred to a per-rank queue.
template <typename C>
void inc_chunk_gate_deferred() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_deferred>();
}
/// @brief Count one writer-side wait for a compressor, and the yields it spent.
template <typename C>
void inc_chunk_gate_wait(int yields, bool mark_hit) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::gate_wait>();
    bump_chunk_stat<C, &ChunkCounters::gate_wait_yields>(yields);
    bump_chunk_stat<C, &ChunkCounters::gate_mark_hit>(mark_hit ? 1 : 0);
}
/// @brief Count one element read done BY a compression-candidate scan (not an application read).
template <typename C>
void inc_chunk_scan_read() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::scan_read>();
}
/// @brief Count @p count element reads done by one scan (ChunkBase::scan_constants and friends).
template <typename C>
void add_chunk_scan_read(std::int64_t count) noexcept
{
    bump_chunk_stat<C, &ChunkCounters::scan_read>(count);
}
/// @brief Count one rechunk_to() operation (geometry change).
template <typename C>
void inc_chunk_rechunk() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::rechunk>();
}
/// @brief Count one new chunk actually rebuilt by a rechunk.
template <typename C>
void inc_chunk_rechunk_rebuilt() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::rechunk_rebuilt>();
}
/// @brief Count one new chunk left compressed by a rechunk (nothing to rebuild).
template <typename C>
void inc_chunk_rechunk_skipped() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::rechunk_skipped>();
}

/// @brief Count one write, unconditionally (see the value-aware overload below).
template <typename C>
void inc_chunk_write() noexcept
{
    bump_chunk_stat<C, &ChunkCounters::write>();
}

/**
 * @brief Whether V can be compared to a zero-initialised V, so
 *        inc_chunk_write(V) can skip counting a write that is itself a
 *        compressible zero.
 * @details The zero is V{}, the value the library compresses: 0 for an
 *          arithmetic type, a complex zero, the all-zero aggregate. Not
 *          V(0): for an aggregate (Point3, Pair16) it initialises the first
 *          member only (-Wmissing-field-initializers), and std::complex has
 *          no operator!=(complex, int). V can even be a Proxy (proxy-to-proxy
 *          assign), which is not default-constructible: not zero-comparable,
 *          every such write is counted.
 * @tparam V Type being written.
 */
template <typename V>
concept ChunkStatsZeroComparable = requires(const V& value) {
    { value == V{} } -> std::convertible_to<bool>;
};

/**
 * @brief Count a write, skipping values that are zero (the library
 *        compresses zeros, so a zero write does not materialise anything).
 *        The zero test is only applied when it is well-formed for V (see
 *        ChunkStatsZeroComparable); anything we cannot test is simply counted.
 * @tparam C Chunk type (selects the variant slot).
 * @tparam V Type of the value being written.
 * @param v Value being written.
 */
template <typename C, typename V>
void inc_chunk_write([[maybe_unused]] V v) noexcept
{
    if constexpr (!chunk_config::stats)
    {
        // Nothing to count: the comparison below is not even compiled.
    }
    else if constexpr (ChunkStatsZeroComparable<V>)
    {
        if (!same_value(v, V{})) // -0.0 is not the zero a compressed chunk holds
        {
            bump_chunk_stat<C, &ChunkCounters::write>();
        }
    }
    else
    {
        bump_chunk_stat<C, &ChunkCounters::write>();
    }
}

// ---- reduction / lifecycle -------------------------------------------------

#if CHUNK_OPT_STATS

/**
 * @brief Dyn-only, end-of-life state: how many arrays had each chunk size when
 *        they were destroyed, per variant ([chunk size] -> [array count]).
 * @details Written only when an array is destroyed (rare), hence a mutex. Static
 *          builds (chunk_dynamic == false) never touch it: one compile-time size.
 */
inline std::array<std::mutex, chunk_stats_n_variant> g_chunk_size_dist_mutex;
/// @brief See g_chunk_size_dist_mutex.
inline std::array<std::map<unsigned int, std::int64_t>, chunk_stats_n_variant> g_chunk_size_dist;

/**
 * @brief Record one array's current chunk size in the end-of-life size
 *        distribution (g_chunk_size_dist). No-op on static builds. Exists
 *        only in CHUNK_STATS builds (see below).
 * @tparam C Chunk type (selects the variant slot).
 * @param size The array's current chunk size.
 */
template <typename C>
void record_chunk_size_at_exit(unsigned int size) noexcept
{
    if constexpr (build_config::chunk_dynamic && chunk_config::stats)
    {
        const std::scoped_lock lock(g_chunk_size_dist_mutex[C::stat_variant]);
        ++g_chunk_size_dist[C::stat_variant][size];
    }
}

/**
 * @brief Totals for one variant, summed over all threads.
 * @param variant Chunk variant index (see stat_variant / chunk_variant_name).
 * @return A ChunkStatsThr holding the sum of every thread's slot for that variant.
 */
inline ChunkStatsThr reduce_chunk_stats(int variant) noexcept
{
    ChunkStatsThr acc{};
    // Every rank seen, not omp_get_max_threads() now: a larger num_threads(), or an
    // omp_set_num_threads() since, would leave ranks out of the sum.
    const int nthr = std::min<int>(CHUNK_PMP_RANK_BOUND, CHUNK_STATS_MAX_THR);
    for (int t = 0; t < nthr; ++t)
    {
        acc += g_chunk_stats[variant][t];
    }
    return acc;
}

// record_chunk_size_at_exit() and reduce_chunk_stats() exist in a CHUNK_STATS build only:
// every call to the former is under `if constexpr (chunk_config::stats)`
// (zero*_array_inline.h), the callers of the latter are under `#if CHUNK_OPT_STATS`.

#endif // CHUNK_OPT_STATS

} // namespace shrink_array
