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

/**
 * @file slab_arena.h
 * @brief Disjoint address-space arenas, so two slab pools can never collide.
 *
 * @par The hazard this makes impossible
 * With slabs taken from the general allocator, a freed op slab goes back to glibc,
 * the value pool can reobtain THE SAME ADDRESS while a deferred op still lives
 * there, and value writes overwrite the op's vtable.
 *
 * Each pool gets its own arena: large mmap reservations carved by a bump pointer,
 * never unmapped; freed slabs are recycled only WITHIN their arena.
 *
 * @par What that costs
 * A deallocated slab stays resident. EmptySlabSweep drops the pages of emptied
 * slabs while leaving their addresses valid and the slabs reusable.
 *
 * @note Three arenas, not two: ctx slabs can alias op slabs the same way.
 *       @see ArenaKind
 *
 * @warning The arenas are deliberately leaked. They must outlive every static
 *          and thread_local that might free into them at teardown. @see op_arena
 */

#pragma once

#include <sys/mman.h>    // mmap, madvise
#include <unistd.h>      // sysconf(_SC_PAGESIZE)
#include <algorithm>     // std::max, the high-water mark
#include <bit>           // std::bit_cast (addr_ptr), std::countr_zero (size_tag), std::has_single_bit
#include <cstddef>       // std::size_t, std::byte (region_base_)
#include <cstdint>       // std::uintptr_t, std::uint8_t
#include <cstdlib>       // std::getenv
#include <vector>        // std::vector
#include <mutex>         // std::mutex, std::scoped_lock, std::unique_lock
#include <atomic>        // std::atomic, std::memory_order_relaxed
#include <charconv>      // std::from_chars (CHUNK_RECLAIM_THREADS)
#include <cstring>       // std::strerror
#include <string_view>   // std::string_view (reclaim_env_number)
#include <array>         // std::array (reclaim_gap_count, Refused)
#include <unordered_map> // std::unordered_map
#include <system_error>  // std::errc (std::from_chars)

#include "fast_allocators/internal/raw_memory.h"       // address_bits
#include "fast_allocators/internal/flat_address_set.h" // detail::FlatAddressSet (the live slabs)
#include "fast_allocators/internal/pmp_loops.h"        // pmp::parallel_for (the sweeps)
#include "fast_allocators/internal/pmp_runtime.h"      // pmp::in_parallel, pmp::max_threads
#include "fast_allocators/internal/fatal.h"            // FAST_ALLOC_FATAL
#include "fast_allocators/internal/log_core.h"         // CHUNK_LOG, CHUNK_LOG_ALWAYS, logging::enabled (arena=info)

namespace fast_alloc
{

// The reclaim counters live in this lowest-level header so every user sees one definition.

/// @brief How many slabs have been advised away (by an EmptySlabSweep, by
///        SlabArena::advise_recycled(), or one by one by detail::advise_one_slab()).
///        A count of SLABS, not of syscalls: see reclaim_syscalls().
inline std::atomic<std::size_t>& reclaim_calls() noexcept
{
    static std::atomic<std::size_t> counter{0};
    return counter;
}
/// @brief How many bytes that represents.
inline std::atomic<std::size_t>& reclaim_bytes() noexcept
{
    static std::atomic<std::size_t> counter{0};
    return counter;
}
/// @brief How many madvise() system calls those slabs took; smaller than
///        reclaim_calls() when adjacent slabs are merged (each syscall is a TLB
///        shootdown to every CPU of the process).
inline std::atomic<std::size_t>& reclaim_syscalls() noexcept
{
    static std::atomic<std::size_t> counter{0};
    return counter;
}
/// @brief Wall time spent in EmptySlabSweep::flush() (sort, flags, madvise), ns.
inline std::atomic<std::size_t>& reclaim_sweep_ns() noexcept
{
    static std::atomic<std::size_t> counter{0};
    return counter;
}
/// @brief Number of non-empty EmptySlabSweep::flush() calls.
inline std::atomic<std::size_t>& reclaim_sweeps() noexcept
{
    static std::atomic<std::size_t> counter{0};
    return counter;
}

/// @brief Why a slab was NOT advised away, per reason: tells "nothing was
///        drained" from "drained but madvise could not take it".
///@{
inline std::atomic<std::size_t>& reclaim_skip_live() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
inline std::atomic<std::size_t>& reclaim_skip_unaligned() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
inline std::atomic<std::size_t>& reclaim_skip_small() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
/// @brief Where an EmptySlabSweep's runs break (CHUNK_LOG=arena=info only):
///        the gaps between two consecutive runs of one flush, by size in
///        slabs of the run they end -- [0] one slab, [1] 2-3, [2] 4-15,
///        [3] 16 or more, [4] not a whole number of slabs -- and in bytes.
///@{
inline std::array<std::atomic<std::size_t>, 5>& reclaim_gap_count() noexcept
{
    static std::array<std::atomic<std::size_t>, 5> count{};
    return count;
}
inline std::atomic<std::size_t>& reclaim_gap_bytes() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
///@}
/// @brief Empty slabs a sweep found already advised away and not allocated
///        from since (backptr_dropped): no madvise for them again.
inline std::atomic<std::size_t>& reclaim_skip_dropped() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
inline std::atomic<std::size_t>& reclaim_entered() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
///@}

/// @brief Free pages given back from slabs still in use (TCSlab::advise_free_pages):
///        bytes, madvise() calls, and slabs in use scanned.
///@{
inline std::atomic<std::size_t>& reclaim_partial_bytes() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
inline std::atomic<std::size_t>& reclaim_partial_syscalls() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
inline std::atomic<std::size_t>& reclaim_partial_scanned() noexcept
{
    static std::atomic<std::size_t> count{0};
    return count;
}
///@}

/// @brief A global counter alone on its cache lines.
/// @details Not a bare `static std::atomic`: the linker packs it next to other
///          globals read by every write, and each fetch_add then invalidates that
///          line on every core. 128: adjacent-line prefetch, 128-byte lines.
struct alignas(128) IsolatedCounter
{
    std::atomic<std::size_t> v{0};
};
static_assert(sizeof(IsolatedCounter) == 128, "IsolatedCounter must fill its alignment");

/// @brief What the chunk layer did with a buffer it stopped using: says whether
///        any block reached the allocator (parked blocks are retained by design).
///        Bumped through CHUNK_FREEPATH_INC (chunk/internal/freepath_counters.h).
///@{
inline std::atomic<std::size_t>& freepath_freed() noexcept
{
    static IsolatedCounter counter;
    return counter.v;
}
inline std::atomic<std::size_t>& freepath_park_own() noexcept
{
    static IsolatedCounter counter;
    return counter.v;
}
inline std::atomic<std::size_t>& freepath_park_foreign() noexcept
{
    static IsolatedCounter counter;
    return counter.v;
}
inline std::atomic<std::size_t>& freepath_kept_nomigrate() noexcept
{
    static IsolatedCounter counter;
    return counter.v;
}
///@}
/// @brief Materialisations routed with NO affinity key and with one. A large
///        keyless count while keys were granted means the key does not reach the
///        allocation: shared slabs never empty.
///@{
inline std::atomic<std::size_t>& freepath_alloc_key0() noexcept
{
    static IsolatedCounter counter;
    return counter.v;
}
inline std::atomic<std::size_t>& freepath_alloc_keyed() noexcept
{
    static IsolatedCounter counter;
    return counter.v;
}
///@}

namespace detail
{
/// @brief A non-negative integer from the environment, read once by the
///        caller's static; @p fallback when unset, empty or malformed (warned).
inline std::size_t reclaim_env_number(const char* name, std::size_t fallback) noexcept
{
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0')
    {
        return fallback;
    }
    const std::string_view text{env};
    const char* const      end   = text.data() + text.size();
    std::size_t            value = 0;
    if (const auto res = std::from_chars(text.data(), end, value); res.ec != std::errc{} || res.ptr != end)
    {
        CHUNK_LOG(warn, env, "{}=\"{}\" is not a valid value: ignored, {} kept", name, env, fallback);
        return fallback;
    }
    return value;
}

/// @brief CHUNK_RECLAIM_THREADS (default 1 = serial): threads issuing the
///        sweep's madvise calls; 0 = the backend's team size (pmp::max_threads(),
///        1 in a serial build).
inline int reclaim_sweep_threads() noexcept
{
    static const int threads = []
    {
        const std::size_t value = reclaim_env_number("CHUNK_RECLAIM_THREADS", 1);
        if (value == 0)
        {
            return pmp::max_threads();
        }
        return static_cast<int>(std::min<std::size_t>(value, 4096));
    }();
    return threads;
}

/// @brief The system page size, read once.
inline std::size_t reclaim_page_size() noexcept
{
    static const std::size_t page = []
    {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return ps > 0 ? static_cast<std::size_t>(ps) : std::size_t{0};
    }();
    return page;
}

/// @brief Address @p addr as a syscall argument (madvise, mincore); nothing
///        dereferences the result. Blocks handed to callers are stepped from the
///        region's base instead (SlabArena::allocate), which keeps provenance.
inline void* addr_ptr(std::uintptr_t addr) noexcept
{
    return std::bit_cast<void*>(addr);
}

/// @brief A byte range to advise away: @p len is a page multiple.
struct Run
{
    std::uintptr_t begin; ///< first byte of the run
    std::size_t    len;   ///< bytes, page multiple
};

/// @brief Merge, in place, the runs of @p spans (sorted by begin) that touch: [begin, begin + len) next to the next
///        one's begin. @p spans keeps the merged runs at its front and is resized to them.
/// @return Their total bytes.
inline std::size_t coalesce_runs(std::vector<Run>& spans) noexcept
{
    std::size_t runs  = 0;
    std::size_t bytes = 0;
    for (std::size_t first = 0; first < spans.size();)
    {
        std::size_t last = first;
        while (last + 1 < spans.size() && spans[last].begin + spans[last].len == spans[last + 1].begin)
        {
            ++last;
        }
        const std::uintptr_t begin = spans[first].begin;
        const std::size_t    len   = spans[last].begin + spans[last].len - begin;
        spans[runs++]              = Run{.begin = begin, .len = len};
        bytes += len;
        first = last + 1;
    }
    spans.resize(runs); // shrinking: no allocation
    return bytes;
}

/// @brief madvise(MADV_DONTNEED) every run, serially or from a team of CHUNK_RECLAIM_THREADS threads.
/// @details No nested team (the sweeps are meant for a quiescent, serial point), and not for a handful of runs: a
///          team costs more than it saves. Callers hold their own lock; the team does not need it.
inline void advise_runs(const std::vector<Run>& runs) noexcept
{
    const auto n_runs = static_cast<long>(runs.size());
    if (const int nthr = reclaim_sweep_threads();
        pmp::threaded && nthr > 1 && !pmp::in_parallel() && n_runs >= 4L * nthr)
    {
        const Run* data = runs.data();
        pmp::parallel_for(0L, n_runs, pmp::Options{.num_threads = nthr, .sched = pmp::Schedule::dynamic(16)},
                          [data](long i) { ::madvise(addr_ptr(data[i].begin), data[i].len, MADV_DONTNEED); });
        return;
    }
    for (const Run& run : runs)
    {
        ::madvise(addr_ptr(run.begin), run.len, MADV_DONTNEED);
    }
}

/// @brief The checks before a slab is advised away, without the syscall: how
///        many bytes of @p slab may be advised away, or 0 if none. Bumps the
///        reclaim_entered() / reclaim_skip_*() counters.
template <typename Slab>
std::size_t reclaimable_bytes(const Slab* slab) noexcept
{
    reclaim_entered().fetch_add(1, std::memory_order_relaxed);
    if (slab == nullptr || slab->n_live != 0)
    {
        if (slab != nullptr)
        {
            reclaim_skip_live().fetch_add(1, std::memory_order_relaxed);
        }
        return 0;
    }
    const void* base = slab->data;
    const auto  len  = static_cast<std::size_t>(slab->slab_bytes());
    if (base == nullptr || len == 0)
    {
        return 0;
    }
    const std::size_t up = reclaim_page_size();
    if (up == 0)
    {
        return 0;
    }
    if ((fast_alloc::address_bits(base) % up) != 0)
    {
        reclaim_skip_unaligned().fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const std::size_t adv = (len / up) * up;
    if (adv == 0)
    {
        reclaim_skip_small().fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    return adv;
}

/**
 * @brief Give ONE emptied slab's pages back, on its own: the fallback of
 *        EmptySlabSweep::add() when the batch cannot grow (bad_alloc).
 * @details A sweep of one slab: same checks, flag-before-madvise and counters;
 *          rationale and preconditions are EmptySlabSweep's. No other caller is
 *          meant to exist (it cannot merge adjacent slabs).
 * @return true if the pages were dropped and @p slab was flagged.
 */
template <typename Slab>
bool advise_one_slab(Slab* slab) noexcept
{
    const std::size_t adv = detail::reclaimable_bytes(slab);
    if (adv == 0)
    {
        return false;
    }
    if (slab->backptr_dropped)
    {
        // Already given back, and nothing allocated from it since.
        reclaim_skip_dropped().fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Flag first: the trailing back-pointer is no longer trusted until alloc() restores it.
    slab->backptr_dropped = true;
    ::madvise(slab->data, adv, MADV_DONTNEED);
    reclaim_calls().fetch_add(1, std::memory_order_relaxed);
    reclaim_syscalls().fetch_add(1, std::memory_order_relaxed);
    reclaim_bytes().fetch_add(adv, std::memory_order_relaxed);
    return true;
}
} // namespace detail

/**
 * @brief Give emptied slabs' resident pages back, the last page included, with
 *        ONE madvise() per run of adjacent slabs.
 *
 * @tparam Slab Duck-typed on `n_live`, `data`, `slab_bytes()` and
 *         `backptr_dropped`. A template so those members need only be complete
 *         at instantiation.
 *
 * @par Giving a slab's pages back
 *          MADV_DONTNEED returns the pages but keeps the mapping: the address
 *          stays valid and the next allocation faults fresh zero pages in. Safe
 *          only for a pool whose free list lives OUTSIDE the slab (the value
 *          family); the op/ctx family threads it through the freed elements.
 *
 *          The last page, holding the self back-pointer TCSlab::slab_from()
 *          reads on every free, is advised too (kept, it is the whole residue of
 *          a large re-chunk). Nobody can read it: the slab holds no block
 *          (n_live == 0), and alloc() restores it before handing a block out; the
 *          slab's flag records that.
 *
 * @par Batching
 *          Each MADV_DONTNEED is a syscall plus a TLB shootdown to every CPU of
 *          the process. Same-size slabs are mostly contiguous, so merging turns
 *          thousands of calls into a few.
 *
 *          add() only records the slab. flush() drops duplicates, runs
 *          detail::reclaimable_bytes() on each, sorts by address, merges runs
 *          whose bytes touch, sets backptr_dropped on every slab of a run, then
 *          advises it. A slab whose advisable length is shorter than the slab ends
 *          its run, so nothing outside a slab is advised.
 *
 *          A slab already advised and untouched since (backptr_dropped) bridges
 *          two runs, but a run made of such slabs only is not advised again.
 *
 * @warning Two preconditions, not checkable here, held from the first add() until
 *          flush() returns: every collected slab is empty as a FACT, not just by
 *          n_live; and no alloc() from them can interleave (it could restore the
 *          back-pointer only to have the madvise wipe it). A re-chunk's quiescent
 *          end-of-move point qualifies; a free path does not.
 */
template <typename Slab>
class EmptySlabSweep
{
  public:
    EmptySlabSweep()                                 = default;
    EmptySlabSweep(const EmptySlabSweep&)            = delete;
    EmptySlabSweep& operator=(const EmptySlabSweep&) = delete;
    EmptySlabSweep(EmptySlabSweep&&)                 = delete;
    EmptySlabSweep& operator=(EmptySlabSweep&&)      = delete;
    /// @brief Anything collected and not yet flushed is flushed: a collected
    ///        slab is never silently left resident.
    ~EmptySlabSweep()
    {
        flush();
    }

    /// @brief Collect @p slab; flush() decides whether it is advised away (see
    ///        detail::reclaimable_bytes() for the checks).
    void add(Slab* slab) noexcept;

    /// @brief Advise every collected slab away, one madvise() per run.
    /// @details Sort, checks, runs, flags and counters serially; then the madvise
    ///          calls, from CHUNK_RECLAIM_THREADS threads (serial by default): every
    ///          flag is set before the first madvise. Timed (reclaim_sweep_ns).
    /// @return Number of slabs advised.
    std::size_t flush() noexcept;

  private:
    struct Item
    {
        std::uintptr_t begin;   ///< slab->data, set by flush()
        std::size_t    len;     ///< advisable bytes (page multiple), set by flush()
        Slab*          slab;    ///< to set backptr_dropped
        bool           dropped; ///< already advised away, untouched since; set by flush()
    };
    std::vector<Item>        items_;
    std::vector<detail::Run> runs_;
};

/**
 * @brief A growable bump arena whose mmap reservations are never unmapped.
 *
 * @details Recycles freed slabs through a per-size free list; nothing goes back to
 *          the OS, so an address it handed out is never handed out by another
 *          allocator.
 *
 * @note One mutex guards everything: not a hot path (one call per slab).
 *
 * @warning Growing STRANDS the rest of the previous reservation: many oversized
 *          requests would waste the tail of each region.
 */
class SlabArena
{
  public:
    /// @brief The smallest slab alignment and size allocate() takes: the arena keeps
    ///        log2(size) in the low bits of a slab's address (FlatAddressSet).
    static constexpr std::size_t min_slab_bytes = detail::FlatAddressSet::tag_align;
    static_assert(std::has_single_bit(min_slab_bytes), "min_slab_bytes: a power of two");

    /**
     * @brief Create an empty arena; the first allocate() maps its first region.
     * @param name Short label, used only in diagnostics.
     * @param reservation_chunk Size of each mmap reservation. A request larger
     *        than this gets its own region, rounded up to 2 MiB.
     */
    explicit SlabArena(const char* name, std::size_t reservation_chunk = (static_cast<std::size_t>(256) << 20U))
        : name_(name), reservation_chunk_(reservation_chunk)
    {
    }

    /**
     * @brief Hand out @p size bytes aligned to @p align.
     * @param size  Slab size in bytes, a power of two; also the free-list key
     *        it is recycled under.
     * @param align Required alignment of the slab: a power of two, at least
     *        #min_slab_bytes (64). Fatal otherwise: the arena keeps
     *        log2(@p size) in the low bits of the slab's address.
     * @param rank Rank asking (TCSlab::owner_rank), -1 if none: a slab a
     *        re-chunk recycled (recycle_batch) is taken first from this rank's
     *        list, then from the others', before the free list and the cursor.
     * @return Never null: a failed mmap aborts.
     * @details Prefers an exactly-@p size slab from the free list, falls back to
     *          bumping the cursor, and grows the reservation if that does not
     *          fit.
     * @warning Aborts if the free list hands back a slab still marked live (a
     *          slab recycled with blocks in it). Unconditional and fatal on
     *          purpose: cheap here, and silent recovery would hide the bug.
     */
    void* allocate(std::size_t size, std::size_t align, int rank = -1);

    /**
     * @brief Up to @p n slabs under ONE lock: @p out[0..k) receives them, the
     *        one to hand out first LAST.
     * @param size, align, rank As allocate().
     * @param out Room for @p n slabs.
     * @param n Most slabs wanted (n >= 1).
     * @return k, 1 <= k <= n: several only from @p rank's own resident
     *         recycled slabs, otherwise the one slab allocate() would give
     *         (a batch never touches memory ahead of need).
     * @details For a pool that takes its slabs a few at a time (TCSlabPool's spares):
     *          one lock per slab queued all the ranks on this mutex during a re-chunk.
     */
    std::size_t allocate_batch(std::size_t size, std::size_t align, int rank, void** out, std::size_t n);

    /**
     * @brief Take a slab back into THIS arena's free list. Never to the OS.
     * @param block The slab, as returned by allocate(); null is a no-op.
     * @param size The size it was allocated with. The arena keeps that size
     *        with the slab and frees it at it: another size warns (arena=warn)
     *        and is not used -- the free list is keyed by size, and a slab on
     *        another size's list would go out again at that size.
     * @note An unknown or already-freed slab warns and is dropped rather than
     *       aborting: at teardown a ~TCTypeCAllocator may free a slab whose
     *       bookkeeping is gone (harmless). A live slab handed out again is
     *       fatal, in allocate().
     */
    void deallocate(void* block, std::size_t size) noexcept;

    /**
     * @brief Take back @p count slabs a re-chunk has just emptied, for the next
     *        allocate() of rank @p rank. One lock for the whole batch.
     * @param blocks The slabs, as returned by allocate(); their headers are
     *        gone (TCSlabPool::recycle_empty_slabs). Null entries are skipped.
     * @param count Number of entries in @p blocks.
     * @param size Their allocation size: the key allocate() looks them up by.
     *        A slab handed out at another size warns and goes to the free list
     *        of that size instead (as deallocate()).
     * @param rank The rank that held them (-1 counts as 0): allocate(size, ..,
     *        rank) takes them back first, their pages having been first
     *        touched there.
     * @details Unlike deallocate(), the slabs KEEP their pages: the re-chunk's next
     *          slice reuses them without page faults. What it does not take stays
     *          resident too.
     * @note An unknown or already-freed slab warns and is dropped, as in
     *       deallocate().
     */
    void recycle_batch(void* const* blocks, std::size_t count, std::size_t size, int rank) noexcept;

  private:
    /// @brief The slabs a recycle_batch() did not take, to warn about once #mtx_ is released.
    struct Refused
    {
        /// @brief One of them.
        struct Slab
        {
            void*       block = nullptr; ///< Its address.
            std::size_t given = 0;       ///< The size it was handed out at; 0: not a live slab.
        };
        std::array<Slab, 8> first{};   ///< The first ones; the others are only counted.
        std::size_t         count = 0; ///< All of them.

        /// @brief Count @p block, and keep it when there is room.
        void add(void* block, std::size_t given) noexcept
        {
            if (count < first.size())
            {
                first[count] = Slab{.block = block, .given = given};
            }
            ++count;
        }
    };

    /// @brief deallocate() under #mtx_: the size @p block was handed out at, 0 when it is not a live slab.
    std::size_t deallocate_locked(void* block) noexcept;

    /// @brief recycle_batch() under #mtx_; may throw std::bad_alloc, which recycle_batch() reports.
    void recycle_batch_locked(void* const* blocks, std::size_t count, std::size_t size, int rank, Refused& refused);

  public:
    /**
     * @brief Give back the pages of every recycled slab nobody took and that
     *        was not advised yet: one madvise per run of adjacent slabs.
     * @param keep_bytes Leave up to this many bytes of not-yet-advised slabs
     *        resident, split evenly over the ranks (0 = advise them all).
     *        Each rank keeps its newest ones -- the end of its list, which
     *        allocate() takes first -- and its resident slabs are moved
     *        behind its advised ones, so they are handed out first.
     * @return Number of slabs advised.
     * @details The slabs stay on their rank's list, without pages, each advised once.
     *          Under the lock, so none is taken while its pages are dropped. Whole
     *          slabs: TCSlab::alloc_block rewrites the back-pointer.
     * @pre Meant for a quiescent point (TypeStateRegistry::trim_reuse_pools()
     *      calls it, keep_bytes 0).
     * @warning With CHUNK_RECLAIM_THREADS > 1 the advice runs from a team opened under
     *          the lock: a caller with an OMPT tool suspends its callbacks around the
     *          call, or parallel_end may re-enter this arena and deadlock
     *          (TypeStateRegistry::trim_reuse_pools).
     */
    std::size_t advise_recycled(std::size_t keep_bytes = 0) noexcept;

    /**
     * @brief Bytes of this arena's mappings resident RIGHT NOW (mincore()).
     * @details `live` counts slabs handed out, madvise'd ones included, and the
     *          reclaim counters are cumulative: neither is resident memory at a
     *          given moment. One mincore() per mapping, one byte of scratch per
     *          page -- meant for a trace point, not a hot path.
     */
    [[nodiscard]] std::size_t resident_bytes() const noexcept;

    /// @brief Bytes currently handed out (slabs, madvise'd ones included).
    [[nodiscard]] std::size_t live_bytes() const noexcept
    {
        const std::scoped_lock lk(mtx_);
        return bytes_live_;
    }

    /// @brief Bytes of address space reserved by this arena (never shrinks).
    [[nodiscard]] std::size_t mapped_bytes() const noexcept;

    /**
     * @brief Write one line of arena accounting to the log (CHUNK_LOG_ALWAYS, channel arena).
     * @param when Free-text label for the moment of the call.
     *
     * @details The main numbers answer different questions:
     *          - `mapped`   virtual reservation, the sum of the mmap regions.
     *                       Never shrinks, and is NOT resident memory -- a 256
     *                       MiB reservation costs nothing until touched.
     *          - `live`     bytes currently handed out.
     *          - `high`     high-water mark of `live` since the run began.
     *          - `freelist` bytes given back through deallocate(), waiting for reuse.
     *                       Nothing advises their pages away.
     *          - `recycled` bytes given back by recycle_batch(): resident until
     *                       advise_recycled().
     */
    void report(const char* when) const noexcept;

  private:
    /// @brief One mmap reservation, as a half-open address range.
    struct Region
    {
        std::uintptr_t begin; ///< First address of the mapping.
        std::uintptr_t end;   ///< One past its last address.
    };

    /// @brief allocate()'s body, #mtx_ held.
    void* allocate_locked(std::size_t size, std::size_t align, int rank);

    /// @brief Fatal unless @p size and @p align are powers of two and @p align
    ///        is at least FlatAddressSet::tag_align: #live_ keeps log2(@p size)
    ///        in the low bits of the slab's address.
    void check_geometry(std::size_t size, std::size_t align) const;

    /// @brief The tag #live_ keeps for a slab of @p size (a power of two).
    [[nodiscard]] static unsigned size_tag(std::size_t size) noexcept
    {
        return static_cast<unsigned>(std::countr_zero(size));
    }

    /// @brief The size a #live_ tag stands for.
    [[nodiscard]] static std::size_t tag_size(unsigned tag) noexcept
    {
        return std::size_t{1} << tag;
    }

    /// @brief A slab of @p size from the recycled lists (recycle_batch), or
    ///        null: rank @p rank's list first, then the following ranks' in
    ///        turn (neighbouring ranks, usually the same socket).
    /// @pre The lock is held.
    void* pop_recycled(std::size_t size, int rank) noexcept;

    /// @brief Map a fresh reservation and restart the bump cursor in it.
    /// @param min_bytes Lower bound for the new region; larger than
    ///        #reservation_chunk_ rounds up to a 2 MiB multiple.
    /// @warning Abandons the tail of the current region. @see SlabArena
    void grow(std::size_t min_bytes);

    /// @brief Round @p value up to a multiple of @p align. @p align must be a power of two.
    static std::uintptr_t align_up(std::uintptr_t value, std::size_t align) noexcept
    {
        return (value + (align - 1)) & ~(static_cast<std::uintptr_t>(align) - 1);
    }

    const char*         name_;                  ///< Diagnostic label only.
    std::size_t         reservation_chunk_;     ///< Size of each new mmap region.
    std::byte*          region_base_ = nullptr; ///< The current region's start: allocate() steps from it.
    std::uintptr_t      cursor_      = 0;       ///< Bump pointer inside the current region.
    std::uintptr_t      region_end_  = 0;       ///< End of the current region.
    std::vector<Region> regions_;               ///< Every reservation, for the reports.

    /// @brief Slabs given back through deallocate(), keyed by their exact allocation size.
    std::unordered_map<std::size_t, std::vector<void*>> free_lists_;

    /// @brief Slabs currently handed out: lets allocate() refuse to recycle a live one
    ///        (the corruption check). A flat table, no malloc per slab.
    detail::FlatAddressSet live_;

    /// @brief A slab given back by recycle_batch(); advised = its pages were
    ///        dropped since (advise_recycled()).
    struct Recycled
    {
        void* block;
        bool  advised;
    };
    /// @brief One size's recycled slabs, a list per rank that gave them back.
    struct RecycledLists
    {
        std::vector<std::vector<Recycled>> by_rank;
        std::size_t                        count = 0; ///< Over every rank.
    };
    /// @brief Recycled slabs, keyed by their exact allocation size. Taken by
    ///        allocate() before #free_lists_. Never holds a live slab.
    std::unordered_map<std::size_t, RecycledLists> recycled_;
    std::size_t                                    recycled_in_      = 0; ///< Slabs ever given to recycle_batch().
    std::size_t                                    recycled_out_     = 0; ///< ... and taken back by allocate().
    std::size_t                                    recycled_foreign_ = 0; ///< ... by another rank than the giver.
    std::size_t                                    recycled_advised_ = 0; ///< ... advised before being taken.

    std::size_t        bytes_live_    = 0; ///< Bytes currently handed out.
    std::size_t        bytes_high_    = 0; ///< High-water mark of #bytes_live_.
    std::size_t        alloc_calls_   = 0; ///< Slabs ever handed out.
    std::size_t        dealloc_calls_ = 0; ///< Slabs ever taken back (recycle_batch() included).
    std::size_t        dealloc_bytes_ = 0; ///< The bytes of those.
    mutable std::mutex mtx_;               ///< Guards everything above.
};

/**
 * @brief The arena backing the deferred-operation pool.
 *
 * @warning IMMORTAL on purpose (never deleted), so it outlives every static and
 *          thread_local that deallocates at exit. Do not make it a function-local
 *          `static SlabArena`.
 */
inline SlabArena& op_arena()
{
    static auto* arena = new SlabArena("ops");
    return *arena;
}

/// @brief The arena backing the deferred-operation CONTEXT pool.
/// @copydetails op_arena
inline SlabArena& ctx_arena()
{
    static auto* arena = new SlabArena("ctx");
    return *arena;
}

/// @brief The arena backing the chunk value slabs.
/// @copydetails op_arena
inline SlabArena& value_arena()
{
    static auto* arena = new SlabArena("values");
    return *arena;
}

/**
 * @brief Which arena an allocator draws its slabs from.
 *
 * @details The three must never share an address: value data or a ctx layout
 *          landing on a live op overwrites its vtable. Hence three reservations.
 *
 * @warning The default is Op. A pool that holds values or contexts has to say
 *          so before its first slab -- @see TCSlabPool::set_arena.
 */
enum class ArenaKind : std::uint8_t
{
    op,   ///< Deferred operations.
    ctx,  ///< Their contexts.
    value ///< Chunk value buffers.
};

/// @brief The arena for @p kind.
inline SlabArena& arena_for(ArenaKind kind)
{
    using enum ArenaKind;
    switch (kind)
    {
        case ctx:
            return ctx_arena();
        case value:
            return value_arena();
        case op:
        default:
            return op_arena();
    }
}

/// @brief Is arena reporting switched on (CHUNK_LOG=arena=info)?
/// @details Read ONCE, at the first call: later logging::configure() has no effect.
inline bool arena_report_enabled() noexcept
{
    static const bool on = logging::enabled(logging::Channel::arena, logging::Level::info);
    return on;
}

/**
 * @brief Report all three arenas and the reclaim counters, if enabled.
 * @param when Free-text label for the moment of the call.
 * @details Called at each phase end, after its flush and compression pass: tells an RSS
 *          gap of free-list and recycled bytes from one of genuinely live bytes.
 */
inline void report_all_arenas(const char* when) noexcept
{
    if (!arena_report_enabled())
    {
        return;
    }
    op_arena().report(when);
    ctx_arena().report(when);
    value_arena().report(when);
    CHUNK_LOG_ALWAYS(
        arena,
        "reclaim {:<16} madvise_calls={}  slabs={}  advised={} MiB  (emptied-slab calls={}, skipped: still-live={} "
        "unaligned={} too-small={} already-advised={})  sweep={:.1f} ms in {} flushes (threads={})",
        when, reclaim_syscalls().load(std::memory_order_relaxed), reclaim_calls().load(std::memory_order_relaxed),
        reclaim_bytes().load(std::memory_order_relaxed) >> 20U, reclaim_entered().load(std::memory_order_relaxed),
        reclaim_skip_live().load(std::memory_order_relaxed), reclaim_skip_unaligned().load(std::memory_order_relaxed),
        reclaim_skip_small().load(std::memory_order_relaxed), reclaim_skip_dropped().load(std::memory_order_relaxed),
        static_cast<double>(reclaim_sweep_ns().load(std::memory_order_relaxed)) * 1e-6,
        reclaim_sweeps().load(std::memory_order_relaxed), detail::reclaim_sweep_threads());
    const auto gap = [](std::size_t i) { return reclaim_gap_count()[i].load(std::memory_order_relaxed); };
    CHUNK_LOG_ALWAYS(arena, "gaps    {:<16} 1 slab={}  2-3={}  4-15={}  16+={}  other={}  bytes={} MiB", when, gap(0),
                     gap(1), gap(2), gap(3), gap(4), reclaim_gap_bytes().load(std::memory_order_relaxed) >> 20U);
    CHUNK_LOG_ALWAYS(arena, "partial {:<16} madvise_calls={}  advised={} MiB  (slabs in use scanned={})", when,
                     reclaim_partial_syscalls().load(std::memory_order_relaxed),
                     reclaim_partial_bytes().load(std::memory_order_relaxed) >> 20U,
                     reclaim_partial_scanned().load(std::memory_order_relaxed));
    CHUNK_LOG_ALWAYS(arena, "freepath {:<15} freed={}  parked_own={}  parked_foreign={}  kept_no_migrate={}", when,
                     freepath_freed().load(std::memory_order_relaxed),
                     freepath_park_own().load(std::memory_order_relaxed),
                     freepath_park_foreign().load(std::memory_order_relaxed),
                     freepath_kept_nomigrate().load(std::memory_order_relaxed));
    CHUNK_LOG_ALWAYS(arena, "freepath {:<15} materialised: keyed={}  keyless={}", when,
                     freepath_alloc_keyed().load(std::memory_order_relaxed),
                     freepath_alloc_key0().load(std::memory_order_relaxed));
}

} // namespace fast_alloc

#include "fast_allocators/internal/slab_arena_inline.h" // the template bodies
