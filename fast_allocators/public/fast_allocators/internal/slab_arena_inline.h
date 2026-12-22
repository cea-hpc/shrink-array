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
#include <ranges>     // std::views::reverse (the recycled list, from the back)
#include <algorithm>  // std::max, std::min, std::ranges::sort, std::stable_partition
#include <array>      // std::array (resident_bytes)
#include <atomic>     // std::memory_order_relaxed
#include <bit>        // std::has_single_bit, std::countr_zero (live_'s size tags)
#include <chrono>     // std::chrono::duration_cast, std::chrono::nanoseconds, std::chrono::steady_clock
#include <cstddef>    // std::byte, std::size_t
#include <cstdint>    // std::uintptr_t
#include <cstring>    // std::strerror
#include <functional> // std::less
#include <limits>     // std::numeric_limits (the slab size bound)
#include <mutex>      // std::scoped_lock
#include <new>        // std::bad_alloc (the noexcept deallocate / recycle_batch)
#include <utility>    // std::cmp_less
#include <vector>     // std::vector

#include "fast_allocators/slab_arena.h" // the class these bodies belong to

namespace fast_alloc
{

// ---------------------------------------------------------------------------
// fast_alloc::EmptySlabSweep<Slab>
// ---------------------------------------------------------------------------

template <typename Slab>
void EmptySlabSweep<Slab>::add(Slab* slab) noexcept
{
    if (slab == nullptr)
    {
        return;
    }
    try
    {
        items_.push_back(Item{0, 0, slab, false});
    }
    catch (...)
    {
        // Out of memory for the batch: advise this one on its own rather
        // than leave it resident.
        detail::advise_one_slab(slab);
    }
}

template <typename Slab>
std::size_t EmptySlabSweep<Slab>::flush() noexcept
{
    if (items_.empty())
    {
        return 0;
    }
    // Whatever path this flush leaves by, it is timed and counted.
    struct SweepTimer
    {
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        SweepTimer()                                = default;
        SweepTimer(const SweepTimer&)               = delete;
        SweepTimer& operator=(const SweepTimer&)    = delete;
        SweepTimer(SweepTimer&&)                    = delete;
        SweepTimer& operator=(SweepTimer&&)         = delete;
        ~SweepTimer()
        {
            const auto dt = std::chrono::steady_clock::now() - start;
            reclaim_sweep_ns().fetch_add(
                static_cast<std::size_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count()),
                std::memory_order_relaxed);
            reclaim_sweeps().fetch_add(1, std::memory_order_relaxed);
        }
    };
    const SweepTimer timer;

    std::sort(items_.begin(), items_.end(),
              [](const Item& lhs, const Item& rhs) { return std::less<Slab*>{}(lhs.slab, rhs.slab); });
    items_.erase(std::unique(items_.begin(), items_.end(),
                             [](const Item& lhs, const Item& rhs) { return lhs.slab == rhs.slab; }),
                 items_.end());
    for (Item& it : items_)
    {
        it.len     = detail::reclaimable_bytes(it.slab);
        it.begin   = fast_alloc::address_bits(it.slab->data);
        it.dropped = it.slab->backptr_dropped;
    }
    items_.erase(std::remove_if(items_.begin(), items_.end(), [](const Item& it) { return it.len == 0; }),
                 items_.end());
    std::sort(items_.begin(), items_.end(), [](const Item& lhs, const Item& rhs) { return lhs.begin < rhs.begin; });

    std::size_t bytes        = 0;
    std::size_t advised      = 0; // slabs given back by this flush
    std::size_t dropped      = 0; // slabs found already given back
    std::size_t inline_calls = 0; // runs advised at once because runs_ could not grow
    runs_.clear();
    std::size_t first = 0;
    while (first < items_.size())
    {
        // Extend the run while the next slab starts exactly where this one's
        // advisable bytes end.
        std::size_t last = first;
        while (last + 1 < items_.size() && items_[last].begin + items_[last].len == items_[last + 1].begin)
        {
            ++last;
        }
        const std::uintptr_t begin = items_[first].begin;
        const std::uintptr_t end   = items_[last].begin + items_[last].len;
        std::size_t          fresh = 0; // slabs of the run with pages to give back
        for (std::size_t i = first; i <= last; ++i)
        {
            fresh += items_[i].dropped ? 0 : 1;
        }
        dropped += (last + 1 - first) - fresh;
        if (fresh == 0)
        {
            // Every slab of the run was advised away already: nothing to give back.
            first = last + 1;
            continue;
        }
        advised += fresh;
        // Flag first, for every slab of the run: from here their trailing
        // back-pointers are not to be trusted, and alloc() puts them back.
        for (std::size_t i = first; i <= last; ++i)
        {
            items_[i].slab->backptr_dropped = true;
        }
        try
        {
            runs_.push_back(Run{begin, end - begin});
        }
        catch (...)
        {
            ::madvise(detail::addr_ptr(begin), end - begin, MADV_DONTNEED); // no room: now
            ++inline_calls;
        }
        bytes += end - begin;
        if (last + 1 < items_.size() && arena_report_enabled()) [[unlikely]]
        {
            // The gap to the next run, in slabs of the one this run ends with.
            const std::uintptr_t gap_bytes = items_[last + 1].begin - end;
            const std::uintptr_t slab      = items_[last].slab->slab_bytes();
            const std::uintptr_t n         = slab != 0 ? gap_bytes / slab : 0;
            std::size_t          bucket    = 4;
            if (slab != 0 && gap_bytes % slab == 0)
            {
                bucket = n <= 1 ? 0 : (n < 4 ? 1 : (n < 16 ? 2 : 3));
            }
            reclaim_gap_count()[bucket].fetch_add(1, std::memory_order_relaxed);
            reclaim_gap_bytes().fetch_add(gap_bytes, std::memory_order_relaxed);
        }
        first = last + 1;
    }
    const std::size_t slabs = advised;
    reclaim_calls().fetch_add(slabs, std::memory_order_relaxed);
    reclaim_skip_dropped().fetch_add(dropped, std::memory_order_relaxed);
    reclaim_syscalls().fetch_add(runs_.size() + inline_calls, std::memory_order_relaxed);
    reclaim_bytes().fetch_add(bytes, std::memory_order_relaxed);

    advise_runs();

    items_.clear();
    runs_.clear();
    return slabs;
}

template <typename Slab>
void EmptySlabSweep<Slab>::advise_runs() noexcept
{
    const auto n_runs = static_cast<long>(runs_.size());
    // No nested team (the sweep is meant for a quiescent, serial point),
    // and not for a handful of runs: a team costs more than it saves.
    if (const int nthr = detail::reclaim_sweep_threads();
        pmp::threaded && nthr > 1 && !pmp::in_parallel() && n_runs >= 4L * nthr)
    {
        const Run* runs = runs_.data();
        pmp::parallel_for(0L, n_runs, pmp::Options{.num_threads = nthr, .sched = pmp::Schedule::dynamic(16)},
                          [runs](long i) { ::madvise(detail::addr_ptr(runs[i].begin), runs[i].len, MADV_DONTNEED); });
        return;
    }
    for (long i = 0; i < n_runs; ++i)
    {
        ::madvise(detail::addr_ptr(runs_[i].begin), runs_[i].len, MADV_DONTNEED);
    }
}

// ---------------------------------------------------------------------------
// fast_alloc::SlabArena
// ---------------------------------------------------------------------------

inline void SlabArena::check_geometry(std::size_t size, std::size_t align) const
{
    // live_ keeps log2(size) in the low bits of the slab's address.
    if (!std::has_single_bit(size) || !std::has_single_bit(align) || align < detail::FlatAddressSet::tag_align)
        [[unlikely]]
    {
        FAST_ALLOC_FATAL("arena {}: slab of {} bytes aligned on {}: the size must be a power of two and the alignment "
                         "a power of two of at least {}",
                         name_, size, align, detail::FlatAddressSet::tag_align);
    }
}

inline void* SlabArena::allocate(std::size_t size, std::size_t align, int rank)
{
    check_geometry(size, align);
    const std::scoped_lock lk(mtx_);
    return allocate_locked(size, align, rank);
}

inline std::size_t SlabArena::allocate_batch(std::size_t size, std::size_t align, int rank, void** out, std::size_t n)
{
    check_geometry(size, align);
    const std::scoped_lock lk(mtx_);
    // Only this rank's own resident recycled slabs come in a batch: they
    // already count in the RSS. A fresh or advised slab would be touched
    // ahead of need, raising the peak (GH200, +2.6 GB at 256 threads).
    std::size_t taken = 0;
    if (const auto it = recycled_.find(size);
        it != recycled_.end() && rank >= 0 && std::cmp_less(rank, it->second.by_rank.size()))
    {
        auto& list = it->second.by_rank[static_cast<std::size_t>(rank)];
        // Before any slab leaves its list: insert() below cannot throw and lose it.
        live_.reserve_more(std::min(n, list.size()));
        while (taken < n && !list.empty() && !list.back().advised)
        {
            void* const block = list.back().block;
            if (live_.contains(fast_alloc::address_bits(block)))
            {
                FAST_ALLOC_FATAL("arena {}: DOUBLE-ALLOC recycled slab {} (size={}): handed out while still live",
                                 name_, block, size);
            }
            list.pop_back();
            --it->second.count;
            ++recycled_out_;
            live_.insert(fast_alloc::address_bits(block), size_tag(size));
            bytes_live_ += size;
            ++alloc_calls_;
            out[n - 1 - taken] = block;
            ++taken;
        }
        bytes_high_ = std::max(bytes_high_, bytes_live_);
    }
    if (taken == 0)
    {
        out[n - 1] = allocate_locked(size, align, rank);
        taken      = 1;
    }
    if (taken < n)
    {
        // Packed at the front, the first one taken last.
        std::copy(out + (n - taken), out + n, out);
    }
    return taken;
}

inline void* SlabArena::allocate_locked(std::size_t size, std::size_t align, int rank)
{
    // Before a slab leaves its list: insert() below cannot throw and lose it.
    live_.reserve_more(1);

    // A slab a re-chunk gave back (recycle_batch), this rank's first: this rank
    // touched its pages first, and they are resident unless advise_recycled()
    // gave them back.
    if (void* block = pop_recycled(size, rank); block != nullptr)
    {
        if (live_.contains(fast_alloc::address_bits(block)))
        {
            FAST_ALLOC_FATAL("arena {}: DOUBLE-ALLOC recycled slab {} (size={}): handed out while still live", name_,
                             block, size);
        }
        live_.insert(fast_alloc::address_bits(block), size_tag(size));
        bytes_live_ += size;
        bytes_high_ = std::max(bytes_high_, bytes_live_);
        ++alloc_calls_;
        return block;
    }

    // Reuse a same-size slab from this arena's free-list if available.
    if (const auto it = free_lists_.find(size); it != free_lists_.end() && !it->second.empty())
    {
        void* const block = it->second.back();
        it->second.pop_back();
        // Impossible by construction (a free-list slab was removed from live_).
        if (live_.contains(fast_alloc::address_bits(block)))
        {
            FAST_ALLOC_FATAL("arena {}: DOUBLE-ALLOC slab {} (size={}): handed out while still live -- a slab was "
                             "recycled with live blocks still in it",
                             name_, block, size);
        }
        live_.insert(fast_alloc::address_bits(block), size_tag(size));
        bytes_live_ += size;
        bytes_high_ = std::max(bytes_high_, bytes_live_);
        ++alloc_calls_;
        return block;
    }

    // Otherwise bump-allocate, growing the reservation if needed.
    // Compared by difference: aligned + size would wrap for a size near SIZE_MAX.
    std::uintptr_t aligned = align_up(cursor_, align);
    if (aligned > region_end_ || size > region_end_ - aligned)
    {
        // Both bounded: size + align, and grow()'s rounding of it, cannot wrap.
        if (constexpr std::size_t bound = std::numeric_limits<std::size_t>::max() / 4; size > bound || align > bound)
            [[unlikely]]
        {
            FAST_ALLOC_FATAL("arena {}: slab of {} bytes (align {}) is past the address space", name_, size, align);
        }
        grow(size + align);
        aligned = align_up(cursor_, align);
    }
    cursor_ = aligned + size;
    live_.insert(aligned, size_tag(size));
    bytes_live_ += size;
    bytes_high_ = std::max(bytes_high_, bytes_live_);
    ++alloc_calls_;
    return region_base_ + (aligned - fast_alloc::address_bits(region_base_));
}

inline void SlabArena::deallocate(void* block, std::size_t size) noexcept
{
    if (block == nullptr)
    {
        return;
    }
    std::size_t given = 0; // the size it was handed out at; 0: not a live slab
    {
        const std::scoped_lock lk(mtx_);
        given = deallocate_locked(block);
    }
    // Outside the lock: a program's sink may use the library.
    if (given == 0)
    {
        // Warn, do NOT abort (see @note).
        CHUNK_LOG(warn, arena, "{}: double-free/unknown slab {} (size={}) -- ignored", name_, block, size);
    }
    else if (given != size) [[unlikely]]
    {
        CHUNK_LOG(warn, arena, "{}: slab {} freed at size {}, handed out at {} -- freed at {}", name_, block, size,
                  given, given);
    }
}

inline std::size_t SlabArena::deallocate_locked(void* block) noexcept
{
    unsigned tag = 0;
    if (live_.erase(fast_alloc::address_bits(block), &tag) == 0)
    {
        return 0; // don't push an unknown slab onto the free-list
    }
    // The size it was handed out at, not the caller's: on another size's list
    // it would go out again at that size, over its neighbour.
    const std::size_t given = tag_size(tag);
    bytes_live_ -= given;
    ++dealloc_calls_;
    dealloc_bytes_ += given;
    try
    {
        free_lists_[given].push_back(block);
    }
    catch (const std::bad_alloc&)
    {
        // noexcept: it would end in std::terminate, with no word of why.
        FAST_ALLOC_FATAL("arena {}: out of memory growing the free list of {}-byte slabs", name_, given);
    }
    return given;
}

inline void SlabArena::recycle_batch(void* const* blocks, std::size_t count, std::size_t size, int rank) noexcept
{
    if (count == 0)
    {
        return;
    }
    Refused refused;
    try
    {
        const std::scoped_lock lk(mtx_);
        recycle_batch_locked(blocks, count, size, rank, refused);
    }
    catch (const std::bad_alloc&)
    {
        // noexcept, as deallocate(): reported rather than std::terminate.
        FAST_ALLOC_FATAL("arena {}: out of memory growing the recycled lists of {}-byte slabs", name_, size);
    }
    if (refused.count == 0) [[likely]]
    {
        return;
    }
    // Outside the lock, as deallocate()'s.
    const std::size_t shown = std::min(refused.count, refused.first.size());
    for (std::size_t i = 0; i < shown; ++i)
    {
        if (const auto& [block, given] = refused.first[i]; given == 0)
        {
            CHUNK_LOG(warn, arena, "{}: recycle of an unknown/free slab {} (size={}) -- ignored", name_, block, size);
        }
        else
        {
            CHUNK_LOG(warn, arena, "{}: slab {} recycled at size {}, handed out at {} -- freed at {}", name_, block,
                      size, given, given);
        }
    }
    if (refused.count > shown)
    {
        CHUNK_LOG(warn, arena, "{}: {} more slab(s) of the same batch, unknown or of another size than {}", name_,
                  refused.count - shown, size);
    }
}

inline void
SlabArena::recycle_batch_locked(void* const* blocks, std::size_t count, std::size_t size, int rank, Refused& refused)
{
    auto&      lists    = recycled_[size];
    const auto rank_idx = static_cast<std::size_t>(rank < 0 ? 0 : rank);
    if (lists.by_rank.size() <= rank_idx)
    {
        lists.by_rank.resize(rank_idx + 1);
    }
    auto& mine = lists.by_rank[rank_idx];
    for (std::size_t i = 0; i < count; ++i)
    {
        void* const block = blocks[i];
        if (block == nullptr)
        {
            continue;
        }
        unsigned tag = 0;
        if (live_.erase(fast_alloc::address_bits(block), &tag) == 0)
        {
            refused.add(block, 0);
            continue;
        }
        if (const std::size_t given = tag_size(tag); given != size) [[unlikely]]
        {
            // Not on this size's recycled lists: freed at the size it was
            // handed out at, as deallocate() does.
            refused.add(block, given);
            bytes_live_ -= given;
            ++dealloc_calls_;
            dealloc_bytes_ += given;
            free_lists_[given].push_back(block);
            continue;
        }
        bytes_live_ -= size;
        ++dealloc_calls_;
        dealloc_bytes_ += size;
        mine.push_back(Recycled{.block = block, .advised = false});
        ++lists.count;
        ++recycled_in_;
    }
}

inline std::size_t SlabArena::advise_recycled(std::size_t keep_bytes) noexcept
{
    const std::scoped_lock lk(mtx_);
    const std::size_t      page = detail::reclaim_page_size();
    if (page == 0)
    {
        return 0;
    }
    struct Span
    {
        std::uintptr_t begin;
        std::size_t    len;
    };
    std::vector<Span> spans;
    std::size_t       slabs = 0;
    // keep_bytes: an even share per rank, of the slabs not advised yet.
    std::size_t n_ranks = 0;
    for (const auto& [size, lists] : recycled_)
    {
        n_ranks = std::max(n_ranks, lists.by_rank.size());
    }
    const std::size_t        per_rank = n_ranks != 0 ? keep_bytes / n_ranks : 0;
    std::vector<std::size_t> kept;
    if (per_rank != 0)
    {
        try
        {
            kept.assign(n_ranks, 0);
        }
        catch (...)
        {
            // No room for the counters: advise them all, as with keep_bytes = 0
            // (the loop below keeps nothing while `kept` is empty).
            kept.clear();
        }
    }
    for (auto& [size, lists] : recycled_)
    {
        const std::size_t adv = (size / page) * page;
        for (std::size_t r = 0; r < lists.by_rank.size(); ++r)
        {
            auto& list = lists.by_rank[r];
            // Newest last: pop_recycled() takes from the back, so a rank
            // keeps from the back.
            for (Recycled& entry : std::views::reverse(list))
            {
                if (entry.advised)
                {
                    continue;
                }
                if (!kept.empty() && kept[r] + size <= per_rank)
                {
                    kept[r] += size; // stays resident, for the next allocate()
                    continue;
                }
                const auto begin = fast_alloc::address_bits(entry.block);
                if (adv == 0 || begin % page != 0)
                {
                    entry.advised = true; // never advisable: do not look again
                    continue;
                }
                try
                {
                    spans.push_back(Span{.begin = begin, .len = adv});
                }
                catch (...)
                {
                    ::madvise(entry.block, adv, MADV_DONTNEED); // no room for the batch: now
                    reclaim_syscalls().fetch_add(1, std::memory_order_relaxed);
                    reclaim_bytes().fetch_add(adv, std::memory_order_relaxed);
                }
                entry.advised = true;
                ++slabs;
            }
            if (!kept.empty())
            {
                // Resident slabs behind the advised ones: pop_recycled()
                // hands out the back first, pages already there.
                std::stable_partition(list.begin(), list.end(), [](const Recycled& entry) { return entry.advised; });
            }
        }
    }
    std::ranges::sort(spans, [](const Span& lhs, const Span& rhs) { return lhs.begin < rhs.begin; });
    // Coalesced in place: spans[0, runs) become the runs.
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
        spans[runs++]              = Span{.begin = begin, .len = len};
        bytes += len;
        first = last + 1;
    }
    // Serial, or from a team of CHUNK_RECLAIM_THREADS as the slab sweep
    // (EmptySlabSweep::advise_runs): still under the lock, which the team
    // does not need, so no allocate() takes a slab mid-advise.
    const auto n_runs = static_cast<long>(runs);
    if (const int nthr = detail::reclaim_sweep_threads();
        pmp::threaded && nthr > 1 && !pmp::in_parallel() && n_runs >= 4L * nthr)
    {
        const Span* run = spans.data();
        pmp::parallel_for(0L, n_runs, pmp::Options{.num_threads = nthr, .sched = pmp::Schedule::dynamic(16)},
                          [run](long i) { ::madvise(detail::addr_ptr(run[i].begin), run[i].len, MADV_DONTNEED); });
    }
    else
    {
        for (std::size_t i = 0; i < runs; ++i)
        {
            ::madvise(detail::addr_ptr(spans[i].begin), spans[i].len, MADV_DONTNEED);
        }
    }
    reclaim_calls().fetch_add(slabs, std::memory_order_relaxed);
    reclaim_syscalls().fetch_add(runs, std::memory_order_relaxed);
    reclaim_bytes().fetch_add(bytes, std::memory_order_relaxed);
    recycled_advised_ += slabs;
    return slabs;
}

[[nodiscard]] inline std::size_t SlabArena::resident_bytes() const noexcept
{
    const std::scoped_lock lk(mtx_);
    const long             page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0)
    {
        return 0;
    }
    const auto  psz = static_cast<std::size_t>(page);
    std::size_t res = 0;
    // A window of pages at a time, on the stack: this function is noexcept, no allocation.
    std::array<unsigned char, 4096> states{};
    const std::size_t               window = states.size() * psz;
    for (const auto& region : regions_)
    {
        for (auto begin = region.begin; begin < region.end; begin += window)
        {
            const std::size_t len = std::min<std::size_t>(region.end - begin, window);
            if (::mincore(detail::addr_ptr(begin), len, states.data()) != 0)
            {
                continue;
            }
            const std::size_t pages = (len + psz - 1) / psz;
            for (std::size_t i = 0; i < pages; ++i)
            {
                res += (states[i] & 1u) != 0u ? psz : 0;
            }
        }
    }
    return res;
}

[[nodiscard]] inline std::size_t SlabArena::mapped_bytes() const noexcept
{
    const std::scoped_lock lk(mtx_);
    std::size_t            mapped = 0;
    for (const auto& region : regions_)
    {
        mapped += (region.end - region.begin);
    }
    return mapped;
}

inline void SlabArena::report(const char* when) const noexcept
{
    std::unique_lock lk(mtx_);
    std::size_t      mapped = 0;
    for (const auto& region : regions_)
    {
        mapped += (region.end - region.begin);
    }
    std::size_t freelist = 0;
    for (const auto& [block_size, blocks] : free_lists_)
    {
        freelist += block_size * blocks.size();
    }
    std::size_t recycled = 0;
    for (const auto& [block_size, lists] : recycled_)
    {
        recycled += block_size * lists.count;
    }
    const std::size_t n_regions     = regions_.size();
    const std::size_t live          = bytes_live_;
    const std::size_t high          = bytes_high_;
    const auto        allocs        = alloc_calls_;
    const auto        deallocs      = dealloc_calls_;
    const std::size_t dealloc_bytes = dealloc_bytes_;
    const std::size_t in            = recycled_in_;
    const std::size_t out           = recycled_out_;
    const std::size_t foreign       = recycled_foreign_;
    const std::size_t advised       = recycled_advised_;
    lk.unlock(); // a program's sink may use the library
    // arena=info asked for it (report_all_arenas): a report, written in full.
    CHUNK_LOG_ALWAYS(arena,
                     "{:<6} {:<16} mapped={:8} KiB  live={:8} KiB  high={:8} KiB  freelist={:8} KiB  regions={}  "
                     "allocs={}  deallocs={}  deallocMiB={}  recycled={} KiB (in={} out={} foreign={} advised={})",
                     name_, when, mapped >> 10U, live >> 10U, high >> 10U, freelist >> 10U, n_regions, allocs, deallocs,
                     dealloc_bytes >> 20U, recycled >> 10U, in, out, foreign, advised);
}

inline void* SlabArena::pop_recycled(std::size_t size, int rank) noexcept
{
    const auto it = recycled_.find(size);
    if (it == recycled_.end() || it->second.count == 0)
    {
        return nullptr;
    }
    auto&             lists  = it->second.by_rank;
    const std::size_t nlists = lists.size();
    const bool        known  = rank >= 0 && std::cmp_less(rank, nlists);
    const std::size_t start  = known ? static_cast<std::size_t>(rank) : 0;
    for (std::size_t i = 0; i < nlists; ++i)
    {
        auto& list = lists[(start + i) % nlists];
        if (!list.empty())
        {
            void* const block = list.back().block;
            list.pop_back();
            --it->second.count;
            ++recycled_out_;
            if (i != 0 || !known)
            {
                ++recycled_foreign_;
            }
            return block;
        }
    }
    return nullptr;
}

inline void SlabArena::grow(std::size_t min_bytes)
{
    std::size_t want = reservation_chunk_;
    if (min_bytes > want)
    {
        want = align_up(min_bytes, static_cast<std::size_t>(1) << 21U); // round to 2 MiB
    }

    void* const base = ::mmap(nullptr, want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED)
    {
        const int err = errno;
        FAST_ALLOC_FATAL("arena {}: mmap of {} bytes failed ({})", name_, want, std::strerror(err));
    }
    // No huge-page advice: the kernel's THP mode decides (MADV_HUGEPAGE
    // changed neither time nor memory on Milan).
    auto region_begin = fast_alloc::address_bits(base);
    regions_.push_back(Region{.begin = region_begin, .end = region_begin + want});
    region_base_ = static_cast<std::byte*>(base);
    cursor_      = region_begin;
    region_end_  = region_begin + want;
}

} // namespace fast_alloc
