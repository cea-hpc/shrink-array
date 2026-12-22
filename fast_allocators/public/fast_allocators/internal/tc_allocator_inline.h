/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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

// Bodies of the slab classes declared in tc_allocator.h, which includes this
// file at its end.

#include <sys/mman.h> // madvise, MADV_DONTNEED (advise_free_pages)
#include <algorithm>  // std::min, std::max (slab_bytes_for)
#include <bit>        // std::bit_width, the element-size shift
#include <cstddef>    // std::ptrdiff_t, the element offsets; std::byte (the blocks)
#include <cstdint>    // std::uintptr_t
#include <utility>    // std::cmp_less (the element-size check), std::cmp_greater_equal
#include <vector>     // std::vector
#include <atomic>     // std::memory_order_relaxed
#include <cstring>    // std::memset, std::strerror
#include <limits>     // std::numeric_limits

#include "fast_allocators/internal/raw_memory.h" // store_to_bytes
#include "fast_allocators/tc_allocator.h"        // the declarations these bodies belong to
#include "fast_allocators/slab_arena.h"          // disjoint op/ctx/value slab arenas
#include "fast_allocators/internal/fatal.h"      // FAST_ALLOC_FATAL

namespace fast_alloc
{

template <FreeLinks Links>
inline void TCSlab<Links>::alloc_block(void* block)
{
    // The rounding rule lives in slab_bytes_for(): the owning pool applies the
    // same one at init(), so it can resolve a pointer to its slab without a
    // slab to ask (TCSlabPool::slab_bytes_).
    slab_bytes_ = slab_bytes_for(slab_bytes_);

    // Not even one element fits next to the back-pointer: the first one would
    // overwrite it. Nothing to round to -- refuse, with the sizes. Compared
    // before the subtraction below: unsigned, it wraps for a slab smaller than
    // the back-pointer, and the quotient, cast to int, could pass a test made
    // on it.
    if (element_size < 1 || slab_bytes_ < sizeof(void*) + static_cast<uintptr_t>(element_size)) [[unlikely]]
    {
        FAST_ALLOC_FATAL("TCSlab: element of {} bytes does not fit in a slab of {} bytes (back-pointer included)",
                         element_size, slab_bytes_);
    }

    if constexpr (side_links)
    {
        slab_meta::deallocate(array_first_free_, array_bytes_); // a slab laid out again: its old links
        array_first_free_ = nullptr;
        array_bytes_      = 0;
    }

    // Capped before the cast: a slab of 2 GiB of 1-byte elements is past an int.
    constexpr auto most =
        static_cast<uintptr_t>(side_links ? static_cast<int>(free_list_end - 1) : std::numeric_limits<int>::max());
    block_size = static_cast<int>(std::min((slab_bytes_ - sizeof(void*)) / static_cast<uintptr_t>(element_size), most));

    if constexpr (side_links)
    {
        array_bytes_      = static_cast<std::uint32_t>(link_bytes()); // < 32767 x 2 B < 64 KiB
        array_first_free_ = static_cast<unsigned short*>(slab_meta::allocate(array_bytes_));
    }

    // From the slab's own arena, never glibc: arena addresses are never returned to the OS
    // and the op, ctx and value arenas are disjoint, so a freed op slab's address can never
    // be reobtained by the value pool. owner_rank (set before init()): a slab the rank
    // recycled comes back to it first (SlabArena::allocate).
    // A block the pool took in a batch is from this arena, at this size.
    data = static_cast<std::byte*>(
        block != nullptr ? block : fast_alloc::arena_for(arena_kind).allocate(slab_bytes_, slab_bytes_, owner_rank));

    if (data == nullptr) [[unlikely]]
    {
        FAST_ALLOC_FATAL("slab arena (kind {}) failed to allocate {} bytes", static_cast<int>(arena_kind), slab_bytes_);
    }

    // NOTE: no memset, fresh slab or recycled. The pool makes no promise about element
    // contents (TCSlab's @warning). Do NOT blanket-zero a recycled slab: it can wipe a block
    // the op pool still considers live, and it makes the whole slab resident at once instead
    // of page by page as elements are handed out.

    fast_alloc::store_to_bytes(data + slab_bytes_ - sizeof(void*), this);

    first_free = free_list_end;
}

template <FreeLinks Links>
void TCSlab<Links>::destroy()
{
    if constexpr (side_links)
    {
        slab_meta::deallocate(array_first_free_, array_bytes_); // releases the free-list links
        array_first_free_ = nullptr;
        array_bytes_      = 0;
    }

    // Back to the slab's own arena's free-list, never to glibc: the address
    // stays inside that arena.
    fast_alloc::arena_for(arena_kind).deallocate(static_cast<void*>(data), slab_bytes_);
}

template <FreeLinks Links>
void TCSlab<Links>::init(int elem_size, uintptr_t block_bytes, void* block)
{
    if constexpr (!side_links)
    {
        // The free list is threaded THROUGH freed elements (free_block() writes the next
        // index, an int, into the element's first bytes): an element must hold an aligned int.
        // element_size is a run-time value, so this is a release check, once per slab.
        if (std::cmp_less(elem_size, sizeof(int)) || elem_size % static_cast<int>(alignof(int)) != 0) [[unlikely]]
        {
            FAST_ALLOC_FATAL("TCSlab: element size {} bytes cannot hold the free-list index (an int: {} bytes, "
                             "aligned on {})",
                             elem_size, sizeof(int), alignof(int));
        }
    }

    element_size = elem_size;
    slab_bytes_  = block_bytes;

    log2_element_size_ = std::bit_width(static_cast<unsigned int>(element_size)) - 1;

    // num_block()'s magic is exact for offsets below 2^32 only. Slabs are a
    // few MiB; a release check, once per slab, like the one above.
    if (slab_bytes_for(block_bytes) > (std::uintptr_t{1} << 32)) [[unlikely]]
    {
        FAST_ALLOC_FATAL("TCSlab: slab of {} bytes: num_block() indexes offsets below 4 GiB only",
                         slab_bytes_for(block_bytes));
    }
    // Unused (and 0, the +1 wrapping) for an element size of 1: a power of
    // two, num_block_pow2() takes it.
    element_magic_ = UINT64_MAX / static_cast<std::uint64_t>(element_size) + 1u;

    alloc_block(block);
}

template <FreeLinks Links>
inline void* TCSlab<Links>::alloc() noexcept
{
    if constexpr (side_links)
    {
        // A sweep may have given this slab's pages back INCLUDING the trailing back-pointer
        // (fast_alloc::EmptySlabSweep). Restore it before the block escapes: free_elem()
        // resolves the slab by reading that word. Idempotent store (always `this`), on the
        // slab's own rank: no atomic needed.
        if (backptr_dropped) [[unlikely]]
        {
            fast_alloc::store_to_bytes(data + slab_bytes_ - sizeof(void*), this);
            backptr_dropped = false;
        }
    }

    ++n_live;
    std::byte* elem_ptr = nullptr;

    if (first_free != free_list_end)
    {
        elem_ptr   = data + (static_cast<std::ptrdiff_t>(first_free) * element_size);
        first_free = link(first_free); // the link is read before the element is handed out
    }
    else
    {
        elem_ptr = data + (static_cast<std::ptrdiff_t>(used_size) * element_size);
        ++used_size;
    }

    return elem_ptr;
}

template <FreeLinks Links>
inline void TCSlab<Links>::free_block(int elem) noexcept
{
    if (elem == (used_size - 1))
    {
        set_link(elem, free_list_end);
        --used_size;
    }
    else
    {
        set_link(elem, first_free);
        first_free = static_cast<IndexType>(elem);
    }

    --n_live;
}

template <FreeLinks Links>
std::size_t TCSlab<Links>::advise_free_pages(std::size_t page, std::vector<unsigned char>& scratch) noexcept
{
    if constexpr (!side_links)
    {
        // The links are IN the free elements: their pages hold the free list.
        (void)page;
        (void)scratch;
        return 0;
    }
    else
    {
        const auto n     = static_cast<std::size_t>(block_size);
        const auto es    = static_cast<std::size_t>(element_size);
        const auto bytes = static_cast<std::size_t>(slab_bytes_);
        if (n_live <= 0 || n_live >= block_size || page == 0 || bytes <= page || es == 0 ||
            (fast_alloc::address_bits(data) % page) != 0)
        {
            return 0; // empty (the sweep's), full, or a slab of one page
        }
        reclaim_partial_scanned().fetch_add(1, std::memory_order_relaxed);
        try
        {
            scratch.assign(n, 0);
        }
        catch (...)
        {
            return 0;
        }
        // The free elements: the free list, then everything past the bump index.
        std::size_t listed = 0;
        for (int e = first_free; e != free_list_end; e = link(e))
        {
            if (std::cmp_greater_equal(e, n) || scratch[static_cast<std::size_t>(e)] != 0 || listed >= n)
            {
                FAST_ALLOC_DBG_ASSERT(false && "TCSlab::advise_free_pages: malformed free list");
                return 0;
            }
            scratch[static_cast<std::size_t>(e)] = 1;
            ++listed;
        }
        const auto carved = static_cast<std::size_t>(used_size);
        for (std::size_t e = carved; e < n; ++e)
        {
            scratch[e] = 1;
        }
        if (listed + (n - carved) != n - static_cast<std::size_t>(n_live))
        {
            FAST_ALLOC_DBG_ASSERT(false && "TCSlab::advise_free_pages: free list and n_live disagree");
            return 0; // a mis-accounted block stays mapped
        }

        const std::size_t end_of_elements = n * es;
        const std::size_t last_page       = (bytes / page) - 1; // the back-pointer's: kept
        std::size_t       advised         = 0;
        std::size_t       run_begin       = last_page; // none open
        const auto        close_run       = [&](std::size_t run_end) noexcept
        {
            if (run_begin < run_end)
            {
                const std::size_t len = (run_end - run_begin) * page;
                if (::madvise(data + (run_begin * page), len, MADV_DONTNEED) == 0)
                {
                    advised += len;
                    reclaim_partial_syscalls().fetch_add(1, std::memory_order_relaxed);
                }
            }
            run_begin = last_page;
        };
        for (std::size_t pg = 0; pg < last_page; ++pg)
        {
            const std::size_t b0       = pg * page;
            bool              all_free = true;
            if (b0 < end_of_elements)
            {
                const std::size_t e0 = b0 / es;
                const std::size_t e1 = std::min(((b0 + page) - 1) / es, n - 1);
                for (std::size_t e = e0; e <= e1; ++e)
                {
                    if (scratch[e] == 0)
                    {
                        all_free = false;
                        break;
                    }
                }
            }
            if (all_free)
            {
                if (run_begin == last_page)
                {
                    run_begin = pg;
                }
            }
            else
            {
                close_run(pg);
            }
        }
        close_run(last_page);
        reclaim_partial_bytes().fetch_add(advised, std::memory_order_relaxed);
        return advised;
    }
}

// ---------------------------------------------------------------------------
// fast_alloc::TCSlab<Links>
// ---------------------------------------------------------------------------

template <FreeLinks Links>
[[nodiscard]] TCSlab<Links>::IndexType TCSlab<Links>::link(int elem) const noexcept
{
    if constexpr (side_links)
    {
        return array_first_free_[static_cast<std::size_t>(elem)];
    }
    else
    {
        // the index sits in the first bytes of the free element
        return fast_alloc::load_from_bytes<IndexType>(data + (static_cast<std::ptrdiff_t>(elem) * element_size));
    }
}

template <FreeLinks Links>
void TCSlab<Links>::set_link(int elem, IndexType next_free) noexcept
{
    if constexpr (side_links)
    {
        array_first_free_[static_cast<std::size_t>(elem)] = next_free;
    }
    else
    {
        fast_alloc::store_to_bytes(data + (static_cast<std::ptrdiff_t>(elem) * element_size), next_free);
    }
}

// ---------------------------------------------------------------------------
// fast_alloc::TCSlabPool<Derived, ElemT, Slab>
// ---------------------------------------------------------------------------

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::init(size_t element_size, uintptr_t requested_slab_bytes, int n_max_block_emptyl)
{
    n_max_block_empty_ = n_max_block_emptyl;

    if (bypass_slabs())
    {
        // new[] takes an element count, so that is what element_size_ holds.
        element_size_ = element_size;
    }
    else
    {
        // new_slab() hands the size in bytes to TCSlab::init() as an int.
        // Compared before the product, which can wrap back to a small size.
        if (element_size > static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(ElementType)) [[unlikely]]
        {
            FAST_ALLOC_FATAL("TCSlabPool: an element of {} x {} bytes is past INT_MAX", element_size,
                             sizeof(ElementType));
        }
        // A slab is carved in bytes.
        element_size_ = element_size * sizeof(ElementType);

        requested_slab_bytes_ = requested_slab_bytes;
        slab_bytes_           = Slab::slab_bytes_for(requested_slab_bytes);

        if constexpr (Derived::eager_first_slab)
        {
            // Must be stamped with its owner, as alloc_slow() does: a free of
            // an unstamped slab's block falls back to the CALLER's allocator
            // (in a dynamic build, whatever chunk size the thread last served),
            // which unlinks the slab from lists it was never on
            // (ChunkBase::release_to_owner).
            insert(block, new_slab());
        }

        // n_max_block_empty < 0 ("never munmap"): block_empty is never used.
        if (n_max_block_empty_ > 0)
        {
            block_empty_.assign(static_cast<std::size_t>(n_max_block_empty_), nullptr);
        }
    }

    n_block_empty_ = 0;
}

template <typename Derived, typename ElemT, typename Slab>
[[nodiscard]] TCSlabPool<Derived, ElemT, Slab>::ElementType* TCSlabPool<Derived, ElemT, Slab>::alloc()
{
    // if constexpr: the memset must not even be instantiated in a slab
    // build (gcc's -Wclass-memaccess on Bit, std::complex).
    if constexpr (bypass_slabs())
    {
        auto* const elements = new ElementType[element_size_]; // element_size_ is a COUNT here
        if constexpr (Derived::zero_std_alloc)
        {
            std::memset(elements, 0, element_size_ * sizeof(ElementType));
        }
        return elements;
    }

    if (block == nullptr) [[unlikely]]
    {
        return alloc_slow();
    }

    auto* const current_block = block;

    auto* const ptr = static_cast<ElementType*>(current_block->alloc());

    if (current_block->is_full()) [[unlikely]]
    {
        remove(block, current_block);
        insert(block_full, current_block);
    }

    return ptr;
}

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::free_elem_pow2(const ElementType* ptr) noexcept
{
    if (bypass_slabs())
    {
        delete[] ptr;
        return;
    }

    free_elem_pow2(ptr, get_allocator(ptr));
}

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::free_elem_pow2(const ElementType* ptr, Slab* slab) noexcept
{
    // The shift when this slab's element size is a power of two, the
    // magic multiplication otherwise (e.g. 192 doubles, a 24-byte struct,
    // a 40-byte op).
    // Tested on the slab, not deduced from sizeof(ElementType): the element
    // COUNT need not be a power of two. One well-predicted branch.
    const auto size = static_cast<unsigned int>(slab->element_size);
    const int  elem = std::has_single_bit(size) ? slab->num_block_pow2(ptr) : slab->num_block(ptr);

    slab->free_block(elem);

    manage_full_empty(slab);
}

template <typename Derived, typename ElemT, typename Slab>
[[nodiscard]] Slab* TCSlabPool<Derived, ElemT, Slab>::slab_of(const void* ptr) const noexcept
{
    // Mask with #slab_bytes_ (the ROUNDED size, Slab::slab_bytes_for), never
    // the raw budget: a non-pow2 budget would land beside the slab.
    if (slab_bytes_ == 0)
    {
        return nullptr;
    }
    return Slab::slab_from(ptr, slab_bytes_);
}

template <typename Derived, typename ElemT, typename Slab>
std::size_t TCSlabPool<Derived, ElemT, Slab>::detach_empty_slabs(std::vector<void*>& scratch) noexcept
{
    scratch.clear();
    if constexpr (!alloc_config::use_slabs)
    {
        return 0;
    }
    else
    {
        if (bypass_slabs() || slab_bytes_ == 0)
        {
            return 0;
        }
        for (Slab** head : {&block, &block_full})
        {
            for (Slab* p = *head; p != nullptr;)
            {
                Slab* const next = p->next;
                if (p->n_live == 0)
                {
                    try
                    {
                        scratch.push_back(p->data);
                    }
                    catch (...)
                    {
                        break; // no room to record it: it stays, as it was
                    }
                    FAST_ALLOC_DBG_ASSERT(p->owner == self());
                    remove(*head, p);
                    p->data = nullptr; // the block goes back in the batch below, not through ~Slab
                    delete p;
                }
                p = next;
            }
        }
        // The spare blocks go with them: an abandoned set takes no slab again.
        for (; n_spare_ > 0; --n_spare_)
        {
            try
            {
                scratch.push_back(spare_[static_cast<std::size_t>(n_spare_ - 1)]);
            }
            catch (...)
            {
                break; // no room to record it: it stays a spare, as it was
            }
        }
        return scratch.size();
    }
}

template <typename Derived, typename ElemT, typename Slab>
std::size_t TCSlabPool<Derived, ElemT, Slab>::advise_recycled_slabs(std::size_t keep_bytes) const noexcept
{
    if constexpr (!alloc_config::use_slabs)
    {
        return 0;
    }
    else
    {
        return fast_alloc::arena_for(arena_kind_).advise_recycled(keep_bytes);
    }
}

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::destroy()
{
    destroy_int();

    decltype(block_empty_)().swap(block_empty_); // releases the reserve's storage

    element_size_  = 0;
    block_full     = nullptr;
    block          = nullptr;
    n_block_empty_ = 0;
}

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::destroy_int()
{
    // Under FAST_ALLOC_STD_ALLOC there are no slabs: each element was a new[]
    // that free_elem_pow2() already deleted.
    if constexpr (alloc_config::use_slabs)
    {
        if (bypass_slabs())
        {
            return;
        }
        sl_delete_all(block, block_full, block_empty_.data(), n_block_empty_);
        release_spares();
    }
}

template <typename Derived, typename ElemT, typename Slab>
Slab* TCSlabPool<Derived, ElemT, Slab>::new_slab()
{
    // The block first: allocate_batch() may throw (std::bad_alloc), and a
    // header allocated before it would leak.
    if (n_spare_ == 0)
    {
        n_spare_ = static_cast<int>(fast_alloc::arena_for(arena_kind_)
                                        .allocate_batch(slab_bytes_, slab_bytes_, rank_, spare_.data(), spare_batch));
    }
    auto* const slab = new Slab;
    slab->arena_kind = arena_kind_; // route slab to its op/ctx/value arena
    slab->owner      = static_cast<Derived*>(this);
    slab->owner_rank = rank_;
    slab->owner_key  = key_;
    slab->init(static_cast<int>(element_size_), requested_slab_bytes_, spare_[static_cast<std::size_t>(--n_spare_)]);
    FAST_ALLOC_DBG_ASSERT(slab->slab_bytes() == slab_bytes_);
    return slab;
}

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::release_spares() noexcept
{
    for (; n_spare_ > 0; --n_spare_)
    {
        fast_alloc::arena_for(arena_kind_).deallocate(spare_[static_cast<std::size_t>(n_spare_ - 1)], slab_bytes_);
    }
}

template <typename Derived, typename ElemT, typename Slab>
FAST_ALLOC_COLD TCSlabPool<Derived, ElemT, Slab>::ElementType* TCSlabPool<Derived, ElemT, Slab>::alloc_slow()
{
    if (n_block_empty_ > 0)
    {
        auto* const slab = block_empty_[--n_block_empty_];

        insert(block, slab);

        slab->reset();

        return alloc_and_file(slab);
    }

    auto* const slab = new_slab();

    insert(block, slab);

    return alloc_and_file(slab);
}

template <typename Derived, typename ElemT, typename Slab>
TCSlabPool<Derived, ElemT, Slab>::ElementType* TCSlabPool<Derived, ElemT, Slab>::alloc_and_file(Slab* slab)
{
    auto* const ptr = static_cast<ElementType*>(slab->alloc());
    if (slab->is_full()) [[unlikely]]
    {
        remove(block, slab);
        insert(block_full, slab);
    }
    return ptr;
}

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::manage_full_empty(Slab* slab) noexcept
{
    sl_manage_full_empty(
        block, block_full, block_empty_.data(), n_block_empty_, n_max_block_empty_, slab,
        [](Slab* kept) noexcept
        {
            // NO madvise here: only a sweep gives slabs back. On this hot
            // path n_live == 0 is the ONLY evidence the slab holds nothing
            // live, and a mis-accounted block (a buffer parked or released
            // twice, two threads on one counter) falsifies it: MADV_DONTNEED
            // would turn that into a live page reading back as zeros. Left
            // mapped, the same error is harmless.
            //
            // Pages are given back only through
            // TCTypeCAllocator::collect_empty_slabs() and its sweep, on a set
            // the caller KNOWS abandoned (the (key, size) set a re-chunked
            // array just left). Here the slab stays in `block`, allocatable.
            (void)kept;
        },
        [this](Slab* evicted) noexcept { evict_slab(evicted); });
}

template <typename Derived, typename ElemT, typename Slab>
FAST_ALLOC_COLD void TCSlabPool<Derived, ElemT, Slab>::evict_slab(Slab* slab) noexcept
{
    if (fast_alloc::trace_evictions())
    {
        CHUNK_LOG(trace, alloc, "munmap: {} delete slab p={} n_max_block_empty={}", Derived::pool_name,
                  static_cast<void*>(slab), n_max_block_empty_);
    }
    delete slab;
}

// ---------------------------------------------------------------------------
// fast_alloc::TCTypeAllocator<ElemT>
// ---------------------------------------------------------------------------

template <typename ElemT>
void TCTypeAllocator<ElemT>::add_allocated_size(size_t& sum_used_size,
                                                size_t& sum_live_bytes,
                                                size_t& alloc_sz) const noexcept
{
    size_t s_blocks     = 0;
    size_t s_used_size  = 0;
    size_t s_live_bytes = 0;

    // Both lists: a full slab's elements are carved and out too. Walking only
    // #block left them out of the used and live totals, so the figures fell
    // the fuller the pools got.
    for (const InPayloadSlab* head : {this->block, this->block_full})
    {
        for (const InPayloadSlab* node = head; node != nullptr; node = node->next)
        {
            s_used_size += static_cast<size_t>(node->used_size) * node->element_size;
            s_live_bytes += static_cast<size_t>(node->n_live) * node->element_size;
            s_blocks += node->slab_bytes();
        }
    }

    sum_used_size += s_used_size;
    sum_live_bytes += s_live_bytes;
    alloc_sz += s_blocks;
}

// The class exists only in threaded builds (tc_allocator.h): its bodies too.
#if FAST_ALLOC_PMP_THREADED

// ---------------------------------------------------------------------------
// fast_alloc::TCTypeCAllocator<ElemT>
// ---------------------------------------------------------------------------

template <typename ElemT>
std::size_t TCTypeCAllocator<ElemT>::collect_empty_slabs([[maybe_unused]] SlabSweep&  sweep,
                                                         [[maybe_unused]] std::size_t keep_empty) noexcept
{
    if constexpr (alloc_config::use_std_alloc)
    {
        return 0;
    }
    else
    {
        std::size_t collected = 0;
        for (auto* node : {this->block, this->block_full})
        {
            for (auto* p = node; p != nullptr; p = p->next)
            {
                // Whole slab, trailing page included: see fast_alloc::EmptySlabSweep.
                if (p->n_live == 0)
                {
                    if (keep_empty > 0)
                    {
                        --keep_empty;
                        continue;
                    }
                    sweep.add(p);
                    ++collected;
                }
            }
        }
        return collected;
    }
}

template <typename ElemT>
std::size_t TCTypeCAllocator<ElemT>::tidy_slabs_in_use() noexcept
{
    if constexpr (alloc_config::use_std_alloc)
    {
        return 0;
    }
    else
    {
        const std::size_t          page = detail::reclaim_page_size();
        std::vector<unsigned char> scratch;
        std::size_t                advised = 0;
        // Only #block: a full slab has no free element, an empty one is
        // collect_empty_slabs()'s.
        for (auto* p = this->block; p != nullptr; p = p->next)
        {
            advised += p->advise_free_pages(page, scratch);
        }
        return advised;
    }
}

#endif // FAST_ALLOC_PMP_THREADED

// ---------------------------------------------------------------------------
// fast_alloc::FixedGeometrySlab<ElementBytes, BlockBytes>
// ---------------------------------------------------------------------------

template <unsigned int ElementBytes, unsigned int BlockBytes>
FixedGeometrySlab<ElementBytes, BlockBytes>::FixedGeometrySlab()
{
    // alloc() inserts the slab right after this constructor returns: a
    // slab without a block (or without its back-pointer) would be handed
    // out and corrupt memory silently. Abort, as the other families do.
    if (alloc_block() != 0)
    {
        FAST_ALLOC_FATAL("FixedGeometrySlab: its first block could not be allocated");
    }
}

template <unsigned int ElementBytes, unsigned int BlockBytes>
FixedGeometrySlab<ElementBytes, BlockBytes>::~FixedGeometrySlab()
{
    if (use_mmap_)
    {
        munmap(data, block_size);
    }
    else
    {
        free(static_cast<void*>(data));
    }
}

template <unsigned int ElementBytes, unsigned int BlockBytes>
void* FixedGeometrySlab<ElementBytes, BlockBytes>::alloc() noexcept
{
    ++n_live;
    std::byte* elem_ptr = data;

    if (first_free != -1)
    {
        elem_ptr += static_cast<std::ptrdiff_t>(first_free) * element_size;
        first_free = load_from_bytes<T>(elem_ptr);
    }
    else
    {
        elem_ptr += static_cast<std::ptrdiff_t>(used_size) * element_size;
        ++used_size;
    }
    return static_cast<void*>(elem_ptr);
}

template <unsigned int ElementBytes, unsigned int BlockBytes>
void FixedGeometrySlab<ElementBytes, BlockBytes>::free_block(int elem) noexcept
{
    if (elem == (used_size - 1))
    {
        store_to_bytes(data + (static_cast<std::ptrdiff_t>(elem) * element_size), T{-1});
        --used_size;
    }
    else
    {
        store_to_bytes(data + (static_cast<std::ptrdiff_t>(elem) * element_size), static_cast<T>(first_free));
        first_free = elem;
    }
    --n_live;
}

template <unsigned int ElementBytes, unsigned int BlockBytes>
int FixedGeometrySlab<ElementBytes, BlockBytes>::alloc_block()
{
    // The mapping is twice the block, trimmed to an aligned block: in
    // uintptr_t from the start, not an int product widened afterwards.
    constexpr uintptr_t block_bytes   = block_size;
    constexpr uintptr_t mapping_bytes = 2 * block_bytes;
    if (const long ps = page_size(); ps > 0 && mapping_bytes % static_cast<uintptr_t>(ps) == 0)
    {
        use_mmap_ = true;

        auto* const mapping = static_cast<std::byte*>(map_anonymous(mapping_bytes));

        data = mapping + ((0 - address_bits(mapping)) & (block_bytes - 1)); // align up

        const auto lng = static_cast<uintptr_t>(data - mapping);
        if (lng != 0 && munmap(mapping, lng) == -1)
        {
            const int err = errno;
            CHUNK_LOG(warn, alloc, "munmap (head trim) failed: {} -- surplus left mapped", std::strerror(err));
        }
        if (munmap(data + block_bytes, mapping_bytes - (lng + block_bytes)) == -1)
        {
            const int err = errno;
            CHUNK_LOG(warn, alloc, "munmap (tail trim) failed: {} -- surplus left mapped", std::strerror(err));
        }
    }
    else
    {
        use_mmap_   = false;
        void* datal = nullptr;

        if (const int result = posix_memalign(&datal, block_size_pot, block_size); result != 0)
        {
            CHUNK_LOG(error, alloc, "posix_memalign failed: error {} ({})", result, std::strerror(result));
            return 1;
        }
        data = static_cast<std::byte*>(datal);
    }

    fast_alloc::store_to_bytes(data + used_block_size, this);

    first_free = -1;

    return 0;
}

// ---------------------------------------------------------------------------
// fast_alloc::TCTypeAllocatorEBC<ElementSize, BlockSize>
// ---------------------------------------------------------------------------

template <unsigned int ElementSize, unsigned int BlockSize>
void* TCTypeAllocatorEBC<ElementSize, BlockSize>::alloc()
{
    if (block_ == nullptr)
    {
        if (n_block_empty_ > 0)
        {
            auto* const slab = block_empty_[--n_block_empty_];

            insert(block_, slab);

            slab->used_size  = 0;
            slab->first_free = -1;

            return slab->alloc();
        }

        auto* const slab = new SlabType;

        insert(block_, slab);

        return slab->alloc();
    }

    auto* const current_block = block_;

    void* const ptr = current_block->alloc();
    if (current_block->is_full())
    {
        remove(block_, current_block);
        insert(block_full_, current_block);
    }

    return ptr;
}

template <unsigned int ElementSize, unsigned int BlockSize>
void TCTypeAllocatorEBC<ElementSize, BlockSize>::add_allocated_size(size_t& sum_used_size,
                                                                    size_t& sum_live_bytes,
                                                                    size_t& alloc_sz) const noexcept
{
    size_t n_blocks     = 0;
    size_t s_used_size  = 0;
    size_t s_live_bytes = 0;

    // const: this walk only totals, it never touches a slab. Both lists: a
    // full slab's elements are carved and out too (see TCTypeAllocator's).
    for (const SlabType* head : {block_, block_full_})
    {
        for (const SlabType* node = head; node != nullptr; node = node->next)
        {
            s_used_size += node->used_size;
            s_live_bytes += node->n_live;
            n_blocks++;
        }
    }

    sum_used_size += s_used_size * static_cast<std::size_t>(ElementSize);
    sum_live_bytes += s_live_bytes * static_cast<std::size_t>(ElementSize);
    alloc_sz += n_blocks * static_cast<std::size_t>(BlockSize);
}

template <unsigned int ElementSize, unsigned int BlockSize>
void TCTypeAllocatorEBC<ElementSize, BlockSize>::manage_full_empty(SlabType* slab) noexcept
{
    if (slab->was_full())
    {
        if (block_full_)
        {
            remove(block_full_, slab);
            insert(block_, slab);
        }
        return;
    }

    if (slab->is_empty())
    {
        if (n_block_empty_ < n_max_block_empty)
        {
            block_empty_[n_block_empty_++] = slab;
            remove(block_, slab);
        }
        else
        {
            remove(block_, slab);
            delete slab;
        }
    }
}

// ---------------------------------------------------------------------------
// fast_alloc::TCSlabPool<Derived, ElemT, Slab>
// ---------------------------------------------------------------------------

template <typename Derived, typename ElemT, typename Slab>
void TCSlabPool<Derived, ElemT, Slab>::recycle_spares() noexcept
{
    if constexpr (alloc_config::use_slabs)
    {
        fast_alloc::arena_for(arena_kind_)
            .recycle_batch(spare_.data(), static_cast<std::size_t>(n_spare_), slab_bytes_, rank_);
        n_spare_ = 0;
    }
}

// ---------------------------------------------------------------------------
// fast_alloc::TCSlab<Links>
// ---------------------------------------------------------------------------

template <FreeLinks Links>
[[nodiscard]] uintptr_t TCSlab<Links>::slab_bytes_for(uintptr_t block_bytes) noexcept
{
    // std::bit_ceil has no result past the top power of two.
    if (block_bytes > (std::numeric_limits<uintptr_t>::max() / 2) + 1) [[unlikely]]
    {
        FAST_ALLOC_FATAL("slab of {} bytes: no power of two holds it", block_bytes);
    }
    return std::max<uintptr_t>(next_power_of_2(block_bytes), SlabArena::min_slab_bytes);
}

// ---------------------------------------------------------------------------
// fast_alloc::TCTypeAllocator<ElemT>
// ---------------------------------------------------------------------------

template <typename ElemT>
[[nodiscard]] bool TCTypeAllocator<ElemT>::free_to_owner(std::byte* block) const noexcept
{
    static_assert(sizeof(ElemT) == 1, "free_to_owner: a byte allocator (elements are blocks of element_size bytes)");
    const auto* slab = this->slab_of(block);
    if (slab == nullptr || slab->owner == nullptr)
    {
        return false;
    }
    auto* const owner = static_cast<TCTypeAllocator*>(const_cast<void*>(slab->owner));
    void*       head  = owner->remote_head_.load(std::memory_order_relaxed);
    do
    {
        std::memcpy(block, &head, sizeof(void*));
    } while (
        !owner->remote_head_.compare_exchange_weak(head, block, std::memory_order_release, std::memory_order_relaxed));
    return true;
}

} // namespace fast_alloc
