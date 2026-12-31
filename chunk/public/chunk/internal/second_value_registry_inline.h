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
#include <iostream>  // std::cout
#include <algorithm> // std::min
#include <atomic> // std::memory_order_acq_rel, std::memory_order_acquire, std::memory_order_relaxed, std::memory_order_release, std::memory_order_seq_cst
#include <cstddef> // std::byte, std::size_t
#include <cstdint> // std::uint32_t, std::uint8_t
#include <cstring> // std::memcpy, std::strerror
#include <memory>  // std::unique_ptr
#include <mutex>   // std::mutex, std::scoped_lock
#include <new>     // std::bad_alloc
#include <vector>  // std::vector

#include "chunk/internal/second_value_registry.h" // the class these bodies belong to
#include "chunk/internal/same_value.h"            // same_value
#include "chunk/internal/test_hooks.h"            // forced_alloc_failure (reclaim_unmarked)
#include "fast_allocators/internal/os_memory.h"   // os::reserve_pages, os::commit_pages, os::discard_pages

namespace shrink_array
{

// ---------------------------------------------------------------------------
// shrink_array::SecondValueRef<T>
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] T SecondValueRef<T>::get() const noexcept
{
    if constexpr (SecondValueTraits<T>::indexed)
    {
        return SecondValueRegistry<T>::value_of_id(*slot);
    }
    else
    {
        return *slot;
    }
}

template <typename T>
void SecondValueRef<T>::set(T value) const
{
    if constexpr (SecondValueTraits<T>::indexed)
    {
        // Up to the record: a reclaim must not run in between (LookupGuard).
        const typename GlobalVecHolder<T>::LookupGuard in_flight;
        *slot = SecondValueRegistry<T>::id_for_value(value);
    }
    else
    {
        *slot = value;
    }
}

template <typename T>
void SecondValueRef<T>::set_from_array(const T* src) const noexcept
{
    // bool has no registry (SecondValueRegistry<bool>): value_of_ptr would index
    // value_by_id with an address-sized id.
    static_assert(!std::is_same_v<T, bool>, "SecondValueRef<bool>::set_from_array: bool has no registry");
    if constexpr (SecondValueTraits<T>::indexed)
    {
        *slot = SecondValueRegistry<T>::id_of_ptr(src);
    }
    else
    {
        // NOT *src: nothing is stored at a slot, so that would record 0 and mark the
        // chunk constant at the wrong value, silently.
        *slot = GlobalVecHolder<T>::value_of_ptr(src);
    }
}

template <typename T>
void SecondValueRef<T>::set_from_array_release(const T* src) const noexcept
{
    // pattern::Array only, whose element types have a plain slot (static_assert there).
    static_assert(!SecondValueTraits<T>::indexed, "set_from_array_release: an indexed slot holds an identifier");
    std::atomic_ref<SlotT>(*slot).store(GlobalVecHolder<T>::value_of_ptr(src), std::memory_order_release);
}

// ---------------------------------------------------------------------------
// shrink_array::GlobalVecHolder<T>
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] std::size_t GlobalVecHolder<T>::count_entries() noexcept
{
    std::size_t count = 0;
    for (const Segment<T>* s = head.load(std::memory_order_acquire); s != nullptr; s = s->next)
    {
        count += static_cast<std::size_t>(s->used);
    }
    return count;
}

template <typename T>
[[nodiscard]] SecondValueStats GlobalVecHolder<T>::stats() noexcept
{
    constexpr auto   rx = std::memory_order_relaxed;
    SecondValueStats stats;
    stats.handed_out       = ids_handed_out();
    stats.free             = free_id_count();
    stats.free             = stats.free < stats.handed_out ? stats.free : stats.handed_out; // two relaxed reads
    stats.capacity         = id_capacity();
    stats.degraded         = index_degraded.load(rx);
    stats.reclaims         = reclaim_runs.load(rx);
    stats.freed            = reclaim_freed.load(rx);
    stats.refused_parallel = refused_parallel.load(rx);
    stats.refused_rechunk  = refused_rechunk.load(rx);
    stats.refused_degraded = refused_degraded.load(rx);
    stats.exhausted        = exhausted.load(rx);
    return stats;
}

// ---------------------------------------------------------------------------
// shrink_array::GlobalVecHolder<T>::LookupGuard
// ---------------------------------------------------------------------------

template <typename T>
GlobalVecHolder<T>::LookupGuard::LookupGuard() noexcept
{
    if constexpr (build_config::any_check)
    {
        // seq_cst on both sides (ReclaimScope): each increments its own
        // counter then reads the other's, so one of the two always sees
        // the other. Still true with one counter per thread: the reclaim
        // increments, then reads every slot, all in the single seq_cst order.
        my_in_flight().fetch_add(1, std::memory_order_seq_cst);
        if (reclaims_running.load(std::memory_order_seq_cst) != 0) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("second_value: second-value lookup or registration during a reclaim "
                                   "(reclaim_second_values() needs a sequential point)");
        }
    }
}

// ---------------------------------------------------------------------------
// shrink_array::GlobalVecHolder<T>::ReclaimScope
// ---------------------------------------------------------------------------

template <typename T>
void GlobalVecHolder<T>::ReclaimScope::check_no_lookup(const char* when) noexcept
{
    int in_flight = 0;
    for (const InFlightSlot& slot : lookups_in_flight)
    {
        in_flight += slot.count.load(std::memory_order_seq_cst);
    }
    if (in_flight != 0) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("second_value: reclaim {} with {} second-value lookup(s) or registration(s) "
                               "in flight (reclaim_second_values() needs a sequential point)",
                               when, in_flight);
    }
}

// ---------------------------------------------------------------------------
// shrink_array::GlobalVecHolder<T>
// ---------------------------------------------------------------------------

template <typename T>
std::size_t GlobalVecHolder<T>::reclaim_unmarked(const std::vector<std::uint8_t>& referenced)
{
    const ReclaimScope     scope;            // check builds: no lookup in flight (nests in the caller's)
    const std::scoped_lock lk(insert_mutex); // the contract excludes appenders: uncontended

    // Everything that allocates first: a std::bad_alloc leaves the registry as it was. An
    // identifier listed free with its slot still in the chain would be freed again by the next
    // reclaim, and handed to two values.
    const auto may_fail = [] // TEST KNOB (test_hooks.h)
    {
        if (test_hooks::forced_alloc_failure()) [[unlikely]]
        {
            throw std::bad_alloc{};
        }
    };
    may_fail();
    std::vector<T*>            kept;
    std::vector<std::uint32_t> freed;
    for (const Segment<T>* s = head.load(std::memory_order_acquire); s != nullptr; s = s->next)
    {
        for (int i = 0; i < s->used; ++i)
        {
            T* const            slot = s->slots[i];
            const std::uint32_t id   = slot_id(slot);
            if (id < referenced.size() && referenced[id] == 0)
            {
                freed.push_back(id);
            }
            else
            {
                kept.push_back(slot);
            }
        }
    }
    if (freed.empty())
    {
        return 0;
    }
    may_fail();
    free_ids.reserve(free_ids.size() + freed.size());

    // The chain again, packed: occupancy stays contiguous (Segment's note).
    const auto delete_chain = [](const Segment<T>* seg) noexcept
    {
        while (seg != nullptr)
        {
            const Segment<T>* next = seg->next;
            delete seg;
            seg = next;
        }
    };
    may_fail();
    std::unique_ptr<Segment<T>, decltype(delete_chain)> chain(new Segment<T>(), delete_chain);
    Segment<T>*                                         last = chain.get();
    for (T* const slot : kept)
    {
        if (last->used == Segment<T>::slots_per_segment)
        {
            may_fail();
            last->next = new Segment<T>();
            last       = last->next;
        }
        last->slots[last->used] = slot;
        ++last->used;
    }

    // The index again, from the survivors only: an entry left for a freed
    // slot would answer a lookup of the old value with an identifier that
    // has gone to another one. Large enough for index_publish() not to grow it.
    std::size_t cap = index_cap;
    while (kept.size() * 2 > cap)
    {
        cap *= 2;
    }
    may_fail();
    auto                                     table = std::make_unique<IndexTable>(cap);
    std::vector<std::unique_ptr<IndexTable>> generations;
    generations.reserve(1);

    // Nothing below throws.
    free_ids.insert(free_ids.end(), freed.begin(), freed.end());
    free_ids_count.fetch_add(freed.size(), std::memory_order_relaxed);
    delete_chain(head.exchange(chain.release(), std::memory_order_acq_rel));
    index_clear(); // also drops index_degraded and the cached tail
    index_generations.swap(generations);
    index_table.store(table.get(), std::memory_order_release);
    index_generations.push_back(std::move(table));
    for (T* const slot : kept)
    {
        index_publish(value_of_ptr(slot), slot);
    }
    tail = last;
    return freed.size();
}

template <typename T>
void GlobalVecHolder<T>::register_marker(MarkFn mark) noexcept
{
    for (auto& slot : markers)
    {
        MarkFn expected = nullptr;
        if (slot.compare_exchange_strong(expected, mark, std::memory_order_acq_rel) || expected == mark)
        {
            return;
        }
    }
    CHUNK_INVARIANT_FAILED("GlobalVecHolder::register_marker: more than {} members of the zero_any family "
                           "share the second-value registry",
                           max_markers);
}

template <typename T>
void GlobalVecHolder<T>::mark_all(std::vector<std::uint8_t>& referenced)
{
    for (const auto& slot : markers)
    {
        if (const MarkFn mark = slot.load(std::memory_order_acquire); mark != nullptr)
        {
            mark(referenced);
        }
    }
}

template <typename T>
[[nodiscard]] T* GlobalVecHolder<T>::take_free_slot() noexcept
{
    if (free_ids.empty())
    {
        return nullptr;
    }
    const std::uint32_t id = free_ids.back();
    free_ids.pop_back();
    free_ids_count.fetch_sub(1, std::memory_order_relaxed);
    return reinterpret_cast<T*>(region_begin.load(std::memory_order_relaxed) +
                                ((static_cast<std::size_t>(id) - 1u) * region_stride));
}

template <typename T>
std::byte* GlobalVecHolder<T>::region_alloc(std::size_t bytes)
{
    // Under insert_mutex: the one appender, so the test and the advance need no atomic
    // read-modify-write. region_used does not move when it refuses.
    const std::size_t off = region_used.load(std::memory_order_relaxed);
    // ONE capacity: what the value table holds (region_usable, lowered by
    // CHUNK_SECOND_VALUE_ID_LIMIT); alloc_chunk() writes value_by_id[id] for every slot
    // carved here, so a slot past it would be a write past the table. Warn once at half,
    // once at the bound.
    const std::size_t cap_bytes = (bytes != 0 && id_limit * bytes < region_usable) ? id_limit * bytes : region_usable;
    // The counts of the two messages, in identifiers: a bytes of 0 (no caller
    // passes one, region_stride is not) must not divide by zero.
    const std::size_t per_id   = bytes != 0 ? bytes : 1;
    const char* const limiting = limiting_bound();
    if (bytes != 0 && off + bytes > cap_bytes / 2) [[unlikely]]
    {
        static std::atomic warned{false};
        bool               expected = false;
        if (warned.compare_exchange_strong(expected, true, std::memory_order_relaxed))
        {
            CHUNK_LOG(warn, compress,
                      "second-value identifiers past half used: {} of {} (bound by {}). Raise it if the count keeps "
                      "growing; past it, chunks at a new constant stay materialised.",
                      off / per_id, cap_bytes / per_id, limiting);
        }
    }
    if (off + bytes > cap_bytes) [[unlikely]]
    {
        note_exhausted();
        return nullptr;
    }
    if (!commit_values(((off + bytes) / region_stride) + 1u)) [[unlikely]]
    {
        note_exhausted(); // no memory for the value: the chunk stays materialised
        return nullptr;
    }
    region_used.store(off + bytes, std::memory_order_relaxed);
    return region_begin.load(std::memory_order_relaxed) + off;
}

template <typename T>
bool GlobalVecHolder<T>::commit_values(std::size_t count, T* table) noexcept
{
    const std::size_t needed = count * sizeof(T);
    if (needed <= values_committed) [[likely]]
    {
        return true;
    }
    constexpr std::size_t step   = std::size_t{1} << 20U; // a system call for many identifiers
    const std::size_t     target = std::min((needed + step - 1) / step * step, value_table_bytes());
    if (!::fast_alloc::os::commit_pages(table, target, ::fast_alloc::os::Access::read_write))
    {
        return false;
    }
    values_committed = target;
    return true;
}

template <typename T>
const char* GlobalVecHolder<T>::limiting_bound() noexcept
{
    if (id_limit < max_ids)
    {
        return "CHUNK_SECOND_VALUE_ID_LIMIT";
    }
    return (max_ids * id_stride) < region_bytes ? "CHUNK_SECOND_VALUE_MAX_IDS" : "CHUNK_SECOND_VALUE_REGION_BYTES";
}

template <typename T>
void GlobalVecHolder<T>::note_exhausted()
{
    exhausted.fetch_add(1, std::memory_order_relaxed);
    static std::atomic said{false};
    bool               expected = false;
    if (said.compare_exchange_strong(expected, true, std::memory_order_relaxed))
    {
        CHUNK_LOG(
            warn, compress,
            "second-value identifiers exhausted: {} of {} handed out, bound by {} (CHUNK_SECOND_VALUE_MAX_IDS={}, "
            "CHUNK_SECOND_VALUE_REGION_BYTES={} MiB). From here on, a chunk at a NEW constant stays materialised "
            "(values right, buffer kept; second_value_stats().exhausted counts the refusals). "
            "reclaim_second_values() frees the unused identifiers; or raise the bound.",
            ids_handed_out(), id_capacity(), limiting_bound(), max_ids, region_bytes >> 20U);
    }
}

template <typename T>
T* GlobalVecHolder<T>::index_lookup(InT<T> value) noexcept
{
    // The table named here is never freed while a reader can hold it (see
    // index_generations). A superseded generation misses newer values: a miss
    // only means "not found here".
    const IndexTable* table = index_table.load(std::memory_order_acquire);
    if (table == nullptr)
    {
        return nullptr;
    }
    const size_t mask = table->cap - 1;
    const size_t slot = index_hash(value) & mask;
    for (int probe = 0; probe < index_max_probe; ++probe)
    {
        T* const entry = table->slots[(slot + probe) & mask].load(std::memory_order_acquire);
        if (entry == nullptr)
        {
            return nullptr; // empty slot => value is not indexed here
        }
        if (same_value(value_of_ptr(entry), value))
        {
            return entry; // validated hit
        }
    }
    return nullptr; // probe budget exhausted => treat as miss
}

template <typename T>
void GlobalVecHolder<T>::index_publish(InT<T> value, T* ptr) noexcept
{
    IndexTable* table = index_table.load(std::memory_order_relaxed);
    // Grow before the table passes half full: linear probing degrades
    // sharply beyond that.
    if (table == nullptr || (table->used + 1) * 2 > table->cap)
    {
        table = index_grow();
    }
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        const size_t mask = table->cap - 1;
        const size_t slot = index_hash(value) & mask;
        for (int probe = 0; probe < index_max_probe; ++probe)
        {
            const size_t idx = (slot + probe) & mask;
            if (const T* cur = table->slots[idx].load(std::memory_order_acquire); cur != nullptr)
            {
                if (same_value(value_of_ptr(cur), value))
                {
                    return; // already indexed (equivalent pointer)
                }
                continue; // occupied by another value -> probe on
            }
            // Empty slot: publish (single writer under insert_mutex).
            table->slots[idx].store(ptr, std::memory_order_release);
            ++table->used;
            return;
        }
        // Budget exhausted at <= 50% load: pathological clustering. One
        // more doubling before giving up -- once only: an index already
        // degraded has had its doubling, and a table that doubles at every
        // further failed publication is an allocation without bound (a
        // bad_alloc out of this noexcept function). The lookups scan the chain.
        if (attempt == 0)
        {
            if (index_degraded.load(std::memory_order_relaxed))
            {
                return;
            }
            table = index_grow();
        }
    }
    // Still exhausted: a registered value may now be unfindable by
    // index_lookup, so the cold path must re-enable its authoritative O(N)
    // segment scan. Sticky flag (never reset until index_clear). Said once:
    // from here on reclaim_second_values() is refused, so the identifiers
    // only grow, and the exhaustion warning alone would not name the cause.
    if (!index_degraded.exchange(true, std::memory_order_relaxed))
    {
        CHUNK_LOG(warn, compress,
                  "second-value index degraded (probe budget exhausted after a regrowth): lookups fall back to the "
                  "O(N) chain scan, and reclaim_second_values() is refused until the last array of this type is "
                  "destroyed -- the identifiers can only grow.");
    }
}

template <typename T>
void GlobalVecHolder<T>::install_head()
{
    static const Sentinel<T> sentinel;

    region_init();

    // Install the initial segment, once. The CAS is the transfer: once it
    // succeeds #head owns the segment (clear_if_last(), reclaim_unmarked()
    // and cleanup_all() free the chain). A plain new, as in append_segment():
    // a unique_ptr's dropped release() would hide the transfer from static analysis.
    if (head.load(std::memory_order_relaxed) == nullptr)
    {
        auto* const seg      = new Segment<T>();
        Segment<T>* expected = nullptr;
        if (!head.compare_exchange_strong(expected, seg, std::memory_order_release, std::memory_order_relaxed))
        {
            delete seg; // another thread installed the first segment
        }
    }
}

template <typename T>
void GlobalVecHolder<T>::clear_if_last(int& n_second_values)
{
    if (const int remaining = ref_count.fetch_sub(1, std::memory_order_acq_rel) - 1; remaining > 0)
    {
        return; // Other zero_any::Array<T> instances still alive — do not free
    }

    // Last instance: free the segments and count what they held, for ONE
    // summary line. The slots themselves are region memory:
    // region_reset() below gives them back all at once.
    int         n_segs = 0;
    Segment<T>* seg    = head.exchange(nullptr, std::memory_order_acq_rel);
    while (seg != nullptr)
    {
        ++n_segs;
        const int used = seg->used;
        for (int i = 0; i < used; ++i)
        {
            if (seg->slots[i] != nullptr)
            {
                ++n_second_values;
            }
        }
        const auto owned = std::unique_ptr<Segment<T>>(seg);
        seg              = owned->next;
    }

    if (n_segs > 1)
    {
        CHUNK_LOG(info, compress,
                  "[second_value] {} distinct second values across {} segments (capacity {}), index_degraded={}",
                  n_second_values, n_segs, n_segs * Segment<T>::slots_per_segment,
                  index_degraded.load(std::memory_order_relaxed));
    }

    // The refusals of this registry's life, said again at its end: the first warning
    // may be far up the log, and the count tells how much stayed materialised.
    if (const std::size_t n = exhausted.load(std::memory_order_relaxed); n > exhausted_reported) [[unlikely]]
    {
        CHUNK_LOG(warn, compress,
                  "second-value identifiers ran out: {} registration(s) of a new constant refused, their chunks left "
                  "materialised (capacity {}, bound by {}).",
                  n - exhausted_reported, id_capacity(), limiting_bound());
        exhausted_reported = n;
    }

    // Registry gone: drop the index so no stale pointer survives.
    index_clear();
    region_reset(); // the slots' pages, all at once

    // Reinstall an empty segment for any later pass. NOT init(): that
    // takes a reference, and one taken here, with no array alive, would
    // keep #ref_count above 0 for good.
    install_head();
}

template <typename T>
void GlobalVecHolder<T>::cleanup_all()
{
    // A global array filled after its constructor ran outlives the Sentinel: the values stay for
    // the reads to come, and its destructor frees them (clear_if_last()).
    if (users() > 0)
    {
        return;
    }
    const Segment<T>* seg = head.exchange(nullptr, std::memory_order_relaxed);
    while (seg != nullptr)
    {
        // The slots are region memory, freed by region_reset() below.
        const Segment<T>* next = seg->next;
        delete seg;
        seg = next;
    }
    index_clear(); // registry gone: drop stale advisory index entries
    region_reset();
}

template <typename T>
void GlobalVecHolder<T>::region_init()
{
    if (region_begin.load(std::memory_order_acquire) != nullptr)
    {
        return;
    }
    // Serialised, and region_begin published LAST: a thread that finds it set
    // (the acquire above) also finds region_end, id_limit and the value table.
    // Cold: once per element type and process (region_reset() keeps both
    // reservations). Function-local, so constructed on first use, and
    // trivially destructible: safe from a global array's teardown.
    static std::mutex      init_mutex;
    const std::scoped_lock lk(init_mutex);
    if (region_begin.load(std::memory_order_relaxed) != nullptr)
    {
        return;
    }
    // PROT_NONE for good, in every build: nothing is ever stored in the
    // region, so arr(i) on a chunk compressed to a second value faults
    // instead of reading a plausible zero, or of losing the write.
    void* const raw = ::fast_alloc::os::reserve_pages(region_usable, ::fast_alloc::os::Access::none);
    if (raw == nullptr) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("[second_value] cannot reserve the second-value region ({} MiB): {}",
                               region_usable >> 20U, std::strerror(errno));
    }
    // Every slot is carved at a multiple of region_stride (id_stride),
    // which is what turns a slot pointer into a small identifier and back
    // (SecondValueRegistry::id_of_ptr / value_of_id). Nothing is ever stored
    // in the region, so a slot only has to give each identifier a distinct
    // address: one cache line does, and no page is ever backed.
    region_end     = static_cast<std::byte*>(raw) + region_usable;
    const auto lim = env_number<std::size_t>("CHUNK_SECOND_VALUE_ID_LIMIT", max_ids);
    id_limit       = (lim >= 1 && lim < max_ids) ? lim : max_ids; // lowers only

    // The value table: one T per identifier this run can hand out, plus [0].
    // Reserved the same way, so only the pages of identifiers actually handed
    // out are backed (commit_values()); alloc_chunk() constructs each value.
    void* const vals =
        ::fast_alloc::os::reserve_growing_pages(value_table_bytes(), ::fast_alloc::os::Access::read_write);
    if (vals == nullptr || !commit_values(1, static_cast<T*>(vals))) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("[second_value] cannot reserve the second-value table ({} MiB): {}",
                               value_table_bytes() >> 20U, std::strerror(errno));
    }
    auto* const table = static_cast<T*>(vals);
    std::construct_at(table, T{}); // [0]: "no second value"
    value_by_id = table;
    region_begin.store(static_cast<std::byte*>(raw), std::memory_order_release);
}

template <typename T>
void GlobalVecHolder<T>::region_reset() noexcept
{
    free_ids.clear(); // the identifiers it lists go with the pages
    free_ids_count.store(0, std::memory_order_relaxed);
    if (region_begin.load(std::memory_order_relaxed) == nullptr)
    {
        return;
    }
    const std::size_t used = region_used.exchange(0, std::memory_order_relaxed);
    if (used == 0)
    {
        return;
    }
    // The region itself: PROT_NONE, never backed, nothing to give back.
    // The values of the identifiers carved so far (free ones included: they
    // were carved too). The table is page-aligned and [0] shares the first
    // page, so it is constructed again: T{} need not be all-zero bytes.
    T* const          table  = values();
    const std::size_t carved = ((used / region_stride) + 1u) * sizeof(T);
    (void)::fast_alloc::os::discard_pages(table, carved < value_table_bytes() ? carved : value_table_bytes());
    std::construct_at(table, T{});
}

template <typename T>
size_t GlobalVecHolder<T>::index_hash(InT<T> value) noexcept
{
    uint64_t bits = internal::value_hash_bits(value);
    bits ^= bits >> 33U;
    bits *= 0xff51afd7ed558ccdULL;
    bits ^= bits >> 33U;
    bits *= 0xc4ceb9fe1a85ec53ULL;
    bits ^= bits >> 33U;
    return static_cast<size_t>(bits);
}

template <typename T>
GlobalVecHolder<T>::IndexTable* GlobalVecHolder<T>::index_grow() noexcept
{
    const IndexTable* old = index_table.load(std::memory_order_relaxed);
    const std::size_t cap = old == nullptr ? index_cap : old->cap * 2;
    auto              nt  = std::make_unique<IndexTable>(cap);
    if (old != nullptr)
    {
        const std::size_t mask = cap - 1;
        for (std::size_t i = 0; i < old->cap; ++i)
        {
            T* const entry = old->slots[i].load(std::memory_order_relaxed);
            if (entry == nullptr)
            {
                continue;
            }
            std::size_t idx = index_hash(value_of_ptr(entry)) & mask;
            while (nt->slots[idx].load(std::memory_order_relaxed) != nullptr)
            {
                idx = (idx + 1) & mask;
            }
            nt->slots[idx].store(entry, std::memory_order_relaxed);
        }
        nt->used = old->used;
    }
    IndexTable* const raw = nt.get();
    index_generations.push_back(std::move(nt));
    index_table.store(raw, std::memory_order_release);
    return raw;
}

template <typename T>
void GlobalVecHolder<T>::index_clear() noexcept
{
    index_degraded.store(false, std::memory_order_relaxed);
    tail = nullptr; // drop cached tail; next cold-path append re-seeds from head
    // Single-threaded by contract, so this is the one point where the
    // superseded generations can go: no reader holds any of them. The
    // live table goes too; the next publish starts again at index_cap.
    index_table.store(nullptr, std::memory_order_release);
    index_generations.clear();
}

// ---------------------------------------------------------------------------
// shrink_array::SecondValueRegistry<T>
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] T* SecondValueRegistry<T>::find_or_register_second_value(T second_v, SecondValueRef<T> second_value_slot)
{
    // Up to the record in the second-value table, which the reclaim's mark
    // scans: a reclaim must not run in between (LookupGuard).
    const typename VecHolder::LookupGuard in_flight;
    T* const                              buf = find_or_register(second_v);
    if (buf != nullptr) [[likely]]
    {
        second_value_slot.set_from_array(buf);
    }
    return buf;
}

template <typename T>
[[nodiscard]] T* SecondValueRegistry<T>::find_or_register_second_value_release(T                 second_v,
                                                                               SecondValueRef<T> second_value_slot)
{
    const typename VecHolder::LookupGuard in_flight; // as find_or_register_second_value()
    T* const                              buf = find_or_register(second_v);
    if (buf != nullptr) [[likely]]
    {
        second_value_slot.set_from_array_release(buf);
    }
    return buf;
}

template <typename T>
[[nodiscard]] T* SecondValueRegistry<T>::find_second_value_ptr(InT<T> second_v)
{
    using Gvh = GlobalVecHolder<T>;
    const typename Gvh::LookupGuard in_flight; // holds an index generation / the chain
    if (T* hit = Gvh::index_lookup(second_v)) [[likely]]
    {
        return hit;
    }
    if (!Gvh::index_degraded.load(std::memory_order_relaxed))
    {
        return nullptr;
    }
    const std::scoped_lock lk(Gvh::insert_mutex);
    for (const Segment<T>* seg = Gvh::head.load(std::memory_order_acquire); seg != nullptr; seg = seg->next)
    {
        for (int i = 0; i < seg->used; ++i)
        {
            if (same_value(Gvh::value_of_ptr(seg->slots[i]), second_v))
            {
                return seg->slots[i];
            }
        }
    }
    return nullptr;
}

template <typename T>
[[nodiscard]] T SecondValueRegistry<T>::value_of_ptr_checked(const T* ptr) noexcept
{
    if (!is_second_value_ptr(ptr))
    {
        return T{};
    }
    const std::uint32_t id = id_of_ptr(ptr);
    if (id == 0u || id > VecHolder::id_capacity())
    {
        return T{};
    }
    return VecHolder::values()[id];
}

template <typename T>
[[nodiscard]] std::uint32_t SecondValueRegistry<T>::id_for_value(InT<T> value)
{
    if (same_value(value, T{}))
    {
        return 0;
    }
    const T* const slot = find_or_register(value);
    if (slot == nullptr) [[unlikely]]
    {
        // Only pattern's install_motif() sets a value other than T{} through the slot, and
        // its slots hold the value, not an identifier: never reached.
        CHUNK_INVARIANT_FAILED("[second_value] SecondValueRef::set(): no identifier left for a new value");
    }
    return id_of_ptr(slot);
}

template <typename T>
T* SecondValueRegistry<T>::alloc_chunk(T val)
{
    // A reclaimed identifier first; the region only when none is free.
    T* buf = VecHolder::take_free_slot();
    if (buf == nullptr)
    {
        buf = reinterpret_cast<T*>(VecHolder::region_alloc(VecHolder::region_stride));
        if (buf == nullptr) [[unlikely]]
        {
            return nullptr; // no identifier left
        }
    }
    // Before the slot can be published: a reader gets the identifier only from a
    // slot written after this returns. Constructed, not assigned: the table is
    // raw mapped memory (a reused identifier's old value is trivially
    // destructible, T being trivially copyable).
    std::construct_at(VecHolder::values() + id_of_ptr(buf), val);
    return buf;
}

template <typename T>
[[nodiscard]] T* SecondValueRegistry<T>::find_or_register(InT<T> second_v)
{
    const typename VecHolder::LookupGuard in_flight; // check builds; nests in the callers'
    // ── Hot path, lock-free ───────────────────────────────────────────
    if (T* hit = VecHolder::index_lookup(second_v)) [[likely]]
    {
        return hit;
    }

    // Every identifier handed out and none freed: refused without the lock. A chunk whose
    // constant was refused stays materialised and comes back at every pass. Not when the
    // index is degraded: the value may be registered and unindexed (the chain scan below).
    // No reclaim frees one meanwhile: it runs at a sequential point (checked by LookupGuard).
    if (VecHolder::free_id_count() == 0 && VecHolder::ids_handed_out() >= VecHolder::id_capacity() &&
        !VecHolder::index_degraded.load(std::memory_order_relaxed)) [[unlikely]]
    {
        VecHolder::note_exhausted();
        return nullptr;
    }

    // ── Cold path, under the insert lock ──────────────────────────────
    const std::scoped_lock lk(VecHolder::insert_mutex);

    // Double-check: another thread may have inserted second_v since our miss. The
    // index is single-writer under this lock, so it is authoritative here.
    if (T* hit = VecHolder::index_lookup(second_v)) [[likely]]
    {
        return hit;
    }

    // Only if the index ever overflowed its probe budget (index_degraded) can a
    // registered value be unindexed: then, and only then, scan the chain to avoid a duplicate.
    const bool degraded = VecHolder::index_degraded.load(std::memory_order_relaxed);

    SegmentT* last_seg = VecHolder::tail;
    if (last_seg == nullptr) [[unlikely]]
    {
        // First append after a clear: re-seed the cached tail from head.
        last_seg = VecHolder::head.load(std::memory_order_acquire);
        while (last_seg->next != nullptr)
        {
            last_seg = last_seg->next;
        }
        VecHolder::tail = last_seg;
    }

    if (degraded) [[unlikely]]
    {
        for (const SegmentT* seg = VecHolder::head.load(std::memory_order_acquire); seg != nullptr; seg = seg->next)
        {
            for (int i = 0; i < seg->used; ++i)
            {
                if (same_value(VecHolder::value_of_ptr(seg->slots[i]), second_v))
                {
                    VecHolder::index_publish(second_v, seg->slots[i]);
                    return seg->slots[i];
                }
            }
        }
    }

    // Not present: append. The list is append-only between clears, so the
    // first free slot is last_seg->used (or slot 0 of a fresh segment).
    // create() guarantees head is never nullptr here.
    // The segment first: it can throw, and an identifier carved before would be lost.
    SegmentT* seg = last_seg;
    if (seg->used == SegmentT::slots_per_segment)
    {
        seg = VecHolder::append_segment(last_seg);
    }
    T* const buf = alloc_chunk(second_v); // value_by_id[] BEFORE publication
    if (buf == nullptr) [[unlikely]]
    {
        return nullptr; // no identifier left: nothing registered
    }
    seg->slots[seg->used] = buf;
    ++seg->used;
    VecHolder::index_publish(second_v, buf); // release: readers see the value
    return buf;
}

} // namespace shrink_array
