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

#include <algorithm>       // std::fill_n (init_block)
#include <atomic>          // std::atomic_thread_fence
#include <cstddef>         // std::size_t
#include <cstdio>          // stderr
#include <print>           // std::println
#include <source_location> // std::source_location
#include <tuple>           // the candidate-list entries
#include <type_traits>     // std::remove_cvref_t (the re-queued candidates), std::is_arithmetic_v

#include "chunk/internal/zero_chunk.h" // the declarations these bodies belong to (self-contained, like the other *_inline.h)
#include "chunk/config.h"              // build_config::chunk_dynamic, chunk_config::stats
#include "chunk/internal/invariant_check.h"     // CHUNK_INVARIANT_FAILED
#include "chunk/internal/chunk_size_policy.h"   // alloc_chunk_count
#include "chunk/internal/chunk_stats.h"         // inc_chunk_* / add_chunk_* (CHUNK_STATS)
#include "chunk/internal/type_state.h"          // TypeState:: candidate lists (dependent calls)
#include "chunk/internal/zero_proxy.h"          // Proxy<T>: the compression pass's proxy
#include "chunk/internal/pmp_chunk.h"           // CHUNK_PMP_*, pmp::team, pmp::in_application_phase
#include "chunk/internal/pool_ledger.h"         // CHUNK_LEDGER_*
#include "chunk/internal/block_pass_precheck.h" // block_pass_yields_to_flush
#include "chunk/internal/queue_flag.h"          // queue_flag::hand_back / release: the pass's hand-back

namespace shrink_array
{
// No build guard: the ChunkThreadPolicy definitions below belong to the PRIMARY template,
// instantiated only with Enabled=true (OpenMP); the serial build uses the <..., false>
// specialisation. Chunk's own members compile in both modes.

// Out of line on purpose, as operator delete[] below: see there.
template <typename T, typename Derived, bool Enabled>
[[gnu::noinline]] void* zero::ChunkThreadPolicy<T, Derived, Enabled>::operator new[](std::size_t sz)
{
    auto* chunks = static_cast<zero::Chunk<T>*>(::operator new(sz));
    init_chunks_const_val(chunks, sz / sizeof(zero::Chunk<T>));
    return static_cast<void*>(chunks);
}

// Out of line on purpose, as operator new[] above: avoids a false -Wmismatched-new-delete
// (see zero_any::ChunkThreadPolicy::operator delete[] in zero_any_chunk_inline.h).
template <typename T, typename Derived, bool Enabled>
[[gnu::noinline]] void zero::ChunkThreadPolicy<T, Derived, Enabled>::operator delete[](void* ptr)
{
    ::operator delete(ptr);
}

template <typename T, typename Derived, bool Enabled>
void zero::ChunkFastCompPolicy<T, Derived, Enabled>::classify_rank_candidates(int              thr,
                                                                              CandidateTuples& compressible_chunks)
{
    const auto& vec_tup = Derived::Manager::zero_candidates_thr[thr];

    const auto sz = static_cast<int>(vec_tup.size());

    for (int k = 0; k < sz; ++k)
    {
        const auto& tup = vec_tup[k];

        const auto& chunk_t     = std::get<0>(tup);
        const int&  chunk_index = std::get<1>(tup);
        const int   array_id    = std::get<2>(tup);

        // The chunk's OWN geometry, captured at enqueue -- not the ambient size.
        const auto count = compressible_chunks.size();
        chunk_t->classify_candidate(compressible_chunks, chunk_index, array_id, std::get<3>(tup).count());
        // Scanned, still marked: hand its queue flag back before the mark can go down,
        // here for the chunks the scan drops (queue_flag.h, F6).
        queue_flag::hand_back(Proxy<T>::candidate_flag_row(array_id)[chunk_index]);
        // Not selected by the scan: the writers may have it back now.
        if (compressible_chunks.size() == count)
        {
            chunk_t->steal_unmark();
        }
    }
}

template <typename T, typename Derived, bool Enabled>
void zero::ChunkFastCompPolicy<T, Derived, Enabled>::classify_candidate(this Derived&    self,
                                                                        CandidateTuples& compressible_chunks,
                                                                        int              chunk_index,
                                                                        int              array_id,
                                                                        unsigned int     n_elems)
{
    if (self.written())
    {
        // CHUNK_STATS: one candidate scanned (scan reads, not application reads).
        inc_chunk_compress_attempt<Derived>();
        if (self.is_constant_to(zero, n_elems))
        {
            compressible_chunks.push_back(
                std::make_tuple(std::addressof(self), chunk_index, array_id, ChunkElems{n_elems}));
        }
    }
}

template <typename T, typename Derived, bool Enabled>
void zero::ChunkThreadPolicy<T, Derived, Enabled>::compress(this Derived& self, int thr_rank, unsigned int n_elems)
{
    // Already compressed: nothing to do. Required: a chunk can be reached twice (its queued
    // candidate outlives a compression by another path, e.g. the re-chunk fold). On a first-value
    // chunk `values` IS the shared zero sentinel: is_constant_to(0) would answer true and
    // compress_and_release() would park the SENTINEL into a reuse list, to be handed out as a buffer.
    if (!self.written())
    {
        return;
    }

    self.Base::debug_check_written();

    // CHUNK_STATS: counted here so the scan yield reflects what actually runs.
    if constexpr (chunk_config::stats)
    {
        inc_chunk_compress_attempt<ChunkType>();
    }

    if (self.Base::is_constant_to(T{}, n_elems))
    {
        self.compress_and_release(thr_rank, n_elems);
    }
}

template <typename T>
void zero::Chunk<T>::compress_sweep_rank(int thr)
{
    // Bypasses CompressionManager::start(): see check_no_flush_outside_start.
    check_no_flush_outside_start<Proxy<T>>("Chunk::compress_sweep_rank");
    auto& chunk_t = Manager::zero_candidates_thr[thr];
    // Dynamic geometry: pin the ambient chunk size to EACH candidate's own (its ChunkElems),
    // restored after the loop. free_block_to_pool() parks in the list of the AMBIENT size,
    // which after a re-chunk may be another array's: a 64-buffer parked in the 128 list
    // is later handed out as a 128-buffer. zero_or_value and zero_any pin the same way.
    [[maybe_unused]] const unsigned int saved_sz = thread_chunk_size();
    for (auto& tup : chunk_t)
    {
        auto* chunk_p = std::get<0>(tup);
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(std::get<3>(tup).count());
        }
        chunk_p->compress(thr, std::get<3>(tup).count());

        // Release the dedup gate: queue_as_candidate queues a chunk only when its
        // is_inside flag CASes 0->1, so a flag left at 1 means the chunk is never queued
        // again (compression stalls). Reset it TOGETHER with the list clear below: one
        // without the other lets a write re-append the chunk and make_block_compression
        // double-clears it (see zero_any::Chunk<T>::compress_rank_queue).
        Proxy<T>::clear_candidate_flag(std::get<2>(tup), std::get<1>(tup));
    }

    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(saved_sz);
    }
    // clear() keeps the capacity for the next pass.
    chunk_t.clear();
}

template <typename T>
void zero::Chunk<T>::compress_queued(bool /*apply*/)
{
    // Each rank its own list, the ranks beyond the team too: a flag left at 1 is a
    // chunk never queued again (see ChunkBase::sweep_every_rank).
    const auto sweep = [](int thr) { compress_sweep_rank(thr); };
    Base::sweep_every_rank(sweep, sweep);
}


template <typename T, typename Derived, bool Enabled>
bool zero::ChunkFastCompPolicy<T, Derived, Enabled>::has_queued(int max_thr)
{
    if (Manager::zero_candidates_thr.empty())
    {
        return false;
    }

    for (int thr = 0; thr < max_thr; ++thr)
    {
        const auto& chunk_t = Manager::zero_candidates_thr[thr];

        const bool is_empty = chunk_t.empty();
        if (!is_empty)
        {
            return true;
        }
    }

    return false;
}

/**
 * @brief Zero-fill a freshly allocated zero::Chunk buffer before it is published (create_value's fresh-block
 *        initialiser).
 * @param vals buffer of shrink_array::alloc_chunk_count() elements
 * @details The pooled allocator needs the fill (its blocks are not zeroed). The std path takes
 *          svcalloc_align's zeroed memory, which is T{} for an arithmetic type and nothing more:
 *          a class type whose T{} is not all-zero bytes (struct S { int v = 7; }) is filled too,
 *          or the cells read before written (the rest of a chunk a write materialised) read 0.
 *          The std path must stay on a zeroing allocator: plain malloc leaves garbage in
 *          cells read before written.
 */
template <typename T, typename Derived, bool Enabled>
void zero::ChunkThreadPolicy<T, Derived, Enabled>::zero_fill_fresh(T* vals) noexcept
{
    if constexpr (build_config::use_fast_alloc || !std::is_arithmetic_v<T>)
    {
        std::fill_n(vals, alloc_chunk_count(), Base::zero);
    }
}

template <typename T, typename Derived, bool Enabled>
void zero::ChunkThreadPolicy<T, Derived, Enabled>::create_value(this Derived& self, int thr_rank) noexcept
{
    // Reuse pool first, then a fresh allocation (ChunkAllocPolicy::allocate_chunk_internal,
    // shared with zero_or_value/zero_any). Initialisers differ from zero_or_value/zero_any: a zero::Chunk is
    // compressed only when all-zero, so a recycled buffer is already zero and needs no fill.
    T* values_loc = self.Base::allocate_chunk_internal(
        thr_rank, [](T*) noexcept { /* recycled: already zero, see above */ },
        [](T* vals) noexcept { zero_fill_fresh(vals); });

    if (self.compare_and_swap(values_loc)) // NOSONAR(cpp:S6004): a 3-line initialiser with two lambdas
    {
        self.Base::reclaim_value(values_loc, thr_rank);
    }

    // Release fence: the caller's following stores cannot be reordered before the CAS (AArch64).
    std::atomic_thread_fence(std::memory_order_release);
}

template <typename T, typename Derived>
void zero::ChunkThreadPolicy<T, Derived, false>::create_value(this Derived& self) noexcept
{
    // Serially there is no reuse list: the first initialiser is ignored (serial
    // ChunkAllocPolicy).
    self.values_ = self.Base::allocate_chunk_internal(
        0, [](T*) noexcept {},
        [](T* vals) noexcept
        {
            if constexpr (build_config::use_fast_alloc || !std::is_arithmetic_v<T>)
            {
                std::fill_n(vals, alloc_chunk_count(), Base::zero);
            }
        });
}

// No guard needed: the primary template is only instantiated with Enabled=true.
template <typename T, typename Derived, bool Enabled>
void zero::ChunkFastCompPolicy<T, Derived, Enabled>::make_block_compression(int                   thr,
                                                                            const zero::Proxy<T>* trigger_proxy)
{
    // Before the first parallel region the per-rank lists do not exist (sized at region
    // begin), yet zero::Array::resize() calls this from create(): do not index them.
    if (thr < 0 || static_cast<size_t>(thr) >= Manager::zero_candidates_thr.size())
    {
        return;
    }

    auto& candidates = Manager::zero_candidates_thr[thr];

    const auto sz = static_cast<int>(candidates.size());

    if (sz == 0)
    {
        return;
    }

    // The ranks that may hold work, NOT omp_get_max_threads(): that one is the
    // size of the NEXT region. With OMP_NUM_THREADS=1 it is 1 inside a team
    // opened with num_threads(4), whose threads share the candidates -- the
    // pass then ran unguarded and folded chunks under their writers (lost
    // writes, and non-zero buffers parked as "already zero"). The bound never
    // falls below one past the highest rank seen (chunk_rank_bound()).
    const int max_thr = CHUNK_PMP_RANK_BOUND;
    // Other threads may write the candidates: a team of more than one, or --
    // std backend -- an application phase, whose threads no team counts (a
    // team of one there still has the application's writers around it). Taken
    // once: the start() below and its finish() at the end must agree.
    const bool guarded = trigger_proxy != nullptr && (max_thr > 1 || pmp::in_application_phase());

    if (guarded)
    {
        // A flush in progress makes start() decline: ask first, before marking, or the pass
        // spins in mark/unmark rounds (block_pass_precheck.h).
        if (block_pass_yields_to_flush<Proxy<T>, Chunk<T>>(max_thr))
        {
            return;
        }
        // Per-chunk exclusion (ChunkBase::steal_mark_): claim every candidate
        // BEFORE start(), whose heavy barrier publishes the marks; released
        // per chunk as the pass goes, and all again at the end.
        for (int k = 0; k < sz; ++k)
        {
            if (auto* const chunk_t = std::get<0>(candidates[k]))
            {
                chunk_t->steal_mark();
            }
        }
        if (const bool ret = trigger_proxy->compression_mgr.template start<Proxy<T>>(); !ret)
        {
            for (int k = 0; k < sz; ++k)
            {
                if (auto* const chunk_t = std::get<0>(candidates[k]))
                {
                    chunk_t->steal_unmark();
                }
            }
            return;
        }
        // Check builds: window shut, commit the claims (tested by store_value()'s guard).
        if constexpr (build_config::any_check)
        {
            for (int k = 0; k < sz; ++k)
            {
                if (auto* const chunk_t = std::get<0>(candidates[k]))
                {
                    chunk_t->steal_commit();
                }
            }
        }
    }

    CandidateTuples compressible_chunks;

    compressible_chunks.reserve((sz / 10) + 1);

    // The scan hands every candidate's queue flag back as it goes, before any mark goes
    // down (classify_rank_candidates: queue_flag.h, F6); the loop at the end
    // releases them.
    classify_rank_candidates(thr, compressible_chunks);

    // Geometry: a rank's list mixes chunks of EVERY array, at their own sizes. compress_to_constant()
    // frees into the reuse list of the AMBIENT size, so pin each chunk to its own n_elems
    // right before its clear (as zero_or_value / zero_any) -- never once to the triggering array's.
    [[maybe_unused]] const unsigned int saved_sz = shrink_array::thread_chunk_size();
    for (const auto& tup : compressible_chunks)
    {
        auto* chunk_ptr = std::get<0>(tup);

        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(std::get<3>(tup).count());
        }
        chunk_ptr->compress_to_constant(thr);
        chunk_ptr->steal_unmark();
    }
    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(saved_sz);
    }

    queue_flag::release_candidates(
        candidates, sz,
        [](int array_id, int chunk_index) -> auto& { return Proxy<T>::candidate_flag_row(array_id)[chunk_index]; },
        [](int array_id, int chunk_index) { Proxy<T>::clear_candidate_flag(array_id, chunk_index); });

    if (guarded)
    {
        if (trigger_proxy->is_not_constant())
        {
            trigger_proxy->queue_as_candidate(candidates);
        }

        trigger_proxy->compression_mgr.template finish<Proxy<T>>();
    }
}

// CHUNK_STATS: release counter is "pool" under OpenMP, "free" serially. The OMP zero::Chunk
// path does not come here (compress_to_constant releases the block itself and counts there): do not
// count in both if this entry point is ever wired up.
template <typename T>
void zero::Chunk<T>::block_clear(this auto& self, [[maybe_unused]] int thr_rank)
{
    if constexpr (chunk_config::stats)
    {
        inc_chunk_compress<Chunk<T>>();
        add_chunk_bytes_freed<Chunk<T>>(chunk_buffer_bytes<Chunk<T>, T>(shrink_array::alloc_chunk_count()));
        if constexpr (build_config::threaded)
        {
            inc_chunk_release_pool<Chunk<T>>();
        }
        else
        {
            inc_chunk_release_free<Chunk<T>>();
        }
    }

    if constexpr (build_config::threaded)
    {
        self.Base::free_block_to_pool(thr_rank, self.values_);
    }
    else
    {
        self.Base::free_values();
        self.init_values_const_val();
    }
}

template <typename T, typename Derived, bool Enabled>
void zero::ChunkThreadPolicy<T, Derived, Enabled>::compress_to_constant(this Derived& self, int thr_rank)
{
    T* old = self.try_mark_const_and_get_old();
    if (old)
    {
        if constexpr (chunk_config::stats)
        {
            inc_chunk_compress<Chunk<T>>();
            add_chunk_bytes_freed<Chunk<T>>(chunk_buffer_bytes<Chunk<T>, T>(shrink_array::alloc_chunk_count()));
            inc_chunk_release_pool<Chunk<T>>();
        }
        self.Base::free_block_to_pool(thr_rank, old);
    }
}


template <typename T, typename Derived, bool Enabled>
void zero::ChunkThreadPolicy<T, Derived, Enabled>::compress_and_release(this Derived& self,
                                                                        int           thr_rank,
                                                                        unsigned int  n_elems)
{
    // CHUNK_STATS: a compression completing. Count here, not in init_values_const_val (also
    // reached from teardown/neutralisation, which are not compressions). The re-chunk
    // rebuild releases through release_buffer() directly so it is not counted as compression.
    if constexpr (chunk_config::stats)
    {
        inc_chunk_compress<Chunk<T>>();
        add_chunk_bytes_freed<Chunk<T>>(chunk_buffer_bytes<Chunk<T>, T>(n_elems));
        inc_chunk_release_park<Chunk<T>>();
    }
    self.release_buffer(thr_rank, n_elems, /*count_release=*/false);
}

template <typename T, typename Derived, bool Enabled>
void zero::ChunkThreadPolicy<T, Derived, Enabled>::release_buffer(this Derived& self,
                                                                  int           thr_rank,
                                                                  unsigned int  n_elems,
                                                                  bool          count_release)
{
    // CHUNK_STATS: a release that is not a compression (re-chunk rebuild): bytes still
    // leave the live figure.
    if constexpr (chunk_config::stats)
    {
        if (count_release)
        {
            add_chunk_released<Chunk<T>>(1, chunk_buffer_bytes<Chunk<T>, T>(n_elems));
        }
    }

    if constexpr (build_config::any_check)
    {
        if (!self.written())
        {
            invariant_failed(std::source_location::current(), "trying to clear a chunk that is not written (chunk={})",
                             &self);
        }
    }

    // Park into the list of the buffer's OWN geometry (n_elems), not the ambient one:
    // get_reuse_list(thr) routes by thread_chunk_size(), i.e. by whichever array
    // wrote last. With two geometries alive, a 64-element buffer would land in the 256 list
    // and be popped for a 256-element chunk (overflow). The memset and the push must agree.
    auto& ll_block_free_thr = Manager::get_reuse_list_for_size(thr_rank, n_elems);

    Base::init_block(self.values_.load(), n_elems);
    CHUNK_LEDGER_PARK(self.values_.load(), "compress_and_release.park"); // LIVE -> parked before it re-enters the pool
    ll_block_free_thr.push_back(self.values_);

    self.init_values_const_val();
}

template <typename T, typename Derived>
void zero::ChunkThreadPolicy<T, Derived, false>::compress_and_release(this Derived& self)
{
    // CHUNK_STATS: serial twin of the OpenMP compress_and_release above.
    if constexpr (chunk_config::stats)
    {
        inc_chunk_compress<Chunk<T>>();
        add_chunk_bytes_freed<Chunk<T>>(chunk_buffer_bytes<Chunk<T>, T>(shrink_array::alloc_chunk_count()));
        inc_chunk_release_free<Chunk<T>>();
    }
    self.release_buffer(/*count_release=*/false);
}

template <typename T, typename Derived>
void zero::ChunkThreadPolicy<T, Derived, false>::release_buffer(this Derived& self, bool count_release)
{
    if constexpr (chunk_config::stats)
    {
        if (count_release)
        {
            add_chunk_released<Chunk<T>>(1, chunk_buffer_bytes<Chunk<T>, T>(shrink_array::alloc_chunk_count()));
        }
    }

    if constexpr (build_config::is_debug)
    {
        if (!self.written())
        {
            // As ChunkBase::debug_check_written: clearing an unwritten chunk frees the shared
            // sentinel as a buffer.
            CHUNK_INVARIANT_FAILED("trying to clear a chunk that is not written");
        }
    }

    self.Base::free_values();

    self.init_values_const_val();
}

// ---------------------------------------------------------------------------
// shrink_array::ChunkThreadPolicy<T, Derived, Enabled>
// ---------------------------------------------------------------------------

template <typename T, typename Derived, bool Enabled>
T* zero::ChunkThreadPolicy<T, Derived, Enabled>::try_mark_const_and_get_old(this Derived& self)
{
    T* old = self.Base::values_load();
    if (old == Base::first_value_ptr()) [[unlikely]]
    {
        return nullptr;
    }

    T* expected = old;
    if (T* new_ptr = Base::first_value_ptr();
        !self.values_.compare_exchange_strong(expected, new_ptr, std::memory_order_acq_rel, std::memory_order_acquire))
        [[unlikely]]
    {
        return nullptr;
    }
    return old;
}

// ---------------------------------------------------------------------------
// shrink_array::Chunk<T>
// ---------------------------------------------------------------------------

template <typename T>
zero::Chunk<T>::Chunk(const Chunk& other) : ChunkCounterPolicy<chunk_config::use_compression_with_counter>(other)
{
    if constexpr (build_config::threaded)
    {
        values_.store(other.values_.load());
    }
    else
    {
        values_ = other.values_;
    }
}

template <typename T>
zero::Chunk<T>& zero::Chunk<T>::operator=(const Chunk<T>& other)
{
    if (this == &other)
    {
        return *this;
    }

    // Same reason as the copy ctor: propagate the zero-counter state.
    ChunkCounterPolicy<chunk_config::use_compression_with_counter>::operator=(other);

    if constexpr (build_config::threaded)
    {
        T* loaded_value = other.values_.load();
        values_.store(loaded_value);
    }
    else
    {
        values_ = other.values_;
    }

    return *this;
}

template <typename T>
void zero::Chunk<T>::alloc_chunk(this auto& self, [[maybe_unused]] int thr_rank)
{
    if (self.is_first_value())
    {
        if constexpr (chunk_config::stats)
        {
            inc_chunk_write<ChunkType>();
        }

        if constexpr (build_config::threaded)
        {
            self.create_value(thr_rank);
        }
        else
        {
            self.create_value();
        }
    }
}

template <typename T>
auto& zero::Chunk<T>::get_manager() noexcept
{
    // Do not make this a function-local static: its lazy guard's first init
    // can run from compress() inside an OpenMP region and deadlock threads on
    // __cxa_guard_acquire. A LazyImmortal (chunk/internal/immortal.h) is built
    // by the manager's registration (TypeState::init_static_state), before
    // any array or thread reaches it, and never destroyed (a global array
    // still uses it after main).
    return *s_manager_;
}

} // namespace shrink_array