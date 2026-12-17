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

#include <algorithm>       // std::fill_n (the create_value fills)
#include <cstdlib>         // std::abort
#include <optional>        // std::nullopt (the clears)
#include <thread>          // std::this_thread::yield (wait_before_materialise)
#include <type_traits>     // std::remove_cvref_t (the re-queued candidates)
#include <atomic>          // std::memory_order_* on the values pointer
#include <source_location> // std::source_location::current() in the invariants

#include "chunk/internal/in_t.h"            // InT<T>: the element snapshots
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED (steal-mark check)

#include "chunk/internal/chunk_size_policy.h" // ChunkElems, set_thread_chunk_size
#include "chunk/internal/pmp_chunk.h"         // CHUNK_PMP_*, get_thr_rank_fast, pmp::team
#include "chunk/config.h"                     // build_config::threaded, chunk_config::use_chunk_steal_mark
#include "chunk/internal/cpu_pause.h"         // CHUNK_CPU_PAUSE (spin in create_value*)
#include "chunk/internal/zero_any_chunk.h" // the declarations these bodies belong to (self-contained, like the other *_inline.h)
#include "chunk/internal/zero_any_proxy.h"      // zero_any::Proxy<T>
#include "chunk/internal/type_state.h"          // Manager:: (dependent calls the include tools cannot attribute)
#include "chunk/internal/block_pass_precheck.h" // block_pass_yields_to_flush
#include "chunk/internal/write_compress_sync_policy.h" // WriteCompressSyncPolicy::is_thread_writing_on (wait_before_materialise)
#include "chunk/internal/chunk_traits.h"               // ChunkTraits<ChunkT>::ProxyType (wait_before_materialise)
#include "chunk/internal/second_value_registry.h" // SecondValueRef
#include "chunk/internal/queue_flag.h"            // queue_flag::hand_back / release: the pass's hand-back
#include "chunk/internal/same_value.h"            // same_value

/**
 * @file zero_any_chunk_inline.h
 * @brief Out-of-line definitions of zero_any::Chunk: materialisation and compression.
 *
 * A zero_any block is in one of three states; every function here moves it between them
 * or decides that it should move:
 *  - **first_value**: `values` points at the shared all-`first_value` block;
 *  - **second_value**: `values` points at the identifier slot of THIS chunk's own
 *    second value (second_value_registry.h; zero_any's distinguishing feature —
 *    zero_or_value has one second value per array, zero_any one per chunk);
 *  - **materialised**: `values` points at a private heap buffer.
 *
 * The two directions:
 *  - **materialise** (create_value(), create_value_bool()): allocate a buffer, pre-fill it,
 *    then CAS it into `values`. The CAS is the publication: a concurrent reader sees either
 *    the old constant or the finished buffer, never a half-built one;
 *  - **compress** (the clear / block_clear / compress_to_constant family): release the
 *    buffer and point `values` back at a shared constant block.
 *
 * Around those sits the candidate pipeline: a write flags a chunk as a
 * candidate, classify_candidate() scans it and sorts it into the
 * "all-first_value" or "all-one-other-value" list, and make_block_compression()
 * applies the clears and clears the flags.
 *
 *  - **The materialise / clear functions exist twice**, on the two specialisations of
 *    zero_any::ChunkThreadPolicy (build_config::threaded); the passes branch with `if constexpr`.
 *    The serial twin often takes a shorter path (no CAS, no rank, no handshake).
 *  - **Geometry is pinned per chunk, never inherited.** A candidate list can hold chunks
 *    of several arrays, so a single pin at the top of a pass is wrong: each entry carries
 *    its array's ChunkElems, set as ambient size right before the clear. Otherwise a buffer
 *    is freed through the wrong size pool.
 *
 * @see zero_any_chunk.h for the declarations, chunk_base.h for the shared
 *      allocate/free machinery, zero_any_proxy_inline.h for the write paths that feed
 *      the candidate lists.
 */

namespace shrink_array
{

// ── Array-new (placement-new arrays; see chunk_array_new.h) ────────────────
// Out of line on purpose, as operator delete[] below: see there.
template <typename T, typename Derived, bool Enabled>
[[gnu::noinline]] void* zero_any::ChunkThreadPolicy<T, Derived, Enabled>::operator new[](std::size_t sz)
{
    auto* chunks = static_cast<Derived*>(::operator new(sz));
    init_chunks_const_val(chunks, sz / sizeof(Derived));
    return static_cast<void*>(chunks);
}

// Out of line on purpose, as operator new[] above: inlined, either one shows gcc's
// -Wmismatched-new-delete a ::operator new/delete paired with the class's other operator
// (a false positive). As calls, the pair it sees is the class's own new[] / delete[].
template <typename T, typename Derived, bool Enabled>
[[gnu::noinline]] void zero_any::ChunkThreadPolicy<T, Derived, Enabled>::operator delete[](void* ptr)
{
    ::operator delete(ptr);
}

/**
 * @brief Scans this chunk and sorts it into one of the two compression lists.
 *
 * One read of the chunk tracks two hypotheses -- "all first_value" and "all one other
 * value" -- and stops once both are disproved. A chunk satisfying both is filed compact1 only.
 *
 * The candidate second value is element 0; a compact2 hit is queued WITH that value, for
 * the caller to register. A chunk already at second_value is not scanned (see the body).
 *
 * @param compressible_to_first  List of chunks compressible to first_value.
 * @param compressible_to_second  List of chunks compressible to one other value.
 * @param chunk_index  Index of this chunk in its array.
 * @param array_id    Table number of the owning array.
 * @param size       Geometry of the owning array, carried through to the clear.
 * @param claimed    Whether the caller claimed (steal-marked) the chunk first;
 *                   check builds assert it.
 *
 * @note Chunks already compressed to first_value are skipped outright.
 * @note make_block_compression() treats a `T{}` second value as "skip": unambiguous only
 *       because `first_value` is 0 (an all-zero chunk is classified compact1).
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::classify_candidate(this Derived&         self,
                                                         CandidateTuples&      compressible_to_first,
                                                         CandidateValueTuples& compressible_to_second,
                                                         int                   chunk_index,
                                                         int                   array_id,
                                                         ChunkElems            size,
                                                         [[maybe_unused]] bool claimed)
{
    if (self.is_not_first_value())
    {
        // The chunk scanned must be claimed: make_block_compression() marks every entry
        // before start(), whose barrier publishes the marks to the writers. Asserted: an
        // unclaimed scan races store_value().
        if constexpr (build_config::any_check && chunk_config::use_chunk_steal_mark)
        {
            // Only where a claim was made: the resize entry point
            // (make_block_compression(thr, nullptr)) runs outside any parallel region and
            // skips the claim loop by design.
            if (claimed && !self.steal_marked()) [[unlikely]]
            {
                CHUNK_INVARIANT_FAILED("classify_candidate on an unclaimed chunk (chunk_index=%d array_id=%d)",
                                       chunk_index, array_id);
            }
        }

        // CHUNK_STATS: one candidate scanned (compress/compress_attempt = scan yield).
        inc_chunk_compress_attempt<Derived>();

        // Already at its second value (compress() ran over it while queued): do not scan.
        // `values` is a second-value slot that reads as all first_value; the chunk would go
        // on compressible_to_first and block_clear() would free the slot as a buffer.
        if (self.is_second_value())
        {
            return;
        }

        // The first element is the candidate second constant.
        const InT<T> second_v = self.read_value_scan(0);
        const auto   scan     = self.scan_constants(first_value, second_v, size.at(chunk_index).scan_count());

        if (scan.first)
        {
            compressible_to_first.emplace_back(std::make_tuple(&self, chunk_index, array_id, size));
        }
        // A value outside the array's CompressOnly list is not queued: the chunk stays
        // materialised, as for a constant the registry refuses.
        if (scan.second && ProxyType::allows_second_value(array_id, second_v))
        {
            compressible_to_second.emplace_back(std::make_tuple(&self, second_v, chunk_index, array_id, size));
        }
        if constexpr (has_motif_state_v<Derived>)
        {
            // Neither constant: a registered motif plus an offset? (pattern::Chunk queues it
            // for its own commit, Derived::compress_motif_candidates().)
            if (!scan.first && !scan.second)
            {
                self.classify_motif(chunk_index, array_id, size);
            }
        }
    }
}

/**
 * @brief Runs a full compression pass over one thread's candidate list.
 *
 * Scans every queued candidate into the two lists (classify_rank_candidates),
 * applies the clears, resets the per-chunk "already queued" flags and empties the list.
 *
 * A second-list chunk's new second value must be REGISTERED (find_or_register_second_value)
 * before the clear, so compress_to_constant() commits the right pointer. `T{}` entries are skipped.
 *
 * @param thr     Rank whose candidate list is processed.
 * @param trigger_proxy Proxy of the write that triggered the pass; may be null. Used ONLY for
 *                the compression handshake and re-queueing its chunk, never for sizing.
 *
 * @note Under OpenMP the body is gated by `compression_mgr.start()`, which can decline
 *       (another thread is compressing): the pass then does nothing.
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::make_block_compression(int thr, ProxyType* trigger_proxy)
{
    // Geometry is pinned PER CHUNK, never once here (see the @file comment): each entry
    // carries its array's ChunkElems (from push_candidate()), pinned right before
    // compress_to_constant() reaches ChunkBase::free_values(), which routes by the ambient
    // thread_chunk_size() (see zero_or_value::Proxy::manage_full_first_value() in zero_or_value_proxy.h).
    auto& candidates = Manager::get_zero_any_candidates(thr);

    const auto sz = static_cast<int>(candidates.size());

    if (sz == 0)
    {
        return;
    }

    // The body runs in both modes; only the compression_mgr start/finish coordination is
    // OpenMP-specific.
    if constexpr (build_config::threaded)
    {
        if (trigger_proxy)
        {
            // Per-chunk exclusion (ChunkBase::steal_mark_): claim every candidate BEFORE
            // start(), whose heavy barrier publishes the marks to the writers (its window then
            // waits only for writers whose flag points to a marked chunk). Each chunk is
            // released when the pass is done with it, and all again at the end.
            // A flush in progress makes start() decline: ask first, before marking
            // (block_pass_precheck.h).
            if (block_pass_yields_to_flush<ProxyType, Derived>(CHUNK_PMP_MAX_THREADS))
            {
                return;
            }
            for (int k = 0; k < sz; ++k)
            {
                if (auto* const chunk_t = std::get<0>(candidates[k]))
                {
                    chunk_t->steal_mark();
                }
            }
            if (const bool ret = trigger_proxy->compression_mgr.template start<ProxyType>(); !ret)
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
    }

    CandidateTuples      compressible_to_first;
    CandidateValueTuples compressible_to_second;

    compressible_to_first.reserve((sz / 50) + 1);
    compressible_to_second.reserve((sz / 50) + 1);

    // `claimed`: the claim loop runs only with a proxy (without: the resize path).
    // The scan hands each candidate's queue flag back as soon as it is scanned,
    // before its mark can go down (queue_flag.h, F6).
    classify_rank_candidates(thr, compressible_to_first, compressible_to_second, trigger_proxy != nullptr);

    for (auto& tup : compressible_to_first)
    {
        const int chunk_index = std::get<1>(tup);
        const int array_id    = std::get<2>(tup);

        auto* chunk_ptr = std::get<0>(tup);

        // Per-chunk geometry pin -- see this function's header comment.
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(std::get<3>(tup).count());
        }

        ConstSlot* const_slot = &ProxyType::const_slots[array_id][chunk_index];

        // Long form in both modes: thr is 0 with OpenMP off.
        const SecondValueRef<T> second_value_slot = ProxyType::BaseSpec::get_array_second_value(array_id, chunk_index);
        chunk_ptr->compress_to_constant(0, const_slot, second_value_slot, thr);
        chunk_ptr->steal_unmark();
    }

    for (const auto& tup : compressible_to_second)
    {
        auto [chunk_ptr, second_v, chunk_index, array_id, csize] = tup;

        // Per-chunk geometry pin -- see this function's header comment.
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(csize.count());
        }

        if constexpr (Base::is_not_bool)
        {
            if (!same_value(second_v, T{}))
            {
                ConstSlot* const_slot = &ProxyType::const_slots[array_id][chunk_index];

                // find_or_set records the second value in the chunk's slot and returns the
                // shared array; compress_to_constant installs it as `values` (the CAS).
                const SecondValueRef<T> second_value_slot =
                    ProxyType::BaseSpec::get_array_second_value(array_id, chunk_index);

                T* new_second_value_ptr = nullptr;
                if constexpr (has_motif_state_v<Derived>)
                {
                    // A reader of the chunk's former motif may load the slot (F5).
                    new_second_value_ptr =
                        chunk_ptr->Holder::find_or_register_second_value_release(second_v, second_value_slot);
                }
                else
                {
                    new_second_value_ptr =
                        chunk_ptr->Holder::find_or_register_second_value(second_v, second_value_slot);
                }

                // Null: a new constant and no identifier left (second_value_stats().exhausted):
                // the chunk stays materialised, its values right.
                if (new_second_value_ptr != nullptr) [[likely]]
                {
                    chunk_ptr->compress_to_constant(1, const_slot, second_value_slot, thr, new_second_value_ptr);
                }
            }
        }
        else
        {
            // bool: no second-value pointer, ordering issue does not apply. The
            // shared array of true needs no registering: compress_to_constant() takes it
            // from Holder::find_second_value_ptr().

            ConstSlot* const_slot = &ProxyType::const_slots[array_id][chunk_index];

            const SecondValueRef<T> second_value_slot =
                ProxyType::BaseSpec::get_array_second_value(array_id, chunk_index);
            chunk_ptr->compress_to_constant(1, const_slot, second_value_slot, thr);
        }
        chunk_ptr->steal_unmark();
    }

    if constexpr (has_motif_state_v<Derived>)
    {
        // The chunks found equal to a registered motif plus an offset.
        Derived::compress_motif_candidates(thr);
    }

    queue_flag::release_candidates(
        candidates, sz, [](int array_id, int chunk_index) -> auto&
        { return ProxyType::Base::candidate_flag_row(array_id)[chunk_index]; },
        [](int array_id, int chunk_index) { ProxyType::Base::clear_candidate_flag(array_id, chunk_index); });

    if (trigger_proxy)
    {
        if (trigger_proxy->is_not_constant())
        {
            trigger_proxy->set_info_on_chunk();
            // Only one thread runs this section at a time, but another may be in
            // queue_as_candidate concurrently.
            trigger_proxy->queue_as_candidate(candidates);
        }

        if constexpr (build_config::threaded)
        {
            trigger_proxy->compression_mgr.template finish<ProxyType>();
        }
    }
}

/**
 * @brief Scans one chunk and compresses it in place if it is constant.
 *
 * Single-chunk counterpart of make_block_compression(): same scan, the clear done here.
 *
 * @param thr_rank       Calling thread's rank (OMPT path only).
 * @param chunk_index      Index of this chunk in its array.
 * @param array_id        Table number of the owning array.
 * @param apply          true: scan, and compress the chunk if constant;
 *                       false: nothing at all in an OpenMP build without OMPT (see the
 *                       body), the scan alone elsewhere.
 * @param size           Geometry of the owning array.
 *
 * @note In an OpenMP build without OMPT the between-region pass is
 *       make_block_compression() (compress_queued); this is what
 *       the rechunk fold calls on a chunk of its own, with apply = true.
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::compress(this Derived&         self,
                                               [[maybe_unused]] int  thr_rank,
                                               int                   chunk_index,
                                               int                   array_id,
                                               [[maybe_unused]] bool apply,
                                               ChunkElems            size)
{
    // OpenMP without OMPT, apply = false (the lists' purge walks): the body would only scan
    // and register a second_value that make_block_compression redoes -- a large cost for no
    // compression, so skip it. apply = true (rechunk fold, chunk no writer can reach) runs.
    if constexpr (build_config::threaded && chunk_config::not_use_compression_with_ompt)
    {
        if (!apply)
        {
            return;
        }
    }

    // Only a MATERIALISED chunk can be compressed: a queued entry can outlive the chunk's
    // materialisation. Do not test first_value alone: a chunk at second_value would be scanned and
    // its shared second-value block cleared a second time.
    if (self.written())
    {
        // CHUNK_STATS: one candidate scanned (compress/compress_attempt = scan yield).
        inc_chunk_compress_attempt<Derived>();
        bool compact1 = false;
        bool compact2 = false;

        // new_second_value_ptr: result of find_or_set, the array compress_to_constant
        // installs as the chunk's values pointer.
        T* new_second_value_ptr = nullptr;

        if constexpr (Base::is_not_bool)
        {
            // Against values[0], as classify_candidate does, not the registered second
            // value: a chunk uniform at another value is compressed to THAT value.
            const SecondValueRef<T> second_value_slot =
                ProxyType::BaseSpec::get_array_second_value(array_id, chunk_index);
            const InT<T> second_v = self.read_value_scan(0);
            const auto   scan     = self.scan_constants(first_value, second_v, size.at(chunk_index).scan_count());
            compact1              = scan.first;
            // Outside the array's CompressOnly list: left materialised, as in classify_candidate().
            compact2 = scan.second && ProxyType::allows_second_value(array_id, second_v);
            if (compact2)
            {
                if constexpr (has_motif_state_v<Derived>)
                {
                    // A reader of the chunk's former motif may load the slot (F5).
                    new_second_value_ptr = self.find_or_register_second_value_release(second_v, second_value_slot);
                }
                else
                {
                    new_second_value_ptr = self.find_or_register_second_value(second_v, second_value_slot);
                }
                // Null: no identifier left for a new constant; the chunk stays materialised.
                compact2 = new_second_value_ptr != nullptr;
            }
        }
        else
        {
            const auto scan =
                self.scan_constants(static_cast<T>(false), static_cast<T>(true), size.at(chunk_index).scan_count());
            compact1 = scan.first;
            compact2 = scan.second && ProxyType::allows_second_value(array_id, true);
            // new_second_value_ptr stays nullptr: compress_to_constant() takes bool's one
            // shared array from Holder::find_second_value_ptr().
        }

        // Both modes go through the long self.compress_to_constant(): the type-2 clear MUST commit
        // new_second_value_ptr first, or init_values_const_val() points the chunk at a never
        // installed second-value slot (nullptr).
        if (apply)
        {
            const SecondValueRef<T> second_value_slot =
                ProxyType::BaseSpec::get_array_second_value(array_id, chunk_index);
            ConstSlot* const_slot = &ProxyType::const_slots[array_id][chunk_index];
            if (compact1)
            {
                self.compress_to_constant(0, const_slot, second_value_slot, thr_rank);
            }
            if (compact2)
            {
                self.compress_to_constant(1, const_slot, second_value_slot, thr_rank, new_second_value_ptr);
            }
        }
    }
}

/**
 * @brief Sets every element of this chunk to @p v through its state alone.
 *
 * @details A whole-chunk fill needs no buffer: the chunk ends up a constant.
 *          - materialised: register @p v (unless it is the first value) and
 *            run the compression's own clear (compress_to_constant), which frees the
 *            buffer and installs the constant -- what compress() does after a
 *            scan, the scan being pointless here;
 *          - compressed: switch the constant in place. The second-value slot
 *            and the type are written first, then the values pointer: the
 *            order compress_to_constant keeps. No CAS, no buffer allocated, filled,
 *            scanned and freed again. Model-checked against the compression pass
 *            (formal/switch_mt.c, docs/formal_models.md 6.1): safe because the switch
 *            only touches a chunk that is not a buffer, which the pass only ever
 *            changes by a CAS; load-bearing is the caller's precondition, that nobody
 *            else materialises this chunk (the span covers all of it): the pointer is
 *            stored, not swapped.
 *          The value the chunk held before stays registered; a chunk
 *          records no reference to it (reclaim_second_values() frees what no
 *          chunk points at any more).
 *
 * @param thr_rank  Rank whose pool takes a released buffer.
 * @param chunk_index Index of this chunk in its array.
 * @param array_id   Table number of the owning array.
 * @param v         The value of every element.
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::fill_constant_st(this Derived& self,
                                                       int           thr_rank,
                                                       int           chunk_index,
                                                       int           array_id,
                                                       InT<T>        v)
{
    static_assert(Base::is_not_bool, "fill_constant_st: bool chunks are bit-packed, fill them element by element");

    const SecondValueRef<T> second_value_slot = Proxy<T>::BaseSpec::get_array_second_value(array_id, chunk_index);
    ConstSlot*              const_slot        = &Proxy<T>::const_slots[array_id][chunk_index];
    const bool              to_first          = same_value(v, static_cast<T>(first_value));

    if (self.written())
    {
        // CHUNK_STATS: a compression reached without a scan, its attempt
        // counted with it (as fill_range does on zero).
        inc_chunk_compress_attempt<Derived>();
        T* second_ptr = to_first ? nullptr : self.find_or_register_second_value(v, second_value_slot);
        self.compress_to_constant(to_first ? 0 : 1, const_slot, second_value_slot, thr_rank, second_ptr);
        return;
    }

    if (to_first)
    {
        if (self.is_first_value())
        {
            return;
        }
        second_value_slot.reset();
        set_to_first_value(const_slot);
        self.values_store(self.first_value_ptr());
        return;
    }

    T* second_ptr = self.find_or_register_second_value(v, second_value_slot);
    if (self.values_load() == second_ptr)
    {
        return; // already at v
    }
    set_to_second_value(const_slot);
    self.values_store(second_ptr);
}

/**
 * @brief Compresses every thread's candidate chunks, opening a parallel region if needed.
 *
 * Used between parallel phases (by compress_queued(), which disarms the OMPT
 * callbacks so its own region does not re-enter compression). Without OMPT the per-chunk
 * compress() is a no-op and the pass is make_block_compression() over every rank.
 *
 * @param thr            Rank whose candidate chunks are compressed.
 * @param apply          Forwarded to compress().
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::compress_sweep_rank(int thr, bool apply)
{
    if constexpr (build_config::threaded && chunk_config::not_use_compression_with_ompt)
    {
        // The only between-region compressor for zero_any in this mode. No writer is live
        // between regions, so the pass runs without handshake (nullptr proxy), each rank on
        // its own list (the second-value registry takes its mutex); ranks beyond the team
        // are done serially (compress_sweep_mops_up), as zero_or_value does.
        if (apply)
        {
            make_block_compression(thr, nullptr);
            return;
        }
    }
    compress_rank_queue(thr, apply);
}

template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::compress_queued(bool apply)
{
    // Inside a region the calling rank runs compress_rank_queue; outside,
    // compress_sweep_rank, and the ranks beyond the team only when
    // compress_sweep_mops_up (see ChunkBase::sweep_every_rank).
    Base::sweep_every_rank([apply](int thr) { compress_rank_queue(thr, apply); },
                           [apply](int thr) { compress_sweep_rank(thr, apply); }, compress_sweep_mops_up(apply));
}

/**
 * @brief Is there any chunk waiting to be compressed?
 *
 * Cheap gate for callers that would otherwise open a parallel region for nothing.
 *
 * @param max_thr Number of per-thread lists to examine (OpenMP builds only).
 * @return True as soon as one list is non-empty.
 */
template <typename T, typename Derived>
bool zero_any::ChunkImpl<T, Derived>::has_queued([[maybe_unused]] int max_thr)
{
    const bool is_empty = no_candidates();
    if (is_empty)
    {
        return false;
    }

    if constexpr (build_config::threaded)
    {
        for (int thr = 0; thr < max_thr; ++thr)
        {
            const auto& chunk_t      = candidates_of_thread(thr);
            const bool  is_empty_thr = chunk_t.empty();
            if (!is_empty_thr)
            {
                return true;
            }
        }
    }
    else
    {
        if (!is_empty)
        {
            return true;
        }
    }

    return false;
}

/**
 * @brief Compresses one thread's candidate chunks, from inside a parallel region.
 *
 * Walks the rank's list and calls compress() on each entry, using the geometry
 * each entry carries rather than any ambient size.
 *
 * @param thr            Rank whose list is processed.
 * @param apply          Forwarded to compress().
 *
 * @warning The "already queued" flag reset and the list clear MUST stay under the same
 *          condition (`use_compression_with_ompt`): a flag cleared with the entry still listed
 *          lets a later write queue the chunk twice, and the second clear hits a constant.
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::compress_rank_queue([[maybe_unused]] int thr, bool apply)
{
    auto& vec_tup = Manager::get_zero_any_candidates(thr);

    if constexpr (build_config::threaded)
    {
        // The clear reaches free_block_to_pool(), which routes by the ambient
        // thread_chunk_size(); the list mixes arrays (e.g. an array and its rechunk tmp), so
        // pin each chunk to its own csize and restore afterwards, as make_block_compression().
        [[maybe_unused]] const unsigned int saved_sz = shrink_array::thread_chunk_size();

        for (const auto& tup : vec_tup)
        {
            auto* const      chunk_t     = std::get<0>(tup);
            const int        chunk_index = std::get<1>(tup);
            const int        array_id    = std::get<2>(tup);
            const ChunkElems csize       = std::get<3>(tup);

            if (chunk_t)
            {
                if constexpr (build_config::chunk_dynamic)
                {
                    set_thread_chunk_size(csize.count());
                }

                chunk_t->compress(thr, chunk_index, array_id, apply, csize);
                // Same condition as the list clear below: see the @warning above.
                if constexpr (chunk_config::use_compression_with_ompt)
                {
                    if constexpr (has_motif_state_v<Derived>)
                    {
                        // Neither constant: a registered motif plus an offset? This pass
                        // has no make_block_compression() to do it (pattern::Chunk).
                        if (apply && chunk_t->written())
                        {
                            chunk_t->compress_to_motif(thr, chunk_index, array_id, csize);
                        }
                    }
                    ProxyType::set_candidate_flag(array_id, chunk_index, 0);
                }
            }
        }

        if constexpr (build_config::chunk_dynamic)
        {
            set_thread_chunk_size(saved_sz);
        }
    }
    else
    {
        for (auto& tup : vec_tup)
        {
            const int chunk_index = std::get<1>(tup);
            const int array_id    = std::get<2>(tup);

            // Per-entry geometry, as above: a default size would under-scan dynamic chunks.
            std::get<0>(tup)->compress(0, chunk_index, array_id, apply, std::get<3>(tup));
            ProxyType::set_candidate_flag(array_id, chunk_index, 0);
        }
    }

    if constexpr (chunk_config::use_compression_with_ompt)
    {
        // clear() keeps the capacity for the next pass.
        vec_tup.clear();
    }
}

/**
 * @brief Scans one thread's candidate list into the two compression lists.
 *
 * Forwards each live entry to classify_candidate(), passing the geometry the
 * entry carries. Null chunk pointers are the batch sentinels and are skipped.
 *
 * @param thr       Rank whose candidate list is scanned.
 * @param compressible_to_first Output: chunks compressible to first_value.
 * @param compressible_to_second Output: chunks compressible to one other value.
 * @param claimed   Whether the caller claimed (steal-marked) the candidates
 *                  first; forwarded to classify_candidate().
 */
template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::classify_rank_candidates([[maybe_unused]] int  thr,
                                                               CandidateTuples&      compressible_to_first,
                                                               CandidateValueTuples& compressible_to_second,
                                                               [[maybe_unused]] bool claimed)
{
    auto& vec_tup = Manager::get_zero_any_candidates(thr);

    const auto sz = static_cast<int>(vec_tup.size());

    // pattern: the motif candidates the scan set aside; 0 for plain zero_any.
    const auto motif_count = []
    {
        if constexpr (has_motif_state_v<Derived>)
        {
            return Derived::motif_candidate_count();
        }
        else
        {
            return std::size_t{0};
        }
    };

    for (int k = 0; k < sz; ++k)
    {
        const auto& tup = vec_tup[k];

        auto* const chunk_t = std::get<0>(tup);
        if (chunk_t)
        {
            const int chunk_index = std::get<1>(tup);
            const int array_id    = std::get<2>(tup);
            // Per-entry geometry: the chunk size of its owning array.
            const ChunkElems csize = std::get<3>(tup);

            const auto n1 = compressible_to_first.size();
            const auto n2 = compressible_to_second.size();
            // A motif candidate is stolen too (compress_motif_candidates()): it keeps its claim.
            [[maybe_unused]] const auto n3 = motif_count();
            chunk_t->classify_candidate(compressible_to_first, compressible_to_second, chunk_index, array_id, csize,
                                        claimed);
            // Scanned, still marked: hand its queue flag back BEFORE the mark can go
            // down, as zero does (queue_flag.h, F6). After it, a writer that finds the
            // mark down and makes the chunk constant notes itself on the flag, and the
            // pass queues the chunk again (release_candidates). Handed back after all
            // the scans, as it was, the flag of a dropped candidate was still "queued"
            // when that writer tried: it gave up, and the chunk stayed constant and
            // materialised in no list (formal/queue_handback.c, MUT_HANDBACK_AFTER_UNMARK).
            if constexpr (build_config::threaded)
            {
                if (chunk_index >= 0)
                {
                    queue_flag::hand_back(ProxyType::Base::candidate_flag_row(array_id)[chunk_index]);
                }
            }
            // Not selected: nothing will be stolen, release it to the writers now.
            if (compressible_to_first.size() == n1 && compressible_to_second.size() == n2 && motif_count() == n3)
            {
                chunk_t->steal_unmark();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// zero_any::ChunkThreadPolicy<T, Derived, true>: materialise and clear, threaded mode.
// ---------------------------------------------------------------------------
/**
 * @brief Materialise-side exclusion against the compressor's steal.
 *
 * make_block_compression() CAS-steals a chunk's `values` and free_block_to_pool()s it;
 * materialising that chunk meanwhile races the free on the same recycled block.
 *
 * The compressor only steals a chunk it has MARKED, holding the mark from before start()
 * to after the CAS, so this chunk's own mark is the exact condition (cheaper than the global
 * is_hard_compression_inflight(), which makes every materialisation spin for a whole pass).
 *
 * A fast-path writer -- its flag raised on THIS chunk, check #2 passed -- does not wait: a
 * mark it sees now was set AFTER its check #2 (set before, the handshake made the writer
 * see it and defer), so the pass that owns it is parked in start(), waiting for this very
 * flag, and steals nothing before end_write(). Waiting here was the writer waiting for the
 * compressor waiting for the writer, resolved only by the compressor's yield budget
 * (CHUNK_COMPRESS_MAX_YIELDS): a stall of both for that whole budget, then an abandoned
 * pass (formal/writer_compressor.c, MUT_MATERIALISE_WAIT_UNDER_FLAG). The callers with no
 * flag keep the wait: alloc_chunk() (pre-allocation, usable from a parallel region) and a
 * flush replay, which never overlaps a stealer anyway (flush_deferred waits
 * stealing_inflight_ out and blocks start()). Never a broad "compression active" as the
 * condition: it also counts flush-draining slow paths, and deadlocks from a flusher's write
 * body. (The serial build has no marks and no concurrent pass: the other branch is its
 * no-op.)
 *
 * @param chunk    The chunk about to be materialised.
 * @param thr_rank The calling thread's rank: whose writer flag is consulted.
 */
template <typename T, typename ChunkT>
void wait_before_materialise(const ChunkT& chunk, [[maybe_unused]] int thr_rank) noexcept
{
    // The library's wait: 1000 pauses, then a yield (cpu_pause.h). A pause alone
    // spun out a whole time slice whenever the pass holding the mark waited for a
    // core (more threads than cores: the std backend, TBB).
    auto relax = [spins = 0]() mutable
    {
        if (++spins > 1000)
        {
            std::this_thread::yield();
            spins = 0;
        }
        else
        {
            CHUNK_CPU_PAUSE();
        }
    };
    if constexpr (chunk_config::use_chunk_steal_mark)
    {
        using Policy = WriteCompressSyncPolicy<typename ChunkTraits<ChunkT>::ProxyType>;
        if (Policy::is_thread_writing_on(thr_rank, &chunk))
        {
            return; // our own write session: the pass holding the mark is parked on our flag
        }
        while (chunk.steal_marked())
        {
            relax();
        }
    }
    else
    {
        while (CompressionManager<T, ChunkT>::is_hard_compression_inflight())
        {
            relax();
        }
    }
}

/**
 * @brief Materialises this chunk: allocate a buffer, fill it, publish it by CAS.
 *
 * The buffer is filled BEFORE publication, a single CAS against the constant pointer the
 * chunk holds: a reader sees the old constant or the finished buffer. Losing the CAS means
 * another thread materialised first; apply_cas_or_reclaim() recycles our buffer.
 *
 * @warning Waits first until no compressor may steal THIS chunk
 *          (wait_before_materialise(); not when the caller's own writer flag is
 *          on the chunk). Never on a broad "compression
 *          active": this can run from a flusher's write body while a slow-path
 *          thread waits on the lock that flusher holds -- a deadlock.
 */
template <typename T, typename Derived, bool Enabled>
void zero_any::ChunkThreadPolicy<T, Derived, Enabled>::create_value(this Derived&     self,
                                                                    bool              need_set_second_value,
                                                                    SecondValueRef<T> second_value_slot,
                                                                    int               thr_rank)
{
    if constexpr (is_not_bool)
    {
        // Exclude a concurrent steal of this chunk: see wait_before_materialise().
        wait_before_materialise<T>(self, thr_rank);

        if constexpr (has_motif_state_v<Derived>)
        {
            // A motif chunk: fill from its motif plus the offset its slot holds,
            // and publish against THAT motif pointer (a lost CAS recycles the
            // buffer, as below). The offset stays in the slot: a reader that
            // loaded the motif pointer may still be reading it.
            T* const motif = self.SecondValueChunkBase<T, Derived>::values_load();
            if (Derived::is_motif_ptr(motif)) [[unlikely]]
            {
                // The slot is stable: wait_before_materialise() keeps the pass away.
                const T    off  = internal::load_element_relaxed(second_value_slot.slot);
                const auto fill = [motif, off](T* ptr)
                {
                    for (unsigned int j = 0; j < shrink_array::alloc_chunk_count(); ++j)
                    {
                        ptr[j] = Derived::motif_value(motif, static_cast<int>(j), off);
                    }
                };
                T* const values_loc = self.SecondValueChunkBase<T, Derived>::allocate_chunk_internal(thr_rank, fill);
                self.SecondValueChunkBase<T, Derived>::apply_cas_or_reclaim(
                    values_loc, thr_rank,
                    [&self, motif](T* new_ptr) { return self.compare_and_swap_gen(new_ptr, motif); });
                return;
            }
        }

        // The constant the buffer is filled from, and the one the CAS expects: the
        // same load. Filled from the slot and published against whatever constant the
        // chunk held at CAS time, a chunk that another thread materialised, wrote and
        // a pass recompressed to another second value meanwhile took a buffer of the
        // OLD value (its writes lost). Without a writer flag (alloc_chunk()) nothing
        // keeps that pass away. A chunk no longer at that constant: nothing done, the
        // caller looks again (alloc_chunk() loops while the chunk is constant).
        T* const seen = self.SecondValueChunkBase<T, Derived>::values_load();
        if (need_set_second_value ? !Derived::is_second_value_ptr_of(seen) : seen != Base::first_value_ptr())
        {
            return;
        }
        const auto init_func = [need_set_second_value, seen](T* ptr)
        {
            if (!need_set_second_value)
            {
                Base::init_block(ptr);
            }
            else
            {
                // Object-level fill: safe for any T (complex...).
                std::fill_n(ptr, shrink_array::alloc_chunk_count(), Derived::second_value_from_ptr(seen));
            }
        };

        // SecondValueChunkBase spelled out, not Base: `self.Base::` looks Base up in Derived first,
        // where zero_any::Chunk's alias is private (clang rejects it; gcc lets it through).
        T* values_loc = self.SecondValueChunkBase<T, Derived>::allocate_chunk_internal(thr_rank, init_func);

        self.SecondValueChunkBase<T, Derived>::apply_cas_or_reclaim(
            values_loc, thr_rank, [&self, seen, need_set_second_value](T* new_ptr)
            { return self.compare_and_swap(new_ptr, seen, need_set_second_value); });
    }

    else
    {
        static_assert(false, "create_value(..., second value) is for non-bool elements: use create_value_bool()");
    }
}

/**
 * @brief Materialises a `bool` chunk.
 *
 * Same allocate-fill-CAS shape as create_value(); bool has no per-chunk second value, so
 * the flag doubles as the fill value.
 *
 * @note Same wait_before_materialise() as create_value(): bool chunks are stolen alike.
 */
template <typename T, typename Derived, bool Enabled>
void zero_any::ChunkThreadPolicy<T, Derived, Enabled>::create_value_bool(this Derived& self,
                                                                         bool          need_set_second_value,
                                                                         int           thr_rank)
{
    if constexpr (is_bool)
    {
        // Same exclusion as create_value(): a bool chunk is CAS-stolen like any other (see
        // wait_before_materialise()).
        wait_before_materialise<T>(self, thr_rank);

        const auto init_func = [need_set_second_value](bool* ptr)
        {
            // The flag is the fill value.
            std::fill_n(ptr, shrink_array::alloc_chunk_count(), need_set_second_value);
        };

        T* values_loc = self.SecondValueChunkBase<T, Derived>::allocate_chunk_internal(thr_rank, init_func);

        self.SecondValueChunkBase<T, Derived>::apply_cas_or_reclaim(
            values_loc, thr_rank,
            [&self, need_set_second_value](bool* const_ptr)
            {
                return self.compare_and_swap(
                    const_ptr, need_set_second_value ? SecondValueRegistry<T>::m_ptr.data() : Base::first_value_ptr(),
                    need_set_second_value);
            });
    }
    else
    {
        static_assert(false, "create_value_bool() is for bool elements: use create_value(..., second value)");
    }
}

// ---------------------------------------------------------------------------
// zero_any::ChunkThreadPolicy<T, Derived, false>: materialise and clear, serial mode.
// ---------------------------------------------------------------------------

/**
 * @brief Materialises this chunk (serial build): allocate, fill, assign.
 *
 * No CAS and no inflight wait — with nothing else running, the buffer is simply
 * assigned to `values`.
 */
template <typename T, typename Derived>
void zero_any::ChunkThreadPolicy<T, Derived, false>::create_value(this Derived&     self,
                                                                  bool              need_set_second_value,
                                                                  SecondValueRef<T> second_value_slot)
{
    if constexpr (has_motif_state_v<Derived>)
    {
        // A motif chunk: fill from its motif plus the offset its slot holds.
        const T* const motif = self.values_;
        if (Derived::is_motif_ptr(motif)) [[unlikely]]
        {
            const T    off  = *second_value_slot.slot; // serial: no other thread
            const auto fill = [motif, off](T* ptr)
            {
                for (unsigned int j = 0; j < alloc_chunk_count(); ++j)
                {
                    ptr[j] = Derived::motif_value(motif, static_cast<int>(j), off);
                }
            };
            self.values_ = self.SecondValueChunkBase<T, Derived>::allocate_chunk_internal(0, fill);
            return;
        }
    }

    const auto init_func = [need_set_second_value, second_value_slot](T* ptr)
    {
        if (!need_set_second_value)
        {
            Base::init_block(ptr);
        }
        else
        {
            for (unsigned int i = 0; i < alloc_chunk_count(); ++i)
            {
                ptr[i] = second_value_slot.get();
            }
        }
    };

    self.values_ = self.SecondValueChunkBase<T, Derived>::allocate_chunk_internal(0, init_func);
}

/**
 * @brief Materialises a `bool` chunk (serial build).
 * @param need_set_second_value Fill value — true for the second constant, false for the first.
 */
template <typename T, typename Derived>
void zero_any::ChunkThreadPolicy<T, Derived, false>::create_value_bool(this Derived& self, bool need_set_second_value)
{
    // bool's second value is always `true`: this IS create_value() at that value
    // (Base::init_block() is the `false` fill).
    static auto k_second_value = static_cast<T>(true); // a slot the handle can point at; never written
    self.create_value(need_set_second_value, SecondValueRef<T>{&k_second_value});
}

/**
 * @brief Compresses this chunk to the FIRST constant and forgets its second value.
 *
 * Serial-build variant used at teardown: releases the buffer, resets the
 * chunk's second value to zero, and points it back at the first constant.
 *
 * @param const_slot     Slot of the per-chunk type table to update.
 * @param second_value_slot The chunk's second-value slot, reset to `T{}`.
 */
template <typename T, typename Derived>
void zero_any::ChunkThreadPolicy<T, Derived, false>::clear(this Derived&     self,
                                                           ConstSlot*        const_slot,
                                                           SecondValueRef<T> second_value_slot)
{
    if (self.written())
    {
        self.SecondValueChunkBase<T, Derived>::free_values(self.values_);

        second_value_slot.reset();
        Derived::set_to_first_value(const_slot);
        self.init_values_const_val(const_slot, second_value_slot);
    }
}

/**
 * @brief Unconditional twin of clear(): compresses without testing `written()`.
 *
 * For callers that have already established the chunk is materialised; the test
 * is kept as a debug-only assertion.
 *
 * @param const_slot     Slot of the per-chunk type table to update.
 * @param second_value_slot The chunk's second-value slot, reset to `T{}`.
 */
template <typename T, typename Derived>
void zero_any::ChunkThreadPolicy<T, Derived, false>::compress_to_first(this Derived&     self,
                                                                       ConstSlot*        const_slot,
                                                                       SecondValueRef<T> second_value_slot)
{
    self.SecondValueChunkBase<T, Derived>::debug_check_written();

    self.SecondValueChunkBase<T, Derived>::free_values(self.values_);

    second_value_slot.reset();
    Derived::set_to_first_value(const_slot);
    self.init_values_const_val(const_slot, second_value_slot);
}

template <typename T, typename Derived, bool Enabled>
void zero_any::ChunkThreadPolicy<T, Derived, Enabled>::release_buffer(this Derived&     self,
                                                                      ConstSlot*        const_slot,
                                                                      SecondValueRef<T> second_value_slot,
                                                                      int               thr_rank)
{
    // CHUNK_STATS: a release, not a compression (block_clear counts those). The
    // compression's own steps otherwise: type slot to the first value and second-value slot
    // reset BEFORE the CAS, then the buffer to free_block_to_pool() (ambient
    // geometry: the caller's old one; the slab's owner key).
    if constexpr (chunk_config::stats)
    {
        add_chunk_released<Derived>(1, chunk_buffer_bytes<Derived, T>(shrink_array::alloc_chunk_count()));
    }
    self.SecondValueChunkBase<T, Derived>::block_clear_common(0, 0, thr_rank, const_slot, second_value_slot, nullptr);
}

/**
 * @brief Releases this chunk's buffer and points it back at a constant.
 *
 * The single point every compression path funnels through (both modes, every variant):
 * the "block compressed" statistic is counted here and nowhere else.
 */
template <typename T, typename Derived, bool Enabled>
void zero_any::ChunkThreadPolicy<T, Derived, Enabled>::block_clear(this Derived&        self,
                                                                   int                  const_index,
                                                                   ConstSlot*           const_slot,
                                                                   SecondValueRef<T>    second_value_slot,
                                                                   [[maybe_unused]] int thr_rank,
                                                                   T*                   second_ptr)
{
    // CHUNK_STATS: one block released (see the function comment).
    inc_chunk_compress<Derived>();
    // Bytes released, as zero_or_value counts them (with bytes_alloc/bytes_reused: live buffers).
    add_chunk_bytes_freed<Derived>(chunk_buffer_bytes<Derived, T>(shrink_array::alloc_chunk_count()));
    self.SecondValueChunkBase<T, Derived>::block_clear_common(const_index, 0, thr_rank, const_slot, second_value_slot,
                                                              second_ptr);
}

/**
 * @brief Compresses this chunk, committing its second-value pointer first.
 *
 * When compressing to the second constant, the registered pointer is resolved BEFORE
 * block_clear(), which installs it; otherwise it would pick up a stale one.
 */
template <typename T, typename Derived, bool Enabled>
void zero_any::ChunkThreadPolicy<T, Derived, Enabled>::compress_to_constant(this Derived&     self,
                                                                            int               const_index,
                                                                            ConstSlot*        const_slot,
                                                                            SecondValueRef<T> second_value_slot,
                                                                            int               thr_rank,
                                                                            T*                new_second_value_ptr)
{
    self.SecondValueChunkBase<T, Derived>::check_not_constant_before_clear(const_index, std::nullopt);

    // Type-2 array: the caller's, or the one registered for the second value (bool path).
    if (const_index == 1 && new_second_value_ptr == nullptr)
    {
        new_second_value_ptr = Derived::Holder::find_second_value_ptr(second_value_slot.get());
    }

    self.block_clear(const_index, const_slot, second_value_slot, thr_rank, new_second_value_ptr);
}

/// @brief Serial block_clear(): frees the buffer outright instead of parking it
///        in a rank pool, and points the chunk at a constant.
/// @param const_index 0 for the first constant, otherwise the second.
/// @param const_slot       Slot of the per-chunk type table to update.
/// @param second_value_slot   The chunk's second-value slot.
/// @param second_ptr           Second-value slot of the constant (type 2).
/// @note The rank argument is unused: there is no rank pool serially.
template <typename T, typename Derived>
void zero_any::ChunkThreadPolicy<T, Derived, false>::block_clear(this Derived&     self,
                                                                 int               const_index,
                                                                 ConstSlot*        const_slot,
                                                                 SecondValueRef<T> second_value_slot,
                                                                 int /*thr_rank*/,
                                                                 T* second_ptr)
{
    // As try_mark_const_and_get_old() on the OpenMP side: a chunk already at a constant has no
    // buffer; freeing that pointer corrupts the allocator (or faults). The type table already
    // describes the constant in place.
    if (self.values_ == Base::first_value_ptr() || Derived::Holder::is_second_value_ptr(self.values_)) [[unlikely]]
    {
        return;
    }

    inc_chunk_compress<Derived>();
    self.SecondValueChunkBase<T, Derived>::free_values(self.values_);
    Derived::set_const_val_to_const_val(const_index, const_slot);

    // Serial: no CAS; the caller's array for a type 2, from the tables otherwise.
    if (const_index == 1 && second_ptr != nullptr)
    {
        self.values_ = second_ptr;
    }
    else
    {
        self.init_values_const_val(const_slot, second_value_slot);
    }
}

/**
 * @brief Serial twin of the five-argument compress_to_constant(): same commit-then-block_clear
 *        order. thr_rank is 0 here.
 * @copydetails zero_any::ChunkThreadPolicy::compress_to_constant
 */
template <typename T, typename Derived>
void zero_any::ChunkThreadPolicy<T, Derived, false>::compress_to_constant(this Derived&     self,
                                                                          int               const_index,
                                                                          ConstSlot*        const_slot,
                                                                          SecondValueRef<T> second_value_slot,
                                                                          int               thr_rank,
                                                                          T*                new_second_value_ptr)
{
    self.SecondValueChunkBase<T, Derived>::check_not_constant_before_clear(const_index, std::nullopt);
    if (const_index == 1 && new_second_value_ptr == nullptr)
    {
        new_second_value_ptr = Derived::Holder::find_second_value_ptr(second_value_slot.get());
    }
    self.block_clear(const_index, const_slot, second_value_slot, thr_rank, new_second_value_ptr);
}

// compress_to_constant(const_index, const_slot, second_value_slot), which supplies the calling
// rank, is defined in-class on the OpenMP zero_any::ChunkThreadPolicy specialisation.

// ---------------------------------------------------------------------------
// shrink_array::ChunkConcurrentOps<T, Derived>
// ---------------------------------------------------------------------------

template <typename T, typename Derived>
[[nodiscard]] T* zero_any::ChunkConcurrentOps<T, Derived>::try_mark_const_and_get_old(this Derived& self,
                                                                                      int           const_index,
                                                                                      T*            second_ptr) noexcept
{
    T* old = self.values_load();
    if (old == Base::first_value_ptr() || Holder::is_second_value_ptr(old))
    {
        return nullptr;
    }

    T* new_ptr  = (const_index == 0) ? Base::first_value_ptr() : second_ptr;
    T* expected = old;

    if constexpr (chunk_config::ring_log_debug)
    {
        const uint32_t chunk_id = self.ring_chunk_id();
        const uint32_t info     = (chunk_id & 0x00FFFFFFu) | (static_cast<uint32_t>(const_index + 1) << 24U);
        ring_log(get_tid(), EventCode::compress_attempt, info);
    }

    if (!self.values_.compare_exchange_strong(expected, new_ptr, std::memory_order_acq_rel, std::memory_order_acquire))
    {
        return nullptr;
    }

    if constexpr (build_config::any_check)
    {
        T* observed = self.values_load();
        if (observed != new_ptr && observed != Base::first_value_ptr() && !Holder::is_second_value_ptr(observed))
        {
            invariant_failed(std::source_location::current(),
                             "try_mark_const_and_get_old: post-CAS values={} not in expected set "
                             "(new_ptr={}, first_value={}, a second-value array)",
                             static_cast<const void*>(observed), static_cast<const void*>(new_ptr),
                             static_cast<const void*>(Base::first_value_ptr()));
        }
    }

    if constexpr (chunk_config::ring_log_debug)
    {
        const uint32_t chunk_id = self.ring_chunk_id();
        const uint32_t info     = (chunk_id & 0x00FFFFFFu) | (static_cast<uint32_t>(const_index + 1) << 24U);
        ring_log(get_tid(), EventCode::cas_values_to_const, info);
    }
    return old;
}

template <typename T, typename Derived>
[[nodiscard]] bool zero_any::ChunkConcurrentOps<T, Derived>::compare_and_swap(this Derived& self,
                                                                              T*            values_loc,
                                                                              T*            expected,
                                                                              bool expected_second_value) noexcept
{
    // @p expected is the constant the caller filled @p values_loc from, loaded before
    // the fill: never "whatever values holds now". If another thread materialised the
    // chunk since, values is its buffer and a CAS expecting it would replace that buffer
    // -- and its write -- by ours; if a pass then compressed it to another second value,
    // ours holds the old one. Either way the CAS fails and the caller recycles our buffer.
    // Spelled out, not self.Base::: name lookup in `self` finds zero_any::Chunk's own
    // private Base alias first (clang rejects it).
    const bool failed = self.SecondValueChunkBase<T, Derived>::compare_and_swap_gen(values_loc, expected);

    if constexpr (build_config::any_check)
    {
        if (!failed)
        {
            T* current = self.values_load();
            if (current != values_loc && current != Base::first_value_ptr() && !Holder::is_second_value_ptr(current))
            {
                invariant_failed(std::source_location::current(),
                                 "post-create_value CAS: values={}, expected one of "
                                 "{{values_loc={}, first_value={}, a second-value array}}",
                                 static_cast<const void*>(current), static_cast<const void*>(values_loc),
                                 static_cast<const void*>(Base::first_value_ptr()));
            }
        }
    }
    if constexpr (chunk_config::ring_log_debug)
    {
        const uint32_t chunk_id = self.ring_chunk_id();
        const uint32_t info = (chunk_id & 0x00FFFFFFu) | (static_cast<uint32_t>(expected_second_value ? 2 : 1) << 24U);
        ring_log(get_tid(), failed ? EventCode::cas_values_fail : EventCode::cas_values_from_const, info);
    }
    return failed;
}

// ---------------------------------------------------------------------------
// shrink_array::ChunkStateQueries<T, Derived>
// ---------------------------------------------------------------------------

template <typename T, typename Derived>
[[nodiscard]] bool zero_any::ChunkStateQueries<T, Derived>::is_second_value(this const Derived& self) noexcept
{
    const T* current_value = self.values_load();
    if constexpr (has_motif_state_v<Derived>)
    {
        // A motif chunk is compressed too, to no second value: for the write
        // engine a constant to materialise (create_value() fills it from its
        // motif). is_second_value_ptr_of() stays the registry test alone: the
        // reads and the second-value shortcuts must not see a motif there.
        return Holder::is_second_value_ptr(current_value) || Derived::is_motif_ptr(current_value);
    }
    else if constexpr (is_not_bool)
    {
        return Holder::is_second_value_ptr(current_value); // a range test on the region
    }
    else
    {
        return current_value == Holder::m_ptr.data();
    }
}

template <typename T, typename Derived>
[[nodiscard]] bool zero_any::ChunkStateQueries<T, Derived>::is_second_value_ptr_of(const T* ptr) noexcept
{
    if constexpr (is_not_bool)
    {
        return Holder::is_second_value_ptr(ptr);
    }
    else
    {
        return ptr == Holder::m_ptr.data();
    }
}

template <typename T, typename Derived>
[[nodiscard]] T zero_any::ChunkStateQueries<T, Derived>::second_value_from_ptr(const T* ptr) noexcept
{
    if constexpr (is_not_bool)
    {
        return Holder::value_of_id(Holder::id_of_ptr(ptr));
    }
    else
    {
        return true;
    }
}

template <typename T, typename Derived>
[[nodiscard]] bool zero_any::ChunkStateQueries<T, Derived>::is_constant_ptr(const T* ptr) noexcept
{
    if (ptr == Base::first_value_ptr())
    {
        return true;
    }
    if constexpr (has_motif_state_v<Derived>)
    {
        return Holder::is_second_value_ptr(ptr) || Derived::is_motif_ptr(ptr); // a motif is shared memory
    }
    else if constexpr (is_not_bool)
    {
        return Holder::is_second_value_ptr(ptr);
    }
    else
    {
        return ptr == Holder::m_ptr.data();
    }
}

// ---------------------------------------------------------------------------
// shrink_array::ChunkImpl<T, Derived>
// ---------------------------------------------------------------------------

template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::init_values_const_val(const ConstSlot*  const_slot,
                                                            SecondValueRef<T> second_value_slot) noexcept
{
    if (*const_slot == ConstSlot::first)
    {
        Base::values_ = Base::first_value_ptr();
        return;
    }
    if constexpr (has_motif_state_v<Derived>)
    {
        // A motif chunk's pointer is in no table (its slot holds an offset, not a second
        // value): nothing rebuilds it from the type. A path that gets here lost the motif.
        if (*const_slot == ConstSlot::motif) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("init_values_const_val: a motif chunk cannot be rebuilt from its type");
        }
    }
    if constexpr (is_not_bool)
    {
        T* registered_ptr = Holder::find_second_value_ptr(second_value_slot.get());
        if constexpr (build_config::any_check)
        {
            if (registered_ptr == nullptr)
            {
                invariant_failed(std::source_location::current(),
                                 "init_values_const_val: type says second_value but no array is registered for the "
                                 "chunk's second value");
            }
        }
        Base::values_ = registered_ptr;
    }
    else
    {
        Base::values_ = Holder::m_ptr.data();
    }
}

template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::alloc_chunk(this Derived& self, SecondValueRef<T> second_value_slot)
{
    // A loop, not an if: create_value() gives up when the chunk left the constant it
    // read (materialised and recompressed by others meanwhile); it is looked at again.
    while (self.is_constant())
    {
        // From the constant the chunk holds: filled with the first one, a
        // chunk compressed to a second value read T{} from then on.
        const bool from_second = self.is_second_value();
        // bool has its own materialiser (the second value is the flag).
        if constexpr (is_not_bool)
        {
            self.create_value(from_second, second_value_slot);
        }
        else
        {
            self.create_value_bool(from_second);
        }
    }
}

template <typename T, typename Derived>
void zero_any::ChunkImpl<T, Derived>::alloc_chunk(this Derived&        self,
                                                  SecondValueRef<T>    second_value_slot,
                                                  [[maybe_unused]] int thr_rank)
{
    while (self.is_constant()) // see alloc_chunk(second_value_slot)
    {
        if constexpr (chunk_config::stats)
        {
            inc_chunk_write<ChunkType>();
        }

        const bool from_second = self.is_second_value(); // see alloc_chunk(second_value_slot)
        if constexpr (build_config::threaded)
        {
            if constexpr (is_not_bool)
            {
                self.create_value(from_second, second_value_slot, thr_rank);
            }
            else
            {
                self.create_value_bool(from_second, thr_rank);
            }
        }
        else
        {
            if constexpr (is_not_bool)
            {
                self.create_value(from_second, second_value_slot);
            }
            else
            {
                self.create_value_bool(from_second);
            }
        }
    }
}

template <typename T, typename Derived>
[[nodiscard]] bool zero_any::ChunkImpl<T, Derived>::no_candidates() noexcept
{
    if constexpr (build_config::threaded)
    {
        return Manager::is_zero_any_candidates_empty();
    }
    else
    {
        return Manager::get_zero_any_candidates().empty();
    }
}

} // namespace shrink_array