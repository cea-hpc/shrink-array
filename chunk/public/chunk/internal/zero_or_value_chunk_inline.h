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

#include <cassert>     // assert (the candidate-list lookups)
#include <cstddef>     // std::size_t
#include <optional>    // std::nullopt (the clears)
#include <type_traits> // std::remove_cvref_t (the re-queued candidates)
#include <atomic>      // std::memory_order_acq_rel, std::memory_order_acquire, std::memory_order_release
#include <cerrno>      // errno (map_second_value_block)
#include <cstring>     // std::strerror (same)
#include <memory>      // std::uninitialized_fill_n (same)
#include <mutex>       // std::mutex (same)

#include <sys/mman.h> // mmap, mprotect (same)
#include <unistd.h>   // sysconf(_SC_PAGESIZE) (same)

#include "chunk/config.h"                       // build_config::chunk_dynamic, chunk_config::OMPTcc
#include "chunk/internal/pmp_chunk.h"           // CHUNK_PMP_*, pmp::team
#include "chunk/internal/chunk_size_policy.h"   // ChunkElems, set_thread_chunk_size
#include "chunk/internal/in_t.h"                // InT<T>
#include "chunk/internal/zero_or_value_chunk.h" // zero_or_value::Chunk, the class these bodies belong to
#include "chunk/internal/zero_or_value_proxy.h" // zero_or_value::Proxy<T>
#include "chunk/internal/block_pass_precheck.h" // block_pass_yields_to_flush
#include "chunk/internal/invariant_check.h"     // CHUNK_INVARIANT_FAILED
#include "chunk/internal/queue_flag.h"          // queue_flag::hand_back / release: the pass's hand-back
#include "chunk/internal/same_value.h"          // same_value

/**
 * @file zero_or_value_chunk_inline.h
 * @brief Out-of-line definitions of zero_or_value's policies: materialisation and compression.
 *
 * zero_or_value's second value is shared by the WHOLE array (zero_any: one per chunk),
 * so the candidate lists are keyed BY second value
 * (`zero_or_value_candidates_map_thr[thr][value]`) and a pass always drains the list of
 * one (rank, second value) pair.
 *
 * A chunk is compressed to first_value, compressed to the array's second value, or
 * materialised on a private heap buffer.
 *
 *  - **bool** has no index (its second constant is `true`): almost every function has a
 *    `_bool` twin, kept in step by hand.
 *  - **Serial builds** take another path (no CAS, no rank, element counters to reset):
 *    the two specialisations of zero_or_value::ChunkThreadPolicy.
 *  - **Geometry comes from the queued entry, never from the ambient size**: every
 *    candidate tuple carries its array's chunk size (field `<3>`, a ChunkElems); after a
 *    rechunk, scanning at the ambient size overruns the buffer.
 */

namespace shrink_array
{

// ---------------------------------------------------------------------------
// zero_or_value::ChunkFastCompPolicy<T, Derived, true>: the queue-driven compression.
// ---------------------------------------------------------------------------

/**
 * @brief Scans this chunk and files it into one of the two compression lists.
 *
 * Thin wrapper over classify_candidate_impl(): it unpacks the array-wide
 * second value from @p array_info and supplies the current second_value test.
 *
 * @param compressible_to_first  Output list of chunks compressible to first_value.
 * @param compressible_to_second  Output list of chunks compressible to the second value.
 * @param array_info  (second_value, index, ...) of the owning array.
 * @param chunk_index  Index of this chunk in its array.
 * @param array_id    Table number of the owning array.
 * @param n_elems    This chunk's own element count, captured when it was queued.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::classify_candidate(
    this Derived&    self,
    CandidateTuples& compressible_to_first,
    CandidateTuples& compressible_to_second,
    const ArrayInfo& array_info,
    int              chunk_index,
    int              array_id,
    ChunkElems       n_elems)
{
    // InT: a reference into the caller-owned tuple when T is large.
    const InT<T> second_v = array_info.second_value;
    self.classify_candidate_impl(
        compressible_to_first, compressible_to_second, chunk_index, array_id,
        [&second_v]() -> InT<T> { return second_v; }, self.is_not_second_value(array_info.second_index), n_elems);
}

/**
 * @brief Shared body of the two classify_candidate entry points.
 *
 * Reads the chunk once, testing both "all first_value" and "all second value"; a chunk
 * satisfying both is filed as compact1 only. Compressed chunks are skipped.
 *
 * @tparam SecondValueFunc Nullary callable returning the second value.
 * @param compressible_to_first        Output list of chunks compressible to first_value.
 * @param compressible_to_second        Output list of chunks compressible to the second value.
 * @param chunk_index        Index of this chunk in its array.
 * @param array_id          Table number of the owning array.
 * @param get_second_value Supplies the second value; deferred so the bool twin
 *                         can pass a constant and skip the tuple lookup.
 * @param check_second_value   True when the chunk is NOT currently compressed to its
 *                         second value, i.e. when the scan is worth doing.
 * @param n_elems          This chunk's own element count, captured at enqueue.
 */
template <typename T, typename Derived, bool Enabled>
template <typename SecondValueFunc>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::classify_candidate_impl(
    this Derived&     self,
    CandidateTuples&  compressible_to_first,
    CandidateTuples&  compressible_to_second,
    int               chunk_index,
    int               array_id,
    SecondValueFunc&& get_second_value,
    bool              check_second_value,
    ChunkElems        n_elems)
{
    // Skip a chunk already compressed to either constant.
    if (self.Base::is_not_first_value() && check_second_value)
    {
        // CHUNK_STATS: one compression candidate scanned (see zero_any).
        inc_chunk_compress_attempt<Derived>();

        // n_elems: see zero_or_value::Chunk<T>::compress() -- the chunk's own geometry,
        // captured at enqueue, never the ambient alloc_chunk_count().
        const auto scan =
            self.Base::scan_constants(first_value, get_second_value(), n_elems.at(chunk_index).scan_count());

        if (scan.first)
        {
            compressible_to_first.emplace_back(std::make_tuple(&self, chunk_index, array_id, n_elems.count()));
        }
        if (scan.second)
        {
            compressible_to_second.emplace_back(std::make_tuple(&self, chunk_index, array_id, n_elems.count()));
        }
    }
}

/**
 * @brief Scans one chunk and compresses it in place if it is constant.
 *
 * Single-chunk counterpart of the make_block_compression() sweep. A run equal to
 * both constants is reported as the first only.
 *
 * @tparam SecondValueFunc Nullary callable returning the array's second value.
 * @tparam ClearFunc       Callable `(int const_index)` applying the clear.
 * @param apply            true: compress a constant chunk; false: scan only.
 * @param n_elems          This chunk's own element count, captured at enqueue.
 * @param get_second_value Supplies the second value (a constant for the bool twin).
 * @param clear_one        Clears to the first (0) or second (1) constant.
 *
 * @warning With @p apply false the chunk is scanned and the verdict discarded.
 */

template <typename T, typename Derived, bool Enabled>
template <typename SecondValueFunc, typename ClearFunc>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_impl(this Derived&   self,
                                                                            bool            apply,
                                                                            ChunkElems      n_elems,
                                                                            SecondValueFunc get_second_value,
                                                                            ClearFunc&&     clear_one)
{
    if (self.Base::is_not_first_value())
    {
        // CHUNK_STATS: a second candidate scan, it counts its own attempt.
        inc_chunk_compress_attempt<Derived>();

        // n_elems is THIS chunk's geometry, captured at enqueue, never the consuming
        // thread's ambient size.
        //
        // Always scan, even when the second value equals first_value: skipping
        // would leave BOTH verdicts `true` and clear the chunk twice.
        // scan_constants reports such a run as `first` only.
        const auto scan = self.Base::scan_constants(first_value, get_second_value(), n_elems.scan_count());

        if (apply)
        {
            if (scan.first)
            {
                clear_one(0);
            }
            if (scan.second)
            {
                clear_one(1);
            }
        }
    }
}

template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress(this Derived&        self,
                                                                       [[maybe_unused]] int thr_rank,
                                                                       const ArrayInfo&     array_info,
                                                                       bool                 apply,
                                                                       ChunkElems           n_elems)
{
    // Only a MATERIALISED chunk can be compressed. A queued entry can outlive
    // the chunk's materialisation: make_block_compression (or a previous
    // drain) compresses it, and the OMPT end-of-region drain then replays
    // the stale entry. compress_impl only refuses first_value; a chunk already at
    // second_value would pass, scan the SHARED second-value block, find it
    // constant and clear it a second time -- freeing that shared block.
    if (!self.written(array_info.second_index))
    {
        return;
    }

    self.compress_impl(
        apply, n_elems, [&array_info] { return array_info.second_value; },
        [&self, thr_rank, &array_info](int const_index)
        { self.compress_to_constant(const_index, array_info.second_index, thr_rank); });
}

/**
 * @brief Bool twin of compress().
 *
 * @param thr_rank       Rank whose pool receives the released buffer.
 * @param apply          true: compress the chunk if constant; false: scan only.
 * @param n_elems        This chunk's own element count, captured at enqueue.
 *
 * @warning Same as compress(): with @p apply false the scan runs and the
 *          verdict is dropped.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_bool(this Derived&        self,
                                                                            [[maybe_unused]] int thr_rank,
                                                                            bool                 apply,
                                                                            ChunkElems           n_elems)
{
    if constexpr (is_bool)
    {
        if (!self.written()) // see compress(): a stale entry for a chunk already at a constant
        {
            return;
        }
        self.compress_impl(
            apply, n_elems, [] { return true; },
            [&self, thr_rank](int const_index) { self.compress_to_constant_bool(const_index, thr_rank); });
    }
}

/**
 * @brief Compresses the candidates of one second value, across every rank.
 *
 * Entry point used between parallel phases. The OMPT callbacks are disarmed for
 * the duration, so nothing re-enters the compression machinery underneath.
 *
 * @note Like the zero_any equivalent: outside a parallel region it opens one and
 *       lets each rank sweep its own list (serial mop-up for ranks beyond the
 *       team size); inside a region it sweeps the calling rank only.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_queued(const ArrayInfo& array_info, bool apply)
{
    // Every per-rank body is rank-local (list, pool, atomic flag reset): the ranks
    // are independent.
    const auto sweep = [&array_info, apply](int thr) { compress_rank_queue(thr, array_info, apply); };
    Base::sweep_every_rank(sweep, sweep);
}

/**
 * @brief Bool twin of compress_queued().
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_queued_bool(bool apply)
{
    if constexpr (is_bool)
    {
        // Same as compress_queued(): rank-local sweeps.
        const auto sweep = [apply](int thr) { compress_rank_queue_bool(thr, apply); };
        Base::sweep_every_rank(sweep, sweep);
    }
}

/**
 * @brief Compresses one rank's candidates for one key, then releases them.
 *
 * Shared body of the two entry points below: they differ only in the key that
 * Shared body of the two entry points below, which differ in the key and in the
 * compress overload. Null chunk pointers are batch sentinels; the list is emptied
 * afterwards (capacity kept).
 *
 * ORDER -- compress FIRST, clear the "already queued" flag SECOND. That flag is the
 * CAS gate of ProxyBase::queue_as_candidate(): cleared before compress(), a
 * concurrent write could re-queue the SAME chunk mid-compression and a later drain
 * would double-clear it. Today the drain has no concurrent writer (end of parallel
 * region, or !CHUNK_PMP_IN_PARALLEL_REGION); this order stays correct if that slips.
 *
 * @tparam CompressFn callable `(ChunkType*, ChunkElems n_elems)`.
 * @param thr_rank     Rank whose list is drained.
 * @param key          Second value indexing the per-rank candidate map.
 * @param compress_one Per-chunk compression.
 */
template <typename T, typename Derived, bool Enabled>
template <typename CompressFn>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_rank_queue_impl(int          thr_rank,
                                                                                       InT<T>       key,
                                                                                       CompressFn&& compress_one)
{
    // A per-rank VECTOR of maps, sized by resize_all_reuse_lists(): until then,
    // [thr_rank] is out of bounds. set_second_value registers a key for every rank in
    // one loop, so rank 0 answers for all.
    if (no_candidates())
    {
        return;
    }

    auto* const vec_tuple_p = Manager::compress_candidates(thr_rank, key);
    assert(vec_tuple_p != nullptr && "key registered for every rank by set_second_value()");
    if (vec_tuple_p == nullptr) [[unlikely]]
    {
        return;
    }
    auto& vec_tuple = *vec_tuple_p;

    // Geometry: the list mixes chunks of every array sharing `key`, and the clear
    // routes by the ambient thread_chunk_size() (reuse list and allocator): pin each
    // chunk to its own size, restore afterwards.
    [[maybe_unused]] const unsigned int saved_sz = thread_chunk_size();

    for (auto& tup : vec_tuple)
    {
        auto* const chunk_t = std::get<0>(tup);
        if (chunk_t)
        {
            const int chunk_index = std::get<1>(tup);
            const int array_id    = std::get<2>(tup);

            if constexpr (build_config::chunk_dynamic)
            {
                shrink_array::set_thread_chunk_size(std::get<3>(tup).count());
            }

            compress_one(chunk_t, std::get<3>(tup).at(chunk_index));

            // AFTER the compression, see the ORDER note above.
            Proxy<T>::clear_candidate_flag(array_id, chunk_index);
        }
    }

    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(saved_sz);
    }

    // clear() keeps the capacity for the next pass.
    vec_tuple.clear();
}

/**
 * @brief Compresses one rank's candidates for one second value.
 * @param thr_rank       Rank whose list is drained.
 * @param array_info      (second_value, index, ...) selecting the list.
 * @param apply          Forwarded to compress().
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_rank_queue(int              thr_rank,
                                                                                  const ArrayInfo& array_info,
                                                                                  bool             apply)
{
    compress_rank_queue_impl(thr_rank, array_info.second_value,
                             [thr_rank, &array_info, apply](auto* chunk_t, ChunkElems n_elems)
                             { chunk_t->compress(thr_rank, array_info, apply, n_elems); });
}

/**
 * @brief Bool twin of compress_rank_queue().
 * @param thr_rank       Rank whose list is drained.
 * @param apply          Forwarded to compress_bool().
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compress_rank_queue_bool(int thr_rank, bool apply)
{
    if constexpr (is_bool)
    {
        compress_rank_queue_impl(thr_rank, true, [thr_rank, apply](auto* chunk_t, ChunkElems n_elems)
                                 { chunk_t->compress_bool(thr_rank, apply, n_elems); });
    }
}

/**
 * @brief Scans one rank's candidates for one key into the two compression lists.
 *
 * Shared body of the two entry points below, which differ in the key and in the
 * per-chunk scan. Null chunk pointers are batch sentinels.
 *
 * @tparam ScanFn callable `(ChunkType*, int chunk_index, int array_id, ChunkElems)`.
 * @param thr_rank Rank whose candidate list is scanned.
 * @param key      Second value indexing the per-rank candidate map.
 * @param scan_one Per-chunk scan.
 */
template <typename T, typename Derived, bool Enabled>
template <typename ScanFn>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::classify_rank_candidates_impl(int      thr_rank,
                                                                                            InT<T>   key,
                                                                                            ScanFn&& scan_one)
{
    const auto* const vec_tuple_p = Manager::compress_candidates(thr_rank, key);
    assert(vec_tuple_p != nullptr && "key registered for every rank by set_second_value()");
    if (vec_tuple_p == nullptr) [[unlikely]]
    {
        return;
    }
    const auto& vec_tuple = *vec_tuple_p;

    const auto nn = static_cast<int>(vec_tuple.size());

    for (int k = 0; k < nn; ++k)
    {
        const auto& tup     = vec_tuple[k];
        const auto& chunk_t = std::get<0>(tup);
        if (chunk_t)
        {
            const int& chunk_index = std::get<1>(tup);
            const int  array_id    = std::get<2>(tup);
            // Per-entry geometry: each queued chunk carries its array's chunk size.
            scan_one(chunk_t, chunk_index, array_id, std::get<3>(tup));
        }
    }
}

/**
 * @brief Scans one rank's candidates for one second value into the two lists.
 * @param thr_rank  Rank whose candidate list is scanned.
 * @param compressible_to_first Output: chunks compressible to first_value.
 * @param compressible_to_second Output: chunks compressible to the second value.
 * @param array_info (second_value, index, ...) selecting the list.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::classify_rank_candidates(
    int              thr_rank,
    CandidateTuples& compressible_to_first,
    CandidateTuples& compressible_to_second,
    const ArrayInfo& array_info)
{
    classify_rank_candidates_impl(thr_rank, array_info.second_value,
                                  [&compressible_to_first, &compressible_to_second,
                                   &array_info](auto* chunk_t, int chunk_index, int array_id, ChunkElems n_elems)
                                  {
                                      const auto n1 = compressible_to_first.size();
                                      const auto n2 = compressible_to_second.size();
                                      chunk_t->classify_candidate(compressible_to_first, compressible_to_second,
                                                                  array_info, chunk_index, array_id, n_elems);
                                      // Still marked: hand its queue flag back before the mark can go down,
                                      // also for the chunks the scan drops (queue_flag.h, F6).
                                      queue_flag::hand_back(Proxy<T>::candidate_flag_row(array_id)[chunk_index]);
                                      // Not selected by the scan: the writers may have it back now.
                                      if (compressible_to_first.size() == n1 && compressible_to_second.size() == n2)
                                      {
                                          chunk_t->steal_unmark();
                                      }
                                  });
}

/**
 * @brief Bool twin of classify_rank_candidates().
 * @param thr_rank  Rank whose candidate list is scanned.
 * @param compressible_to_first Output: chunks compressible to first_value.
 * @param compressible_to_second Output: chunks compressible to `true`.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::classify_rank_candidates_bool(
    int              thr_rank,
    CandidateTuples& compressible_to_first,
    CandidateTuples& compressible_to_second)
{
    classify_rank_candidates_impl(thr_rank, static_cast<T>(true),
                                  [&compressible_to_first, &compressible_to_second](auto* chunk_t, int chunk_index,
                                                                                    int array_id, ChunkElems n_elems)
                                  {
                                      const auto n1 = compressible_to_first.size();
                                      const auto n2 = compressible_to_second.size();
                                      chunk_t->classify_candidate_bool(compressible_to_first, compressible_to_second,
                                                                       chunk_index, array_id, n_elems);
                                      // Scanned, still marked: hand its queue flag back first (queue_flag.h, F6).
                                      queue_flag::hand_back(Proxy<T>::candidate_flag_row(array_id)[chunk_index]);
                                      if (compressible_to_first.size() == n1 && compressible_to_second.size() == n2)
                                      {
                                          chunk_t->steal_unmark();
                                      }
                                  });
}

// --- The sweep, as zero's make_block_compression.

// make_block_compression_impl. Shape: pin geometry -> take the compression handshake ->
// scan into the two buckets -> clear each -> reset every queued flag -> empty the list ->
// re-queue the triggering chunk. The two callables are the only bool/non-bool difference.
// Geometry: the list mixes arrays of different chunk sizes, so each chunk is pinned to
// its own n_elems before its clear; the single pin on the triggering proxy's size is for
// the handshake only.
template <typename T, typename Derived, bool Enabled>
template <typename FillFunc, typename ClearFunc>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::make_block_compression_impl(int         thr_rank,
                                                                                          T           second_value,
                                                                                          Proxy<T>*   trigger_proxy,
                                                                                          FillFunc&&  fill_func,
                                                                                          ClearFunc&& clear_func)
{
    // find, NOT operator[]: on a missing key operator[] inserts a NULL shared_ptr that
    // the next dereference crashes on. A missing key is normal (an array without
    // set_second_value reaches this via resize_common); no_candidates() is not enough,
    // it only tests "no key anywhere".
    auto&      map_thr = Manager::zero_or_value_candidates_map_thr[thr_rank];
    const auto it      = map_thr.find(second_value);

    if (it == map_thr.end() || !it->second)
    {
        return;
    }

    auto& candidates = *it->second;

    const auto sz = static_cast<int>(candidates.size());

    if (sz == 0)
    {
        return;
    }

    // Geometry: each free below is pinned to the chunk's OWN size; the ambient is saved
    // and restored on every exit (this may run as an OMPT callback). The triggering
    // proxy's size is applied first, for the handshake.
    [[maybe_unused]] const unsigned int saved_sz = thread_chunk_size();

    if (trigger_proxy)
    {
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(trigger_proxy->chunk_size());
        }

        // A flush in progress makes start() decline: ask first, before
        // marking -- see block_pass_precheck.h.
        if (block_pass_yields_to_flush<Proxy<T>, Chunk<T>>(CHUNK_PMP_MAX_THREADS))
        {
            if constexpr (build_config::chunk_dynamic)
            {
                set_thread_chunk_size(saved_sz);
            }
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
            if constexpr (build_config::chunk_dynamic)
            {
                set_thread_chunk_size(saved_sz);
            }
            return;
        }
        // Check builds: commit the claims, which the store_value() guard tests
        // (ChunkBase::steal_commit).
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

    CandidateTuples compressible_to_first;
    CandidateTuples compressible_to_second;

    compressible_to_first.reserve((sz / 50) + 1);
    compressible_to_second.reserve((sz / 50) + 1);

    // The scan hands every candidate's queue flag back before any mark goes down
    // (queue_flag.h, F6); the loop at the end releases them.
    fill_func(compressible_to_first, compressible_to_second);

    // Per-chunk geometry pin, see the comment above this function.
    for (const auto& tup : compressible_to_first)
    {
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(std::get<3>(tup));
        }
        clear_func(std::get<0>(tup), 0);
        std::get<0>(tup)->steal_unmark();
    }

    for (const auto& tup : compressible_to_second)
    {
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(std::get<3>(tup));
        }
        clear_func(std::get<0>(tup), 1);
        std::get<0>(tup)->steal_unmark();
    }

    queue_flag::release_candidates(
        candidates, sz,
        [](int array_id, int chunk_index) -> auto& { return Proxy<T>::candidate_flag_row(array_id)[chunk_index]; },
        [](int array_id, int chunk_index) { Proxy<T>::clear_candidate_flag(array_id, chunk_index); });

    if (trigger_proxy)
    {
        // Re-queue the writer's chunk only into the list of ITS array's second
        // value. zero_or_value::Proxy::perform_compression runs the pass of every key of the
        // rank with the same writer: queued under another array's key, the
        // chunk could be compressed to the OTHER array's constant, and its own
        // array, which only recognises its own constant, would then write into
        // that shared block, changing every chunk compressed to it.
        if (trigger_proxy->is_not_constant() && same_value(trigger_proxy->second_value_, second_value))
        {
            trigger_proxy->queue_as_candidate(candidates);
        }

        trigger_proxy->compression_mgr.template finish<Proxy<T>>();
    }

    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(saved_sz);
    }
}

// make_block_compression: binds the non-bool scan and clear callables to the shared sweep.
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::make_block_compression(int              thr_rank,
                                                                                     const ArrayInfo& array_info,
                                                                                     Proxy<T>*        trigger_proxy)
{
    if constexpr (is_not_bool)
    {
        const InT<T> second_value = array_info.second_value; // the caller's record, alive for the call

        const auto lbd_clear_func = [thr_rank, &array_info](auto* chunk_t, int clear_type)
        { chunk_t->compress_to_constant(clear_type, array_info.second_index, thr_rank); };

        make_block_compression_impl(
            thr_rank, second_value, trigger_proxy,
            [thr_rank, &array_info](auto& compressible_to_first, auto& compressible_to_second)
            { Derived::classify_rank_candidates(thr_rank, compressible_to_first, compressible_to_second, array_info); },
            lbd_clear_func);
    }
    else
    {
        static_assert(false, "make_block_compression(thr, array_info, proxy) is for non-bool elements: "
                             "use make_block_compression_bool()");
    }
}

// make_block_compression_bool: the same binding for bool (second value `true`, no index).
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::make_block_compression_bool(int       thr_rank,
                                                                                          Proxy<T>* trigger_proxy)
{
    if constexpr (is_bool)
    {
        const auto lbd_clear_func = [thr_rank](auto* chunk_t, int clear_type)
        { chunk_t->compress_to_constant_bool(clear_type, thr_rank); };

        make_block_compression_impl(
            thr_rank, true, trigger_proxy, [thr_rank](auto& compressible_to_first, auto& compressible_to_second)
            { Derived::classify_rank_candidates_bool(thr_rank, compressible_to_first, compressible_to_second); },
            lbd_clear_func);
    }
    else
    {
        static_assert(
            false,
            "make_block_compression_bool() is for bool elements: use make_block_compression(thr, array_info, proxy)");
    }
}

// make_block_compression, thread-only overload: one sweep per second value this rank has
// queued. Passes nullptr as the proxy: no handshake and no proxy-size pin.
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::make_block_compression(int thr_rank)
{
    if constexpr (is_not_bool)
    {
        const auto& ml = Manager::zero_or_value_candidates_map_thr[thr_rank];

        for (auto& elm : ml)
        {
            const InT<T> second_val = elm.first; // the map key, by reference when T is large
            const auto   it         = Manager::zero_or_value_candidates_map_thr[thr_rank].find(second_val);
            if (it == Manager::zero_or_value_candidates_map_thr[thr_rank].end())
            {
                continue;
            }
            const auto* vec_tuple_p = it->second.get();

            if (vec_tuple_p)
            {
                // The map keeps a slot per second value ever declared; its arrays may
                // all be gone: no info tuple, skip.
                const auto* array_info = Proxy<T>::array_registry->find_array_info(second_val);
                if (array_info == nullptr)
                {
                    continue;
                }
                make_block_compression(thr_rank, *array_info, nullptr);
            }
        }
    }
    else
    {
        if (no_candidates())
        {
            return;
        }

        const auto it = Manager::zero_or_value_candidates_map_thr[thr_rank].find(true);
        if (it == Manager::zero_or_value_candidates_map_thr[thr_rank].end())
        {
            return;
        }

        const auto* vec_tuple_p = it->second.get();

        if (vec_tuple_p)
        {
            make_block_compression_bool(thr_rank, nullptr);
        }
    }
}

// ---------------------------------------------------------------------------
// zero_or_value::ChunkThreadPolicy<T, Derived, true>: materialise and clear, threaded mode.
// ---------------------------------------------------------------------------

/**
 * @brief Shared body of create_value() and create_value_bool(): allocate, fill, publish.
 *
 * @tparam IsBoolCas true to publish with compare_and_swap_bool, false with the
 *                   indexed compare_and_swap.
 * @tparam InitFn    callable `(T*)` pre-filling the freshly allocated block.
 * @param thr_rank             Rank whose allocator provides the buffer.
 * @param init_func            Pre-fill applied before publication.
 * @param second_index                  Index of the array's second value; unused when
 *                             @p IsBoolCas (bool has no index).
 * @param need_set_second_value Which constant the block was filled with.
 *
 * @warning The CAS exists only on the fast-block-compression policy, so the lambda
 *          naming it must stay INSIDE the `if constexpr` branch below. Passed in from
 *          the call site it does NOT compile in a serial build: FastCompPolicy is a
 *          concrete type, so the name is looked up eagerly.
 */
template <typename T, typename Derived, bool Enabled>
template <bool IsBoolCas, typename InitFn>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::create_value_impl(
    this Derived&         self,
    int                   thr_rank,
    InitFn&&              init_func,
    [[maybe_unused]] int  second_index,
    [[maybe_unused]] bool need_set_second_value) noexcept
{
    T* const values_loc = self.Base::allocate_chunk_internal(thr_rank, std::forward<InitFn>(init_func));

    if constexpr (chunk_config::use_fast_block_compression)
    {
        self.Base::apply_cas_or_reclaim(values_loc, thr_rank,
                                        [&self, second_index, need_set_second_value](T* const_ptr)
                                        {
                                            if constexpr (IsBoolCas)
                                            {
                                                (void)second_index; // only the non-bool CAS takes the index
                                                return self.compare_and_swap_bool(const_ptr, need_set_second_value);
                                            }
                                            else
                                            {
                                                // Propagate the observed state to the CAS so it refuses a
                                                // wrong-side transition after a first_value <-> second_value race.
                                                return self.compare_and_swap(const_ptr, second_index,
                                                                             need_set_second_value);
                                            }
                                        });
    }
    else
    {
        // apply_cas_or_reclaim takes its non-CAS branch in this mode anyway.
        self.Base::apply_cas_or_reclaim(values_loc, thr_rank, [](T*) { return false; });
    }
}

/**
 * @brief Materialises this chunk: allocate a buffer, fill it, publish it by CAS.
 *
 * Filled BEFORE publication by a single CAS: a reader sees the old constant or the
 * finished buffer. The CAS is told which constant it replaces; the loser recycles its
 * buffer (apply_cas_or_reclaim()). A serial build has no CAS.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::create_value(this Derived&    self,
                                                                         bool             need_set_second_value,
                                                                         const ArrayInfo& array_info,
                                                                         int              thr_rank) noexcept
{
    if constexpr (is_not_bool)
    {
        self.template create_value_impl</*IsBoolCas=*/false>(
            thr_rank,
            [need_set_second_value, &array_info](T* ptr)
            {
                if (!need_set_second_value)
                {
                    Base::init_block(ptr);
                }
                else
                {
                    BaseSpec::init_block_2nd_value(ptr, array_info);
                }
            },
            array_info.second_index, need_set_second_value);
    }
    else
    {
        static_assert(false, "create_value(bool, array_info, thr) is for non-bool elements: use create_value_bool()");
    }
}

/**
 * @brief Materialises a `bool` chunk.
 *
 * Same allocate-fill-CAS shape as create_value(), with no index to carry.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::create_value_bool(this Derived& self,
                                                                              bool          need_set_second_value,
                                                                              int           thr_rank) noexcept
{
    self.template create_value_impl</*IsBoolCas=*/true>(
        thr_rank,
        [need_set_second_value](T* ptr)
        {
            if (!need_set_second_value)
            {
                Base::init_block(ptr);
            }
            else
            {
                BaseSpec::init_block_2nd_value(ptr);
            }
        },
        /*second_index=*/0, need_set_second_value);
}

// ---------------------------------------------------------------------------
// zero_or_value::ChunkThreadPolicy<T, Derived, false>: materialise and clear, serial mode.
// ---------------------------------------------------------------------------

/**
 * @brief Materialises this chunk (serial build): allocate, fill, assign.
 *
 * No CAS. It also resets the per-chunk element counter (`use_compression_with_counter`).
 *
 * @tparam Init2ndFn callable `(T*)` filling the block with the second value.
 * @param need_set_second_value True to pre-fill with the second value, false for first_value.
 * @param init_2nd              The second-value fill, applied when the flag is set.
 */
template <typename T, typename Derived>
template <typename Init2ndFn>
void zero_or_value::ChunkThreadPolicy<T, Derived, false>::create_value_serial_impl(this Derived& self,
                                                                                   bool          need_set_second_value,
                                                                                   Init2ndFn&&   init_2nd) noexcept
{
    const auto init_func = [&self, need_set_second_value, &init_2nd](T* ptr)
    {
        // The reset is CROSSED on purpose: filling with one constant invalidates the
        // count of the OTHER one.
        if (!need_set_second_value)
        {
            Base::init_block(ptr);
            self.reset_n_val_eq_second_value();
        }
        else
        {
            init_2nd(ptr);
            self.reset_n_val_eq_first_value();
        }
    };

    self.values_ = self.Base::allocate_chunk_internal(0, init_func);
}

template <typename T, typename Derived>
void zero_or_value::ChunkThreadPolicy<T, Derived, false>::create_value(this Derived&    self,
                                                                       bool             need_set_second_value,
                                                                       const ArrayInfo& array_info) noexcept
{
    if constexpr (is_not_bool)
    {
        self.create_value_serial_impl(need_set_second_value,
                                      [&array_info](T* ptr) { BaseSpec::init_block_2nd_value(ptr, array_info); });
    }
    else
    {
        static_assert(false, "create_value(bool, array_info) is for non-bool elements: use create_value_bool()");
    }
}

/**
 * @brief Materialises a `bool` chunk (serial build).
 */
template <typename T, typename Derived>
void zero_or_value::ChunkThreadPolicy<T, Derived, false>::create_value_bool(this Derived& self,
                                                                            bool need_set_second_value) noexcept
{
    if constexpr (is_bool)
    {
        self.create_value_serial_impl(need_set_second_value, [](T* ptr) { BaseSpec::init_block_2nd_value(ptr); });
    }
    else
    {
        static_assert(false, "create_value_bool() is for bool elements: use create_value(bool, array_info)");
    }
}

template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::release_buffer(this Derived& self,
                                                                           int           second_index,
                                                                           int           thr_rank)
{
    // CHUNK_STATS: a release, not a compression, but the bytes leave the live figure.
    // The CAS cannot lose (the refill source is quiescent); the buffer is routed by the
    // ambient geometry (the caller's: the old one) and the slab's owner key.
    if constexpr (chunk_config::stats)
    {
        add_chunk_released<Derived>(1, chunk_buffer_bytes<Derived, T>(alloc_chunk_count()));
    }
    self.Base::block_clear_common(0, second_index, thr_rank);
}

/**
 * @brief Releases this chunk's buffer and points it back at a constant.
 *
 * Every compression path funnels through here: the "block compressed" and
 * "bytes freed" statistics are counted here only.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::block_clear(this Derived&        self,
                                                                        int                  const_index,
                                                                        int                  second_index,
                                                                        [[maybe_unused]] int thr_rank)
{
    // CHUNK_STATS: one block released by a successful compression.
    inc_chunk_compress<Derived>();
    add_chunk_bytes_freed<Derived>(chunk_buffer_bytes<Derived, T>(alloc_chunk_count()));
    self.Base::block_clear_common(const_index, second_index, thr_rank);
}

/// Serial build: frees the buffer outright instead of parking it in a rank
/// pool, and resets the per-chunk element counters. The rank argument is
/// unused (documented with the declaration).
template <typename T, typename Derived>
void zero_or_value::ChunkThreadPolicy<T, Derived, false>::block_clear(this Derived& self,
                                                                      int           const_index,
                                                                      int           second_index,
                                                                      int /*thr_rank*/)
{
    // CHUNK_STATS: as the threaded block_clear above.
    inc_chunk_compress<Derived>();
    add_chunk_bytes_freed<Derived>(chunk_buffer_bytes<Derived, T>(alloc_chunk_count()));
    self.Base::free_values(self.values_);

    self.init_values_const_val(const_index, second_index);
    if constexpr (chunk_config::use_compression_with_counter)
    {
        self.reset_n_val_eq_value();
    }
}

/**
 * @brief Bool twin of compress_to_constant(): no second-value index to pass.
 */
template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::compress_to_constant_bool(this Derived& self,
                                                                                      int           const_index,
                                                                                      int           thr_rank)
{
    if constexpr (is_bool)
    {
        self.Base::check_not_constant_before_clear(const_index, std::nullopt);
        self.block_clear(const_index, 0, thr_rank);
    }
}

/**
 * @brief Compresses this chunk to the named constant (serial build).
 *
 * Does NOT go through block_clear(): own statistics, and it resets the element
 * counter of the adopted constant.
 *
 * @pre The chunk is materialised (debug-only assertion).
 */
template <typename T, typename Derived>
void zero_or_value::ChunkThreadPolicy<T, Derived, false>::compress_to_constant(this Derived& self,
                                                                               int           const_index,
                                                                               int           second_index)
{
    // Debug-only check: bool has no index.
    if constexpr (is_bool)
    {
        self.Base::debug_check_written();
    }
    else
    {
        self.Base::debug_check_written(second_index);
    }

    // CHUNK_STATS: counted here, this path bypasses block_clear.
    inc_chunk_compress<Derived>();
    add_chunk_bytes_freed<Derived>(chunk_buffer_bytes<Derived, T>(alloc_chunk_count()));

    self.Base::free_values(self.values_);

    if (const_index == 0)
    {
        self.reset_n_val_eq_first_value();
    }
    else
    {
        self.reset_n_val_eq_second_value();
    }

    if constexpr (is_bool)
    {
        self.init_values_const_val_bool(const_index);
    }
    else
    {
        self.init_values_const_val(const_index, second_index);
    }
}

// compress_to_constant(const_index, second_index), which supplies the thread rank, is
// defined in-class on each zero_or_value::ChunkThreadPolicy specialisation.

// ---------------------------------------------------------------------------
// zero_or_value::ChunkSpec<T>
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] T* zero_or_value::ChunkSpec<T>::second_value_ptr(int second_index) noexcept
{
    // An array with no second value (chunk_config::no_second_value_index)
    // has no block: nullptr, which no chunk's `values` ever equals.
    if (second_index < 0)
    {
        return nullptr;
    }
    if constexpr (build_config::any_check)
    {
        if (static_cast<size_t>(second_index) >= second_value_buffers->size()) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("[chunk] suspect second_value_ptr<{}>: second_index={} size={}", typeid(T).name(),
                                   second_index, second_value_buffers->size());
            return nullptr;
        }
    }

    T* const ret = (*second_value_buffers)[second_index];
    CHUNK_CHECK_VALUES_PTR(ret, "second_value_ptr");
    return ret;
}

// Out of Doxygen, as is_any_second_value() below.
/// @cond
template <typename T>
[[nodiscard]] T* zero_or_value::ChunkSpec<T>::map_second_value_block(InT<T> value)
{
    // Two arrays of T may be built at once. Function-local and trivially destructible:
    // safe from a global array's teardown.
    static std::mutex      map_mutex;
    const std::scoped_lock lk(map_mutex);

    static const auto  page              = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    static const auto  stride            = (const_buffer_size * sizeof(T) + page - 1) / page * page;
    constexpr auto     reservation_bytes = std::size_t{2} << 20U;
    static const auto  per_reservation   = stride < reservation_bytes ? reservation_bytes / stride : std::size_t{1};
    static std::byte*  reservation       = nullptr;
    static std::size_t carved            = 0;

    if (reservation == nullptr || carved == per_reservation)
    {
        // PROT_NONE: only the blocks carved below are backed. The previous reservation
        // is never unmapped (chunks hold its addresses).
        void* const raw =
            mmap(nullptr, per_reservation * stride, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("[second_value] cannot reserve {} bytes for the second-value blocks: {}",
                                   per_reservation * stride, std::strerror(errno));
        }
        reservation = static_cast<std::byte*>(raw);
        carved      = 0;
    }
    std::byte* const block = reservation + (carved * stride);
    if (mprotect(block, stride, PROT_READ | PROT_WRITE) != 0) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("[second_value] cannot open a second-value block for its fill: {}",
                               std::strerror(errno));
    }
    // Constructed in raw mapped memory (T is trivially copyable).
    auto* const values = reinterpret_cast<T*>(block);
    std::uninitialized_fill_n(values, const_buffer_size, value);
    if (mprotect(block, stride, PROT_READ) != 0) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("[second_value] cannot make a second-value block read-only: {}", std::strerror(errno));
    }
    ++carved;
    return values;
}
/// @endcond

// Out of Doxygen: it ties this definition to the bool ChunkSpec<T> specialisation, which has
// no such member; the documentation is on the declaration (zero_or_value_chunk.h).
/// @cond
template <typename T>
[[nodiscard]] bool zero_or_value::ChunkSpec<T>::is_any_second_value(const T* vals) noexcept
{
    const auto n_second_values = static_cast<int>(second_value_buffers->size());
    for (int i = 0; i < n_second_values; ++i)
    {
        if (vals == second_value_ptr(i))
        {
            return true;
        }
    }
    return false;
}
/// @endcond

template <typename T>
    requires is_bool_like_v<T>
void zero_or_value::ChunkSpec<T>::init_block_2nd_value(T* values_loc)
{
    if constexpr (is_packed_bit_v<T>)
    {
        bits::fill_bits(internal::as_words(values_loc), alloc_chunk_count(), true);
    }
    else
    {
        std::fill_n(values_loc, alloc_chunk_count(), true);
    }
}

// ---------------------------------------------------------------------------
// zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>
// ---------------------------------------------------------------------------

template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::create_value(this Derived&    self,
                                                                         bool             need_set_second_value,
                                                                         const ArrayInfo& array_info) noexcept
{
    if constexpr (is_not_bool)
    {
        self.create_value(need_set_second_value, array_info, get_thr_rank_fast());
    }
    else
    {
        static_assert(false, "create_value(bool, array_info) is for non-bool elements: use create_value_bool()");
    }
}

template <typename T, typename Derived, bool Enabled>
void zero_or_value::ChunkThreadPolicy<T, Derived, Enabled>::create_value_bool(this Derived& self,
                                                                              bool need_set_second_value) noexcept
{
    if constexpr (is_bool)
    {
        self.create_value_bool(need_set_second_value, get_thr_rank_fast());
    }
    else
    {
        static_assert(false, "create_value_bool() is for bool elements: use create_value(bool, array_info)");
    }
}

// ---------------------------------------------------------------------------
// zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>
// ---------------------------------------------------------------------------

template <typename T, typename Derived, bool Enabled>
bool zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::has_queued(T second_value, int max_thr)
{
    if (no_candidates())
    {
        return false;
    }

    for (int thr_rank = 0; thr_rank < max_thr; ++thr_rank)
    {
        auto&      map_thr = Manager::zero_or_value_candidates_map_thr[thr_rank];
        const auto it      = map_thr.find(second_value);
        if (it != map_thr.end() && !it->second->empty())
        {
            return true;
        }
    }
    return false;
}

template <typename T, typename Derived, bool Enabled>
[[nodiscard]] bool
zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compare_and_swap(this Derived& self,
                                                                          T*            values_loc,
                                                                          int           second_index,
                                                                          bool          expected_second_value) noexcept
{
    if constexpr (is_not_bool)
    {
        // One CAS against the precise expected pointer: two CAS combined with && could
        // succeed on the wrong side after a first_value <-> second_value race.
        T* const expected = expected_second_value ? BaseSpec::second_value_ptr(second_index) : Base::first_value_ptr();
        return self.Base::compare_and_swap_gen(values_loc, expected);
    }
    else
    {
        static_assert(
            false,
            "compare_and_swap(values_loc, second_index, ...) is for non-bool elements: use compare_and_swap_bool()");
    }
}

template <typename T, typename Derived, bool Enabled>
[[nodiscard]] bool
zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::compare_and_swap_bool(this Derived& self,
                                                                               T*            values_loc,
                                                                               bool expected_second_value) noexcept
{
    if constexpr (is_bool)
    {
        T* const expected = expected_second_value ? BaseSpec::second_value_ptr() : Base::first_value_ptr();
        return self.Base::compare_and_swap_gen(values_loc, expected);
    }
    else
    {
        static_assert(
            false, "compare_and_swap_bool() is for bool elements: use compare_and_swap(values_loc, second_index, ...)");
    }
}

template <typename T, typename Derived, bool Enabled>
CandidateList<zero_or_value::Chunk, T>&
zero_or_value::ChunkFastCompPolicy<T, Derived, Enabled>::candidates_of_thread(int thr, InT<T> second_value) noexcept
{
    // find(), not operator[]: see zero_or_value::Proxy::candidates_of_thread.
    auto&      lists_by_value = Manager::zero_or_value_candidates_map_thr[thr];
    const auto it             = lists_by_value.find(second_value);
    if (it == lists_by_value.end() || it->second == nullptr) [[unlikely]]
    {
        zero_or_value_missing_candidate_list(thr);
    }
    return *it->second;
}

// ---------------------------------------------------------------------------
// zero_or_value::Chunk<T>
// ---------------------------------------------------------------------------

template <typename T>
zero_or_value::Chunk<T>::Chunk(const Chunk& other) : CounterPolicy(other)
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
void zero_or_value::Chunk<T>::init_after_constructor()
{
    if constexpr (is_not_bool)
    {
        init_to_first_value();
    }
    else
    {
        init_values_const_val_bool(0);
    }
}

template <typename T>
void zero_or_value::Chunk<T>::init_values_const_val(int const_index, int second_index)
{
    if (const_index == 0)
    {
        values_ = Base::first_value_ptr();
    }
    else
    {
        if constexpr (is_not_bool)
        {
            values_ = BaseSpec::second_value_ptr(second_index);
        }
        else
        {
            static_assert(
                false,
                "Logic Error: init_values_const_val is for non-bool elements: use init_values_const_val_bool instead.");
        }
    }
}

template <typename T>
void zero_or_value::Chunk<T>::init_values_const_val_bool(int const_index)
{
    if constexpr (is_bool)
    {
        values_ = const_index == 0 ? Base::first_value_ptr() : BaseSpec::second_value_ptr();
    }
    else
    {
        static_assert(false, "Logic Error: init_values_const_val_bool called on a non-boolean chunk type.");
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::written() const
    requires is_bool_like_v<T>
{
    return values_ != Base::first_value_ptr() && is_not_second_value();
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::owns_live_buffer() const noexcept
{
    const T* vals = Base::values_load();
    if (vals == Base::first_value_ptr())
    {
        return false;
    }
    if constexpr (is_bool)
    {
        return !BaseSpec::is_second_value(vals);
    }
    else
    {
        return !BaseSpec::is_any_second_value(vals);
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::written(int second_index) const
{
    if constexpr (is_not_bool)
    {
        return values_ != Base::first_value_ptr() && is_not_second_value(second_index);
    }
    else
    {
        static_assert(false, "Logic Error: written(int second_index) called on a boolean chunk. Boolean "
                             "chunks use a single shared second value, use written() instead.");
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::is_second_value(int second_index) const noexcept
{
    if constexpr (is_not_bool)
    {
        return values_ == BaseSpec::second_value_ptr(second_index);
    }
    else
    {
        static_assert(false, "Logic Error: is_second_value(int second_index) called on a boolean chunk. Boolean "
                             "chunks do not use indexed constants.");
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::is_second_value() const noexcept
{
    if constexpr (is_bool)
    {
        return values_ == BaseSpec::second_value_ptr();
    }
    else
    {
        static_assert(false, "Logic Error: is_second_value() called on a non-boolean chunk. Non-bool types require an "
                             "index (int second_index).");
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::is_not_second_value(int second_index) const noexcept
{
    if constexpr (is_not_bool)
    {
        return !is_second_value(second_index);
    }
    else
    {
        static_assert(false, "Logic Error: is_not_second_value(int second_index) called on a boolean chunk.");
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::is_not_second_value() const noexcept
{
    if constexpr (is_bool)
    {
        return !is_second_value();
    }
    else
    {
        static_assert(false, "Logic Error: is_not_second_value() called on a non-boolean chunk.");
    }
}

template <typename T>
bool zero_or_value::Chunk<T>::alloc_from_second_value(const ArrayInfo& array_info) const noexcept
{
    if constexpr (is_not_bool)
    {
        return !Base::is_first_value() && is_second_value(array_info.second_index);
    }
    else
    {
        return !Base::is_first_value() && is_second_value();
    }
}

template <typename T>
void zero_or_value::Chunk<T>::alloc_set_counter([[maybe_unused]] bool from_second) noexcept
{
    if constexpr (chunk_config::use_compression_with_counter)
    {
        const auto full = static_cast<CounterValueT>(thread_chunk_size());
        if (from_second)
        {
            this->set_n_val_eq_second_value(full);
        }
        else
        {
            this->set_n_val_eq_first_value(full);
        }
    }
}

template <typename T>
void zero_or_value::Chunk<T>::alloc_chunk(const ArrayInfo& array_info)
{
    if (is_constant(array_info.second_index))
    {
        // Fill from the constant the chunk holds, first or second.
        const bool from_second = alloc_from_second_value(array_info);
        // bool has its own materialiser.
        if constexpr (is_not_bool)
        {
            create_value(from_second, array_info);
        }
        else
        {
            create_value_bool(from_second);
        }
        alloc_set_counter(from_second);
    }
}

template <typename T>
void zero_or_value::Chunk<T>::alloc_chunk(const ArrayInfo& array_info, [[maybe_unused]] int thr_rank)
{
    if (is_constant(array_info.second_index))
    {
        if constexpr (chunk_config::stats)
        {
            inc_chunk_write<ChunkType>();
        }

        const bool from_second = alloc_from_second_value(array_info);
        if constexpr (build_config::threaded)
        {
            if constexpr (is_not_bool)
            {
                create_value(from_second, array_info, thr_rank);
            }
            else
            {
                create_value_bool(from_second, thr_rank);
            }
        }
        else
        {
            if constexpr (is_not_bool)
            {
                create_value(from_second, array_info);
            }
            else
            {
                create_value_bool(from_second);
            }
            alloc_set_counter(from_second);
        }
    }
}

template <typename T>
void zero_or_value::Chunk<T>::values_store(T* ptr) noexcept
{
    if constexpr (build_config::threaded)
    {
        values_.store(ptr, std::memory_order_release);
    }
    else
    {
        values_ = ptr;
    }
}

template <typename T>
[[nodiscard]] T* zero_or_value::Chunk<T>::try_mark_const_and_get_old(this auto& self, int const_index, int second_index)
{
    T* const old = self.Base::values_load();
    if constexpr (is_bool)
    {
        if (old == Base::first_value_ptr() || BaseSpec::is_second_value(old)) [[unlikely]]
        {
            return nullptr;
        }
    }
    else
    {
        if (old == Base::first_value_ptr() || self.BaseSpec::is_second_value(old, second_index)) [[unlikely]]
        {
            return nullptr;
        }
        // Guard only: the scans never file such a chunk under the second constant.
        if (const_index != 0 && second_index < 0) [[unlikely]]
        {
            if constexpr (build_config::any_check)
            {
                CHUNK_INVARIANT_FAILED("[chunk] compress to second_value on an array with no second value");
            }
            return nullptr;
        }
    }

    T* expected = old;
    T* new_ptr  = nullptr;

    if (const_index == 0)
    {
        new_ptr = Base::first_value_ptr();
    }
    else
    {
        if constexpr (is_bool)
        {
            new_ptr = BaseSpec::second_value_ptr();
        }
        else
        {
            new_ptr = BaseSpec::second_value_ptr(second_index);
        }
    }

    // Only the thread whose CAS replaces 'old' by 'new_ptr' may free/recycle the old block.
    CHUNK_CHECK_VALUES_PTR_C(new_ptr, "try_mark.new_ptr", &self);
    if (!self.values_.compare_exchange_strong(expected, new_ptr, std::memory_order_acq_rel, std::memory_order_acquire))
        [[unlikely]]
    {
        // Another thread changed 'values': free nothing.
        return nullptr;
    }

    // Unique transition to a constant: the caller frees/recycles the old pointer.
    return old;
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::is_constant() const noexcept
{
    if constexpr (is_bool)
    {
        return Base::is_first_value() || is_second_value();
    }
    else
    {
        static_assert(false, "Logic Error: is_constant() without index called on a non-boolean chunk.");
    }
}

template <typename T>
[[nodiscard]] bool zero_or_value::Chunk<T>::is_constant(int second_index) const noexcept
{
    if constexpr (is_not_bool)
    {
        return Base::is_first_value() || BaseSpec::is_second_value(values_, second_index);
    }
    else
    {
        return Base::is_first_value() || BaseSpec::is_second_value(values_);
    }
}

} // end namespace shrink_array
