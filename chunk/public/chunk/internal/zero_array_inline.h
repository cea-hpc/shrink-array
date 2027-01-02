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

#include <algorithm> // std::fill_n, std::count_if (resize: the tail past the new size)
#include <array>     // std::array (the residual's sample)
#include <cstdint>   // std::int64_t
#include <ostream>   // print_compression_stats(std::ostream&)
#include <vector>    // std::vector

#include "chunk/internal/type_state_registry.h"         // ensure_manager's body (array_chunk_base calls it)
#include "chunk/zero_array.h"                           // zero::Array, the class these bodies belong to
#include "chunk/internal/chunk_stats.h"                 // inc_chunk_* (CHUNK_STATS)
#include "chunk/internal/chunk_stats_printer.h"         // print_formatted_chunk_stats
#include "chunk/internal/type_state.h"                  // TypeState, through Manager: candidate lists, counts
#include "chunk/internal/phase_hooks.h"                 // compress_all
#include "chunk/internal/pmp_chunk.h"                   // CHUNK_PMP_*, pmp::parallel_sum
#include "chunk/internal/pool_ledger.h"                 // CHUNK_LEDGER_PARK / DISCARD
#include "chunk/internal/type_name.h"                   // type_name<T>
#include "chunk/config.h"                               // build_config::chunk_dynamic, chunk_config::stats
#include "chunk/internal/invariant_check.h"             // CHUNK_INVARIANT_FAILED
#include "chunk/internal/chunk_index_sample.h"          // chunk_index_sample (the residual's sample)
#include "chunk/log.h"                                  // CHUNK_LOG_ALWAYS
#include "chunk/internal/chunk_size_policy.h"           // set_thread_chunk_size
#include "chunk/internal/concept_array_chunk_element.h" // ArrayChunkElement
#include "chunk/internal/parallel_storage_init.h"       // for_each_chunk, resize_unfilled
#include "chunk/internal/cold_path_lock.h"              // ColdPathLock: construction, teardown, resize
#include "chunk/internal/exclusive_step.h"              // ExclusiveStep: no write may overlap (check builds)
#include "chunk/internal/teardown_probe.h"              // teardown_probe (rechunk=debug: the tmp teardown split)
#include "chunk/internal/teardown_park.h"               // park_live_chunks (the park step)
#include "chunk/internal/same_value.h"                  // same_value

namespace shrink_array
{

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::rebuild_storage(IntType sz)
{
    if (!sz)
    {
        return;
    }
    if (!this->size_policy_.size())
    {
        CHUNK_INVARIANT_FAILED("create({} elements): the chunk size is 0 (no geometry set)", sz);
    }
    this->resize_storage(sz, [this](int /*old_count*/, int count) { size_chunk_tables(count); });

    // A team of its own outside a region; the calling thread inside one
    // (an orphaned `omp for` would initialise 1/N of an array created by
    // each thread, and hang one created under `omp single`).
    parallel_storage_init::for_each_chunk(chunk_count_,
                                          [this](int i) { this->construct_chunk(i).init_values_const_val(); });
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::size_chunk_tables(int chunk_count)
{
    if constexpr (chunk_config::use_fast_block_compression)
    {
        Proxy<T>::resize_chunk_tables(this->array_id_, chunk_count);
    }
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::print_compression_stats(std::ostream& os) const
{
    if (chunk_count_ == 0)
    {
        return;
    }

    const auto& registry = *Proxy<T>::array_registry;
    const int   array_id = registry.get_array_id(this->registry_key());

    // Read before the clear() drain mutates state. Not written() = compressed
    // to first_value. A written() chunk is also classified by CONTENT (as in
    // zero_or_value/zero_any): whether the deferred compression caught it depends on
    // the thread count, so counting by content makes still@exit a function of
    // the data alone.
    //
    // Cross-variant probe: a block constant to another value than first_value
    // stays materialised here but a zero_or_value/zero_any would have compressed it;
    // the same scan counts those. O(materialised * chunk_size), once, shared
    // over a team (never nested in a caller's region, not for a few chunks).
    const auto csz = static_cast<unsigned int>(this->size_policy_.size());

    // acc[0]: compressed (or compressible to first_value), acc[1]: would be type-2.
    const auto counts = pmp::parallel_sum<int, 2>(
        0, chunk_count_, pmp::Options{.use_team = !CHUNK_PMP_IN_PARALLEL_REGION && chunk_count_ > 500},
        [&](int j, auto& acc)
        {
            const auto& ck = chunk_list_[j];
            if (!ck.written())
            {
                ++acc[0]; // collapsed to first_value
                return;
            }
            // Materialised: is it constant to a single value?
            const auto v0 = ck.constant_value(csz);
            if (!v0)
            {
                return;
            }
            if (same_value(*v0, Chunk<T>::first_value))
            {
                ++acc[0]; // compressible now; the drain just had not caught it yet
            }
            else
            {
                ++acc[1]; // a second constant: zero_or_value/zero_any material
            }
        });
    const int n_compressed  = counts[0];
    const int n_would_be_t2 = counts[1];

    // Plain Chunk has no type-2 (n_t1 = 0).
    if constexpr (chunk_config::stats)
    {
        add_chunk_still_compressed_at_exit<Chunk<T>>(n_compressed);
        // Dyn-only end-of-life size distribution (see chunk_stats.h).
        record_chunk_size_at_exit<Chunk<T>>(static_cast<unsigned int>(this->size_policy_.size()));
    }
    print_formatted_chunk_stats(os, array_id, this->debug_name(), type_name<T>(), n_compressed, chunk_count_,
                                /*n_t1=*/0, "zero",
                                /*n_cross=*/n_would_be_t2, /*cross_name=*/"zero_or_value");
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::clear()
{
    this->invalidate_proxies();
    // Per-array compression stats, read BEFORE the drain below mutates state.
    // Only when it is read -- the line (CHUNK_LOG=compress=info) or the counters
    // of a CHUNK_STATS build: the census scans every materialised chunk.
    if (this->exit_census_ && (chunk_config::stats || exit_census_shown()))
    {
        exit_census([this](std::ostream& os) { print_compression_stats(os); });
    }

    clear_core();
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::clear_core()
{
    const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
    // Pin the ambient size to THIS array's geometry before the sweep:
    // get_chunk_allocator() routes on thread_chunk_size(), not on the buffer, so
    // a size left by another array would send these buffers to the wrong
    // allocator. See zero_or_value::Array::clear_core().
    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(static_cast<unsigned int>(this->size_policy_.size()));
    }

    // Drain deferred writes before chunk_list_ is freed. force: the pending-op
    // counter can read 0 while ops are queued (array_chunk_parallel_common_inline.h),
    // so a point that frees chunks must not trust it.
    // Inside a region, a work array of this thread's: this rank's structures only.
    const int                               array_id = Proxy<T>::array_registry->get_array_id(this->registry_key());
    const bool                              own_rank = this->teardown_on_own_rank(array_id);
    const internal::ExclusiveStep<Chunk<T>> exclusive_step(
        own_rank ? nullptr : "the destruction or clear() of an array several ranks have used");
    // rechunk=debug, tmp teardown only (armed by rechunk_to): the split's marks
    // (teardown_probe.h; the same steps as zero_any::ArrayImpl::clear_core()).
    auto& probe = internal::teardown_probe();
    probe.mark(internal::TeardownStep::entry);
    this->flush_pending_deferred_ops(/*force=*/true, own_rank);
    probe.mark(internal::TeardownStep::flush);

    // Remove this array's queued candidates before its chunks are freed: they
    // would dangle for the next make_block_compression, and rechunk_to relies on
    // it to keep foreign-geometry chunks out of the shared list.
    if constexpr (chunk_config::use_fast_block_compression)
    {
        Manager::remove_from_zero_candidates_by_array_id(array_id, own_rank);
    }
    probe.mark(internal::TeardownStep::candidates);

    if (!chunk_count_)
    {
        this->set_element_count(0);
        chunk_list_.clear();
        return;
    }

    // Give this array's chunks back to the manager's count (as zero_or_value::Array /
    // zero_any do): the compression threshold (total_chunk_create / (factor_div *
    // threads)) must track the chunks alive, not every chunk ever created --
    // otherwise it climbs by orders of magnitude, compressions become rare and
    // buffers stop returning to the reuse lists. Balances resize_storage()'s
    // increment, that of rechunk_to()'s temporary included.
    Manager::dec_total_chunk_create(chunk_count_);
    // And recompute what derives from the total, as resize_storage() does: a
    // re-chunk would otherwise keep a threshold sized for the old geometry
    // (several times too large, a large throughput loss).
    Manager::compute_max_parked_buffers();
    Manager::compute_size_max_number_of_chunk_to_check_compress();
    probe.mark(internal::TeardownStep::terminal);

    if constexpr (build_config::threaded)
    {
        pmp::team(internal::teardown_team_options(chunk_count_),
                  [&](pmp::Team& team)
                  {
                      // init_values_const_val() frees nothing; written() then reports
                      // false, so every compress path short-circuits.
                      internal::park_live_chunks<T, internal::ParkedBuffer::zero_filled>(
                          team, chunk_list_, chunk_count_, this->size_policy_.size(), [](const Chunk<T>& chunk)
                          { return chunk.written(); }, [](Chunk<T>& chunk) { chunk.init_values_const_val(); });
                  });
        internal::rehome_after_team<Chunk<T>>(chunk_count_ > internal::teardown_team_min_chunks);
    }
    else
    {
        for (int j = 0; j < chunk_count_; ++j)
        {
            if (chunk_list_[j].written())
            {
                if constexpr (chunk_config::stats)
                {
                    inc_chunk_teardown_clear<Chunk<T>>();
                }
                // release_buffer: counted as teardown_clear above, not also as a
                // compression.
                chunk_list_[j].release_buffer();
            }
        }
    }
    this->set_element_count(0);
    probe.mark(internal::TeardownStep::park);

    this->release_chunk_list();

    chunk_count_ = 0;
    probe.mark(internal::TeardownStep::tables);

    // An array with its own allocator set: its memory goes back now, and the set with it
    // (not a re-chunk's old storage, retires_alloc_key_ false: rechunk_to() retires that one).
    this->drain_own_reuse_list(/*retire=*/this->retires_alloc_key_);
    probe.mark(internal::TeardownStep::key_drain);

    // The candidate flags (one byte per chunk): released now that the purge
    // at the top has run and the chunks are gone -- a re-chunk's old storage
    // dies under its own array_id, and the next array may take it.
    Proxy<T>::release_chunk_tables(this->array_id_);
    probe.mark(internal::TeardownStep::tables);
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::compress_int(pmp::Team& team, bool verbose)
{
    if (!verbose)
    {
        return; // a report nobody asked for
    }
    // Pin the ambient size to THIS array's geometry (see clear_core()).
    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(static_cast<unsigned int>(this->size_policy_.size()));
    }

    const int chunk_count0 = get_size_max_array_omp(chunk_count_, true);

    std::vector<int> ll;
    ll.reserve(chunk_count0);

    team.for_static<int>(
        0, chunk_count_,
        [&](int j)
        {
            const auto& chunk = chunk_list_[j];

            if (chunk.written())
            {
                // One compression attempt per materialised chunk: this sweep
                // bypasses compress(), which would otherwise count it.
                if constexpr (chunk_config::stats)
                {
                    inc_chunk_compress_attempt<Chunk<T>>();
                }

                if (chunk.is_constant_to(T{}, static_cast<unsigned int>(this->size_policy_.size())))
                {
                    ll.push_back(j);
                }
            }
        },
        pmp::nowait);

    const auto n = static_cast<int>(ll.size());

    // ── What this reports, and what it does NOT assert ───────────────────────
    // The chunks constant at zero and still materialised. NOT an invariant violation:
    // compression is incremental (a write only QUEUES its chunk), so a chunk written by
    // another thread inside a region, or queued meanwhile, waits for the next pass. Its SIZE
    // and TREND matter: a handful is normal, a large or growing count means the incremental
    // path is not keeping up. One line per thread (its share of the chunks), whatever
    // CHUNK_LOG says: the caller asked.
    if (n != 0)
    {
        std::array<char, 256> sample{};
        CHUNK_LOG_ALWAYS(
            compress,
            "residual zero::Array<{}, {}>: {} chunk(s) constant at zero, still materialised (awaiting the next "
            "compression pass): {}",
            type_name<T>(), type_name<IntType>(), n,
            internal::chunk_index_sample(sample, ll, static_cast<IntType>(this->size_policy_.size())));
    }
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::compress_unqueued(pmp::Team& team, bool verbose)
{
    const auto chunk_sz = static_cast<unsigned int>(this->size_policy_.size());
    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(chunk_sz); // the releases route on it (see clear_core())
    }
    [[maybe_unused]] const int rank     = get_thr_rank_fast();
    std::int64_t               n_folded = 0;
    team.for_static<int>(
        0, chunk_count_,
        [&](int j)
        {
            auto& chunk = chunk_list_[j];
            if (!chunk.written())
            {
                return;
            }
            if constexpr (chunk_config::use_fast_block_compression)
            {
                // Still queued: its pass will take it, and would release it twice.
                if (Proxy<T>::candidate_flag_row(this->array_id_)[j].load(std::memory_order_acquire) != 0)
                {
                    return;
                }
            }
            if constexpr (build_config::threaded)
            {
                chunk.compress(rank, chunk_sz);
            }
            else if (chunk.is_constant_to(T{}, chunk_sz))
            {
                if constexpr (chunk_config::stats)
                {
                    inc_chunk_compress_attempt<Chunk<T>>();
                }
                chunk.compress_and_release();
            }
            n_folded += chunk.written() ? 0 : 1;
        },
        pmp::nowait);
    if (n_folded != 0 && verbose)
    {
        CHUNK_LOG_ALWAYS(compress,
                         "zero::Array<{}, {}>: {} chunk(s) constant at zero that no write had queued, compressed",
                         type_name<T>(), type_name<IntType>(), n_folded);
    }
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::release_chunk_range(int first, int last)
{
    if (first >= last)
    {
        return;
    }
    // The release routes by the ambient geometry: pin it to this array's.
    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(static_cast<unsigned int>(this->size_policy_.size()));
    }

    if constexpr (build_config::threaded)
    {
        // A large shrink takes a team of its own, as clear_core()'s release
        // does: each thread zeroes and parks into ITS rank's reuse list of this
        // array's geometry. Inside a region, or for a few chunks, the calling
        // thread.
        const unsigned int my_sz = this->size_policy_.size();
        const bool         alone = !parallel_storage_init::use_own_team(static_cast<std::int64_t>(last) - first);
        parallel_storage_init::for_each_chunk_in(
            first, last, [my_sz, alone]() { return internal::BufferParker<Chunk<T>, T>(alone, my_sz); },
            [this, my_sz, first, last](int j, auto& parker)
            {
                if (chunk_list_[j].written())
                {
                    if constexpr (chunk_config::stats)
                    {
                        inc_chunk_teardown_clear<Chunk<T>>();
                        add_chunk_released<Chunk<T>>(1, chunk_buffer_bytes<Chunk<T>, T>(my_sz));
                    }
                    // As clear_core(): zero's reuse lists hold zeroed buffers.
                    T* const    values_loc = chunk_list_[j].values_;
                    constexpr T zero{};
                    std::uninitialized_fill_n(values_loc, my_sz, zero);
                    CHUNK_LEDGER_PARK(values_loc, "resize.shrink_park");
                    parker.park(values_loc, j - first, last - first);
                    chunk_list_[j].init_values_const_val();
                }
            });
        internal::rehome_after_team<Chunk<T>>(!alone);
    }
    else
    {
        for (int j = first; j < last; ++j)
        {
            if (chunk_list_[j].written())
            {
                if constexpr (chunk_config::stats)
                {
                    inc_chunk_teardown_clear<Chunk<T>>();
                }
                chunk_list_[j].release_buffer();
            }
        }
    }
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::resize(const IntType newsz)
{
    this->check_length(newsz, "resize");
    const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
    this->invalidate_proxies();

    // Drain the deferred ops on the CURRENT chunks before chunk_list_ and the
    // dirty bitset are reallocated: a queued op holds a reference to its chunk.
    // And BEFORE the compression pass (as SecondValueArrayBase::resize_common()): a
    // replayed write can queue its chunk again, and the realloc and
    // resize_chunk_tables() rely on the pass leaving the lists empty.
    // Inside a region, a work array of this thread's: its own rank's ops only.
    this->flush_deferred_ops_of_array();

    if constexpr (chunk_config::use_fast_block_compression)
    {
        this->drain_candidates(); // not make_block_compression(): resize() may run in a region
    }

    const IntType old_size = m_size_; // the stale-tail reset at the end
    const int     old_chunk_count =
        this->resize_storage(newsz, [this](int /*old_count*/, int count) { size_chunk_tables(count); });

    // The new chunks [old_chunk_count, chunk_count): a team of its own outside a
    // region, the calling thread inside one -- never an orphaned `omp for`
    // (it would construct only 1/N of a thread's own array).
    parallel_storage_init::for_each_chunk(chunk_count_ - old_chunk_count, [this, old_chunk_count](int k)
                                          { this->construct_chunk(old_chunk_count + k).init_values_const_val(); });

    // The regrown range [old_size, newsz) reads T{}, as std::vector's.
    this->reset_regrown_tail(old_size, newsz, old_chunk_count);

    // A shrink into the middle of a chunk: the elements past the new size go back to
    // zero in its buffer. The pass scans the whole chunk (a reuse list holds zeroed
    // buffers): left as they were, they would keep the chunk materialised whatever
    // its live elements hold. A sequential point for this array: its deferred ops are
    // flushed, its candidates drained, its proxies invalidated.
    if (newsz < old_size && newsz > 0)
    {
        const auto csz  = static_cast<IntType>(this->chunk_size());
        const auto kept = static_cast<unsigned int>(newsz % csz);
        if (auto& last = chunk_list_[chunk_count_ - 1]; kept != 0 && last.written())
        {
            T* const values = last.values_load();
            std::fill_n(values + kept, static_cast<unsigned int>(csz) - kept, T{});
            // Serial: the fill bypassed the zero count, and the write that brings it to the
            // chunk's size is what compresses.
            if constexpr (chunk_config::use_compression_with_counter)
            {
                const auto zeros = std::count_if(values, values + static_cast<unsigned int>(csz),
                                                 [](const T& v) { return same_value(v, T{}); });
                const auto proxy = this->element_proxy(static_cast<IntType>(newsz - 1));
                proxy.resync_n_val_eq_zero(static_cast<CounterValueT>(zeros));
                static_cast<void>(proxy.fold_if_full_zero());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// shrink_array::zero::Array<T, IntType>
// ---------------------------------------------------------------------------

template <ArrayChunkElement T, typename IntType>
zero::Array<T, IntType>::~Array()
{
    const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
    clear();
    // After clear(), which still needs get_array_id(registry_key()).
    this->retire_identity();
    // rechunk=debug, tmp teardown only (armed by rechunk_to): free chunk_list_'s
    // buffer here rather than with the member, so that the split can time it
    // (as zero_any::ArrayImpl::destroy_storage()). The same release, a few
    // instructions earlier.
    auto& probe = internal::teardown_probe();
    if (probe.on)
    {
        probe.mark(internal::TeardownStep::erase);
        typename Base::ChunkListType().swap(chunk_list_);
        probe.mark(internal::TeardownStep::list_unmap);
    }
}

template <ArrayChunkElement T, typename IntType>
zero::Array<T, IntType>& zero::Array<T, IntType>::operator=(Array&& other) noexcept
{
    if (this != &other)
    {
        clear();
        this->swap_storage_and_identity(other);
    }
    return *this;
}

template <ArrayChunkElement T, typename IntType>
void zero::Array<T, IntType>::compress(bool verbose)
{
    const bool in_parr = CHUNK_PMP_IN_PARALLEL_REGION;
    if (!chunk_config::embedded_compression && in_parr)
    {
        // Nothing protects the other threads' reads and writes from a pass in such a build:
        // the candidates stay queued for the next compress_all().
        return;
    }

    // The queued candidates first. Here, by the calling thread alone, NOT inside the team
    // compress_unqueued() runs on: every thread of a team would drain every rank's list at once.
    // Outside a region drain_candidates() runs every rank's list. Inside one, the calling
    // thread's list only, this array's candidates (drain_calling_rank_candidates()): several
    // threads may call compress() at once, each on its own shared array (multi_mat), and
    // drain_own_candidates() would have each of them drain every rank's list at once.
    // Serial builds queue nothing.
    if constexpr (chunk_config::use_fast_block_compression)
    {
        if (in_parr)
        {
            this->drain_calling_rank_candidates();
        }
        else if constexpr (!chunk_config::embedded_compression)
        {
            compress_all(); // every array's list, by a team: nothing drained them since the last call
        }
        else
        {
            this->drain_candidates();
        }
    }

    if (in_parr)
    {
        compress_int(verbose); // the report alone: another thread may be writing the array
    }
    else
    {
        // Then every chunk the queues missed: a constant chunk no write marked would stay
        // materialised until a write touches it again.
        pmp::team(pmp::Options{}, [&](pmp::Team& team) { compress_unqueued(team, verbose); });
    }
}

} // namespace shrink_array
