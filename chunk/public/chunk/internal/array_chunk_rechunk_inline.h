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

// CHUNK_DYNAMIC re-chunk bodies (RechunkSupport<Derived, true>). Included at the end
// of array_chunk_base.h: self() needs a complete Derived, and the heavy includes stay
// out of the container declaration. Refill: array_chunk_rechunk_refill.h; traces:
// array_chunk_rechunk_trace.h.

#include <algorithm>   // std::min (the capacity kept by a re-chunk)
#include <cstddef>     // std::size_t
#include <limits>      // std::numeric_limits (the capacity kept by a re-chunk)
#include <new>         // std::bad_alloc (the capacity of an empty array)
#include <type_traits> // std::remove_reference_t (the sweep's type)
#include <utility>     // std::swap (the array swap)
#include <vector>      // std::vector (the recycled slabs, rechunk_all_to's keys)

#include "chunk/internal/in_t.h"                       // InT<T>: the captured state
#include "chunk/internal/array_chunk_base.h"           // ArrayChunkBase: self.set_chunk_size, invalidate_proxies
#include "chunk/internal/array_chunk_core.h"           // internal::RechunkStorageScope
#include "chunk/internal/array_chunk_rechunk.h"        // RechunkSupport, the class these bodies belong to
#include "chunk/internal/array_chunk_rechunk_refill.h" // RechunkSupport::Refill (rechunk_refill)
#include "chunk/internal/array_chunk_rechunk_trace.h"  // RechunkPhaseTrace
#include "chunk/internal/chunk_stats.h"                // inc_chunk_rechunk (CHUNK_STATS)
#include "chunk/internal/pmp_chunk.h"                  // CHUNK_PMP_RANK_BOUND
#include "chunk/internal/cold_path_lock.h"             // ColdPathLock: construction, teardown, resize
#include "chunk/log.h"                                 // CHUNK_LOG (the pool census)
#include "chunk/config.h"                              // build_config::threaded, use_fast_alloc, any_check
#include "chunk/internal/chunk_size_policy.h"          // set_*_chunk_size, DynChunkSizeGuard, BirthAtActiveSize
#include "chunk/internal/invariant_check.h"            // CHUNK_INVARIANT_FAILED (the identity swap)
#include "chunk/internal/env_parse.h"                  // env_flag (CHUNK_RECHUNK_SWEEP_ADVISE)

namespace shrink_array
{

namespace internal
{
/// @brief Restores the active chunk size (process-wide and calling thread's) on scope
///        exit: a re-chunk that throws must not leave later arrays born at the new size.
class RechunkGeometryScope
{
  public:
    /// @brief Note the process-wide size; @p thread_size is what the thread gets back.
    explicit RechunkGeometryScope(unsigned int thread_size) noexcept : thread_size_(thread_size) {}
    ~RechunkGeometryScope()
    {
        restore();
    }
    RechunkGeometryScope(const RechunkGeometryScope&)            = delete ("a scope: it restores the chunk size once");
    RechunkGeometryScope& operator=(const RechunkGeometryScope&) = delete ("a scope: it restores the chunk size once");
    RechunkGeometryScope(RechunkGeometryScope&&)                 = delete ("a scope: it restores the chunk size once");
    RechunkGeometryScope& operator=(RechunkGeometryScope&&)      = delete ("a scope: it restores the chunk size once");

    /// @brief Put both sizes back now.
    void restore() const noexcept
    {
        set_active_chunk_size(active_size_);
        set_thread_chunk_size(thread_size_);
    }

  private:
    unsigned int active_size_ = active_chunk_size();
    unsigned int thread_size_;
};
} // namespace internal

template <typename Derived>
void RechunkSupport<Derived, true>::rechunk_empty(this Derived& self, unsigned int old_size, unsigned int new_size)
{
    // Nothing to move. A reserve()d array still has chunks, and set_chunk_size()
    // refuses a new size while chunks exist: release the storage and reserve
    // again at new_size. set_chunk_size() also makes new_size the thread's
    // active size (reserve() allocates at it), so the previous one is put back
    // only afterwards.
    const auto reserved = self.capacity();
    // The last index, not the count: n elements take n / size + 1 chunks
    // (chunks_for()), so reserving the capacity itself would add a chunk.
    const auto                           last_reserved = static_cast<IndexType>(reserved) - 1;
    const internal::RechunkGeometryScope geometry(old_size);
    if (reserved != 0)
    {
        // Not an end of life: no census (ArrayChunkBase::exit_census_).
        const bool census = self.exit_census_;
        self.exit_census_ = false;
        self.clear();
        self.exit_census_ = census;
    }
    self.set_chunk_size(new_size);
    if (reserved != 0)
    {
        try
        {
            self.reserve(last_reserved);
        }
        catch (const std::bad_alloc&)
        {
            // Back to the old size, with the capacity if its tables can be had again.
            self.set_chunk_size(old_size);
            try
            {
                self.reserve(last_reserved);
            }
            catch (const std::bad_alloc&) // NOLINT(bugprone-empty-catch): no element lost
            {
                // the old size without its capacity: the first bad_alloc is rethrown below
            }
            throw;
        }
    }
}

template <typename Derived>
void RechunkSupport<Derived, true>::swap_storage_with(this Derived& self, Derived& tmp, const InT<T>& state)
{
    // Swap the storage (array_count is static, not swapped). array_id, registry
    // and variant members go through the identity hook: zero / zero_any swap the
    // array_id member, zero_or_value resolves it from the registry and must not.
    using std::swap;
    swap(self.chunk_list_, tmp.chunk_list_);
    // The allocator key travels with the storage: tmp takes the old one, and its
    // clear_core() drains that key's lists so the old slabs empty.
    swap(self.alloc_key_, tmp.alloc_key_);
    self.swap_dirty_bitset(tmp);
    swap(self.m_size_, tmp.m_size_);
    swap(self.elem_count_, tmp.elem_count_);
    swap(self.chunk_count_, tmp.chunk_count_);
    swap(self.size_policy_, tmp.size_policy_);
    self.invalidate_proxies();

    const bool ok = self.rechunk_swap_identity(tmp);
    if constexpr (build_config::any_check)
    {
        if (!ok)
        {
            // The storage is swapped, the registry is not: the per-array_id
            // tables no longer follow the chunks.
            CHUNK_INVARIANT_FAILED("[RECHUNK] identity swap failed (this or tmp not registered) -- storage "
                                   "swapped, registry not");
        }
    }
    (void)ok;

    // After the swap: zero_or_value takes over tmp's registry mirror and refreshes
    // its record.
    self.rechunk_reown_after_swap(tmp, state);
}

template <typename Derived>
void RechunkSupport<Derived, true>::retire_old_geometry(this Derived&                self,
                                                        unsigned int                 old_key,
                                                        unsigned int                 old_size,
                                                        internal::RechunkPhaseTrace& trace)
{
    using Mark = internal::RechunkPhaseTrace::Mark;
    // Free the OLD-geometry blocks tmp parked in the old-size reuse list: nothing pops
    // them again, they would be pure retention (~one array of buffers per change), and
    // a later pop could get a wrong-size block. Under fast alloc the sweep below
    // returns the memory.
    self.rechunk_drain_reuse_list(old_size);
    trace.mark(Mark::drained);
    sweep_old_geometry(old_key, old_size);
    trace.mark(Mark::swept);
    if (trace.memory_on())
    {
        log_old_pool_census(old_key, old_size);
    }
    // Last: the sweep and the census above read the old set.
    ArrayChunkTraits<Derived>::ManagerType::retire_alloc_key(old_key, old_size);
}

template <typename Derived>
void RechunkSupport<Derived, true>::rechunk_to(this Derived& self, unsigned int new_size)
{
    // A refusal is a caller bug, on a cold path: a message in EVERY build.
    if (const auto done = self.try_rechunk_to(new_size); !done) [[unlikely]]
    {
        warn_chunk_size_refused("rechunk_to", new_size, done.error());
    }
}

template <typename Derived>
std::expected<void, ChunkSizeError> RechunkSupport<Derived, true>::try_rechunk_to(this Derived& self,
                                                                                  unsigned int  new_size)
{
    // Sequential point only: it swaps the storage, switches the process geometry and
    // drains every rank's queues, while other threads of a region still access and
    // allocate at the old geometry (allocator corruption). Refused with a message in
    // EVERY build (RechunkDecider::consider() lands here too).
    if (CHUNK_PMP_IN_PARALLEL_REGION) [[unlikely]]
    {
        return std::unexpected(ChunkSizeError::in_parallel_region);
    }
    const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
    const unsigned int           old_size = self.size_policy_.size();
    // Read before the swap gives `self` tmp's key: (old_key, old_size) is the
    // allocator set whose slabs must empty for memory to come back.
    const unsigned int old_key = self.alloc_key();
    if (new_size == old_size)
    {
        return {};
    }

    // A power of two or a multiple of 64, at most const_buffer_size: the shared
    // constant buffers (first_value / second_value) are that wide, a wider chunk
    // would read out of bounds.
    if (const auto ok = check_chunk_size(new_size); !ok) [[unlikely]]
    {
        return ok;
    }

    // Serial fast-alloc builds re-chunk too: allocator_pool_serial_ routes by size,
    // so both geometries coexist during the refill.

    const IndexType total = self.m_size_;
    if (total <= 0)
    {
        self.rechunk_empty(old_size, new_size);
        return {};
    }
    // What a reserve() gave the array, kept across the re-chunk as rechunk_empty() keeps it.
    const auto reserved = self.capacity();

    // All refusal exits are above. Only std::bad_alloc can still stop the re-chunk:
    // whatever throws is allocated before the refill releases the first source chunk,
    // so *this still holds every element and tmp dies empty. After that only element
    // buffers are allocated, whose failure is fatal.

    // rechunk=debug: per-phase wall time (tmp creation, refill, flush+swap,
    // tmp teardown); memory=debug: the RSS at the phase boundaries.
    using Mark = internal::RechunkPhaseTrace::Mark;
    internal::RechunkPhaseTrace trace;

    // Drain THIS array's deferred writes at the OLD geometry, FORCED (required before
    // a re-chunk: the pending counter can read 0 while an op is queued). An op left
    // here misses the refill and is applied to the storage the swap discards.
    self.flush_pending_deferred_ops(/*force=*/true);
    trace.mark(Mark::flushed);

    // Compress, then remove, THIS array's queued candidates before the active size
    // changes: a pass during tmp's refill must not meet OLD-size chunks.
    self.rechunk_drop_candidates();

    // Variant state captured BEFORE the geometry switch (zero_or_value's
    // array-level second_value; T{} / ignored for zero & zero_any).
    const InT<T> state = self.rechunk_capture_state();

    // Build the fresh array at S'. The active geometry is set around its
    // construction and refill only. The process-wide size is saved, the thread's is NOT:
    // see the restore below.
    const internal::RechunkGeometryScope geometry(old_size);

    // Primes S' pools. First: it may throw, set_active_chunk_size() is noexcept.
    register_runtime_chunk_size(new_size);
    set_active_chunk_size(new_size);
    set_thread_chunk_size(new_size);

    // Drain the S' reuse free-list BEFORE allocating at S': a buffer of another
    // geometry parked there would overflow at init.
    self.rechunk_drain_reuse_list(new_size);

    {
        trace.mark(Mark::before_tmp);
        // Born at S', with its own array_id and, when large enough, its own allocator
        // set (see assign_alloc_key()). Both scopes end once it is built (guaranteed
        // elision).
        Derived tmp = [total]
        {
            const internal::RechunkStorageScope affinity_scope;
            const BirthAtActiveSize             birth_scope;
            return Derived(total);
        }();
        // Without the end-of-life census, from its birth: tmp's death is not an exit
        // (ArrayChunkBase::exit_census_), when the re-chunk gives up either.
        tmp.exit_census_ = false;

        // The capacity of a reserve() past the size: tmp was born for the elements only.
        // Before the refill, as whatever may throw (the comment above); the new chunks
        // are at the first constant. The last index, not the count (rechunk_empty()), and
        // no further than IndexType goes: the capacity of an array of its largest size
        // is past it.
        const auto last_reserved =
            std::min(reserved - 1, static_cast<decltype(reserved)>(std::numeric_limits<IndexType>::max()));
        if (last_reserved >= tmp.capacity())
        {
            tmp.reserve(static_cast<IndexType>(last_reserved));
        }

        // Seed the variant state BEFORE the refill (zero_or_value second_value,
        // used by its compression decisions).
        tmp.rechunk_seed_fresh(state);
        // ... and the array's settings (zero_any's CompressOnly list).
        self.rechunk_seed_settings(tmp);

        // Refill OLD -> NEW: chunk by chunk, skipping the spans still at the first
        // constant.
        trace.mark(Mark::refill_start);
        self.rechunk_refill(tmp, old_size, new_size, old_key);
        trace.mark(Mark::refill_end);
        // Nothing throws from here on: count the change (per-chunk work is counted
        // in rebuild_one()).
        ++shrink_array::g_rechunk_count;
        inc_chunk_rechunk<ChunkType>();

        tmp.flush_pending_deferred_ops(); // materialise tmp's deferred writes

        // tmp's refill candidates are deliberately KEPT: dropped, every rebuilt chunk
        // holding a constant would stay materialised until teardown (a chunk only
        // re-enters the list on a write that transitions it to a constant), at a large
        // memory cost per re-chunk. Each tuple carries the chunk's own geometry
        // (field <3>), and all three variants scan at that size. They stay valid
        // across the swap below:
        //  - they point into tmp.chunk_list_'s storage, handed to *this unchanged
        //    (buffer swap, no move);
        //  - they carry tmp's array_id, which rechunk_swap_identity() makes *this's
        //    (member swap for zero/zero_any, registry swap for zero_or_value), so
        //    clear_candidate_flag(array_id, chunk_index) hits the row allocated at
        //    new_size;
        //  - tmp's destruction removes candidates by its post-swap array_id (already
        //    emptied by rechunk_drop_candidates()) and, for zero_any, by the OLD
        //    chunk_list_'s pointer range: neither touches these.
        // The next end-of-phase sweep folds the constant ones back.

        // Drain again before the swap, FORCED: the ops are keyed by the OLD
        // chunk_list_'s addresses, destroyed with tmp; left queued, they would be
        // replayed against a recycled, wrong-size chunk.
        self.flush_pending_deferred_ops(/*force=*/true);

        self.swap_storage_with(tmp, state);

        // Restore the geometry BEFORE tmp is destroyed, so it frees its blocks into
        // the OLD-size pool. The thread's size gets old_size, NOT a value saved at entry:
        // every write path sets it to its own array's chunk_size() before
        // materialising (ensure_writable_storage()), so a saved value may belong to an
        // unrelated array and route free_elem_pow2() to the WRONG size pool.
        geometry.restore();

        trace.mark(Mark::swapped);
        // tmp is destroyed here: clear_core drops its candidates by array_id and parks
        // its OLD-geometry blocks by size. It holds the OLD allocator set now, retired
        // below once swept (ArrayChunkBase::retires_alloc_key_).
        tmp.retires_alloc_key_ = false;
        // Its chunk_list_ (the OLD geometry's) is freed with it.
        // rechunk=debug: split tmp's teardown into its steps (teardown_probe.h).
        trace.arm_teardown();
    }
    trace.tmp_destroyed();

    self.retire_old_geometry(old_key, old_size, trace);
    trace.log(old_size, new_size);
    return {};
}

template <typename Derived>
void RechunkSupport<Derived, true>::sweep_old_geometry(unsigned int old_key, unsigned int old_size)
{
    // The array has left (old_key, old_size) for good, but manage_full_empty() only
    // inspects a slab when a block is freed, so slabs that emptied unobserved stay
    // resident. Sweep them, key 0 too: the shared per-type pool of every array below
    // CHUNK_ALLOC_AFFINITY_MIN_BYTES holds most of that residue.
    //
    // Sweeping a SHARED pool trusts n_live, which the hot path may not (concurrent
    // frees, transient zero). This is the quiescent end of a re-chunk, with no free
    // in flight: an empty slab is empty, whichever arrays' blocks it held.
    if constexpr (build_config::use_fast_alloc && build_config::threaded)
    {
        const DynChunkSizeGuard at_old{old_size};
        // By default the empty slabs stay resident in the value arena (as in
        // Refill::run_slice): the next re-chunk and writes take them back without a
        // page fault. Advising them away costs a madvise per run of adjacent slabs
        // (a TLB shootdown on every CPU of the process) then a fault and a zeroed
        // page per page reused: on Turin, 128 threads, zero_or_value int64 dyn
        // --multiply 10, ~89 M page faults for ~336 GiB advised per run.
        // CHUNK_RECHUNK_SWEEP_ADVISE=1 advises them away.
        if (static const bool advise = env_flag("CHUNK_RECHUNK_SWEEP_ADVISE"); !advise)
        {
            std::vector<void*> scratch;
            for (int r = 0; r < CHUNK_PMP_RANK_BOUND; ++r)
            {
                if (old_key != 0)
                {
                    (void)ChunkType::get_chunk_allocator(r, old_key).recycle_empty_slabs(scratch);
                }
                (void)ChunkType::get_chunk_allocator(r, 0u).recycle_empty_slabs(scratch);
            }
            return;
        }
        // One sweep for every rank and both keys: the abandoned slabs were carved back
        // to back across ranks, so one madvise per contiguous run, not per slab.
        typename std::remove_reference_t<decltype(ChunkType::get_chunk_allocator(0, 0u))>::SlabSweep sweep;
        for (int r = 0; r < CHUNK_PMP_RANK_BOUND; ++r)
        {
            if (old_key != 0)
            {
                ChunkType::get_chunk_allocator(r, old_key).collect_empty_slabs(sweep);
            }
            ChunkType::get_chunk_allocator(r, 0u).collect_empty_slabs(sweep);
        }
        sweep.flush();
    }
}

template <typename Derived>
void RechunkSupport<Derived, true>::log_old_pool_census(unsigned int old_key, unsigned int old_size)
{
    // Occupancy of the set the array left: after the drain its slabs should be empty;
    // "live" > 0 means blocks of that geometry are still out and the memory does not
    // come back. Also key 0, the shared per-type pool, whose slabs mix several arrays.
    struct Occupancy
    {
        std::size_t slabs = 0;
        std::size_t live  = 0;
        std::size_t empty = 0;
    };
    // [&], not [old_size]: old_size is unused where the branch below is discarded, and
    // clang then warns of an explicit capture (-Wunused-lambda-capture).
    const auto scan = [&]([[maybe_unused]] unsigned int key)
    {
        Occupancy occ;
        if constexpr (build_config::use_fast_alloc && build_config::threaded)
        {
            const DynChunkSizeGuard at_old{old_size};
            for (int r = 0; r < CHUNK_PMP_RANK_BOUND; ++r)
            {
                const auto& allocator = ChunkType::get_chunk_allocator(r, key);
                for (const auto* node : {allocator.block, allocator.block_full})
                {
                    for (; node != nullptr; node = node->next)
                    {
                        ++occ.slabs;
                        occ.live += static_cast<std::size_t>(node->n_live);
                        if (node->n_live == 0)
                        {
                            ++occ.empty;
                        }
                    }
                }
            }
        }
        return occ;
    };
    const Occupancy   own    = scan(old_key);
    const Occupancy   shared = old_key != 0 ? scan(0u) : Occupancy{};
    const std::size_t blk    = static_cast<std::size_t>(old_size) * sizeof(T);
    CHUNK_LOG(debug, memory,
              "pool S={} key={} after drain: slabs={}  live_blocks={} ({} MB)  empty_slabs={} | key=0 (shared "
              "pool): slabs={}  live_blocks={} ({} MB)  empty_slabs={}",
              old_size, old_key, own.slabs, own.live, (own.live * blk) >> 20U, own.empty, shared.slabs, shared.live,
              (shared.live * blk) >> 20U, shared.empty);
}

template <typename Derived>
void RechunkSupport<Derived, true>::rechunk_refill(this Derived& self,
                                                   Derived&      tmp,
                                                   int           old_size,
                                                   int           new_size,
                                                   unsigned int  old_key)
{
    Refill(self, tmp, old_size, new_size, old_key).run();
}

// ---------------------------------------------------------------------------
// shrink_array::RechunkSupport<Derived, true>
// ---------------------------------------------------------------------------

template <typename Derived>
void RechunkSupport<Derived, true>::rechunk_all_to(unsigned int new_size)
{
    // Keys first, then the re-chunks: each rechunk_to() registers and erases its tmp in
    // this registry, which would invalidate the iterators of a walk in progress (a
    // vector, or zero_any's small-to-large table move).
    std::vector<ArrayKey<ChunkType>> keys;
    ProxyType::array_registry->for_each_key(
        [&keys](ArrayKey<ChunkType> key)
        {
            if (key != nullptr)
            {
                keys.push_back(key);
            }
        });
    for (const ArrayKey<ChunkType> key : keys)
    {
        // The key is an array's core, and index types may differ between arrays: go
        // through the core (the registry hands out const keys; a re-chunk rebuilds).
        const_cast<ArrayChunkCore<ChunkType>*>(key)->rechunk_erased(new_size); // NOSONAR(cpp:S859)
    }
}

} // namespace shrink_array
