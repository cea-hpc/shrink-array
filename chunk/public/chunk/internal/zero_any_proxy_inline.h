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

#include <atomic>          // std::atomic<char> (the "queued" flags)
#include <source_location> // std::source_location
#include <thread>          // std::this_thread::yield (replay_retry)
#include <type_traits>     // std::remove_cvref_t
#include <utility>         // std::move, std::cmp_greater_equal
#include <vector>          // the per-chunk "queued" flags
#include <exception>       // std::exception (zero_any::PointerMap::erase)
#include <algorithm>       // std::min, std::ranges::fill
#include <cstddef>         // std::size_t

#include "chunk/internal/zero_any_proxy.h"     // the declarations these bodies belong to
#include "chunk/internal/in_t.h"               // InT<T>
#include "chunk/zero_any_array.h"              // zero_any::Array (dependent calls the include tools cannot attribute)
#include "chunk/config.h"                      // build_config::any_check, build_config::chunk_dynamic
#include "chunk/internal/pmp_chunk.h"          // get_thr_rank_fast
#include "chunk/internal/arithmetic_context.h" // ArithmeticAffectationContext
#include "chunk/internal/array_chunk_for.h"    // ArrayKey (ptr_on_array_ reads the array)
#include "chunk/internal/concept_is_clean_assignment.h" // BaseT
#include "chunk/internal/deferred_op_pool.h"            // pool_new_ctx
#include "chunk/internal/bad_ptr_check.h"               // CHUNK_CHECK_VALUES_PTR (check builds)
#include "chunk/internal/invariant_check.h"             // CHUNK_INVARIANT_FAILED
#include "chunk/internal/chunk_stats.h"                 // inc_chunk_* (CHUNK_STATS)
#include "chunk/internal/relaxed_element.h"             // store_element_relaxed (the deferred replay)
#include "chunk/internal/chunk_size_policy.h"           // DynChunkSizeGuard, set_thread_chunk_size
#include "chunk/internal/read_reclaim.h" // read_reclaim::PassScope (perform_compression / compress in a region)
#include "chunk/internal/parallel_storage_init.h" // make_filled, resize_filled, for_each_chunk
#include "chunk/log.h"                            // CHUNK_LOG, CHUNK_LOG_ALWAYS
#include "chunk/internal/same_value.h"            // same_value

/**
 * @file zero_any_proxy_inline.h
 * @brief Out-of-line definitions of zero_any::ProxyImpl and zero_any::ProxyFastCompPolicy.
 *
 * zero_any stores TWO constants: a global `first_value` and a per-chunk
 * `second_value`. A chunk is first_value, second_value, or materialised on the heap;
 * this file moves between those states without losing a concurrent write:
 * metadata arming (set_info_on_chunk() and siblings), compression driving
 * (trigger_compression_if_needed(), perform_compression()), materialisation
 * (ensure_writable_storage()), and the write bodies, each with an `_async`
 * twin replayed from a deferred op.
 *
 * The `_async` protocol: a replay runs long after its write was issued, so it
 * rebuilds a fresh proxy from the context, checks that `chunk.values` is a heap
 * buffer BEFORE storing and re-reads it AFTER -- a change means a compressor
 * swapped the buffer and the store was lost, so the whole body retries
 * (internal::replay_retry).
 *
 * Under dynamic geometry every materialisation first pins the per-thread chunk
 * size to the chunk being written: allocating at the flushing thread's ambient
 * size overflows the buffer.
 *
 * @see zero_any_proxy.h for the declarations, proxy_base_inline.h for the write engine
 *      these bodies are handed to, zero_any_chunk.h for the chunk itself.
 */

namespace shrink_array
{

namespace internal
{
/// Deferred-replay retries past which a check build fails and a release
/// build warns (once per process).
inline constexpr int replay_retry_cap = 1000;
/// Retries past which each further one yields the core first.
inline constexpr int replay_retry_spin = 64;

/**
 * @brief One more turn of a deferred-replay retry loop (the `_async` bodies
 *        below and lbd_equal_asynch).
 *
 * @details A retry means a compressor finished in between: progress was made,
 *          so the loop is NOT bounded in release (an abort would turn a
 *          contention spike into a lost run). Past replay_retry_spin the thread
 *          yields; at replay_retry_cap a check build fails and a release build
 *          warns once per process and keeps going.
 *
 * @param retry_count the loop's counter, starting at 0
 * @param where       the loop and path, for the message
 * @param chunk       chunk being written, for the message
 * @param elem_offset         element offset, for the message
 * @param loc         the caller (defaulted: the retry site, not this function)
 */
inline void replay_retry(int&                        retry_count,
                         const char*                 where,
                         const void*                 chunk,
                         int                         elem_offset,
                         const std::source_location& loc = std::source_location::current()) noexcept
{
    if (retry_count <= replay_retry_cap)
    {
        ++retry_count;
    }
    if (retry_count > replay_retry_cap)
    {
        if constexpr (build_config::any_check)
        {
            invariant_failed(loc, "{}: retry > {} on chunk={} elem_offset={} -- pathological contention?", where,
                             replay_retry_cap, chunk, elem_offset);
        }
        else
        {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed))
            {
                CHUNK_LOG(warn, drain,
                          "{}: deferred replay retried more than {} times on chunk={} elem_offset={} (still retrying; "
                          "reported "
                          "once per process)",
                          where, replay_retry_cap, chunk, elem_offset);
            }
        }
    }
    if (retry_count > replay_retry_spin)
    {
        std::this_thread::yield();
    }
}
} // namespace internal

// Metadata arming. Order matters -- array_id must be resolved before any pointer
// is computed, since every table is indexed by it. The assignment bodies
// (handle_*_assignment) arm only what the write engine has not.

// Full arming: resolves array_id, then every cached pointer.
// Forced inline: every write runs it (the engine's lbd_info). Called out of line,
// it writes into the proxy -- on the caller's stack -- with 8- and 4-byte stores,
// and the caller then reloads the proxy's fields with 16-byte loads that span
// them: a store the core cannot forward, so each write waited for it to reach
// the cache (x86, 1 thread: write-varied 14.5 -> 8.9 ns, rmw 17.1 -> 9.8 ns).
template <typename T, typename Derived, typename ChunkT>
CHUNK_FORCE_INLINE void zero_any::ProxyImpl<T, Derived, ChunkT>::set_info_on_chunk() noexcept
{
    set_array_id();

    Base::bind_candidate_flag();

    const_slot_ = &const_slots[array_id_][chunk_index_];
    if constexpr (is_not_bool)
    {
        BaseSpec::second_value_slot_ = BaseSpec::get_array_second_value(array_id_, chunk_index_);
    }
}

/**
 * @brief Arms second_value_slot alone, from an already-valid array_id.
 *
 * @pre array_id and chunk_index are already resolved.
 * @note No-op for bool, whose specialisation keeps no per-chunk second value.
 */
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::set_second_value_slot() noexcept
{
    if constexpr (is_not_bool)
    {
        BaseSpec::second_value_slot_ = BaseSpec::get_array_second_value(array_id_, chunk_index_);
    }
}

// Re-reads the slot through second_value_slot; prefer the explicit-old-value
// variant below wherever the caller already knows it. bool carries no per-chunk
// second value, so it routes to the plain ProxyBase form.
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::mark_for_compression_if_needed(this const Derived&       self,
                                                                             InT<T>                    new_value,
                                                                             [[maybe_unused]] const T* vals)
{
    if constexpr (is_not_bool)
    {
        // Called BEFORE the store (handle_no_bool_assignment): the memory check
        // must expect the old value -- see mark_for_compression_before_store.
        self.SecondValueBase::mark_for_compression_before_store(self.BaseSpec::second_value_slot_.get(), new_value,
                                                                ChunkT::first_value, vals);
    }
    else
    {
        self.SecondValueBase::mark_for_compression_if_needed(new_value);
    }
}

// Explicit-old-value variant: preferred, as it does not re-read the slot (which
// could race with another writer). bool routes to SecondValueProxyBase's (old, new) form;
// this arm is not instantiated today, so a wrong qualifier would not be caught.
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::mark_for_compression_if_needed_with_value(this const Derived& self,
                                                                                        InT<T>              old_value,
                                                                                        InT<T>              new_value)
{
    if constexpr (is_not_bool)
    {
        self.SecondValueBase::mark_for_compression_if_needed(self.BaseSpec::second_value_slot_.get(), old_value,
                                                             new_value, ChunkT::first_value);
    }
    else
    {
        self.SecondValueBase::mark_for_compression_if_needed(old_value, new_value);
    }
}

// Grow the four per-array tables in lockstep. They are indexed by the same
// array_id, so they must always share the same outer length.
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::resize_chunk_tables(int array_count)
{
    BaseSpec::resize(array_count);
    const_slots.resize(array_count);
    Base::candidate_flags.resize(array_count);
    compress_only_filters.resize(static_cast<std::size_t>(array_count));
}

// Grow one array's per-chunk tables. BaseSpec::resize() and const_slots keep
// existing entries, but candidate_flags is REALLOCATED:
// every "queued for compression" flag goes back to 0. Safe only if no chunk of
// this array is queued -- a queued chunk with a cleared flag could be queued twice
// (pointing into the chunk_list_ just reallocated).
// SecondValueArrayBase::resize_common() guarantees it by flushing the deferred ops
// (whose replay can queue chunks) BEFORE the compression pass that empties every
// list. Do not swap those two steps. Asserted below (flag 1 <=> entry in a list).
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::resize_chunk_tables(int array_id, int chunk_count_old, int chunk_count)
{
    BaseSpec::resize(array_id, chunk_count_old, chunk_count);
    // Check builds: no chunk of this array may still be queued (see above).
    if constexpr (build_config::any_check)
    {
        const auto& row = Base::candidate_flags[static_cast<std::size_t>(array_id)];
        for (std::size_t j = 0; j < row.size(); ++j)
        {
            if (row[j].load(std::memory_order_relaxed) != 0) [[unlikely]]
            {
                CHUNK_INVARIANT_FAILED("resize_chunk_tables: array {} chunk {} still queued for compression while its "
                                       "flag row is reallocated ({} -> {} chunks)",
                                       array_id, j, chunk_count_old, chunk_count);
            }
        }
    }
    // Every flag 0; the new type-of-constant entries ConstSlot::first. Both
    // constructed by a team for a large array (parallel_storage_init).
    Base::candidate_flags[static_cast<std::size_t>(array_id)] =
        parallel_storage_init::make_filled<std::atomic<char>>(static_cast<std::size_t>(chunk_count), char{0});
    parallel_storage_init::resize_filled(const_slots[array_id], static_cast<std::size_t>(chunk_count),
                                         ConstSlot::first);
}

/**
 * @brief Flags this thread's candidate list as worth a compression pass.
 *
 * Called after every fast-path write. It does NOT compress: past the threshold
 * it marks the list "dangerous", so the next write takes the slow path into
 * perform_compression(), which clears the mark. Threaded builds only.
 *
 * @param thr_rank Rank whose candidate list is examined.
 */
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::trigger_compression_if_needed(int thr_rank)
{
    const auto& candidates = Manager::get_zero_any_candidates(thr_rank);

    if constexpr (build_config::threaded)
    {
        const int szm = Manager::get_size_max_number_of_chunk_to_check_compress();

        const auto sz = static_cast<int>(candidates.size());

        if (Base::should_trigger_compression(sz, szm))
        {
            CompressionManagerType::mark_list_dangerous_for_thread(thr_rank);

            if constexpr (chunk_config::verbose)
            {
                CHUNK_LOG_ALWAYS(compress, "candidate list became dangerous: size={}", sz);
            }
        }
    }
}

/**
 * @brief Compresses this thread's candidate chunks, if there are enough of them.
 *
 * The write engine's slow path, and the sequential build's only compression
 * driver. Self-gating: below half the configured maximum it does nothing.
 * Above, it drains the thread's deferred ops first (they must be applied
 * before their chunks are compressed), then runs the block compression.
 */
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::perform_compression() noexcept
{
    // Runs inside a region, next to pure readers: the buffers this pass
    // releases wait for one grace period (read_reclaim.h).
    const read_reclaim::PassScope pass_scope;
    const int                     szm = Manager::get_size_max_number_of_chunk_to_check_compress();

    const int thr_rank = get_thr_rank_fast();

    const auto& candidates = Manager::get_zero_any_candidates(thr_rank);

    const auto sz_before = static_cast<int>(candidates.size());

    if (const int sz_threshold = szm / 2; sz_before > sz_threshold)
    {
        // Serial builds defer nothing, and flush_deferred exists only in the
        // threaded policy specialisation.
        if constexpr (build_config::threaded)
        {
            static_cast<void>(CompressionManagerType::flush_deferred(thr_rank));
        }

        // free_values picks its allocator from thread_chunk_size, which an op on
        // a different-size array may have left stale: pin it to THIS chunk, or
        // the block is freed into the wrong-size slab (fast-alloc).
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(this->chunk_size());
            shrink_array::set_thread_alloc_key(this->alloc_key());
        }
        ChunkT::make_block_compression(thr_rank, static_cast<Derived*>(this));
    }
    // Cleared whether or not there was work. Do not move it inside the `if`:
    // a list drained meanwhile would keep the rank on the slow path for every
    // write (see mark_list_dangerous_for_thread). Threaded builds only, as the trigger.
    if constexpr (build_config::threaded)
    {
        CompressionManagerType::mark_list_safe_for_thread(thr_rank);
    }
}

// Materialises a constant chunk onto the heap. is_second_value() is sampled BEFORE
// set_info_on_chunk(); the arming sits between the sample and create_value().
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::ensure_writable_storage()
{
    if constexpr (build_config::chunk_dynamic)
    {
        if constexpr (build_config::any_check)
        {
            const unsigned int frozen = this->chunk_size_frozen_;
            const unsigned int live   = this->ptr_on_array_ != nullptr ? this->ptr_on_array_->chunk_size() : 0;
            const unsigned int used   = this->chunk_size();
            if (used != live || frozen != 0U)
            {
                CHUNK_LOG(debug, rechunk, "ensure_writable_storage: used={} live={} frozen={}", used, live, frozen);
            }
        }
        shrink_array::set_thread_chunk_size(this->chunk_size());
        shrink_array::set_thread_alloc_key(this->alloc_key());
    }
    const bool is_second = is_second_value();

    // The cached per-chunk pointers are armed here, never earlier. Under fast
    // block compression the write engine already armed array_id and the
    // queued-flag pointer (write_with_optional_lock_info's lbd_info, as
    // handle_no_bool_assignment() relies on): only the type-of-constant slot
    // and the second value are left -- set_info_on_chunk() redid both lookups.
    if constexpr (chunk_config::use_fast_block_compression)
    {
        const_slot_ = &const_slots[array_id_][chunk_index_];
        set_second_value_slot();
    }
    else
    {
        set_info_on_chunk();
    }

    // Allocate from THIS array's chunk-size pool: the per-thread size may be
    // stale (left by an op on another array), and a smaller buffer written at
    // this array's offsets overflows. The in-place path reaches create_value
    // only through here; zero_any::Proxy::create_value (zero_any_proxy.h) does the same on
    // the direct-assignment path.
    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(this->chunk_size());
        shrink_array::set_thread_alloc_key(this->alloc_key());
    }

    if constexpr (is_not_bool)
    {
        if (is_second)
        {
            chunk_.create_value(true, BaseSpec::second_value_slot_);
        }
        else if (Base::is_first_value())
        {
            chunk_.create_value(false, BaseSpec::second_value_slot_);
        }
    }
    else
    {
        if (is_second)
        {
            chunk_.create_value_bool(true);
        }
        else if (Base::is_first_value())
        {
            chunk_.create_value_bool(false);
        }
    }
}

/**
 * @brief Materialises a constant chunk from a replay context.
 *
 * Async twin of zero_any::Proxy::ensure_writable_storage(): the state is read from a
 * proxy rebuilt by the caller rather than from `*this`, and no metadata arming
 * happens here — make_proxy_with_info() already did it.
 *
 * @param proxy Proxy rebuilt from the deferred-operation context.
 * @note Reached from the replay twins (execute_simple_operation_async,
 *       execute_inplace_operation_async): `proxy.chunk_size()` is the op's
 *       geometry, frozen at enqueue.
 */
template <typename Derived, typename T, typename ChunkT, bool Enabled>
void zero_any::ProxyFastCompPolicy<Derived, T, ChunkT, Enabled>::ensure_writable_storage_async(
    const Derived& proxy) const
{
    const bool is_second = proxy.is_second_value();

    // THIS array's chunk-size pool: see ensure_writable_storage() above.
    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(proxy.chunk_size());
        shrink_array::set_thread_alloc_key(proxy.alloc_key());
    }

    if constexpr (is_not_bool)
    {
        if (is_second)
        {
            this->chunk_.create_value(true, proxy.second_value_slot_);
        }
        else if (Base::is_first_value())
        {
            this->chunk_.create_value(false, proxy.second_value_slot_);
        }
    }
    else
    {
        if (is_second)
        {
            this->chunk_.create_value_bool(true);
        }
        else if (Base::is_first_value())
        {
            this->chunk_.create_value_bool(false);
        }
    }
}

/**
 * @brief Stores a value, materialising the chunk only if it has to.
 *
 * Three outcomes, cheapest first:
 *  -# the second value onto a chunk that already reads it back: no-op;
 *  -# from first_value to the second value: materialise, then store;
 *  -# otherwise materialise if still constant, then store.
 *
 * @param vals The chunk's values pointer, loaded by the caller inside the write
 *        session; every state test reads it instead of reloading `values`.
 * @param value Value to store.
 * @pre The metadata pointers this reads are armed (see the handle_*_assignment
 *      callers, which arm exactly what their branch needs).
 */
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::perform_core_assignment(T* vals, InT<T> value) const
{
    // The one reload, after a materialisation: a concurrent writer may have won
    // the CAS (ours went back to the pool). Stable until the session ends.
    const auto materialise = [this, &vals]
    {
        if constexpr (is_not_bool)
        {
            create_value(BaseSpec::second_value_slot_);
        }
        else
        {
            create_value_bool();
        }
        vals = chunk_.values_load();
    };

    const bool is_second = chunk_.is_second_value_ptr_of(vals);

    if constexpr (has_motif_state_v<ChunkT>)
    {
        // A motif chunk: its elements are motif + offset, and its slot holds the
        // offset, not a second value. None of the shortcuts below applies (they
        // read the slot as a second value, the element raw): materialise from
        // the motif, then store.
        if (ChunkT::is_motif_ptr(vals)) [[unlikely]]
        {
            if constexpr (chunk_config::stats)
            {
                inc_chunk_write<ChunkType>(value);
            }
            materialise();
            Base::store_value_at(vals, value);
            return;
        }
    }

    if constexpr (is_not_bool)
    {
        if (same_value(value, static_cast<T>(BaseSpec::second_value_slot_.get())))
        {
            if (is_second || same_value(Base::read_values_at(vals), static_cast<T>(BaseSpec::second_value_slot_.get())))
            {
                return;
            }
            if (Base::is_first_value(vals))
            {
                materialise();

                Base::store_value_at(vals, BaseSpec::second_value_slot_.get());

                return;
            }
        }
    }
    else if (value)
    {
        if (is_second || Base::read_values_at(vals))
        {
            return;
        }
        if (Base::is_first_value(vals))
        {
            materialise();

            Base::store_value_at(vals, true);

            return;
        }
    }

    if constexpr (chunk_config::stats)
    {
        inc_chunk_write<ChunkType>(value);
    }

    if (is_second || Base::is_first_value(vals))
    {
        materialise();
    }

    Base::store_value_at(vals, value);
}
// ========================================================================
// ASSIGNMENT OPERATOR
// ========================================================================

/**
 * @brief Assignment body for non-bool element types.
 *
 * Arms the metadata the write engine has not, marks for compression, stores.
 * The second value is resolved first, for the second_value early-out.
 *
 * @param value Value to assign.
 */
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::handle_no_bool_assignment(this Derived& self, InT<T> value)
{
    if constexpr (is_not_bool)
    {
        // ONE load of the values pointer, as in Proxy::assign_impl: inside the
        // write session no compressor can change it, and no writer once it is
        // not a constant. A concurrent materialisation is what
        // perform_core_assignment() reloads after.
        T* const vals = self.chunk_.values_load();

        // With fast block compression the engine already armed array_id and the
        // queued-flag pointer (write_with_optional_lock_with_set_ptr).
        if constexpr (!chunk_config::use_fast_block_compression)
        {
            self.set_array_id();
            self.Base::bind_candidate_flag();
        }
        self.set_second_value_slot();

        // Second value onto a second_value chunk: nothing to do.
        if (self.chunk_.is_second_value_ptr_of(vals) &&
            same_value(value, static_cast<T>(self.BaseSpec::second_value_slot_.get())))
        {
            return;
        }

        self.const_slot_ = &const_slots[self.array_id_][self.chunk_index_];

        self.mark_for_compression_if_needed(value, vals);

        self.perform_core_assignment(vals, value);
    }
}

/**
 * @brief Assignment body for `T = bool`.
 *
 * As handle_no_bool_assignment(); for bool, second_value means "all true".
 *
 * @param value Value to assign.
 */
template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::handle_bool_assignment(this Derived& self, InT<T> value)
{
    if constexpr (is_bool)
    {
        // One load of the values pointer, as in handle_no_bool_assignment().
        T* const vals = self.chunk_.values_load();

        // Armed by the write engine with the fast block compression: see
        // handle_no_bool_assignment().
        if constexpr (!chunk_config::use_fast_block_compression)
        {
            self.set_array_id();
            self.Base::bind_candidate_flag();
        }

        if (self.chunk_.is_second_value_ptr_of(vals) && value)
        {
            return;
        }

        self.const_slot_ = &const_slots[self.array_id_][self.chunk_index_];

        self.mark_for_compression_if_needed(value, vals);

        self.perform_core_assignment(vals, value);
    }
}

// Entry point of every assignment: early-out on first_value onto first_value, the
// body through the write engine, a deferred op when the engine refuses. The
// deferred body does not reuse handle_*_assignment: a replay cannot trust the
// cached metadata, so it works off a fresh values pointer under the retry protocol.
template <typename T, typename Derived, typename ChunkT>
template <typename U>
T zero_any::ProxyImpl<T, Derived, ChunkT>::assign_impl(this Derived& self, InT<U> value) noexcept
{
    self.check_not_stale();
    if (self.Base::is_first_value_equal_to(value))
    {
        return value;
    }

    [[maybe_unused]] bool need_async = false;

    if constexpr (is_not_bool)
    {
        // By reference: value outlives the synchronous call; the deferred path copies it.
        const auto assignment_body = [&self, &value] { self.handle_no_bool_assignment(value); };

        need_async = self.SecondValueBase::write_with_optional_lock_with_set_ptr(assignment_body);
    }
    else
    {
        const auto assignment_body_bool = [&self, &value] { self.handle_bool_assignment(value); };

        need_async = self.SecondValueBase::write_with_optional_lock_with_set_ptr(assignment_body_bool);
    }

    if constexpr (build_config::threaded)
    {
        if (need_async)
        {
            // The context stores the operand by value: U itself, or the type
            // behind the large-operand operator='s `const U&`.
            using CtxType = ArithmeticAffectationContext<T, std::remove_cvref_t<U>, ChunkType, Derived>;

            auto* const ctx = pool_new_ctx<CtxType>(self, value, self.ptr_on_array_);

            auto lbd_equal_asynch = [ctx] // the operand lives in the context: no second copy in the closure
            {
                auto&      chunk       = ctx->chunk;
                const int  elem_offset = ctx->elem_offset;
                const auto proxy       = Base::template make_proxy_with_info<Derived>(ctx);

                // The flusher's ambient chunk size is unrelated to THIS op's chunk:
                // pin the frozen per-op geometry, restored on exit for the
                // flusher's own in-flight write.
                const DynChunkSizeGuard _{proxy.chunk_size()}; // P2169: unnamed, alive to the end of the scope

                int retry_count = 0;

                while (true)
                {
                    const bool is_first = proxy.is_first_value();
                    if (const bool is_second = proxy.is_second_value(); is_first || is_second)
                    {
                        if constexpr (is_not_bool)
                        {
                            chunk.create_value(is_second, proxy.second_value_slot_);
                        }
                        else
                        {
                            chunk.create_value_bool(is_second);
                        }
                    }

                    T* const values_before = chunk.values_load();

                    // Pre-store guard: ensure values_before is a heap buffer.
                    if (chunk.is_constant_ptr(values_before)) [[unlikely]]
                    {
                        internal::replay_retry(retry_count, "lbd_equal_asynch (pre-store)",
                                               static_cast<const void*>(&chunk), elem_offset);
                        continue;
                    }

                    // The element's value before this write -- the chunk's constant
                    // if it was just materialised -- for the marking below.
                    const InT<T> v_old = Base::read_values_async(ctx);

                    if constexpr (build_config::any_check)
                    {
                        // Catch an out-of-range index BEFORE it writes. Compare against
                        // proxy.chunk_size() (frozen at enqueue), NOT the static
                        // static_chunk_size, which is only the default in a dynamic build.
                        if (const unsigned int csz_guard = proxy.chunk_size();
                            std::cmp_greater_equal(elem_offset, csz_guard))
                        {
                            CHUNK_INVARIANT_FAILED("[deferred2A write] elem_offset OUT OF RANGE "
                                                   "(elem_offset={}, chunk_size={}, chunk={})",
                                                   elem_offset, csz_guard, &chunk);
                        }

                        CHUNK_CHECK_VALUES_PTR_C(values_before, "deferred2A.pre_store", &chunk);

                        // Narrow-race re-check: a chunk (re)compressed since
                        // values_load() goes back through the retry loop instead of
                        // being written blind.
                        if (proxy.is_first_value() || proxy.is_second_value()) [[unlikely]]
                        {
                            if (++retry_count > internal::replay_retry_cap)
                            {
                                CHUNK_INVARIANT_FAILED(
                                    "[deferred2A write] chunk keeps reverting to constant before "
                                    "store (chunk={}, elem_offset={}, values_before={}, cur_first_value={}, "
                                    "cur_values={})",
                                    &chunk, elem_offset, static_cast<const void*>(values_before),
                                    static_cast<const void*>(chunk.first_value_ptr()),
                                    static_cast<const void*>(chunk.values_load()));
                            }
                            continue;
                        }
                    }

                    // raw-read: deferred replay, after materialisation -- flushes exclude the stealers.
                    // A relaxed atomic store where zero_any's element stores must be one
                    // (relaxed_element.h): other writers' scans (may_become_uniform)
                    // read this element meanwhile -- as the compound ops' replay does.
                    if constexpr (internal::relaxed_element_stores_v<ChunkT, T>)
                    {
                        internal::store_parts_relaxed(values_before + elem_offset, static_cast<T>(ctx->operand));
                    }
                    else
                    {
                        // raw-read: deferred replay, after materialisation (as above)
                        values_before[elem_offset] = static_cast<T>(ctx->operand);
                    }
                    Base::check_nan_written_async(ctx, static_cast<T>(ctx->operand));

                    // Post-store confirmation.
                    const T* values_after = chunk.values_load();
                    if (values_after != values_before) [[unlikely]]
                    {
                        internal::replay_retry(retry_count, "lbd_equal_asynch (post-store)",
                                               static_cast<const void*>(&chunk), elem_offset);
                        continue;
                    }

                    // Diagnostic checks (any_check only).
                    if constexpr (build_config::any_check)
                    {
                        if (proxy.is_first_value())
                        {
                            CHUNK_INVARIANT_FAILED("lbd_equal_asynch: is_first_value TRUE after successful store! "
                                                   "chunk={} elem_offset={} values_before={} values_after={}",
                                                   &chunk, elem_offset, static_cast<const void*>(values_before),
                                                   static_cast<const void*>(values_after));
                        }
                        if (proxy.is_second_value())
                        {
                            CHUNK_INVARIANT_FAILED("lbd_equal_asynch: is_second_value TRUE after successful store! "
                                                   "chunk={} elem_offset={} values_before={} values_after={}",
                                                   &chunk, elem_offset, static_cast<const void*>(values_before),
                                                   static_cast<const void*>(values_after));
                        }
                        // raw-read: deferred replay, after materialisation -- flushes exclude the stealers
                        const InT<T> readback = values_after[elem_offset];
                        const auto   expected = static_cast<T>(ctx->operand);
                        if (!same_value(static_cast<T>(readback), expected))
                        {
                            CHUNK_INVARIANT_FAILED("lbd_equal_asynch: readback mismatch after store! "
                                                   "chunk={} elem_offset={} expected={} readback={}",
                                                   &chunk, elem_offset, expected, readback);
                        }
                    }

                    // As the compound ops' replay (execute_simple_operation_async): a
                    // replayed write that makes the chunk uniform queues it, or it
                    // waits for the next direct write. After the store, unlike
                    // the direct path: a flush excludes the passes.
                    SecondValueBase::mark_for_compression_if_needed_with_value_async(proxy, v_old,
                                                                                     static_cast<T>(ctx->operand));
                    break;
                }
            };
            self.Base::enqueue_deferred_write(ctx, std::move(lbd_equal_asynch));
        }
    }

    return value;
}

/**
 * @brief Runs a write body on a materialised chunk, bracketed by compression marking.
 *
 * Materialise, snapshot the old value, run the body (which does its own
 * store), then re-mark for compression from the before/after pair.
 *
 * @tparam ModifyFn Callable performing the store.
 * @param modify_fn Write body.
 */
template <typename T, typename Derived, typename ChunkT>
template <typename ModifyFn>
void zero_any::ProxyImpl<T, Derived, ChunkT>::execute_simple_operation(this Derived& self, ModifyFn modify_fn)
{
    // Under fast block compression the body (arithmetic_assign's, the only
    // caller) marks from its own (old, new) pair, read in the same session:
    // marking here as well read the element twice more and ran the same test
    // a second time.
    if constexpr (chunk_config::use_fast_block_compression)
    {
        // A materialised chunk has nothing to materialise: skip
        // ensure_writable_storage(), which re-armed the per-chunk pointers the
        // engine's set_info_on_chunk() (lbd_info) has just armed and tested both
        // constants -- about 44 instructions on every a[i] += x. Inside the
        // write session a materialised chunk stays so (no compressor can take
        // it back to a constant). pattern::Array keeps the full path: its motif
        // chunks are neither constant.
        if (has_motif_state_v<ChunkT> || !self.chunk_.written())
        {
            self.ensure_writable_storage();
        }
        modify_fn();
    }
    else
    {
        self.ensure_writable_storage();
        const InT<T> v_old = self.read_values();

        modify_fn();

        self.mark_for_compression_if_needed_with_value(v_old, self.read_values());
    }
}

/**
 * @brief Replay twin of execute_simple_operation().
 *
 * The file's retry protocol; a failed check restarts the whole body, proxy
 * included, since a compressor may have changed the chunk state, not just its buffer.
 *
 * @tparam Lambda Callable taking the values pointer to write through.
 * @param ctx       Deferred-operation context being replayed.
 * @param operation Write body.
 */
template <typename Derived, typename T, typename ChunkT, bool Enabled>
template <typename Lambda>
void zero_any::ProxyFastCompPolicy<Derived, T, ChunkT, Enabled>::execute_simple_operation_async(this Derived& self,
                                                                                                auto*         ctx,
                                                                                                Lambda        operation)
{
    int retry_count = 0;

    while (true)
    {
        const Derived proxy = Base::template make_proxy_with_info<Derived>(ctx);
        self.ensure_writable_storage_async(proxy);

        const InT<T> v_old = Base::read_values_async(ctx);

        T* const values_before = ctx->chunk.values_load();

        if (ctx->chunk.is_constant_ptr(values_before)) [[unlikely]]
        {
            internal::replay_retry(retry_count, "execute_simple_operation_async (pre-store)",
                                   static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
            continue;
        }

        operation(values_before);

        if (const T* values_after = ctx->chunk.values_load(); values_after != values_before) [[unlikely]]
        {
            internal::replay_retry(retry_count, "execute_simple_operation_async (post-store)",
                                   static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
            continue;
        }

        SecondValueBase::mark_for_compression_if_needed_with_value_async(proxy, v_old, self.read_values());
        break;
    }
}

/**
 * @brief Applies a compound arithmetic operation, materialising only when the result leaves the constant.
 *
 * Computes in `std::common_type_t<T, U>`, truncates to T, then:
 *  - second_value chunk, result != second value: materialise, @p modify_fn stores;
 *  - materialised chunk: store and re-mark for compression;
 *  - second_value chunk, result == second value: nothing (a compressed chunk whose
 *    value does not change must not be materialised).
 *
 * @tparam Op       Binary operation type.
 * @tparam ModifyFn Callable storing the result on the materialised path.
 * @tparam U        Operand type.
 * @param op        Operation to apply.
 * @param operand         Operand.
 * @param modify_fn Store body, invoked as `modify_fn(op)`.
 */
template <typename T, typename Derived, typename ChunkT>
template <typename Op, typename ModifyFn, typename U>
void zero_any::ProxyImpl<T, Derived, ChunkT>::execute_arithmetic_compound_operation(this Derived& self,
                                                                                    Op            op,
                                                                                    const U&      operand,
                                                                                    ModifyFn      modify_fn)
{
    using ComputeType = std::common_type_t<T, BaseT<U>>;

    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(self.chunk_size());
        shrink_array::set_thread_alloc_key(self.alloc_key());
    }

    // A motif chunk (pattern): its elements are motif + offset, its slot holds the
    // offset, not a second value. is_second_value() counts it as compressed, so a
    // result equal to the OFFSET took the "still the second value" branch below:
    // the write was dropped, and the caller's marking then read the motif without
    // its offset (pattern_validation L3: x *= 0 at offset 0). Materialised first,
    // as the replay (execute_arithmetic_compound_operation_async) and the
    // assignment (handle_no_bool_assignment) do; inside the write session, no
    // pass compresses it again before the store.
    if constexpr (has_motif_state_v<ChunkT>)
    {
        if (ChunkT::is_motif_ptr(self.chunk_.values_load())) [[unlikely]]
        {
            self.chunk_.create_value(true, self.BaseSpec::second_value_slot_);
        }
    }

    const InT<T> v_old = self.read_values();

    const auto v_new_precise =
        static_cast<ComputeType>(op(static_cast<ComputeType>(v_old), static_cast<ComputeType>(operand)));
    const auto v_new_truncated = static_cast<T>(v_new_precise);

    const bool second_value = self.is_second_value();

    if constexpr (is_not_bool)
    {
        const bool will_be_not_second_value =
            !same_value(v_new_truncated, static_cast<T>(self.BaseSpec::second_value_slot_.get())) && second_value;

        if (will_be_not_second_value)
        {
            self.chunk_.create_value(true, self.BaseSpec::second_value_slot_);

            modify_fn(op);
        }
        else if (self.SecondValueBase::is_not_second_value())
        {
            self.Base::store_value(v_new_truncated);

            self.mark_for_compression_if_needed_with_value(v_old, v_new_truncated);
        }
    }
    else
    {
        // bool: second_value means "all true".
        const bool will_be_not_second_value = !v_new_truncated && second_value;

        if (will_be_not_second_value)
        {
            self.chunk_.create_value_bool(true);
            modify_fn(op);
        }
        else if (self.Base::is_not_second_value())
        {
            self.chunk_.assert_writable_buffer(self.chunk_.values_load());

            self.Base::store_value(v_new_truncated);
            self.mark_for_compression_if_needed_with_value(v_old, v_new_truncated);
        }
    }
}

/**
 * @brief Replay twin of execute_arithmetic_compound_operation().
 *
 * Same three-way branch, each arm under the retry protocol. The no-op arm is
 * re-tested before exiting: the state it was decided on may have changed.
 *
 * @tparam Op  Binary operation type.
 * @tparam Body Callable storing the result on the materialised path.
 * @tparam U   Operand type.
 * @param ctx Deferred-operation context being replayed.
 * @param op  Operation to apply.
 * @param operand   Operand.
 * @param lbd Store body, invoked as `lbd(op)`.
 */
template <typename Derived, typename T, typename ChunkT, bool Enabled>
template <typename Op, typename Body, typename U>
void zero_any::ProxyFastCompPolicy<Derived, T, ChunkT, Enabled>::execute_arithmetic_compound_operation_async(
    auto*    ctx,
    Op       op,
    const U& operand,
    Body     lbd) const
{
    using ComputeType = std::common_type_t<T, BaseT<U>>;

    int retry_count = 0;

    while (true)
    {
        // Rebuilt each iteration: it caches state that must be fresh.
        const Derived proxy = Base::template make_proxy_with_info<Derived>(ctx);

        // create_value below must allocate at THIS op's frozen geometry, not the
        // stale per-thread size: otherwise the store overflows the buffer (heap
        // corruption detected only at a later free).
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(proxy.chunk_size());
            shrink_array::set_thread_alloc_key(proxy.alloc_key());
        }

        // A motif chunk (pattern): its elements are motif + offset, the slot
        // holds the offset, not a second value -- the read and the branches below
        // would take it for a constant. Materialised first, as the write path does
        // (perform_core_assignment).
        if constexpr (has_motif_state_v<ChunkT>)
        {
            if (ChunkT::is_motif_ptr(ctx->chunk.values_load())) [[unlikely]]
            {
                ctx->chunk.create_value(true, proxy.second_value_slot_);
                continue; // the proxy and its state, rebuilt
            }
        }

        const InT<T> v_old = Base::read_values_async(ctx);
        const auto   v_new_precise =
            static_cast<ComputeType>(op(static_cast<ComputeType>(v_old), static_cast<ComputeType>(operand)));
        const auto v_new_truncated = static_cast<T>(v_new_precise);

        const bool second_value = proxy.is_second_value();

        if constexpr (is_not_bool)
        {
            if (const bool will_be_not_second_value =
                    !same_value(v_new_truncated, static_cast<T>(proxy.second_value_slot_.get())) && second_value;
                will_be_not_second_value)
            {
                ctx->chunk.create_value(true, proxy.second_value_slot_);

                const T* values_before = ctx->chunk.values_load();

                if (ctx->chunk.is_constant_ptr(values_before)) [[unlikely]]
                {
                    internal::replay_retry(retry_count, "execute_arithmetic_compound_operation_async (decompress path)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                lbd(op);

                if (const T* values_after = ctx->chunk.values_load(); values_after != values_before) [[unlikely]]
                {
                    internal::replay_retry(retry_count,
                                           "execute_arithmetic_compound_operation_async (decompress path post-store)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                break;
            }
            if (proxy.is_not_second_value())
            {
                const T* values_before = ctx->chunk.values_load();

                if (ctx->chunk.is_constant_ptr(values_before)) [[unlikely]]
                {
                    internal::replay_retry(retry_count, "execute_arithmetic_compound_operation_async (heap path)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                Base::store_value_async(ctx, v_new_truncated);

                if (const T* values_after = ctx->chunk.values_load(); values_after != values_before) [[unlikely]]
                {
                    internal::replay_retry(retry_count,
                                           "execute_arithmetic_compound_operation_async (heap path post-store)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                proxy.mark_for_compression_if_needed_with_value(v_old, v_new_truncated);
                break;
            }
            {
                // No-op arm (result == second value on second_value): re-test before exiting.
                if (proxy.is_second_value() &&
                    same_value(v_new_truncated, static_cast<T>(proxy.second_value_slot_.get())))
                {
                    break;
                }
                // State changed between decision and now: retry.
                internal::replay_retry(retry_count, "execute_arithmetic_compound_operation_async (no-op path)",
                                       static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
            }
        }
        else
        {
            // bool: the same protocol, second value = true. Unreachable today (no
            // compound operator on a bool proxy); kept complete so a future one
            // does not skip the protocol.
            if (const bool will_be_not_second_value = !v_new_truncated && second_value; will_be_not_second_value)
            {
                ctx->chunk.create_value_bool(true);

                const T* values_before = ctx->chunk.values_load();
                if (ctx->chunk.is_constant_ptr(values_before)) [[unlikely]]
                {
                    internal::replay_retry(retry_count,
                                           "execute_arithmetic_compound_operation_async (bool, decompress path)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                lbd(op);

                if (ctx->chunk.values_load() != values_before) [[unlikely]]
                {
                    internal::replay_retry(
                        retry_count, "execute_arithmetic_compound_operation_async (bool, decompress path post-store)",
                        static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }
                break;
            }
            if (proxy.is_not_second_value())
            {
                const T* values_before = ctx->chunk.values_load();
                if (ctx->chunk.is_constant_ptr(values_before)) [[unlikely]]
                {
                    internal::replay_retry(retry_count, "execute_arithmetic_compound_operation_async (bool, heap path)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                Base::store_value_async(ctx, v_new_truncated);

                if (ctx->chunk.values_load() != values_before) [[unlikely]]
                {
                    internal::replay_retry(retry_count,
                                           "execute_arithmetic_compound_operation_async (bool, heap path post-store)",
                                           static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
                    continue;
                }

                proxy.mark_for_compression_if_needed_with_value(v_old, v_new_truncated);
                break;
            }
            if (proxy.is_second_value() && v_new_truncated)
            {
                break;
            }
            // State changed between decision and now: retry.
            internal::replay_retry(retry_count, "execute_arithmetic_compound_operation_async (bool, no-op path)",
                                   static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
        }
    }
}
/**
 * @brief Runs an in-place write body (bitwise, ++/--) on a materialised chunk.
 *
 * Like execute_simple_operation(), but the body writes through the values array.
 *
 * @note The old value is snapshotted BEFORE materialising here, AFTER in
 *       execute_simple_operation(). Same value either way, but do not assume
 *       the two wrappers order these steps alike.
 *
 * @tparam ModifyFn Callable taking the values array.
 * @param modify_fn Write body.
 */
template <typename T, typename Derived, typename ChunkT>
template <typename ModifyFn>
void zero_any::ProxyImpl<T, Derived, ChunkT>::execute_inplace_operation(this Derived& self, ModifyFn modify_fn)
{
    const InT<T> v_old = self.read_values();

    self.ensure_writable_storage();

    internal::modify_element<ChunkT, T>(self.values_, self.elem_offset_, modify_fn);

    self.mark_for_compression_if_needed_with_value(v_old, self.read_values());
}

// Replay twin of execute_inplace_operation(), under the retry protocol. Check
// builds assert the chunk did not go back to a constant during the store.
template <typename Derived, typename T, typename ChunkT, bool Enabled>
template <typename Lambda>
void zero_any::ProxyFastCompPolicy<Derived, T, ChunkT, Enabled>::execute_inplace_operation_async(
    this const Derived& self,
    auto*               ctx,
    Lambda              operation)
{
    int retry_count = 0;

    while (true)
    {
        const Derived proxy = Base::template make_proxy_with_info<Derived>(ctx);

        self.ensure_writable_storage_async(proxy);

        // After the materialisation, as execute_simple_operation_async: a motif
        // chunk (pattern) read raw would miss its offset. Best-effort; re-checked
        // by the post-store test.
        const InT<T> v_old = Base::read_values_async(ctx);

        T* const values_before = ctx->chunk.values_load();

        if (ctx->chunk.is_constant_ptr(values_before)) [[unlikely]]
        {
            internal::replay_retry(retry_count, "execute_inplace_operation_async (pre-store)",
                                   static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
            continue;
        }

        internal::modify_element<ChunkT, T>(values_before, ctx->elem_offset, operation);

        if (const T* values_after = ctx->chunk.values_load(); values_after != values_before) [[unlikely]]
        {
            internal::replay_retry(retry_count, "execute_inplace_operation_async (post-store)",
                                   static_cast<const void*>(&ctx->chunk), ctx->elem_offset);
            continue;
        }

        if constexpr (build_config::any_check)
        {
            if (proxy.is_first_value())
            {
                CHUNK_INVARIANT_FAILED("execute_inplace_operation_async: is_first_value TRUE after store! "
                                       "chunk={} elem_offset={}",
                                       &ctx->chunk, ctx->elem_offset);
            }
            if (proxy.is_second_value())
            {
                CHUNK_INVARIANT_FAILED("execute_inplace_operation_async: is_second_value TRUE after store! "
                                       "chunk={} elem_offset={}",
                                       &ctx->chunk, ctx->elem_offset);
            }
        }

        SecondValueBase::mark_for_compression_if_needed_with_value_async(proxy, v_old, self.read_values());
        break;
    }
}
/**
 * @brief Compound operation entry point, with an absorbing-element short-circuit.
 *
 * Applies any foreign deferred write on this offset first, so the RMW sees a
 * truthful old value, then delegates to ProxyBase::apply_atomic_op(). Skipped
 * when the current value is `first_value`, which absorbs the callers'
 * operations (`0 * v == 0`).
 *
 * @tparam U  Operand type.
 * @tparam Op Binary operation type.
 * @param op Operation to apply.
 * @param operand  Operand.
 */
template <typename T, typename Derived, typename ChunkT>
template <typename U, typename Op>
void zero_any::ProxyImpl<T, Derived, ChunkT>::apply_compound_operation(this Derived& self,
                                                                       Op            op,
                                                                       InT<U>        operand) noexcept
{
    self.check_not_stale();
    // No set_info_on_chunk() here: nothing before apply_atomic_op() reads the
    // cached pointers, and under fast block compression the engine arms them
    // (write_with_optional_lock_info's lbd_info). Arming here would do it twice.

    // Apply any foreign deferred write to this offset before reading v_old, so
    // the RMW cannot clobber it (see arithmetic_assign). Outside begin_write.
    self.chunk_.reader_sync(self.elem_offset_);

    // Outside the write session: read under a ReadSection, or a pass may release
    // (and a materialisation zero-fill) the buffer between the pointer and the
    // element loads, and the shortcut below would drop the operation
    // (read_reclaim_validation, mode `compound`).
    const InT<T> v_old = self.Base::read_values_outside_session();

    // first_value absorbs (0 * operand == 0) when the operation keeps it. Racy
    // but safe: a concurrent writer cannot make the "was first_value" branch
    // wrong, provided v_old is a value the element really held (hence the
    // ReadSection).
    if (const auto first = static_cast<T>(ChunkT::first_value); same_value(v_old, first))
    {
        // Not kept (0 / 0, 0 * inf: NaN; 0 * -1: -0.0, see op_keeps_value): the
        // result is op(first, operand), written as an assignment, which
        // materialises a constant chunk. Not apply_atomic_op(): it takes the
        // chunk for materialised, and would write into the shared constant.
        if constexpr (std::is_floating_point_v<T> || internal::is_std_complex<T>::value)
        {
            if (!op_keeps_value(op, first, operand))
            {
                static_cast<void>(self.template assign_impl<T>(static_cast<T>(op(first, static_cast<T>(operand)))));
            }
        }
    }
    else
    {
        // Serial build: apply_atomic_op() runs the body without the engine's
        // lbd_info, and the body reads second_value_slot.
        if constexpr (!chunk_config::use_fast_block_compression)
        {
            self.set_info_on_chunk();
        }
        // An operand the operation cannot take as it is -- an integer for a
        // std::complex, whose operators are templates -- goes in as a T.
        if constexpr (std::is_invocable_r_v<T, Op, T, BaseT<U>>)
        {
            self.Base::apply_atomic_op(op, operand, v_old);
        }
        else
        {
            self.Base::apply_atomic_op(op, static_cast<T>(operand), v_old);
        }
    }
}

// ---------------------------------------------------------------------------
// shrink_array::PointerMap<ChunkT, SmallN>
// ---------------------------------------------------------------------------

template <typename ChunkT, size_t SmallN>
[[nodiscard]] int zero_any::PointerMap<ChunkT, SmallN>::get_array_id(Key key) const noexcept
{
    const internal::RegistryReadLock registry_lock(internal::registry_mutex());
    if (!using_big_)
    {
        for (const auto& [entry_key, arr] : small_)
        {
            if (entry_key == key)
            {
                return arr;
            }
        }
        CHUNK_INVARIANT_FAILED("[zero_any::PointerMap get_array_id] key NOT FOUND: this={} size={} key={}", this,
                               small_.size(), key);
    }

    if (const auto it = big_.find(key); it != big_.end())
    {
        return it->second;
    }
    CHUNK_INVARIANT_FAILED("[zero_any::PointerMap get_array_id] key NOT FOUND: this={} size={} key={}", this,
                           big_.size(), key);
}

template <typename ChunkT, size_t SmallN>
void zero_any::PointerMap<ChunkT, SmallN>::erase(Key key) noexcept
{
    const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
    if (!using_big_)
    {
        for (auto it = small_.begin(); it != small_.end(); ++it)
        {
            if (it->first == key)
            {
                small_.erase(it);
                return;
            }
        }
    }
    else
    {
        // ankerl's erase throws on a key it finds changed; ~zero_any::Array
        // calls this and is noexcept: fail with the key instead.
        try
        {
            big_.erase(key);
        }
        catch (const std::exception& e)
        {
            CHUNK_INVARIANT_FAILED("[zero_any::PointerMap erase] failed: {} (this={} key={})", e.what(), this, key);
        }
    }
}

template <typename ChunkT, size_t SmallN>
void zero_any::PointerMap<ChunkT, SmallN>::insert(Key key, int array_id)
{
    const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
    if (!using_big_)
    {
        small_.emplace_back(key, array_id);

        if (small_.size() > SmallN)
        {
            using_big_ = true;
            big_.reserve(small_.size());
            for (const auto& [small_key, arr] : small_)
            {
                big_[small_key] = arr;
            }
            small_.clear();
        }
    }
    else
    {
        big_[key] = array_id;
    }
}

template <typename ChunkT, size_t SmallN>
bool zero_any::PointerMap<ChunkT, SmallN>::set_array_id(Key key, int new_array_id) noexcept
{
    const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
    if (!using_big_)
    {
        for (auto& [k, arr] : small_)
        {
            if (k == key)
            {
                arr = new_array_id;
                return true;
            }
        }
        return false;
    }

    const auto it = big_.find(key);
    if (it == big_.end())
    {
        return false;
    }
    it->second = new_array_id;
    return true;
}

template <typename ChunkT, size_t SmallN>
bool zero_any::PointerMap<ChunkT, SmallN>::swap_keys(Key key_a, Key key_b) noexcept
{
    const internal::RegistryWriteLock registry_lock(internal::registry_mutex());
    int                               na = 0;
    int                               n  = 0;
    bool                              fa = false;
    bool                              fb = false;
    if (!using_big_)
    {
        for (const auto& [key, arr] : small_)
        {
            if (key == key_a)
            {
                na = arr;
                fa = true;
            }
            if (key == key_b)
            {
                n  = arr;
                fb = true;
            }
        }
        if (!fa || !fb)
        {
            return false;
        }
        for (auto& [key, arr] : small_)
        {
            if (key == key_a)
            {
                arr = n;
            }
            else if (key == key_b)
            {
                arr = na;
            }
        }
        return true;
    }

    const auto ia = big_.find(key_a);
    const auto ib = big_.find(key_b);
    if (ia == big_.end() || ib == big_.end())
    {
        return false;
    }
    std::swap(ia->second, ib->second);
    return true;
}

template <typename ChunkT, size_t SmallN>
template <typename F>
void zero_any::PointerMap<ChunkT, SmallN>::for_each_key(F&& func) const
{
    if (!using_big_)
    {
        for (const auto& [key, arr] : small_)
        {
            func(key);
        }
    }
    else
    {
        for (const auto& [key, arr] : big_)
        {
            func(key);
        }
    }
}

// ---------------------------------------------------------------------------
// shrink_array::ProxySpec<T, Derived, ChunkT>
// ---------------------------------------------------------------------------

template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxySpec<T, Derived, ChunkT>::resize(int array_count, int chunk_count_old, int chunk_count)
{
    auto&      row  = array_second_value[static_cast<std::size_t>(array_count)];
    const auto held = static_cast<int>(row.size());
    // Keeps [0, min(old, new)); new slots value-initialised (by a team for a large array).
    parallel_storage_init::resize_filled(row, static_cast<std::size_t>(chunk_count), SecondValueSlotT{});
    // Clear from the OLD count too: the row may hold more than chunk_count_old entries.
    // Only up to what it held: resize_filled() initialised the rest.
    for (int k = chunk_count_old; k < std::min(held, chunk_count); ++k)
    {
        row[static_cast<std::size_t>(k)] = SecondValueSlotT{};
    }
}

template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxySpec<T, Derived, ChunkT>::clear([[maybe_unused]] int array_id)
{
    // Released, not just emptied: a re-chunk destroys the old storage under its own
    // array_id, so a row left allocated leaks at every re-chunk. Swap with an empty
    // row: `= {}` would keep the capacity.
    if (array_id >= 0 && static_cast<std::size_t>(array_id) < array_second_value.size())
    {
        SecondValueRowT().swap(array_second_value[static_cast<std::size_t>(array_id)]);
    }
}

// ---------------------------------------------------------------------------
// shrink_array::ProxySpec<bool, Derived, ChunkT>
// ---------------------------------------------------------------------------

template <typename Derived, typename ChunkT>
void zero_any::ProxySpec<bool, Derived, ChunkT>::resize(int array_count, int chunk_count_old, int chunk_count)
{
    realloc_unique(array_second_value[array_count], chunk_count_old, chunk_count);

    // realloc_unique leaves the new tail indeterminate: fill it here.
    if (chunk_count > chunk_count_old)
    {
        std::ranges::fill(array_second_value[array_count].get() + chunk_count_old,
                          array_second_value[array_count].get() + chunk_count, false);
    }
}

// ---------------------------------------------------------------------------
// shrink_array::ProxyImpl<T, Derived, ChunkT>
// ---------------------------------------------------------------------------

template <typename T, typename Derived, typename ChunkT>
const zero_any::ProxyImpl<T, Derived, ChunkT>&
zero_any::ProxyImpl<T, Derived, ChunkT>::operator=(this Derived& self, const ProxyImpl& from) noexcept
{
    if (std::addressof(from) != std::addressof(self)) // operator& is deleted
    {
        const InT<T> value = static_cast<T>(from); // complete before the write starts
        self.template assign_impl<T>(value);
    }
    return self;
}

template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::set_array_id() noexcept
{
    // Armed by the array's operator[]: nothing to look up. A proxy armed otherwise
    // (replay reconstruction, only the array pointer set) resolves it through the registry.
    if (array_id_ >= 0) [[likely]]
    {
        if constexpr (build_config::any_check)
        {
            // Once per (array, array_id) and registry generation, not per write:
            // see verify_once_per_generation().
            internal::verify_once_per_generation(ptr_on_array_, std::pair{ptr_on_array_, array_id_},
                                                 [this]
                                                 {
                                                     if (array_id_ != array_registry->get_array_id(ptr_on_array_))
                                                     {
                                                         CHUNK_INVARIANT_FAILED(
                                                             "zero_any::ProxyImpl::set_array_id: armed array_id {} "
                                                             "differs from the registry's for array {}",
                                                             array_id_, ptr_on_array_);
                                                     }
                                                 });
        }
        return;
    }
    array_id_ = array_registry->get_array_id(ptr_on_array_);
}

template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::clear_chunk_tables(int array_id)
{
    BaseSpec::clear(array_id);
    // Released, not just emptied (clear() keeps the capacity): every re-chunk would
    // leave one byte per old chunk behind.
    parallel_storage_init::NoInitVector<ConstSlot>().swap(const_slots[array_id]);
    // Same for the candidate flags.
    Base::release_chunk_tables(array_id);
}

template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::create_value(SecondValueRef<T> second_value_slot) const noexcept
{
    if constexpr (build_config::chunk_dynamic)
    {
        // Set the per-thread active size from THIS array right before materialising, so a
        // write on any worker allocates from the right size pool.
        shrink_array::set_thread_chunk_size(this->chunk_size());
        shrink_array::set_thread_alloc_key(this->alloc_key());
    }
    if constexpr (is_not_bool)
    {
        chunk_.create_value(is_second_value(), second_value_slot);
    }
    else
    {
        static_assert(false, "create_value(..., second value) is for non-bool elements: use create_value_bool()");
    }
}

template <typename T, typename Derived, typename ChunkT>
void zero_any::ProxyImpl<T, Derived, ChunkT>::create_value_bool() const noexcept
{
    if constexpr (build_config::chunk_dynamic)
    {
        shrink_array::set_thread_chunk_size(this->chunk_size());
        shrink_array::set_thread_alloc_key(this->alloc_key());
    }
    if constexpr (is_bool)
    {
        chunk_.create_value_bool(is_second_value());
    }
    else
    {
        static_assert(false, "create_value_bool() is for bool elements: use create_value(..., second value)");
    }
}

template <typename T, typename Derived, typename ChunkT>
[[nodiscard]] bool
zero_any::ProxyImpl<T, Derived, ChunkT>::should_mark_for_compression(InT<T> old_value,
                                                                     InT<T> new_value,
                                                                     InT<T> second_value,
                                                                     InT<T> first_value) const noexcept
{
    if (CompressionManager<T, ChunkType>::should_mark_for_compression(old_value, new_value, second_value, first_value))
    {
        return true;
    }
    if constexpr (has_motif_state_v<ChunkT>)
    {
        // The completion rule (docs/algo_pattern.md, section 4): a write of the chunk's
        // first or last element queues it; the pass's scan tells a motif from the rest.
        if (static_cast<const Derived*>(this)->is_completion_write())
        {
            return true;
        }
    }
    // discover: a first second value; change: a chunk turning uniform at a third
    // value -- the pass's scan tells.
    const bool discover = (same_value(second_value, first_value) && !same_value(new_value, first_value));
    const bool change   = (!same_value(second_value, first_value) && !same_value(new_value, second_value) &&
                           !same_value(new_value, old_value));
    // elsewhere: the chunk has a second value V, and this write is of a third value W,
    // over W too (which change leaves out). Only for the types with the filter: without
    // it every write of varied data into such a chunk would queue it.
    bool elsewhere = false;
    if constexpr (internal::relaxed_parts_access_v<T>)
    {
        elsewhere = !same_value(second_value, first_value) && !same_value(new_value, first_value) &&
                    !same_value(new_value, second_value);
    }
    if (!discover && !change && !elsewhere)
    {
        return false;
    }
    if constexpr (chunk_config::use_fast_block_compression)
    {
        // Flag up: queued (queue_as_candidate() is then a no-op), or being handed
        // back by its pass (it notes the write: queue_flag.h) -- no need for the filter
        // either way. One relaxed load; the filter's reads are only paid once the pass
        // has reset the flag.
        if (this->candidate_flag_ != nullptr && this->candidate_flag_->load(std::memory_order_relaxed) != 0)
        {
            return true;
        }
    }
    return may_become_uniform(new_value);
}

template <typename T, typename Derived, typename ChunkT>
[[nodiscard]] bool zero_any::ProxyImpl<T, Derived, ChunkT>::may_become_uniform(InT<T> value) const noexcept
{
    if constexpr (!internal::relaxed_parts_access_v<T>)
    {
        return true;
    }
    else
    {
        // The elements below size(): the last reference element of an array's partial
        // last chunk is its last one below the size, never one of the tail past it
        // (which keeps the old constant, and would refuse every such chunk).
        const auto chunk_sz = static_cast<int>(this->candidate_elems().at(this->chunk_index_).scan_count());
        if (chunk_sz < 3) [[unlikely]]
        {
            return true;
        }
        const int offset = this->elem_offset_;
        const int r0     = (offset == 0) ? 1 : 0;
        const int r1     = (offset == chunk_sz - 1) ? chunk_sz - 2 : chunk_sz - 1;
        return same_value(static_cast<T>(this->chunk_.read_value_scan_relaxed(r0)), static_cast<T>(value)) &&
               same_value(static_cast<T>(this->chunk_.read_value_scan_relaxed(r1)), static_cast<T>(value));
    }
}

} // namespace shrink_array