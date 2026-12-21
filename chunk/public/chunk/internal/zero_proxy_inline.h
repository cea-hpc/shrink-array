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

#include <atomic>      // std::atomic_thread_fence, std::memory_order_seq_cst
#include <cstddef>     // std::size_t
#include <type_traits> // std::common_type_t
#include <memory>      // std::addressof (operator=: operator& is deleted)
#include <utility>     // std::move

#include "chunk/internal/in_t.h"       // InT<T>
#include "chunk/internal/zero_proxy.h" // the declarations these bodies belong to
#include "chunk/config.h" // chunk_config::use_compression_with_counter, chunk_config::use_fast_block_compression
#include "chunk/internal/pmp_chunk.h"                   // get_thr_rank_fast
#include "chunk/internal/arithmetic_context.h"          // ArithmeticAffectationProxyContext
#include "chunk/internal/concept_is_clean_assignment.h" // BaseT
#include "chunk/internal/read_reclaim.h"    // read_reclaim::PassScope (perform_compression / compress in a region)
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED
#include "chunk/log.h"                      // CHUNK_LOG, CHUNK_LOG_ALWAYS
#include "chunk/internal/same_value.h"      // same_value

namespace shrink_array
{

template <typename T>
const zero::Proxy<T>& zero::Proxy<T>::operator=(const zero::Proxy<T>& from) noexcept
{
    // std::addressof: Proxy's operator& is deleted (no element address).
    if (std::addressof(from) != this)
    {
        // Read through operator T() (the dirty-bit gated read), complete before
        // the write starts: no reader/writer nesting even in the same chunk.
        const InT<T> value = static_cast<T>(from);

        // Write through the engine (handshake / deferred path, WAW-erase,
        // compression marking, zero counter). Do not store inline: it could
        // land in a CAS-swapped buffer, be overwritten by an older deferred
        // replay, or drift the zero counter.
        assign_impl<T>(value);
    }

    return *this;
}

template <typename Derived, typename T>
void zero::ProxyFastCompPolicy<Derived, T, false>::manage_full_zero(this const Derived& self, bool pending)
{
    const T            zero = Chunk<T>::first_value;
    const unsigned int n    = self.count_raw_equal(zero, pending);
    if (n == self.chunk_size())
    {
        self.chunk_.compress_and_release();
        return;
    }
    // The counter drifted (a raw store): keep the chunk, finish the write, re-state the count.
    if (pending)
    {
        self.raw_elem_set(zero);
    }
    // Through the proxy: the counter base of Chunk<T> befriends zero::Proxy<T> only.
    self.resync_n_val_eq_zero(static_cast<CounterValueT>(n));
}

template <typename T>
T* zero::Proxy<T>::perform_core_assignment(T* vals, InT<T> value) const noexcept
{
    if constexpr (chunk_config::use_compression_with_counter)
    {
        if (same_value(value, static_cast<T>(Chunk<T>::first_value)))
        {
            if (is_not_constant())
            {
                // raw-read: serial counter mode (no fast block compression, no concurrent pass)
                if (!same_value(values_[elem_offset_], Chunk<T>::first_value))
                {
                    chunk_.inc_n_val_eq_zero();
                }

                if (chunk_.is_full_zero(this->chunk_size()))
                {
                    this->manage_full_zero(/*pending=*/true);
                    return vals;
                }
            }
        }
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        else if (is_not_constant() && same_value(values_[elem_offset_], Chunk<T>::first_value))
        {
            chunk_.dec_n_val_eq_zero();
        }
    }

    if constexpr (chunk_config::stats)
    {
        inc_chunk_write<ChunkType>(value);
    }

    if (const bool need_alloc = this->is_first_value(vals); need_alloc)
    {
        // Counter-mode state across the allocation; empty work otherwise.
        class
        {
          public:
            void capture(const Proxy* proxy) noexcept
            {
                if constexpr (chunk_config::use_compression_with_counter)
                {
                    was_const = proxy->is_constant();
                }
            }

            void apply(const Proxy* proxy, T val)
            {
                if constexpr (chunk_config::use_compression_with_counter)
                {
                    if (was_const)
                    {
                        proxy->chunk_.set_n_val_eq_zero(proxy->chunk_size() - 1);
                    }
                    else if (same_value(val, Chunk<T>::first_value))
                    {
                        proxy->chunk_.inc_n_val_eq_zero();
                    }
                }
            }

            [[maybe_unused]] bool was_const = false;
        } state;

        state.capture(this);

        create_value();

        state.apply(this, value);

        // The one reload: a concurrent writer may have won create_value()'s CAS
        // (ours went back to the pool). Materialised now, so stable until the
        // session ends.
        vals = chunk_.values_load();
    }

    Base::store_value_at(vals, value);

    return vals;
}

/**
 * @brief Core unified logic for compression marking.
 * Marks on a qualifying transition, or when memory differs from the expected
 * state (a concurrent write).
 */
template <typename Derived, typename T, bool Enabled>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::mark_for_compression_core(this const Derived& self,
                                                                               InT<T>              old_value,
                                                                               InT<T>              new_value,
                                                                               InT<T>              expected_in_memory)
{
    if constexpr (!chunk_config::write_marking)
    {
        return;
    }
    if (should_mark_for_compression(old_value, new_value) || !same_value(self.read_values(), expected_in_memory))
        [[unlikely]]
    {
        self.queue_as_candidate();
    }
}

template <typename Derived, typename T, bool Enabled>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::mark_for_compression_core(this const Derived& self,
                                                                               InT<T>              old_value,
                                                                               InT<T>              new_value,
                                                                               InT<T>              expected_in_memory,
                                                                               const T*            vals)
{
    if constexpr (!chunk_config::write_marking)
    {
        return;
    }
    // Same test; the race check reads the element again, not the pointer.
    if (should_mark_for_compression(old_value, new_value) || !same_value(self.read_values_at(vals), expected_in_memory))
        [[unlikely]]
    {
        self.queue_as_candidate();
    }
}

template <typename T>
template <typename Op, typename Body, typename U>
void zero::Proxy<T>::execute_arithmetic_compound_operation(Op op, [[maybe_unused]] const U& operand, Body lbd)
{
    using ComputeType = std::common_type_t<T, BaseT<U>>;

    // No compression pass from here: this body runs inside the rank's writer
    // window, so start()'s "no writer" wait would see our own flag and run to
    // its budget, and perform_compression() would clear the dangerous flag the
    // post-end_write driver acts on. The engine drives the pass after end_write().

    const bool was_not_written = !chunk_.written();

    if (was_not_written)
    {
        create_value();
        lbd(op);
    }
    else
    {
        // const T, not InT<T>: a snapshot read before the store below and
        // used after it (in_t.h, corollary for local variables).
        // raw-read: write session -- the write/compress handshake keeps compressors off this chunk
        const T v_old = values_[elem_offset_];

        const ComputeType v_new_precise = op(static_cast<ComputeType>(v_old), static_cast<ComputeType>(operand));

        const auto v_new = static_cast<T>(v_new_precise);

        // raw-read: write session -- the write/compress handshake keeps compressors off this chunk
        values_[elem_offset_] = v_new;
        Base::check_nan_written(v_new);

        if constexpr (chunk_config::use_fast_block_compression)
        {
            this->mark_for_compression_if_needed_with_value(v_old, v_new);
        }
    }
}

// ─── The zero::Proxy replay bodies (`*_async`) and the hypothesis they rest on ──
//
// The `_async` bodies below (execute_arithmetic_compound_operation_async,
// the deferred body of assign_impl, execute_simple_operation_async,
// execute_inplace_operation_async) are called ONLY from a flush drain
// (CompressionManager::flush_deferred() / flush_chunk_all_ranks()). Both
// drains announce the flush and wait out the in-flight hard compressors.
// Invariant: NO COMPRESSOR CAN CHANGE `values` DURING A REPLAY, so these
// bodies load the values pointer once and store through it, with no retry:
//
//   - the block passes (make_block_compression) go through
//     CompressionManager::start(), which refuses while a flush is announced;
//   - Chunk::compress_sweep_rank (phase-end sweep) and
//     RechunkHooks::rechunk_drop_candidates (after the re-chunk's own flush,
//     serial) call compress() directly, bypassing start(): safe only because
//     they run where no drain can. check_no_flush_outside_start()
//     (block_pass_precheck.h) trips in check builds otherwise.
//
// (The re-chunk's fold has no zero branch: array_chunk_rechunk_refill_inline.h, fold_back.)
//
// zero_any::Proxy's twins (zero_any_proxy_inline.h) carry a retry loop instead. Do not add a
// compressor bypassing start() where a drain can run, nor call an `_async`
// body outside a drain: the store would land in a released buffer and be lost
// silently. check_replay_store() below catches it in check builds.

namespace internal
{
/// @brief Check builds: the chunk's values pointer is still the one the replay
///        stored through. A difference means the hypothesis above no longer
///        holds and the store is lost.
/// @param chunk     Chunk the replay wrote to.
/// @param stored_to Values pointer the store went through.
/// @param where     Replay body, for the message.
/// @param elem_offset       Element offset, for the message.
template <typename ChunkT, typename T>
void check_replay_store([[maybe_unused]] ChunkT&     chunk,
                        [[maybe_unused]] const T*    stored_to,
                        [[maybe_unused]] const char* where,
                        [[maybe_unused]] int         elem_offset) noexcept
{
    if constexpr (build_config::any_check)
    {
        if (chunk.values_load() != stored_to) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED(
                "{}: values changed during a deferred replay (chunk={} elem_offset={}): a compressor ran "
                "outside CompressionManager::start() or the replay ran outside a flush drain; "
                "the store is lost",
                where, &chunk, elem_offset);
        }
    }
}
} // namespace internal

/// @brief Replay of a compound arithmetic operation (zero).
/// @pre Called from a flush drain only -- see "The zero::Proxy replay bodies" above.
template <typename Derived, typename T, bool Enabled>
template <typename Op, typename Lambda, typename U>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::execute_arithmetic_compound_operation_async(
    auto*                     ctx,
    Op                        op,
    [[maybe_unused]] const U& operand,
    Lambda                    lbd) const
{
    using ComputeType = std::common_type_t<T, BaseT<U>>;

    const bool was_not_written = !ctx->chunk.written();

    if (was_not_written)
    {
        ctx->chunk.create_value();
        [[maybe_unused]] const T* const materialised = ctx->chunk.values_load();

        lbd(op);

        internal::check_replay_store(ctx->chunk, materialised, "execute_arithmetic_compound_operation_async",
                                     ctx->elem_offset);
    }
    else
    {
        const Proxy proxy = Base::template make_proxy_with_info<Derived>(ctx);

        auto&     chunk_loc   = ctx->chunk;
        const int elem_offset = ctx->elem_offset;

        T* const values_ptr = chunk_loc.values_load();

        const T old_value = values_ptr[elem_offset];

        const ComputeType res = op(static_cast<ComputeType>(old_value), static_cast<ComputeType>(operand));

        const auto final_val = static_cast<T>(res);

        values_ptr[elem_offset] = final_val;
        internal::check_replay_store(chunk_loc, values_ptr, "execute_arithmetic_compound_operation_async", elem_offset);
        Base::check_nan_written_async(ctx, final_val);

        mark_for_compression_if_needed_with_value_async(proxy, old_value, final_val);
    }
}

template <typename T>
template <typename U>
T zero::Proxy<T>::assign_impl(InT<U> value) noexcept
{
    this->check_not_stale();
    if (is_constant_and_zero(value))
    {
        return value;
    }

    // Do not hoist `need_alloc = is_constant()` here: an acquire load paid by
    // every write for a test only the `value == zero` branch makes.
    if constexpr (chunk_config::use_compression_with_counter)
    {
        // The stored value, not the operand: char = 256 stores a zero.
        if (same_value(static_cast<T>(value), zero))
        {
            if (is_constant())
            {
                return zero;
            }

            // raw-read: serial counter mode (no fast block compression, no concurrent pass)
            if (!same_value(values_[elem_offset_], zero))
            {
                chunk_.inc_n_val_eq_zero();
            }

            if (chunk_.is_full_zero(this->chunk_size()))
            {
                this->manage_full_zero(/*pending=*/true);
                return zero;
            }
        }
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        else if (!is_constant() && same_value(values_[elem_offset_], zero))
        {
            chunk_.dec_n_val_eq_zero();
        }
    }
    // Without the counter, the early-out for `= 0` on a compressed chunk is
    // is_constant_and_zero() above, and only it. It must not apply over a
    // pending deferred op (the `= 0` would be skipped, then the replay lands).

    // By reference: value is this call's parameter, alive for the synchronous
    // call (see zero_any::Proxy::assign_impl); the deferred path copies it.
    [[maybe_unused]] const auto lbd_equal_core = [this, &value]
    {
        // ONE load of the values pointer for the whole body, inside the session
        // (or a flush replay): no compressor can change it until end_write. A
        // concurrent WRITER can, but only constant -> materialised, so a
        // materialised capture is stable and a constant one is reloaded once
        // by perform_core_assignment() after create_value().
        T* vals = chunk_.values_load();

        // The value BEFORE the write. Two traps, both making old_value 0 so the
        // non-zero -> zero transition is never seen and nothing gets queued:
        //  - read it before perform_core_assignment(), which materialises the
        //    chunk (a fresh buffer is all-zero);
        //  - read it through a pointer loaded NOW, not the one captured when the
        //    proxy was built (it may designate the constant buffer since).
        // On a still-constant chunk this yields the constant: the right old
        // value. read_value() under CHUNK_STATS, for its read counters.
        const InT<T> old_value = [&]
        {
            if constexpr (chunk_config::stats)
            {
                return chunk_.read_value(elem_offset_);
            }
            else
            {
                return Base::read_values_at(vals);
            }
        }();

        vals = perform_core_assignment(vals, value);

        if constexpr (chunk_config::use_fast_block_compression)
        {
            this->mark_for_compression_if_needed_with_value(old_value, value, vals);
        }
    };

    if constexpr (chunk_config::use_fast_block_compression)
    {
        const bool have_to_fill_aynch_op = write_with_optional_lock(lbd_equal_core);
        if (have_to_fill_aynch_op)
        {
            using CtxType = ArithmeticAffectationProxyContext<T, std::remove_cvref_t<U>>;

            auto* const ctx = pool_new_ctx<CtxType>(*this, value, ptr_on_array_);

            auto lbd_equal_asynch = [ctx] // the operand lives in the context: no second copy in the closure
            {
                auto&     chunk       = ctx->chunk;
                const int elem_offset = ctx->elem_offset;

                const auto proxy = Base::template make_proxy_with_info<Proxy>(ctx);

                // See "The zero::Proxy replay bodies" above. One load of the pointer,
                // reloaded once after a materialisation, as in lbd_equal_core.
                T* values = chunk.values_load();

                const bool at_first_value = chunk.is_first_value(values);

                // Capture the old value BEFORE materialising: create_value()
                // installs an all-zero buffer, and the non-zero -> zero transition
                // would never fire (see lbd_equal_core).
                const InT<T> v_old = [&]
                {
                    if constexpr (chunk_config::stats)
                    {
                        return chunk.read_value(elem_offset);
                    }
                    else
                    {
                        return internal::element_of(values, static_cast<std::size_t>(elem_offset));
                    }
                }();

                if (at_first_value)
                {
                    chunk.create_value();
                    values = chunk.values_load();
                }

                // raw-read: deferred replay, after materialisation -- flushes exclude the stealers
                values[elem_offset] = static_cast<T>(ctx->operand);
                internal::check_replay_store(chunk, values, "assign_impl (deferred)", elem_offset);
                Base::check_nan_written_async(ctx, static_cast<T>(ctx->operand));

                // raw-read: deferred replay, after materialisation -- flushes exclude the stealers
                proxy.mark_for_compression_if_needed_with_value(v_old, values[elem_offset], values);
            };

            Base::enqueue_deferred_write(ctx, std::move(lbd_equal_asynch));
        }
    }
    else
    {
        // Serial path. assign_impl's counter block above ALREADY maintained
        // n_val_eq_zero_. Do NOT go through lbd_equal_core ->
        // perform_core_assignment: its counter block would count a SECOND time,
        // and manage_full_zero would fire on a chunk that is not all-zero.
        // Apply the write directly (arm + store), with only the arm-time
        // counter init.
        if (const bool need_alloc = is_constant(); need_alloc)
        {
            create_value();
            if constexpr (chunk_config::use_compression_with_counter)
            {
                chunk_.set_n_val_eq_zero(this->chunk_size() - 1);
            }
        }
        Base::store_value(value);
    }

    if constexpr (chunk_config::stats)
    {
        inc_chunk_write<ChunkType>(value);
    }

    return value;
}

template <typename T>
template <typename Lambda>
void zero::Proxy<T>::execute_simple_operation(Lambda operation)
{
    // Snapshot BEFORE any arming, to maintain n_val_eq_zero_ across the write
    // for an ALREADY-ARMED chunk (0 -> non-zero must decrement it, else the
    // counter drifts up and manage_full_zero() compresses a non-zero chunk).
    // Mirrors execute_inplace_operation.
    // raw-read: write session -- the write/compress handshake keeps compressors off this chunk
    [[maybe_unused]] const bool was_first_value =
        same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value));

    const bool is_first = Base::is_first_value();

    if (is_first)
    {
        create_value();

        if constexpr (chunk_config::use_compression_with_counter)
        {
            chunk_.set_n_val_eq_zero(this->chunk_size() - 1);
        }
    }

    operation();

    if constexpr (chunk_config::use_compression_with_counter)
    {
        // Armed above at chunk_size - 1, betting the element turns non-zero;
        // 0 += 0 leaves it at the first value and neither transition below
        // fires, so the count would stay one short for good. Settle the bet.
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (is_first && same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value)))
        {
            chunk_.inc_n_val_eq_zero();
            if (chunk_.is_full_zero(this->chunk_size()))
            {
                this->manage_full_zero();
            }
            return;
        }
        // Already-armed transitions (arming handled above).
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (was_first_value && !is_first && !same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value)))
        {
            chunk_.dec_n_val_eq_zero();
        }
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value)) && !was_first_value)
        {
            chunk_.inc_n_val_eq_zero();
            if (chunk_.is_full_zero(this->chunk_size()))
            {
                this->manage_full_zero();
            }
        }
    }
}

/// @brief Replay of a plain store (zero): a deferred `+=` / `-=`
///        (ProxyBase::arithmetic_assign).
/// @details Marks the chunk as its direct path does: a `-=` that brings the
///          last non-zero element back to zero on this path must queue the
///          chunk, else nothing folds it (zero_or_value and zero_any mark here too).
/// @pre Called from a flush drain only -- see "The zero::Proxy replay bodies" above.
template <typename Derived, typename T, bool Enabled>
template <typename Lambda>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::execute_simple_operation_async(auto* ctx, Lambda operation)
{
    const Proxy proxy = Base::template make_proxy_with_info<Derived>(ctx);

    if (const bool is_first = ctx->chunk.is_first_value(); is_first)
    {
        ctx->chunk.create_value();
    }

    const InT<T> v_old  = Base::read_values_async(ctx);
    T* const     values = ctx->chunk.values_load();
    operation(values);
    internal::check_replay_store(ctx->chunk, values, "execute_simple_operation_async", ctx->elem_offset);

    mark_for_compression_if_needed_with_value_async(proxy, v_old, Base::read_values_async(ctx));
}

template <typename T>
template <typename Lambda>
void zero::Proxy<T>::execute_inplace_operation(Lambda operation)
{
    // raw-read: write session -- the write/compress handshake keeps compressors off this chunk
    [[maybe_unused]] const bool was_first_value =
        same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value));

    const bool         is_val = is_constant();
    [[maybe_unused]] T v_old  = T{};

    // A compressed chunk the operation leaves at the first value (0 += 0, 0 &= x,
    // 0 <<= k, 0 |= 0, ...) has nothing to write: do not materialise it. The
    // operation (a pure function of the element) is tried on the constant. In every
    // build: with fast block compression a materialised chunk whose element goes
    // 0 -> 0 is never queued (should_mark needs old != 0 && new == 0), so it would
    // hold its buffer for good.
    if (is_val)
    {
        auto probe = static_cast<T>(Chunk<T>::first_value);
        operation(probe);
        if (same_value(probe, static_cast<T>(Chunk<T>::first_value)))
        {
            return;
        }
    }

    if constexpr (chunk_config::use_fast_block_compression)
    {
        v_old = read_values();
    }

    if (is_val)
    {
        // Through Proxy::create_value(), NOT chunk.create_value() directly: the
        // wrapper pins the ambient geometry to THIS array's chunk_size() first.
        // A direct call pops the reuse list of whichever array wrote last, a
        // buffer of the wrong size when two geometries are alive.
        create_value();

        if constexpr (chunk_config::use_compression_with_counter)
        {
            chunk_.set_n_val_eq_zero(this->chunk_size() - 1);
        }
    }

    // raw-read: write session -- the write/compress handshake keeps compressors off this chunk
    operation(Base::values_[elem_offset_]);

    if constexpr (chunk_config::use_compression_with_counter)
    {
        // Unreachable after the probe above; kept as execute_simple_operation's twin.
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (is_val && same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value)))
        {
            chunk_.inc_n_val_eq_zero();
            if (chunk_.is_full_zero(this->chunk_size()))
            {
                this->manage_full_zero();
            }
            return;
        }
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (was_first_value && !is_val && !same_value(values_[elem_offset_], Chunk<T>::first_value))
        {
            chunk_.dec_n_val_eq_zero();
        }
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (same_value(values_[elem_offset_], static_cast<T>(Chunk<T>::first_value)) && !was_first_value)
        {
            chunk_.inc_n_val_eq_zero();
            if (chunk_.is_full_zero(this->chunk_size()))
            {
                this->manage_full_zero();
            }
        }
    }

    if constexpr (chunk_config::use_fast_block_compression)
    {
        this->mark_for_compression_if_needed_with_value(v_old, read_values());
    }
}

/// @brief Replay of an in-place operation (++, --; zero).
/// @pre Called from a flush drain only -- see "The zero::Proxy replay bodies" above.
template <typename Derived, typename T, bool Enabled>
template <typename Lambda>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::execute_inplace_operation_async(auto* ctx, Lambda operation)
{
    auto&     chunk_loc   = ctx->chunk;
    const int elem_offset = ctx->elem_offset;

    const InT<T> v_old = Base::read_values_async(ctx);

    const Proxy proxy = Base::template make_proxy_with_info<Derived>(ctx);
    if (const bool is_val = chunk_loc.is_first_value(); is_val)
    {
        // Through the proxy: pins the ambient geometry (see execute_inplace_operation).
        proxy.create_value();
    }

    T* const values = chunk_loc.values_load();

    // raw-read: deferred replay, after materialisation -- flushes exclude the stealers
    operation(values[elem_offset]);
    internal::check_replay_store(chunk_loc, values, "execute_inplace_operation_async", elem_offset);

    // InT: nothing writes it afterwards.
    // raw-read: deferred replay, after materialisation -- flushes exclude the stealers
    const InT<T> v_new = values[elem_offset];

    mark_for_compression_if_needed_with_value_async(proxy, v_old, v_new);
}

template <typename T>
template <typename U, typename BinaryOp>
void zero::Proxy<T>::apply_compound_operation(InT<U> operand, BinaryOp op)
{
    this->check_not_stale();
    // Cross-rank RMW materialisation: pull any foreign deferred write first.
    chunk_.reader_sync(elem_offset_);

    if constexpr (chunk_config::use_compression_with_counter)
    {
        // raw-read: serial counter mode (no fast block compression, no concurrent pass)
        if (!same_value(values_[elem_offset_], zero))
        {
            execute_arithmetic_compound_operation(
                op, static_cast<T>(operand),
                [this, &operand](auto op_func) // operand: this call's parameter, alive for the call
                {
                    using LocalComputeType = std::common_type_t<T, BaseT<U>>;

                    const InT<T> result = static_cast<T>(op_func(static_cast<LocalComputeType>(Base::load_value()),
                                                                 static_cast<LocalComputeType>(operand)));

                    Base::store_value(result);
                });

            // Test the result, not the operand: `x /= 0.0` is +-inf, and
            // counting it as a zero would recompress a chunk holding infinities.
            // raw-read: serial counter mode (no fast block compression, no concurrent pass)
            if (same_value(values_[elem_offset_], zero) && !is_constant())
            {
                chunk_.inc_n_val_eq_zero();
                if (chunk_.is_full_zero(this->chunk_size()))
                {
                    this->manage_full_zero();
                }
            }
        }
        else if constexpr (std::is_floating_point_v<T> || internal::is_std_complex<T>::value)
        {
            if (!op_keeps_value(op, zero, operand))
            {
                // A zero the operation does not keep (0 / 0, 0 * inf: NaN;
                // 0 * -1: -0.0). Serial: the result is op(zero, operand),
                // written as an assignment, which keeps the zero count and
                // materialises the chunk.
                static_cast<void>(assign_impl<T>(static_cast<T>(op(zero, static_cast<T>(operand)))));
            }
        }
    }
    else
    {
        // const T, not InT<T>: apply_atomic_op() stores to values[elem_offset]
        // and still reads v_old (in_t.h). Read under a ReadSection (see
        // ProxyBase::read_values_outside_session).
        const T v_old = Base::read_values_outside_session();
        // A zero v_old is not enough to skip: a queued deferred op may change
        // it, and the operation may not keep it (0 / 0, 0 * inf, 0 * -1).
        if (!same_value(v_old, zero) ||
            (chunk_config::concurrent_passes && CompressionManagerType::have_deferred_queue()) ||
            !op_keeps_value(op, zero, operand))
        {
            Base::apply_atomic_op(op, static_cast<T>(operand), v_old);

            // Do NOT read values[elem_offset] back here: apply_atomic_op may have
            // DEFERRED the op, and a foreign thread draining this chunk
            // (reader_sync -> flush_chunk_all_ranks) can be replaying it now.
        }
    }
}

template <typename Derived, typename T, bool Enabled>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::trigger_compression_if_needed(int thr_rank) noexcept
{
    const auto& vec_tuple = Manager::zero_candidates_thr[thr_rank];

    const auto sz = static_cast<int>(vec_tuple.size());

    const int szm = Manager::get_size_max_number_of_chunk_to_check_compress();

    if (Base::should_trigger_compression(sz, szm))
    {
        CompressionManagerType::mark_list_dangerous_for_thread(thr_rank);

        if constexpr (chunk_config::verbose)
        {
            CHUNK_LOG_ALWAYS(compress, "candidate list became dangerous: size={}", sz);
        }
    }
}
template <typename Derived, typename T, bool Enabled>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::perform_compression(this const Derived& self) noexcept
{
    // Runs inside a region, next to pure readers: the buffers this pass
    // releases wait for one grace period (read_reclaim.h).
    const read_reclaim::PassScope pass_scope;
    const int                     thr_rank = get_thr_rank_fast();

    const int szm = Manager::get_size_max_number_of_chunk_to_check_compress();

    const auto& vec_tuple = Manager::zero_candidates_thr[thr_rank];

    if (const auto sz_before = static_cast<int>(vec_tuple.size()); Base::should_trigger_compression(sz_before, szm))
    {
        // Drain this rank's deferred ops first: they must be applied before
        // their chunks are compressed. Do not RETURN when the rank has any
        // before the flag below is cleared: the rank would stay dangerous and
        // every write would take run_slow_path(), which skips the backlog drain.
        static_cast<void>(CompressionManagerType::flush_deferred(thr_rank));

        std::atomic_thread_fence(std::memory_order_seq_cst);

        // std::addressof: the proxies delete operator&.
        Chunk<T>::make_block_compression(thr_rank, std::addressof(self));
    }
    // Looked at, whether or not there was work: clear the flag. See
    // mark_list_dangerous_for_thread.
    CompressionManagerType::mark_list_safe_for_thread(thr_rank);
}

// ---------------------------------------------------------------------------
// zero::PointerMap<T>
// ---------------------------------------------------------------------------

template <typename T>
[[nodiscard]] int zero::PointerMap<T>::get_array_id(Key key) const noexcept
{
    const internal::RegistryReadLock registry_lock(internal::registry_mutex());
    for (const auto& [entry_key, arr] : vec_)
    {
        if (entry_key == key)
        {
            return arr;
        }
    }

    CHUNK_INVARIANT_FAILED("[zero::PointerMap get_array_id] key NOT FOUND: this={} size={} key={}", this, vec_.size(),
                           key);
}

// ---------------------------------------------------------------------------
// zero::ProxyFastCompPolicy<Derived, T, Enabled>
// ---------------------------------------------------------------------------

template <typename Derived, typename T, bool Enabled>
void zero::ProxyFastCompPolicy<Derived, T, Enabled>::set_array_id() noexcept
{
    // Armed by the array's operator[] (see zero_any::Proxy::set_array_id): the
    // registry lookup only for a proxy armed otherwise.
    if (array_id_ >= 0) [[likely]]
    {
        return;
    }
    array_id_ = Derived::get_array_id(ptr_on_array_);
}

template <typename Derived, typename T, bool Enabled>
[[nodiscard]] int
zero::ProxyFastCompPolicy<Derived, T, Enabled>::get_array_id_async(auto*                               ctx,
                                                                   [[maybe_unused]] ArrayKey<Chunk<T>> ptr) noexcept
{
    // The context's array_id, captured at enqueue: the one the replay proxy
    // is armed with (make_proxy_with_info), without a registry scan per
    // replayed op. Check builds compare it with the registry while the
    // array is still registered.
    if constexpr (build_config::any_check)
    {
        // Once per (array, array_id) and registry generation, not per replayed
        // op: see verify_once_per_generation().
        const int array_id = ctx->array_id;
        internal::verify_once_per_generation(
            ptr, std::pair{ptr, array_id},
            [ptr, array_id]
            {
                if (Derived::array_registry->exists(ptr) && Derived::array_registry->get_array_id(ptr) != array_id)
                {
                    CHUNK_INVARIANT_FAILED("[Proxy get_array_id_async] ctx array_id={} but the registry says {} for {}",
                                           array_id, Derived::array_registry->get_array_id(ptr), ptr);
                }
            });
    }
    return ctx->array_id;
}

// ---------------------------------------------------------------------------
// zero::Proxy<T>
// ---------------------------------------------------------------------------

template <typename T>
void zero::Proxy<T>::create_value() const noexcept
{
    if constexpr (build_config::chunk_dynamic)
    {
        // Route this (possibly worker-thread) allocation to the allocator
        // for THIS array's chunk size before materializing.
        shrink_array::set_thread_chunk_size(this->chunk_size());
        shrink_array::set_thread_alloc_key(this->alloc_key());
    }
    chunk_.create_value();
}

template <typename T>
template <typename WriteFn>
CHUNK_FORCE_INLINE bool zero::Proxy<T>::write_with_optional_lock(WriteFn write_fn) noexcept
{
    const auto lbd_info = [this]
    {
        if constexpr (chunk_config::use_fast_block_compression)
        {
            set_info_on_chunk();
        }
    };

    return Base::write_with_optional_lock_impl([&]() noexcept { write_fn(); }, lbd_info);
}

template <typename T>
[[nodiscard]] bool zero::Proxy<T>::fold_if_full_zero() const
{
    if constexpr (chunk_config::use_compression_with_counter)
    {
        if (chunk_.is_not_first_value() && chunk_.is_full_zero(this->chunk_size()))
        {
            if constexpr (build_config::chunk_dynamic)
            {
                shrink_array::set_thread_chunk_size(this->chunk_size());
                shrink_array::set_thread_alloc_key(this->alloc_key());
            }
            this->manage_full_zero();
            return true;
        }
    }
    return false;
}

template <typename T>
zero::Proxy<T>::operator T() const noexcept
{
    this->check_not_stale();
    if constexpr (chunk_config::stats)
    {
        inc_chunk_read<ChunkType>();
    }

    if constexpr (build_config::threaded)
    {
        // chunk_size_frozen_ != 0: a replay proxy whose ptr_on_array may
        // dangle (see ProxyBase::chunk_size_frozen_) -- never dereference it;
        // it runs inside a flush, so go straight to the gated read.
        if (chunk_size_frozen_ == 0U && ptr_on_array_ != nullptr) [[likely]]
        {
            if (!chunk_config::concurrent_passes || !ptr_on_array_->is_chunk_dirty(chunk_index_)) [[likely]]
            {
                // A pure read, like element_at: inside a ReadSection, or a
                // pass in the region may release the buffer between the
                // pointer load and the element load (read_reclaim.h).
                const read_reclaim::ReadSection section;
                // Optimistic reads: read again if a grace period began meanwhile --
                // values_ is the chunk's pointer, reloaded (acquire) by each [].
                for (;;)
                {
                    // raw-read: inside a read_reclaim::ReadSection
                    const T value = values_[elem_offset_];
                    if (!section.retry_after(value)) [[likely]]
                    {
                        return value;
                    }
                }
            }
        }
        return Base::read_pure();
    }

    // raw-read: serial build (no OpenMP, no concurrent pass)
    return values_[elem_offset_];
}

} // namespace shrink_array