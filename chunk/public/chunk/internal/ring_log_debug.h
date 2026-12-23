/*
 * Copyright 2025-2026 CEA (www.cea.fr)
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

#include <cstdint> // uint8_t (EventCode underlying type)

#include "chunk/config.h"                   // chunk_config::ring_log_debug, CHUNK_RING_LOG_ANY
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED (Manual mode: end() not called)

namespace shrink_array
{

// ----------------------------- Simple ring log for debugging (lock-free-ish) -----------------------------
enum class EventCode : std::uint8_t
{
    begin_slow_path = 1,
    end_slow_path,
    begin_fast_path,
    end_fast_path,
    compress_attempt,
    compress_started,
    compress_aborted,
    compress_finished,
    // ─── transitions of a chunk's `values` (zero_any) ─────────────────
    // chunk id: the low 24 bits of the chunk's address >> 4 (ring_chunk_id())
    cas_values_to_const,   // info = (constant, 1 or 2) << 24 | chunk id
    cas_values_from_const, // the same: create_value()'s CAS succeeded
    cas_values_fail,       // the same: that CAS lost, the buffer is recycled
    flush_begin,           // info = chunk id
    flush_end,             // info = chunk id
    lambda_async_arith,    // info = (elem_offset & 0xFF) << 24 | chunk id
    values_load_is_const,  // the same: a replayed write found its chunk constant (race detector)
    policy_begin_write,    // info = thr_rank (entered begin_write)
    policy_end_write,      // info = thr_rank (entered end_write)
    // ─── thread-ops bitmap tracking ──────────────────────────────────
    mark_thread_has_ops,  // info = thr_rank
    clear_thread_has_ops, // info = thr_rank
    // ─── op lifecycle (use-after-free via op_map) ────────────────────
    op_alloc,     // info = 0 ; op storage allocated, op built
    op_enqueue,   // never logged
    op_free,      // info = 0 ; op block recycled (free_op)
    op_flush_one, // info = elem_offset ; about to write_body this op
    // ─── chunk VALUE storage (op/value address aliasing) ─────────────
    value_alloc, // a chunk values buffer was allocated at addr
    value_free,  // a chunk values buffer was freed at addr
};

#ifdef CHUNK_RING_LOG_ANY

/// @brief One ring-buffer record: timestamp, thread id, event, payload and (op events) address.
struct RingEntry
{
    uint64_t  ts;
    uint32_t  tid;
    EventCode ev;
    uint32_t  info;
    uint64_t  addr; // address for the events of ring_log_op() (op_*, value_*), 0 otherwise
};

/// @brief Record a begin event, timestamped by the start counter read (serialising on x86-64).
/// @param tid Thread id (see get_tid()).
/// @param ev Event code.
/// @param info Payload.
extern void ring_log_start(uint32_t tid, EventCode ev, uint32_t info = 0);

/// @brief Record an end event, timestamped by the end counter read (serialising on x86-64).
/// @param tid Thread id (see get_tid()).
/// @param ev Event code.
/// @param info Payload.
extern void ring_log_end(uint32_t tid, EventCode ev, uint32_t info = 0);

/// @brief Record an event in the ring buffer.
/// @param tid Thread id (see get_tid()).
/// @param ev Event code.
/// @param info Payload.
extern void ring_log(uint32_t tid, EventCode ev, uint32_t info = 0);

// Log a lifecycle event of an op or value block with its full address, to correlate
// the alloc, flush and free of the SAME block across threads.
extern void ring_log_op(uint32_t tid, EventCode ev, uint32_t elem_offset, const void* addr);

/// @brief Id recorded for the calling thread: its rank in its team (threaded build), or a 32-bit hash of
///        std::thread::id (serial build).
extern uint32_t get_tid();

/// @brief Print every entry still held in the ring to std::cout.
extern void dump_ring();

/// @brief Print the entries whose address is @p target, then those in the same 64 KiB block.
/// @param target Address to look for.
extern void dump_ring_for_addr(const void* target);

/// @brief Reset the ring head to 0.
extern void ring_init();

/// @brief Find overlaps between fast-path and compression intervals in the ring and report them on std::cout.
/// @return true when a thread's fast-path interval overlaps a compression interval of the same thread.
extern bool analyze_ring_sweep();

#else

// Counterparts of all of them, so `if constexpr (chunk_config::ring_log_debug)`
// compiles and links in every build without an #ifdef at the call site.

/// @brief Ring log disabled: always 0.
inline uint32_t get_tid()
{
    return 0;
}

/// @brief Ring log disabled: no-op.
inline void ring_log(uint32_t /*tid*/, EventCode /*ev*/, uint32_t /*info*/ = 0) {}

/// @brief Ring log disabled: no-op.
inline void ring_log_end(uint32_t /*tid*/, EventCode /*ev*/, uint32_t /*info*/ = 0) {}

/// @brief Ring log disabled: no-op.
inline void ring_log_start(uint32_t /*tid*/, EventCode /*ev*/, uint32_t /*info*/ = 0) {}

/// @brief Ring log disabled: no-op.
inline void ring_log_op(uint32_t /*tid*/, EventCode /*ev*/, uint32_t /*elem_offset*/, const void* /*addr*/) {}

/// @brief Ring log disabled: no-op.
inline void dump_ring() {}

/// @brief Ring log disabled: no-op.
inline void dump_ring_for_addr(const void* /*target*/) {}

/// @brief Ring log disabled: no-op.
inline void ring_init() {}

/// @brief Ring log disabled: always false.
inline bool analyze_ring_sweep()
{
    return false;
}

#endif
/// @brief RAII helper for ring-log paired begin/end events.
///
/// On construction: emits BeginEvent with the (optional) payload.
/// On destruction:  emits EndEvent with the same payload.
///
/// `Manual` mode disables the destructor-emitted end. Caller calls .end()
/// explicitly. Useful when the end must happen at a precise point (after a
/// CAS, before a return) rather than at scope exit.
template <EventCode BeginEvent, EventCode EndEvent, bool Manual = false>
class ScopedRingLog
{
  public:
    /// @param payload_value Optional payload. 0 means no payload.
    explicit ScopedRingLog(uint32_t payload_value = 0) noexcept;

    /// @brief Emit EndEvent unless in Manual mode; in Manual mode, check builds stop (CHUNK_INVARIANT_FAILED) when
    ///        end() was not called.
    ~ScopedRingLog() noexcept;

    ScopedRingLog(const ScopedRingLog&) =
        delete ("a scoped logger: the end event is emitted once, in the scope that began it");
    ScopedRingLog& operator=(const ScopedRingLog&) =
        delete ("a scoped logger: the end event is emitted once, in the scope that began it");
    ScopedRingLog(ScopedRingLog&&) =
        delete ("a scoped logger: the end event is emitted once, in the scope that began it");
    ScopedRingLog&
    operator=(ScopedRingLog&&) = delete ("a scoped logger: the end event is emitted once, in the scope that began it");

    /// Explicit end. For Manual mode. Idempotent: calling twice is OK.
    void end() noexcept;

  private:
    [[maybe_unused]] uint32_t tid_     = 0;
    [[maybe_unused]] uint32_t payload_ = 0;
    [[maybe_unused]] bool     ended_   = false;
};

// Convenience aliases
template <EventCode BeginEvent, EventCode EndEvent>
using ScopedRingLogManualEnd = ScopedRingLog<BeginEvent, EndEvent, /*Manual=*/true>;


} // namespace shrink_array

#include "chunk/internal/ring_log_debug_inline.h" // the template bodies
