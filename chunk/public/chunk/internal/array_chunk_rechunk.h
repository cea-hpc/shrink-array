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

/**
 * @file array_chunk_rechunk.h
 * @brief Runtime geometry change (re-chunk), a CHUNK_DYNAMIC-only mixin.
 *
 * @details Moves an array from a chunk size S to S'. Only the dynamic geometry
 *          (DynamicChunkSize / -DCHUNK_DYNAMIC) allows it: the static one bakes the
 *          size into every shift and mask. RechunkSupport<Derived, false> keeps the
 *          same signatures as no-ops; both inherit the @c rechunk_* defaults
 *          (RechunkHookDefaults), which the derived arrays override.
 *
 * @see array_chunk_rechunk_inline.h for rechunk_to() and rechunk_all_to()
 * @see array_chunk_rechunk_refill.h for the refill (rechunk_refill())
 * @see array_chunk_rechunk_trace.h for their traces
 * @see chunk_size_policy.h for the geometry policies this switches between
 */

#include <expected> // std::expected (try_rechunk_to)

#include "chunk/config.h"                     // build_config::chunk_dynamic
#include "chunk/internal/chunk_size_policy.h" // ChunkSizeError, static_chunk_size (try_rechunk_to)
#include "chunk/internal/chunk_traits.h"      // ArrayChunkTraits
#include "chunk/internal/in_t.h"              // InT<T>: the captured state

namespace shrink_array
{
namespace internal
{
class RechunkPhaseTrace;
} // namespace internal

/**
 * @brief Re-chunking support, present only when the geometry is a runtime value.
 *
 * @tparam Derived the concrete array type (zero::Array, zero_or_value::Array, zero_any::Array).
 * @tparam Dynamic defaulted to build_config::chunk_dynamic; never pass it
 *         explicitly outside of tests.
 */
template <typename Derived, bool Dynamic = build_config::chunk_dynamic>
class RechunkSupport;

/**
 * @brief No-op defaults of the rechunk_* hooks, shared by both specialisations.
 *
 * @details Each concrete array hides (CRTP self(), not virtual) the ones it needs.
 *          Present in a static build too, so the overrides stay valid.
 *
 * @tparam Derived the concrete array type.
 */
template <typename Derived>
class RechunkHookDefaults
{
  public:
    using T = ArrayChunkTraits<Derived>::value_type; ///< Stored element type.

  protected:
    /** @brief Compress, then forget, this array's queued candidates (default: none). */
    static void rechunk_drop_candidates() {}
    /** @brief Drain the reuse lists of the given geometry (default: nothing to drain). */
    static void rechunk_drain_reuse_list(unsigned int /*new_size*/) {}
    /** @brief Capture the variant state to carry across a re-chunk (default: none). */
    [[nodiscard]] static T rechunk_capture_state() noexcept
    {
        return T{};
    }
    /** @brief Apply the captured state to the fresh array (default: no-op). */
    static void rechunk_seed_fresh(InT<T> /*state*/) {}
    /** @brief Hand the array's settings to the fresh array (default: none). */
    static void rechunk_seed_settings(Derived& /*tmp*/) {}
    /** @brief Post-swap fixup so the dying temporary does not take state with it (default: no-op). */
    static void rechunk_reown_after_swap(Derived& /*tmp*/, InT<T> /*state*/) {}
    /** @brief Swap registry identity with the temporary (default: nothing to swap, succeeds). */
    static bool rechunk_swap_identity(Derived& /*tmp*/)
    {
        return true;
    }
};

// ── CHUNK_DYNAMIC build: the real algorithm ──────────────────────────────────
/**
 * @brief Dynamic specialisation: the shared re-chunk algorithm and its hooks.
 */
template <typename Derived>
class RechunkSupport<Derived, true> : public RechunkHookDefaults<Derived>
{
  public:
    using Traits    = ArrayChunkTraits<Derived>; ///< Traits specialisation of the concrete array.
    using T         = Traits::value_type;        ///< Stored element type.
    using IndexType = Traits::IndexType;         ///< Signed global index type.
    using ChunkType = Traits::ChunkType;         ///< Chunk type held in the array's chunk_list_.
    using ProxyType = Traits::ProxyType;         ///< Proxy type owning the per-type array registry.

  protected:
    // ---- Re-chunk to a new geometry S' (SEQUENTIAL / quiescent point) --------
    /**
     * @brief Re-chunk this array to a new geometry S' (sequential, quiescent point).
     *
     * @details Builds a fresh array at S', refills it through the normal write path,
     *          then swaps storage and identity with *this; tmp destroys the old ones.
     *          Not resized in place: the library assumes the geometry is immutable
     *          after construction (frozen size, cached proxy pointers, deferred
     *          compression state). The invariants are documented in the body.
     *
     *          Hooks (overridden by the concrete arrays):
     *          - rechunk_drop_candidates(): compress this array's queued
     *            candidates, then remove them by array_id
     *          - rechunk_drain_reuse_list(new_size): drain the reuse lists of a
     *            geometry (S' before the build, the old one after the swap)
     *          - rechunk_capture_state() -> T: variant state to carry across
     *            (e.g. zero_or_value's array-level second_value)
     *          - rechunk_seed_fresh(state): apply that state to the fresh array
     *          - rechunk_swap_identity(tmp) -> bool: swap array_id member (if any)
     *            + registry entry (swap_keys/entries)
     *          - rechunk_reown_after_swap(tmp,state): post-swap fixup (zero_or_value
     *            takes over tmp's registry mirror and refreshes its record)
     *
     * @param new_size the new chunk size (a power of two or a multiple of 64)
     * @throws std::bad_alloc when a per-chunk table or a working buffer cannot be
     *         allocated: the array keeps its elements, size, capacity and chunk size (an
     *         empty one may lose its reserved capacity). Running out of element
     *         buffers is fatal, as on any write.
     * @note Restores the previously active geometry on exit: arrays created
     *       afterwards are not born at S' (see rechunk_all_to()).
     * @warning Invalidates EVERY outstanding proxy of this array (from
     *          operator[] or a compound operator). A RechunkDecider may call this
     *          on the user's behalf, so a proxy must not be held across an
     *          advisor tick either.
     * @note A refused size is written on the log (channel rechunk, warning);
     *       try_rechunk_to() returns the reason instead.
     */
    void rechunk_to(this Derived& self, unsigned int new_size);

    /**
     * @brief rechunk_to(), which says why it refuses a size.
     * @param new_size the new chunk size (a power of two or a multiple of 64,
     *        at most const_buffer_size: check_chunk_size)
     * @return Nothing -- the array's geometry is now @p new_size, also when it
     *         already was --, or why @p new_size was refused, geometry and
     *         content kept. Writes no message: the caller decides.
     * @warning As rechunk_to(): invalidates every outstanding proxy of the array.
     */
    std::expected<void, ChunkSizeError> try_rechunk_to(this Derived& self, unsigned int new_size);

    /**
     * @brief Refill @p tmp from *this across a geometry change.
     *
     * @details Each new chunk is rebuilt from the old chunks its span covers, in
     *          parallel (guided,16) and, with the fast allocator in a threaded build,
     *          in slices with a drain between them (up to 16; one for BitArray). A
     *          span all at the first value stays compressed; a zero_any span all at
     *          the same second constant gets it installed without a buffer; the
     *          others are copied with copy_range(), then folded back at once when
     *          every source was a constant (zero_or_value, zero_any). In a threaded
     *          build every variant but BitArray releases each source chunk once
     *          transcribed. Quiescent serial point: rechunk_to() has flushed the
     *          deferred ops.
     *
     * @param tmp the fresh array at the NEW geometry, to be filled
     * @param old_size chunk size of *this (the read side)
     * @param new_size chunk size of @p tmp (the write side)
     * @param old_key the allocator key of *this's storage: the set whose slabs
     *        the slice boundaries recycle
     *
     * @note A new chunk that gets a buffer must be ARMED by a real proxy write
     *       (lazy per-chunk pointers: second_value_slot, compression bookkeeping),
     *       which copy_range() does; an unarmed chunk is double-freed by the later
     *       compression/clear (only at scale: rechunk_validation is too small to
     *       show it). Skipped first-value spans need no arming, and the zero_any
     *       install commits what a type-2 compression does, with no buffer.
     */
    void rechunk_refill(this Derived& self, Derived& tmp, int old_size, int new_size, unsigned int old_key);

    /**
     * @brief Re-chunk EVERY live array of this variant to @p new_size (quiescent point only).
     *
     * @details Iterates the per-type registry. Arrays of different geometries can live
     *          together: every write sets the thread's size to its own array's.
     *
     * @param new_size the geometry every array should end up with
     * @throws std::bad_alloc as rechunk_to(): the arrays done stay at @p new_size, the
     *         others at their own.
     * @note Each rechunk_to() restores the active geometry on exit: a caller that
     *       wants LATER arrays to be born at @p new_size sets the active size itself.
     * @see rechunk_to
     */
    static void rechunk_all_to(unsigned int new_size);

  private:
    /// The refill of one re-chunk (array_chunk_rechunk_refill.h): nested, to share
    /// the access the arrays' friendship gives this mixin.
    class Refill;

    /// @brief rechunk_to() of an array with no element: release the storage and reserve again at
    ///        @p new_size (the capacity is kept); the geometry is put back to @p old_size on exit.
    void rechunk_empty(this Derived& self, unsigned int old_size, unsigned int new_size);

    /// @brief Swap the storage, the sizes and the identity of @p self and @p tmp (built at the new
    ///        size), then let the variant take over its registry record. Does not touch the geometry.
    void swap_storage_with(this Derived& self, Derived& tmp, const InT<T>& state);

    /// @brief The end of a re-chunk: free the old-size blocks tmp parked, sweep the old slabs, log the
    ///        census, and retire @p old_key last.
    void retire_old_geometry(this Derived&                self,
                             unsigned int                 old_key,
                             unsigned int                 old_size,
                             internal::RechunkPhaseTrace& trace);

    /**
     * @brief Sweep the empty slabs of the geometry this array left: every rank's
     *        @p old_key set and the shared key-0 pool (fast allocator under threads).
     * @param old_key the allocator key the old storage was built under
     * @param old_size the old chunk size
     */
    static void sweep_old_geometry(unsigned int old_key, unsigned int old_size);

    /**
     * @brief CHUNK_LOG=memory=debug: the occupancy of that set and of the key-0
     *        pool after the drain and the sweep.
     * @param old_key the allocator key the old storage was built under
     * @param old_size the old chunk size
     */
    static void log_old_pool_census(unsigned int old_key, unsigned int old_size);
};

// ── Static-geometry build: nothing to re-chunk ───────────────────────────────
/**
 * @brief Static specialisation: the same surface, inert.
 *
 * @details Kept so that call sites (re-chunk decider, manager, benches) are written
 *          once for both modes.
 */
template <typename Derived>
class RechunkSupport<Derived, false> : public RechunkHookDefaults<Derived>
{
  public:
    using Traits    = ArrayChunkTraits<Derived>; ///< Traits specialisation of the concrete array.
    using T         = Traits::value_type;        ///< Stored element type.
    using ChunkType = Traits::ChunkType;         ///< Chunk type held in the array's chunk_list_.

  protected:
    /** @brief No-op: the geometry is fixed at compile time. */
    static void rechunk_to(unsigned int /*new_size*/) noexcept {}
    /** @brief The compiled size only: any other is refused (fixed_geometry). */
    static std::expected<void, ChunkSizeError> try_rechunk_to(unsigned int new_size) noexcept
    {
        if (new_size != static_chunk_size)
        {
            return std::unexpected(ChunkSizeError::fixed_geometry);
        }
        return {};
    }
    /** @brief No-op: never reached, since rechunk_to() does nothing. */
    static void rechunk_refill(Derived& /*tmp*/, int /*old_size*/, int /*new_size*/, unsigned int /*old_key*/) noexcept
    {
    }

    /** @brief No-op: the geometry is fixed at compile time. */
    static void rechunk_all_to(unsigned int /*new_size*/) noexcept {}
};

} // namespace shrink_array
