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
 * @brief Runtime geometry change (re-chunk) — a CHUNK_DYNAMIC-only concern,
 *        isolated in its own mixin so it vanishes from a static-geometry build.
 *
 * @details Re-chunking means moving an array from a chunk size S to another size
 *          S'. That is only meaningful when the geometry is a runtime value
 *          (DynamicChunkSize / -DCHUNK_DYNAMIC): with the compile-time geometry
 *          the size is baked into every shift and mask, so there is nothing to
 *          change.
 *
 *          RechunkSupport<Derived, chunk_dynamic> splits it in two: the dynamic
 *          specialisation carries the real algorithm, the static one keeps the
 *          same signatures as no-ops. Both inherit the @c rechunk_* hooks'
 *          base defaults (RechunkHookDefaults), because the derived arrays
 *          override them unconditionally.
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
 * @brief Base defaults for the rechunk_* hooks, shared by both specialisations.
 *
 * @details No-ops that suit a variant with no deferred candidates / no
 *          second_value / no registry. Each zero::Array* overrides the ones it
 *          needs (they are hidden, not virtual — resolved on the concrete array through self).
 *          Kept here so a variant only defines what differs; present in a
 *          static build too, so the derived overrides stay valid declarations.
 *
 * @tparam Derived the concrete array type.
 */
template <typename Derived>
class RechunkHookDefaults
{
  public:
    using T = ArrayChunkTraits<Derived>::value_type; ///< Stored element type.

  protected:
    /** @brief Forget this array's compression candidates before the swap (default: none to drop). */
    static void rechunk_drop_candidates() {}
    /** @brief Drain the reuse free-list of the target geometry (default: nothing to drain). */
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
     * @details Shared by zero::Array / zero_or_value::Array / zero_any::Array via CRTP; the
     *          per-variant differences live in the rechunk_* hooks. The delicate
     *          invariants are documented once, in the body.
     *
     *          Build a FRESH array at S', refill it through the normal write path,
     *          then SWAP storage + identity with *this. Do not resize in place: the
     *          library assumes geometry is immutable after construction (frozen
     *          size, cached proxy pointers, deferred-compression state). After the
     *          swap *this carries the S' storage under tmp's array_id, and tmp
     *          destroys the old identity+geometry on scope exit.
     *
     *          Hooks (see each zero::Array*):
     *          - rechunk_drop_candidates() — remove this array's queued
     *            compression candidates by array_id
     *          - rechunk_drain_reuse_list(new_size) — drain the S' reuse free-list
     *            (its buffers were sized for an older geometry)
     *          - rechunk_capture_state() -> T — variant state to carry across
     *            (e.g. zero_or_value's array-level second_value)
     *          - rechunk_seed_fresh(state) — apply that state to the fresh array
     *          - rechunk_swap_identity(tmp) -> bool — swap array_id member (if any)
     *            + registry entry (swap_keys/entries)
     *          - rechunk_reown_after_swap(tmp,state) — post-swap fixup (zero_or_value
     *            re-owns its array_info_map_ entry so it doesn't dangle when tmp dies)
     *
     * @param new_size the new chunk size (a power of two or a multiple of 64)
     * @throws std::bad_alloc when a per-chunk table or a working buffer cannot be
     *         allocated: the array keeps its elements, size, capacity and chunk size (an
     *         empty one may lose the capacity it had reserved). Element buffers are
     *         another matter: running out of them is fatal, as on any write.
     * @warning Restores the previously active geometry on exit; see
     *          rechunk_all_to for what the caller must do afterwards.
     * @warning Invalidates EVERY outstanding proxy of this array (from
     *          operator[] or a compound operator): the storage they refer to is
     *          swapped out and destroyed with tmp. A RechunkDecider may call
     *          this on the user's behalf, so a proxy must not be held across an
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
     * @details Chunk-level rebuild: each new chunk is rebuilt from the old
     *          chunks its span covers, in parallel over the new chunks (schedule
     *          guided,16) and, with the fast allocator in a threaded build, in
     *          slices with a drain between them (up to 16; one for BitArray). A span
     *          whose sources are all at the first value stays compressed; a zero_any
     *          span whose sources are all the same second constant gets that constant
     *          installed without a buffer; the others are read from *this at OLD and
     *          filled through copy_range() at NEW, then folded back at once when every
     *          source was a constant (zero_or_value, zero_any). In a threaded build
     *          every variant but BitArray releases each source chunk as soon as it has
     *          been transcribed. Runs at a quiescent serial point: rechunk_to() has
     *          flushed the deferred ops.
     *
     * @param tmp the fresh array at the NEW geometry, to be filled
     * @param old_size chunk size of *this (the read side)
     * @param new_size chunk size of @p tmp (the write side)
     * @param old_key the allocator key of *this's storage: the set whose slabs
     *        the slice boundaries recycle (rechunk_to() knows it already)
     *
     * @note A new chunk that gets a buffer must be ARMED by a real proxy write
     *       (the lazy per-chunk pointers: second_value_slot, compression
     *       bookkeeping), which copy_range() does; an unarmed chunk is double-freed
     *       by the later compression/clear (only at scale: rechunk_validation is
     *       too small to show it). The skipped first-value spans need no arming, and the
     *       zero_any install commits what a type-2 compression does, with no buffer.
     */
    void rechunk_refill(this Derived& self, Derived& tmp, int old_size, int new_size, unsigned int old_key);

    /**
     * @brief Re-chunk EVERY live array of this variant to @p new_size (quiescent point only).
     *
     * @details Iterates the per-type registry (like
     *          DirtyBitsetSupport::clear_all_dirty_bitsets). For a GLOBAL re-chunk
     *          where all arrays must share one geometry: the allocation path reads
     *          the process-wide t_active, so mixed per-array geometries would
     *          misfit a materialising write.
     *
     * @param new_size the geometry every array should end up with
     * @throws std::bad_alloc as rechunk_to(): the arrays done stay at @p new_size, the
     *         others at their own.
     * @warning Each rechunk_to() restores the OLD active geometry on exit, so the
     *          CALLER must set the active/thread size to @p new_size AFTER this
     *          returns (once, for all types) before the next write phase.
     * @see rechunk_to
     */
    static void rechunk_all_to(unsigned int new_size);

  private:
    /// The refill of one re-chunk (array_chunk_rechunk_refill.h): nested, so it
    /// has the access the arrays' friendship gives this mixin.
    class Refill;

    /**
     * @brief Give back the slabs of the geometry this array has just left:
     *        every rank's (@p old_key, @p old_size) set, and the shared key-0
     *        pool, in one sweep (fast allocator under threads only).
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
 * @details With a compile-time chunk size there is no geometry to move to, so
 *          rechunk_to()/rechunk_all_to()/rechunk_refill() do nothing. They are
 *          kept (rather than removed) because call sites — the re-chunk decider,
 *          the manager, the benches — are written once for both modes.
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
