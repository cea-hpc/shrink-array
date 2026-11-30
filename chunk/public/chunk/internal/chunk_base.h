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

#include <vector>      // std::vector
#include <unistd.h>    // sysconf(_SC_PAGESIZE)
#include <map>         // std::map
#include <cstdint>     // uint32_t, int32_t, std::uint64_t
#include <type_traits> // std::conditional_t, std::is_arithmetic_v
#include <atomic>      // std::atomic, std::memory_order
#include <array>       // std::array
#include <cstddef>     // std::size_t
#include <cerrno>      // errno (use_mm_protect: the first_value buffer's mmap)
#include <cstring>     // std::memset, std::strerror
#include <memory>      // std::unique_ptr, std::make_unique
#include <optional>    // std::optional (constant_value)
#include <sys/mman.h>  // mmap, mprotect, PROT_READ

#include "chunk/internal/def_force_inline.h"            // CHUNK_FORCE_INLINE (element_at)
#include "chunk/internal/chunk_traits.h"                // ChunkTraits, is_zero_any_family_v (element_at variant gate)
#include "chunk/internal/concept_array_chunk_element.h" // ArrayChunkElement, asserted on ChunkBase
#include "chunk/internal/churn_counters.h"              // churn::note_materialisation
#include "chunk/internal/chunk_size_policy.h"           // const_buffer_size, thread_chunk_size, alloc_chunk_count
#include "chunk/internal/in_t.h"                        // InT<T>: the scans' constants, by value or by reference
#include "chunk/internal/constant_walk.h"               // internal::walk_constant: the core layer's uniformity test
#include "chunk/internal/bit_words.h"                   // bits::scan_words / WordT: the Bit scans
#include "chunk/internal/element_access.h"              // elem_get: Bit buffers are words of bits
#include "chunk/internal/relaxed_element.h"             // element_at<true>: the marking filter's reads
#include "fast_allocators/internal/svalloc.h"           // svcalloc_align, svfree
#include "chunk/config.h"                               // build_config::threaded, chunk_config::stats
#include "chunk/internal/pmp_chunk.h"        // CHUNK_PMP_THREAD_RANK, CHUNK_PMP_IN_PARALLEL_REGION, pmp::team
#include "chunk/internal/ring_log_debug.h"   // EventCode::value_alloc/FREE (debug ring log)
#include "chunk/internal/global_check.h"     // global_check_nan (DO_CHECK: config.h's CheckNaN<true>)
#include "chunk/internal/invariant_check.h"  // CHUNK_INVARIANT_FAILED
#include "chunk/internal/deferred_op_pool.h" // DeferredOpPtr
#include "chunk/internal/pool_ledger.h"      // CHUNK_LEDGER_* block-lifecycle checks (check builds)
#include "chunk/internal/chunk_stats.h"      // inc_chunk_* / add_chunk_* (CHUNK_STATS)
#include "chunk/internal/crtp_support.h"     // CRTPSupport
#include "chunk/internal/bad_ptr_check.h"    // CHUNK_CHECK_VALUES_PTR (check builds)

#include "chunk/internal/test_hooks.h"   // TEST KNOB: CHUNK_TEST_READ_DELAY_EVERY (element_at)
#include "chunk/internal/read_reclaim.h" // ReadSection (element_at), defer_release (free_block_to_pool)

#if CHUNK_OPT_FAST_ALLOC
#include "fast_allocators/slab_arena.h"   // the slab header slab_of() returns (owner, owner_key)
#include "fast_allocators/tc_allocator.h" // TCTypeAllocator, TCTypeCAllocator
#else
namespace fast_alloc
{
    template <typename T>
    class TCTypeCAllocator; // forward declaration

    template <typename T>
    class TCTypeAllocator;
} // namespace fast_alloc
#endif

#include "chunk/vendor/flat_hash_map.hpp"        // ska::flat_hash_map
#include "chunk/vendor/ankerl/unordered_dense.h" // ankerl::unordered_dense::map

// The vendored unordered_dense.h keeps upstream's include guard: in a
// translation unit that includes a user's own copy first, that copy is the
// one compiled here. Any 5.x has what chunk uses; another major is refused
// here, by name, rather than deep inside a template.
static_assert(ANKERL_UNORDERED_DENSE_VERSION_MAJOR == 5,
              "chunk needs ankerl::unordered_dense 5.x: another major version of "
              "ankerl/unordered_dense.h was included before chunk's headers");

// deferred_ops_storage.h does not depend on _OPENMP and costs nothing when
// never instantiated (serial builds): always included, so ChunkDeferredOpsPolicy
// below can name it unconditionally.
#include "chunk/internal/deferred_ops_storage.h" // DeferredOpsStorage
#include "chunk/internal/immortal.h"             // Immortal / LazyImmortal: statics safe for global arrays

namespace shrink_array
{
    // Forward declaration: only named here, in contexts that depend on T. The
    // definition (chunk/internal/compression_manager.h) comes with the _inline tails.
    template <typename T, typename ChunkT>
    struct CompressionManager;

    // STAYS a directive. Not a twin of the declaration at the top of this file:
    // that one is in fast_alloc, this one is inside `namespace shrink_array`.
    //
    // Load-bearing: in a SERIAL build this incomplete declaration deliberately
    // SHADOWS the real (threaded, per-rank) fast_alloc::TCTypeCAllocator for the rest
    // of the namespace, so the threaded-only allocator pool below (allocator_pool_,
    // alloc_chunk_allocator_thr) parses against a type that is never completed nor
    // instantiated. Removing the guard or the declaration would bind those uses to
    // the real type; no `if constexpr` can "declare a different type".
#if !FAST_ALLOC_PMP_THREADED
    template <typename T>
    class TCTypeCAllocator;
#else
    using fast_alloc::TCTypeCAllocator;
#endif
    // The serial allocator, by its short name in this file (both builds).
    using fast_alloc::TCTypeAllocator;


    // ============================================================================
    // DeferredReadGate: read-side visibility gate, selected by compile-time mode
    // ----------------------------------------------------------------------------
    // The read gate (reader_sync + ArrayChunkBase::sync_chunk) as a CRTP policy, in
    // the same style as zero::ChunkCounterPolicy / zero_or_value::ChunkCounterPolicy. Not `if
    // constexpr`: pending_ops_ / wait_for_availability exist in
    // some builds only, and a discarded branch would still phase-1-look-up a
    // missing member. Each specialization names ONLY the members of its config.
    //
    //   None    (serial, !threaded)               : nothing can be pending -> no-op
    //   precise (threaded + per-chunk pending_ops_): precise pending_ops_ load
    // ============================================================================
    enum class DeferReadGate : std::uint8_t
    {
        none,
        precise
    };

    inline constexpr DeferReadGate defer_read_gate_mode =
        build_config::threaded ? DeferReadGate::precise : DeferReadGate::none;

    template <typename Derived, DeferReadGate Mode = defer_read_gate_mode>
    class DeferredReadGate; // primary left undefined: only the 2 specializations exist

    // ── Pending-visibility protocol: THE invariants, in one place ────────────────
    // This policy is the single owner of every access to the per-chunk pending
    // counter. Nothing outside it may touch pending_ops_ directly. The verbs:
    //
    //   pending_publish()   enqueue side. +1 RELEASE, called BEFORE the map insert
    //                       (to_be_queued), so pending_any()>0 spans a pending op's
    //                       ENTIRE lifetime: no window for a reader's stale read.
    //                       The op itself is published to flushers via the Dekker
    //                       write flag (begin_write/end_write), not this counter.
    //   pending_retire(n)   drain side. -n RELEASE, called AFTER the ops' write
    //                       bodies ran (flush_deferred / flush_chunk_all_ranks /
    //                       erase_own_rank_op), so a reader that acquire-observes
    //                       the decrement also observes the drained results.
    //   pending_any()       gate side. ACQUIRE load > 0; pairs with the publish.
    //                       False can only mean "nothing pending on this chunk".
    //   read_gate_should_wait(i) / reader_sync(i)
    //                       read-side gates built on the above.
    //   precise             constexpr: true iff the per-chunk counter exists, for
    //                       `if constexpr`-selecting counter-only code (e.g.
    //                       the check-build asserts of array_chunk_base.h).
    //
    // Storage: the counter stays declared in ChunkBase, so the object layout (the
    // cache-line placement of `values`) does not depend on this policy. The policy
    // owns the ACCESS, not the storage.
    // ─────────────────────────────────────────────────────────────────────────────

    // Serial build: the deferred-op machinery does not exist, nothing is ever
    // pending, so the gate is a pure no-op (and names no OpenMP-only member).
    template <typename Derived>
    class DeferredReadGate<Derived, DeferReadGate::none>
    {
    public:
        static constexpr bool precise = false;

        /// @brief Read-side gate check: always false (serial build has no
        ///        deferred writes, so nothing can ever be pending).
        /// @param offset Element offset being read; unused.
        /// @return Always false.
        [[nodiscard]] bool read_gate_should_wait([[maybe_unused]] int offset) const noexcept
        {
            return false;
        }

        /// @brief No-op: nothing to synchronise against in a serial build.
        /// @param offset Element offset being read; unused.
        static void reader_sync([[maybe_unused]] int offset) noexcept
        {
        }

        /// @brief No-op: no per-chunk pending counter exists in a serial build.
        /// @param thr Calling thread's rank; unused.
        static void pending_publish([[maybe_unused]] int thr) noexcept
        {
        }

        /// @brief No-op: no per-chunk pending counter exists in a serial build.
        /// @param count Number of operations retired; unused.
        static void pending_retire([[maybe_unused]] int32_t count) noexcept
        {
        }

        /// @brief Always false: nothing can ever be pending in a serial build.
        /// @return Always false.
        [[nodiscard]] static bool pending_any() noexcept
        {
            return false;
        }

        /// @brief Always false: nothing can ever be pending in a serial build.
        /// @param thr Calling thread's rank; unused.
        /// @param offset Element offset; unused.
        /// @return Always false.
        [[nodiscard]] bool static foreign_pending([[maybe_unused]] int thr, [[maybe_unused]] int offset) noexcept
        {
            return false;
        }
    };

    // OpenMP + per-chunk counter: precise gate. A flat acquire load pairs with the
    // release fetch_add at enqueue; >0 means this chunk has a pending op.
    template <typename Derived>
    class DeferredReadGate<Derived, DeferReadGate::precise>
    {
    public:
        static constexpr bool precise = true;

        /// @brief Publish a newly-enqueued deferred op: increment the per-chunk
        ///        pending count and record this thread as the owner (owner_multi
        ///        once a second rank publishes). Encoding: see the pending-word
        ///        note in the private section.
        /// @param thr Calling (publishing) thread's rank.
        void pending_publish([[maybe_unused]] int thr) noexcept;
        /// @brief Retire `count` deferred ops that have now been applied: decrement
        ///        the per-chunk pending count (clearing the owner once it
        ///        reaches <= 0).
        /// @param count Number of operations being retired.
        void pending_retire(int32_t count) noexcept;
        /// @brief Whether anything is currently pending on this chunk (either
        ///        OFF or ON encoding, decoded correctly either way).
        /// @return true if the (sign-extended) pending count is > 0.
        [[nodiscard]] bool pending_any() const noexcept
        {
            const auto raw = static_cast<const Derived&>(*this).pending_ops_.load(std::memory_order_acquire);
            return sign_extend_count(static_cast<uint32_t>(raw)) > 0;
        }

        /// @brief Is a FOREIGN thread's op pending on this chunk right now?
        /// @param thr Calling (writing) thread's rank.
        /// @param offset Element offset being written; unused (the check is per-chunk).
        /// @return true iff something is pending and it was not published by `thr`.
        [[nodiscard]] bool foreign_pending([[maybe_unused]] int thr, [[maybe_unused]] int offset) const noexcept
        {
            const auto packed =
                static_cast<uint32_t>(static_cast<const Derived&>(*this).pending_ops_.load(std::memory_order_acquire));
            return sign_extend_count(packed) > 0 && (packed >> count_bits) != static_cast<uint32_t>(thr) + 1u;
        }

        /// @brief Read-side gate check: does a reader need to wait/drain before
        ///        reading element `i`?
        /// @details Through pending_any(), never a raw `pending_ops_.load() > 0`:
        ///          once a second rank publishes, the owner field is owner_multi
        ///          (0xFFF), bit 31 of the word is set, the raw int32 is NEGATIVE,
        ///          and a raw `> 0` gate opens while ops are pending -- the reader
        ///          then consumes the stale pre-op value.
        /// @return pending_any(). (`i` unused: the check is per-chunk, not per-offset.)
        [[nodiscard]] bool read_gate_should_wait(int /*i*/) const noexcept
        {
            return pending_any();
        }

        /// @brief Drain this chunk across all ranks if anything is pending on it.
        /// @param offset Element offset being read.
        void reader_sync(int offset) const noexcept
        {
            if (pending_any()) [[unlikely]]
            {
                static_cast<const Derived&>(*this).wait_for_availability(offset);
            }
        }

    private:
        // ── Pending word ────────────────────────────────────────────────────────
        // [owner:12|count:20]. owner = publishing rank + 1, owner_multi once a
        // second rank publishes while count > 0, cleared when count drops to <= 0;
        // foreign_pending() reads it. count is two's complement in 20 bits, read
        // through sign_extend_count(): an over-retire goes negative and self-heals
        // at the next publish, as a plain signed counter would. Never let it wrap
        // as an unsigned count: the gates would stay poisoned for good.
        static constexpr uint32_t count_bits = 20;
        static constexpr uint32_t count_mask = (uint32_t{1} << count_bits) - 1;
        static constexpr uint32_t owner_multi = 0xFFFu;

        /// @brief Sign-extend the low 20 bits of the pending word (the count is
        ///        stored as two's-complement inside those 20 bits).
        /// @param word Raw pending word.
        /// @return The count, sign-extended to a full int32_t.
        [[nodiscard]] static constexpr int32_t sign_extend_count(uint32_t word) noexcept
        {
            return static_cast<int32_t>(word << (32 - count_bits)) >> (32 - count_bits);
        }
    };

    // ============================================================================
    // ChunkAllocPolicy: OpenMP vs serial chunk allocation, selected by
    // build_config::threaded. A genuine two-implementation split: BOTH modes
    // allocate, initialise and keep stats/ledger in sync; only OpenMP tries the
    // per-thread free list first. static_cast<Derived&>(*this) rather than a second
    // CRTPSupport<Derived> base, which would make ChunkBase's derived()/self()
    // ambiguous.
    // ----------------------------------------------------------------------------
    template <typename T, typename Derived, bool Threaded = build_config::threaded>
    struct ChunkAllocPolicy; // primary left undefined: only the 2 specializations exist

    // OpenMP: thread-local free-list reuse first, fresh allocation otherwise.
    template <typename T, typename Derived>
    struct ChunkAllocPolicy<T, Derived, true>
    {
        /// @brief Allocate a chunk with thread-local caching (OpenMP version).
        /// @tparam InitReused Initialiser applied to a buffer popped from the reuse list
        /// @tparam InitFresh  Initialiser applied to a freshly allocated buffer
        /// @param thr_rank Thread rank/ID
        /// @param init_reused Called on a recycled buffer, which still carries
        ///        whatever its previous owner left in it
        /// @param init_fresh Called on a brand-new buffer, which carries whatever
        ///        the allocator hands out -- zeroed by svcalloc_align, raw from the
        ///        pooled allocator
        /// @return Pointer to the allocated and initialized chunk
        /// @note The two-functor form is what lets zero share this path. A zero::Chunk is
        ///       compressed only when it is all-zero, so a buffer coming back from
        ///       the reuse pool is already zero and re-filling it would memset the
        ///       hot path (most materialisations) for nothing. zero_or_value/zero_any compress to
        ///       an arbitrary constant and must initialise both branches alike: they
        ///       call the single-functor overload below.
        template <typename InitReused, typename InitFresh>
        T* allocate_chunk_internal(int thr_rank, InitReused init_reused, InitFresh init_fresh);

        /// @brief Same initialiser on both branches -- the zero_or_value/zero_any form.
        /// @tparam InitFunc Initialization function type
        /// @param thr_rank Thread rank/ID
        /// @param init_func Function to initialize the allocated block
        /// @return Pointer to the allocated and initialized chunk
        template <typename InitFunc>
        T* allocate_chunk_internal(int thr_rank, InitFunc init_func)
        {
            return allocate_chunk_internal(thr_rank, init_func, init_func);
        }
    };

    // Serial: always allocate fresh -- no per-thread free list to contend over,
    // so there is nothing to reuse from.
    template <typename T, typename Derived>
    struct ChunkAllocPolicy<T, Derived, false>
    {
        /// @brief Allocate a chunk (non-OpenMP version).
        /// @tparam InitReused Unused here: serially there is no reuse list to pop from
        /// @tparam InitFresh  Initialiser applied to the freshly allocated buffer
        /// @param thr_rank Thread rank (unused in single-threaded mode)
        /// @param init_reused Accepted and ignored, so that a caller can hand the
        ///        same pair of initialisers to either specialisation
        /// @param init_fresh Function to initialize the allocated block
        /// @return Pointer to the allocated and initialized chunk
        template <typename InitReused, typename InitFresh>
        T* allocate_chunk_internal([[maybe_unused]] int thr_rank,
                                   [[maybe_unused]] InitReused init_reused,
                                   InitFresh init_fresh);

        /// @brief Same initialiser on both branches -- the zero_or_value/zero_any form.
        /// @tparam InitFunc Initialization function type
        /// @param thr_rank Thread rank (unused in single-threaded mode)
        /// @param init_func Function to initialize the allocated block
        /// @return Pointer to the allocated and initialized chunk
        template <typename InitFunc>
        T* allocate_chunk_internal(int thr_rank, InitFunc init_func)
        {
            return allocate_chunk_internal(thr_rank, init_func, init_func);
        }
    };

    // ============================================================================
    // ChunkDeferredOpsPolicy: the whole OpenMP-only deferred-write subsystem --
    // type aliases, CAS, thread-local free-list plumbing, and the deferred-op
    // enqueue/flush/read-gate methods -- in ONE policy, because they are tightly
    // coupled (bodies out-of-line in chunk_base_inline.h). Every name they use is
    // declared in every build; the true specialization is never instantiated in a
    // serial build.
    // Storage: `values` and `pending_ops_` stay on ChunkBase for layout stability
    // (as for DeferredReadGate); the policy owns the access, through
    // static_cast<Derived&>(*this), not CRTPSupport<Derived> (which would make
    // ChunkBase's derived()/self() ambiguous).
    // ----------------------------------------------------------------------------
    template <typename T, typename Derived, bool Threaded = build_config::threaded>
    class ChunkDeferredOpsPolicy; // primary left undefined: only the 2 specializations exist

    template <typename T, typename Derived>
    class ChunkDeferredOpsPolicy<T, Derived, true>
    {
    public:
        using UnorderedMapDeferredOperations = ankerl::unordered_dense::map<int, DeferredOpPtr>;
        // per-thread map type: maps Derived* (chunk pointer) -> unique_ptr<map<elem_offset, op>>
        using PerThreadMap = ska::flat_hash_map<Derived*, std::unique_ptr<UnorderedMapDeferredOperations>>;

        /// @brief Atomic CAS of values from expected constant pointer to a new buffer.
        /// @param values_loc  New buffer to install on success.
        /// @param m_ptr_const_val Expected current value of values. Taken by value on
        ///                      purpose — compare_exchange_strong would otherwise
        ///                      clobber a caller-owned reference on failure.
        /// @return true on failure (caller owns values_loc and must reclaim it).
        ///         false on success (values now points to values_loc).
        ///
        /// Fast path: a relaxed load of values lets us skip the CAS altogether when
        /// the chunk has obviously moved away from the expected constant state. This
        /// saves the cache line exclusive transition that compare_exchange_strong
        /// would force, which matters on ARM/AArch64 under contention.
        ///
        /// Safety on weak memory models (ARM, POWER):
        ///   - The relaxed load is never dereferenced; it is only compared to a
        ///     statically-known pointer, so stale reads cannot cause UB.
        ///   - A stale "match" (load sees old == expected while reality has moved)
        ///     is caught by the strong CAS that follows; the CAS is authoritative.
        ///   - A stale "mismatch" (load sees a newer value than what the CAS will
        ///     observe) is a benign spurious failure; the caller re-checks state.
        ///   - The acq_rel CAS on success provides the only ordering we rely on.
        [[nodiscard]] bool compare_and_swap_gen(T* values_loc, T* m_ptr_const_val) noexcept;

        /// @brief Compare-and-swap against first constant value
        /// @param values_loc New pointer value to set
        /// @return true if swap failed, false if successful
        [[nodiscard]] bool compare_and_swap1(T* values_loc) noexcept
        {
            return compare_and_swap_gen(values_loc, Derived::first_value_ptr());
        }

        /// @brief Reclaim a memory block to the thread-local free list
        /// @param values_loc Pointer to the block to reclaim
        /// @param thr_rank Thread rank/ID
        void reclaim_value(T* values_loc, int thr_rank) const;

        /// @brief Enqueue a deferred write operation for later application to a chunk.
        /// @param thr_rank Calling thread's rank; selects which per-thread map to
        ///                 enqueue on.
        /// @param elem_offset Element offset within the chunk the operation targets.
        /// @param op Deferred operation to enqueue; ownership transfers to the queue.
        void to_be_queued_for_deferred_processing(int thr_rank,
                                                  int elem_offset,
                                                  CompressionManager<T, Derived>::CmpDeferredOpBase* op) const;

        /// @brief Block until every deferred operation pending on this chunk has
        ///        been applied (drains this chunk across all thread ranks).
        /// @param elem_offset Element offset being read; currently unused -- the drain is
        ///            per-chunk, not per-offset. Kept because the call sites have
        ///            the offset in hand and the DeferredReadGate modes must agree
        ///            on one signature.
        void wait_for_availability(int elem_offset) const;

        /// @brief Current per-thread deferred-ops array, or nullptr if it has not
        ///        been allocated yet (see ensure_deferred_array_initialized()).
        /// @return Pointer to the per-thread map array, or nullptr.
        static PerThreadMap* get_deferred_ops() noexcept
        {
            return DeferredOpsStorage<PerThreadMap>::instance().get();
        }

    private:
        // ── Deferred-op enqueue / flush / read gate ────────────────────────────
        /// @brief Allocate the global deferred-op array on first use.
        void ensure_deferred_array_initialized() const
        {
            if (get_deferred_ops() != nullptr) [[likely]]
            {
                return;
            }
            DeferredOpsStorage<PerThreadMap>::instance().allocate();
        }
    };

    // Serial: none of the above exists -- no deferred writes, no CAS
    // (nothing concurrent to protect against), no thread-local free list
    // (nothing to contend over).
    template <typename T, typename Derived>
    class ChunkDeferredOpsPolicy<T, Derived, false>
    {
    };

    // ============================================================================
    // ChunkDynamicAllocPolicy: the CHUNK_DYNAMIC-only per-size allocator pools
    // (allocator_pool_/allocator_pool_serial_) and their registration methods.
    // Static members, so moving them off ChunkBase has no object-layout cost.
    // Selected by build_config::chunk_dynamic. get_chunk_allocator() (on
    // ChunkBase) reaches them through route_omp_dynamic_alloc() /
    // route_serial_dynamic_alloc().
    // ----------------------------------------------------------------------------
    template <typename T, typename Derived, bool IsDynamic = build_config::chunk_dynamic>
    class ChunkDynamicAllocPolicy; // primary left undefined: only the 2 specializations exist

    template <typename T, typename Derived>
    class ChunkDynamicAllocPolicy<T, Derived, true>
    {
    public:
        /// @brief Register (create + init) the per-thread allocator array for
        ///        `size`, once.
        /// @details Sequential context only.
        /// @param size Chunk element count this allocator serves.
        /// @param max_thr Number of per-thread allocator slots to create.
        /// @param block_size Per-thread slab byte budget (mirrored from
        ///                   init_allocators()).
        /// @param key Affinity key (0 = shared rank pool). See pool_key().
        static void register_chunk_size(unsigned int size, int max_thr, int block_size, unsigned int key = 0);

        /// @brief Register (create + init) the single allocator for `size`, once.
        /// @details Mirrors the serial init_allocator() convention:
        ///          init(storage_units(size), block_size, value_slab_reserve), where size is the
        ///          chunk's element count (alloc_chunk_count() in a dynamic build)
        ///          and chunk_config::value_slab_reserve (-1) = never munmap a value
        ///          slab (as init_allocator() / init_allocators()).
        /// @param size Chunk element count this allocator serves.
        /// @param block_size Slab byte budget.
        static void register_chunk_size_serial(unsigned int size, int block_size);

        // ── Routing ──
        // Lives here, not in get_chunk_allocator()'s body: allocator_pool_ exists
        // only in THIS specialization, and a discarded `if constexpr` branch naming
        // it there would still be phase-1-looked-up (same trap as DeferredReadGate).

        /// @brief Route to the allocator for this thread's active chunk size. The
        ///        size must have been registered (set_chunk_size) beforehand.
        /// @param thr_rank Calling thread's rank.
        /// @param key      Affinity key of the array (0: the rank's shared pool).
        /// @return Reference to the per-thread allocator for the active size, or
        ///         to the legacy single allocator (Derived::allocator_data) if
        ///         the active size was never registered.
        static auto& route_omp_dynamic_alloc(int thr_rank, unsigned int key = 0) noexcept;

        /// @brief Serial mirror of route_omp_dynamic_alloc(); no per-thread
        ///        dimension. Registered by register_chunk_size_serial() via
        ///        set_chunk_size before any alloc.
        /// @return Reference to the allocator for the active size, or to the
        ///         legacy single allocator (Derived::allocator_data) if
        ///         unregistered.
        static auto& route_serial_dynamic_alloc() noexcept;

    private:
        // ---------------------------------------------------------------------
        // Multi-size support (dynamic builds): per-thread allocator arrays, keyed by
        // chunk size. register_chunk_size() (from the sequential
        // ArrayChunkBase::set_chunk_size, before any parallel alloc) is the ONLY
        // writer; get_chunk_allocator() only reads, so parallel regions never look
        // up a map being mutated. std::map: references stay valid across inserts,
        // as a new size may be registered while old entries are in use.
        // ---------------------------------------------------------------------
        /// @brief Registry key: (affinity key, chunk size). Key 0 is the rank's
        ///        shared pool; a non-zero key is one array's own allocator set, so that its
        ///        blocks sit in slabs holding nothing else and a re-chunk or a
        ///        destruction of that array empties whole slabs.
        static constexpr std::uint64_t pool_key(unsigned int key, unsigned int size) noexcept
        {
            return (static_cast<std::uint64_t>(key) << 32U) | size;
        }

        static inline constinit internal::LazyImmortal<std::map<std::uint64_t, std::vector<TCTypeCAllocator<T>>>>
        allocator_pool_;

        // Serial counterpart of allocator_pool_: one allocator per chunk size, no
        // per-thread dimension. Held by unique_ptr: TCTypeAllocator is polymorphic
        // and non-movable. Written by register_chunk_size_serial() (sequential
        // set_chunk_size path), read by route_serial_dynamic_alloc(). Required for a
        // re-chunk in serial fast-alloc builds: old and new sizes coexist during
        // rechunk_refill, so re-initialising the single allocator_data would not do.
        static inline constinit internal::LazyImmortal<std::map<unsigned int, std::unique_ptr<TCTypeAllocator<T>>>>
        allocator_pool_serial_;
    };

    // Static (non-dynamic) builds: a single fixed geometry, so there is no
    // per-size pool to keep -- allocator_data (on ChunkBase) is the only
    // allocator that ever exists. Both routing methods just return it directly.
    template <typename T, typename Derived>
    class ChunkDynamicAllocPolicy<T, Derived, false>
    {
    public:
        /// @brief Static builds have no per-size pool: always route to the
        ///        single legacy allocator.
        /// @param thr_rank Calling thread's rank.
        /// @param key      Unused: static builds have a single pool per rank.
        /// @return Reference to the entry of rank @p thr_rank in Derived's allocator_data.
        static auto& route_omp_dynamic_alloc(int thr_rank, [[maybe_unused]] unsigned int key = 0) noexcept
        {
            return (*Derived::allocator_data)[thr_rank];
        }

        /// @brief Serial mirror of the above; no per-thread dimension.
        /// @return Reference to Derived::allocator_data.
        static auto& route_serial_dynamic_alloc() noexcept
        {
            return *Derived::allocator_data;
        }
    };

    // ============================================================================
    // ChunkBase
    // ============================================================================

    /// @brief CRTP base common to all chunk types (zero, zero_or_value, zero_any).
    /// @tparam T       Element type.
    /// @tparam Derived The chunk type.
    template <typename T, typename Derived>
    class ChunkBase : public CRTPSupport<Derived>,
                      public DeferredReadGate<Derived>,
                      public ChunkAllocPolicy<T, Derived>,
                      public ChunkDeferredOpsPolicy<T, Derived>,
                      public ChunkDynamicAllocPolicy<T, Derived>
    {
        static_assert(ArrayChunkElement<T>,
                      "shrink_array element type: trivially copyable, ==, default constructible "
                      "(see concept_array_chunk_element.h)");

    public:
        // Atomic pointer type conditional on OpenMP availability
        using AtomicPtrT = std::conditional_t<build_config::threaded, std::atomic<T*>, T*>;

        using ProxyType = ChunkTraits<Derived>::ProxyType;

        using CRTPSupport<Derived>::derived;
        using CRTPSupport<Derived>::self;

        // std-alloc placeholder for `allocator_data`: no-op stubs of the fast
        // allocator's interface, so manager code shared by both modes compiles in
        // std builds. Never does real work: std-alloc allocates through svalloc, and
        // every call site is behind `if constexpr (build_config::use_fast_alloc)`.
        struct NullValueAllocator
        {
            /// @brief No pool to set up.
            static void init(int /*element_size*/, int /*block_size*/, int /*munmap_flag*/) noexcept
            {
            }

            /// @brief No pool to tear down.
            static void destroy() noexcept
            {
            }

            /// @brief Never allocates: std-alloc buffers come from svalloc.
            [[nodiscard]] static T* alloc() noexcept
            {
                return nullptr;
            }

            /// @brief Nothing to return to a pool.
            static void free_elem_pow2(const T* /*ptr*/) noexcept
            {
            }

            /// @brief No-op counterpart to TCTypeAllocator::set_arena, so call
            ///        sites that set the arena unconditionally (before init())
            ///        compile in std-alloc builds too.
            static void set_arena(fast_alloc::ArenaKind /*k*/) noexcept
            {
            }
        };

        using AllocatorType = std::conditional_t<
            build_config::use_fast_alloc,
            std::conditional_t<build_config::threaded, std::vector<TCTypeCAllocator<T>>, TCTypeAllocator<T>>,
            NullValueAllocator>;

        /// @brief Outcome of scan_constants(): which hypothesis survived the walk.
        struct ConstantScan
        {
            bool first = false; ///< every element equals the first constant
            bool second = false; ///< every element equals the second constant -- never together with `first`
        };

        using FirstValueBuffer = std::conditional_t<build_config::use_mm_protect, T*, std::array<T, const_buffer_size>>;

        ChunkBase() = default;
        ~ChunkBase() = default;
        ChunkBase(const ChunkBase&) = default;
        ChunkBase& operator=(const ChunkBase&) = default;
        ChunkBase(ChunkBase&&) noexcept = default;
        ChunkBase& operator=(ChunkBase&&) noexcept = default;

        // ========================================================================
        // Atomic / Non-atomic pointer management
        // ========================================================================

        /// @brief Load the values pointer with appropriate memory ordering
        /// @return Pointer to the chunk data
        [[nodiscard]] T* values_load() const noexcept;

        /// @brief values_load() for a pure read (element_at): the same acquire, or a relaxed
        ///        load whose users must reach memory only THROUGH the returned pointer --
        ///        under chunk_config::optimistic_dep_entry at an address offset by @p dep
        ///        (ReadSection::dep(): 0, ordered after the epoch's load), under
        ///        chunk_config::read_dep_order (experimental, AArch64) plain.
        [[nodiscard]] const T* values_load_for_read(std::uintptr_t dep = 0) const noexcept;

        /// @brief Store a pointer to the values with appropriate memory ordering
        /// @param new_values Pointer to store
        void values_store(T* new_values) noexcept;

        // ========================================================================
        // Constant value testing (first value)
        // ========================================================================
        /// @brief Check if chunk points to the first constant value
        /// @return true if chunk is compressed to first constant value
        [[nodiscard]] bool is_first_value() const noexcept
        {
            const T* current_value = values_load();
            return current_value == ChunkBase::first_value_ptr();
        }

        /// @brief Check if chunk points to the first constant value
        /// @return true if chunk is compressed to first constant value
        [[nodiscard]] bool is_first_value(const T* current_value) const noexcept
        {
            return current_value == ChunkBase::first_value_ptr();
        }

        // ========================================================================
        // Value reading operations
        // ========================================================================

        /// @brief Element read performed by an INTERNAL scan (compression
        ///        candidate detection), not by the application.
        /// @details Counted separately: these scans read the whole chunk twice
        ///          per element, which would otherwise dominate `read` and make
        ///          the read hit-rate meaningless.
        /// @param offset Index in the chunk.
        /// @return Value at index i.
        [[nodiscard]] T read_value_scan(int offset) const noexcept
        {
            if constexpr (chunk_config::stats)
            {
                inc_chunk_scan_read<Derived>();
            }
            return element_at(offset);
        }

        /// @brief read_value_scan() of an element another thread may be writing:
        ///        a relaxed atomic load (relaxed_element.h). The marking filter's.
        /// @pre internal::relaxed_element_access_v<T>.
        [[nodiscard]] T read_value_scan_relaxed(int offset) const noexcept
        {
            if constexpr (chunk_config::stats)
            {
                inc_chunk_scan_read<Derived>();
            }
            return element_at<true>(offset);
        }

        /**
         * @brief One walk over the materialised buffer against two constants.
         *
         * @details Tracks "all @p first_v" and "all @p second_v" together and stops
         *          as soon as both are disproved; once one is, the rest of the walk
         *          compares against the other only. When the two constants coincide a
         *          constant run satisfies both; it is reported as `first` ONLY --
         *          which is what every caller wants (classify_candidate files it
         *          once, compress_int must not clear it twice). Loads the values
         *          pointer once; the reads are counted as scan work, not as
         *          application reads (see read_value_scan).
         *
         *          This is THE constant test of the library: the compression
         *          candidates, the end-of-run audits and the size predictor all go
         *          through it.
         *
         * @param first_v  first hypothesis, usually first_value
         * @param second_v second hypothesis
         * @param count        elements to scan -- the chunk's OWN geometry, never the
         *                 ambient size (a candidate is scanned by whichever thread
         *                 drains it, whose ambient size may differ after a re-chunk)
         * @pre The chunk is materialised: `values` points at a real buffer.
         */
        [[nodiscard]] ConstantScan scan_constants(InT<T> first_v, InT<T> second_v, unsigned int count) const noexcept;

        /// @brief Is the materialised buffer all @p value over its first @p count elements?
        /// @pre The chunk is materialised.
        [[nodiscard]] bool is_constant_to(InT<T> value, unsigned int count) const noexcept;

        /// @brief The one value the materialised buffer holds over @p count elements, if any.
        /// @return that value, or nullopt when at least two elements differ
        /// @pre The chunk is materialised and @p count > 0.
        [[nodiscard]] std::optional<T> constant_value(unsigned int count) const noexcept
        {
            if (const InT<T> v0 = element_at(0); is_constant_to(v0, count))
            {
                return v0;
            }
            return std::nullopt;
        }

        /// @brief read_value() for a member with the motif state: @p offset_slot
        ///        is the chunk's second-value slot (element_at(offset, slot)).
        /// @param offset Index in the chunk
        /// @param offset_slot The chunk's second-value slot
        /// @return Value at index i
        [[nodiscard]] T read_value(int offset, const T* offset_slot) const noexcept
            requires has_motif_state_v<Derived>;

        /// @brief Read a value at given index with statistics tracking
        /// @param offset Index in the chunk
        /// @return Value at index i
        [[nodiscard]] T read_value(int offset) const noexcept;
        /// @brief read_value() for a caller inside its WRITE SESSION: no ReadSection.
        /// @details The write/compress handshake keeps every pass off a chunk while a
        ///          writer is in it, so the buffer cannot be released under this read:
        ///          the caller reads the buffer it writes (a read-modify-write body,
        ///          the marking after a store). ProxyBase::load_value().
        [[nodiscard]] T read_value_in_session(int offset) const noexcept;

        // reader_sync(i) -- the read-side visibility gate of the pure-read proxy
        // entry points -- is inherited from DeferredReadGate<Derived> above
        // (None/precise per build).

        // ========================================================================
        // Read-only operator[]
        // ========================================================================

        /// @brief Read-only access to chunk elements with optional NaN checking
        /// @param offset Index in the chunk
        /// @return Value at index i
        T operator[](int offset) const noexcept;

        /**
         * @brief Copy elements [@p first, @p first + @p count) into @p out under ONE
         *        read section.
         *
         * @details The reads of @p count element_at() calls for the price of one
         *          read_reclaim::ReadSection: `values` is loaded once, the elements
         *          are copied, the section closes. A compression pass running in
         *          the region waits for the copy (bounded, no caller code inside)
         *          before releasing the buffer, exactly as it waits for one
         *          element_at(). The block is what the chunk held at that load.
         *
         *          Raw like element_at(): no stats, no NaN check. The bulk reads
         *          (ArrayChunkBase::for_each_value / read_range) use it only in
         *          builds without those.
         * @param first first offset in the chunk
         * @param count number of elements, first + count <= chunk size
         * @param out   destination, @p count elements
         */
        // Forced: with the optimistic re-read loop gcc 16 kept it out of line, a call per
        // bulk block -- read-bulk +9 % (zero_or_value) and +32 % (zero), x86.
        CHUNK_FORCE_INLINE void
        read_block(int first, int count, T* out) const noexcept; // NOSONAR(cpp:S3548): forced on both

        /// @brief read_block() for a member with the motif state, given the chunk's
        ///        second-value slot @p offset_slot (a motif chunk reads motif + offset).
        void read_block(int first, int count, T* out, const T* offset_slot) const noexcept
            requires has_motif_state_v<Derived>;

        /// @brief read_block_or_constant() for a member with the motif state, given
        ///        the chunk's second-value slot: a motif chunk is no constant, its
        ///        block is read as motif + offset (returns false).
        bool read_block_or_constant(int first, int count, T* out, T& constant, const T* offset_slot) const noexcept
            requires has_motif_state_v<Derived>;

        /**
         * @brief read_block(), unless the chunk is compressed: then its constant.
         *
         * @details The same single load of `values` under one read section. A
         *          chunk compressed to the first constant -- or, zero_any, to its
         *          second -- sets @p constant and leaves @p out untouched, so the caller
         *          takes the rest of the chunk at once
         *          (ArrayChunkBase::for_each_span). A zero_or_value chunk on its second constant
         *          points at a filled buffer and is read as a block.
         * @return true when @p constant was set, false when @p out was filled
         */
        bool read_block_or_constant(int first, int count, T* out, T& constant) const noexcept;

        /// @brief Proxy access for read-write operations
        /// @param offset Index in the chunk
        /// @return Proxy object for lazy write
        ProxyType operator[](int offset) noexcept
        {
            return ProxyType(values_, offset, derived());
        }

        // ========================================================================
        // operator() - Direct access without checks
        // ========================================================================

        /// @brief Direct read-write access to chunk elements without safety checks
        /// @param offset Index in the chunk
        /// @return Reference to value at index i
        T& operator()(int offset) const noexcept;

        // ========================================================================
        // Block initialization
        // ========================================================================

        /// @brief Initialize the current chunk's memory block
        void init_block() noexcept
        {
            T* val = values_load();
            init_block(val);
        }

        // ========================================================================
        // Chunk allocation with free block cache management
        // ========================================================================

        /// @brief Return a values buffer to the underlying allocator -- a real
        ///        free, not a park onto the thread-local reuse list (see
        ///        free_block_to_pool for that).
        /// @param ptr Buffer to free.
        /// @param thr_rank Calling thread's rank (selects the allocator pool in
        ///                 fast-alloc/OMP builds; ignored otherwise).
        void free_values(T* ptr, [[maybe_unused]] int thr_rank = 0);

        /// @brief Free this chunk's current values buffer.
        /// @param thr_rank Calling thread's rank; forwarded to free_values(T*, int).
        void free_values([[maybe_unused]] int thr_rank = 0)
        {
            T* ptr = values_load();
            free_values(ptr, thr_rank);
        }

        /// @brief Get the allocator to use for the current thread and active
        ///        chunk size.
        /// @details Only meaningful when build_config::use_fast_alloc is set;
        ///          otherwise aborts (this build never uses a fast allocator, so
        ///          this path should never be reached). Dynamic-vs-static
        ///          routing (per-size pool vs the single legacy allocator) is
        ///          delegated to Derived::route_omp_dynamic_alloc()/
        ///          route_serial_dynamic_alloc(), selected on
        ///          build_config::threaded.
        /// @param thr_rank Calling thread's rank; only meaningful in OpenMP
        ///                 builds (ignored in serial builds).
        /// @return Reference to the allocator to use for this thread/build mode.
        /// @param key Affinity key of the array being served (0 = shared rank
        ///            pool). Only the dynamic OpenMP registry honours it so far.
        static auto& get_chunk_allocator([[maybe_unused]] int thr_rank,
                                         [[maybe_unused]] unsigned int key = thread_alloc_key()) noexcept;

        /// @brief The (read-only) buffer every compressed-to-first-value chunk
        ///        points at.
        /// @return Pointer to the shared first-constant buffer.
        static T* first_value_ptr() noexcept;

        /// @brief Set @p n_elems elements of @p values_loc to the first value,
        ///        T{}: memset for arithmetic types, std::fill_n otherwise.
        /// @param values_loc block to initialise
        /// @param n_elems    the block's OWN element count -- callers that know the
        ///                   buffer's geometry MUST use this overload; the no-count
        ///                   form falls back to the ambient size, which overflows a
        ///                   buffer allocated at a different geometry.
        static void init_block(T* values_loc, unsigned int n_elems) noexcept;

        /**
         * @brief Units of T to allocate for a chunk of @p n_elems elements.
         * @details One per element: element i is values[i]. A packed chunk
         *          (ChunkBits: 8 bools per byte) hides this with fewer, and every
         *          allocation, allocator geometry and byte count goes through
         *          Derived::storage_units(), never through the element count alone.
         */
        [[nodiscard]] static constexpr std::size_t storage_units(std::size_t n_elems) noexcept;

        /// @brief init_block() over the active geometry's storage.
        static void init_block(T* values_loc) noexcept;

        static inline constinit internal::LazyImmortal<AllocatorType> allocator_data;

        /// First constant value for compression: the value-initialised T. Spelled
        /// T{} and not 0 everywhere in the library, so that an aggregate (a struct
        /// of doubles, a std::array) is a first-class element type -- `T{0}` would
        /// initialise its first member only, `T(0)` not compile.
        static inline T first_value{};

        // MM_PROTECT: the read-only mapping that first_value_ptr() returns, mapped once.
        static T* map_first_value_buffer();

        // alignas: a Bit chunk compressed to the first constant points here, and
        // its reads load 64-bit words (element_access.h). constinit, every element
        // T{} (= first_value): a global array reaches it before any dynamic
        // initialisation. Unused under MM_PROTECT (null; see first_value_ptr()).
        alignas(bits::WordT) static inline constinit FirstValueBuffer first_value_buffer_{};

    protected:
        /**
         * @brief The rank sweep of the compression passes (compress_queued
         *        of every chunk type): each rank drains ITS OWN candidate list.
         *
         * @details Inside a parallel region: @p in_region(rank) for the calling rank
         *          only -- opening the region below from inside one would make every
         *          thread sweep every rank's list at once. Outside: one region where
         *          each rank runs @p sweep(rank), then, when @p mop_up, @p sweep for
         *          the ranks [team size, CHUNK_PMP_RANK_BOUND) serially -- the lists
         *          are sized by the thread capacity, and a team smaller than an
         *          earlier one leaves the upper ranks' lists (and their candidate
         *          flags) behind otherwise; empty lists are cheap. The OMPT callbacks
         *          are disarmed for the duration, so nothing re-enters the
         *          compression machinery underneath.
         * @param in_region the calling rank's pass inside a region (int rank)
         * @param sweep     one rank's pass outside a region (int rank)
         * @param mop_up    sweep the ranks beyond the team too
         */
        template <typename InRegion, typename Sweep>
        static void sweep_every_rank(InRegion&& in_region, Sweep&& sweep, bool mop_up = true);

        // Type traits
        // bool and Bit (bit.h) share zero_or_value's bool path: one second value, true.
        static constexpr bool is_bool = is_bool_like_v<T>;
        static constexpr bool is_not_bool = !is_bool;

        constexpr static T zero{};

        /// @brief Debug-only assertion: abort if offset j is not currently
        ///        written (a clear on an unwritten offset is a bug). Compiled
        ///        out entirely when build_config::any_check is off.
        /// @param offset Element offset expected to be written.
        void debug_check_written(int offset) const noexcept;

        /// @brief Debug-only assertion: abort if this chunk is not currently
        ///        written. Compiled out entirely when build_config::any_check is
        ///        off.
        void debug_check_written() const noexcept;

        /// @brief Check if chunk does not point to the first constant value
        /// @return true if chunk is not compressed to first constant value
        [[nodiscard]] bool is_not_first_value() const noexcept
        {
            return !is_first_value();
        }

        // ========================================================================
        // Chunk deallocation
        // ========================================================================

        /// @brief Return a block to the free-pool, preferring the local thread's
        ///        free list over a real free -- and never pushing a foreign
        ///        block onto ANOTHER thread's free-list (see the out-of-line
        ///        definition for the full cross-thread-migration rationale).
        /// @param thr_rank Calling thread's rank.
        /// @param val Block to return.
        void free_block_to_pool([[maybe_unused]] int thr_rank, T* val);

        /// @brief free_block_to_pool() for a buffer a scoped pass collected
        ///        (read_reclaim::PassScope): released after the grace period.
        static void release_deferred_block(void* self, int thr_rank, void* val) noexcept
        {
            static_cast<ChunkBase*>(self)->free_block_to_pool(thr_rank, static_cast<T*>(val));
        }

        // ========================================================================
        // Member variables
        // ========================================================================

        /// Pointer to chunk data (atomic if OpenMP enabled)
        alignas(std::atomic<T*>) AtomicPtrT values_;

    public:
#if FAST_ALLOC_PMP_THREADED
        /// Per-chunk count of deferred ops currently pending (enqueued but not yet
        /// drained), plus its owner tag: see DeferredReadGate<Derived, precise>.
        /// Present only where the deferred-op machinery exists: threaded builds.
        /// Protocol: see DeferredReadGate (publish before the map insert, retire
        /// after the drain, acquire-loaded by the read gates).
        ///
        /// A `#if`, not `if constexpr`: gcc still phase-1-looks-up a member named in
        /// a discarded branch. Its readers live in DeferredReadGate<precise>, which
        /// is selected under the same condition (threaded).
        std::atomic<int32_t> pending_ops_{0};

    private:
        /// @brief "A compressor is about to scan and may steal this chunk's
        ///        buffer": the per-chunk half of the write/compress handshake.
        ///
        /// Set (release) by a compressor on every chunk of its candidate list
        /// BEFORE its start(), and cleared (release) per chunk as the pass goes:
        /// right after the scan for a chunk that stays materialised, right after
        /// the CAS-steal for one that is compressed. A writer reads it (acquire,
        /// after its own announce_write) on the line it loads `values` from
        /// anyway: it waits, then defers, ONLY when its chunk is marked. Every
        /// other writer goes on writing while the compressor scans, instead of the
        /// whole team paying a global exclusion window per pass.
        ///
        /// Lives in the 4 bytes of padding after pending_ops_ (8 + 4 + 4: an OpenMP
        /// chunk stays at 16 bytes). Same \#if as pending_ops_, for the same gcc
        /// phase-1 lookup reason (chunk_config::use_chunk_steal_mark).
        std::atomic<uint32_t> steal_mark_{0};

    public:
        /// @brief Is a compressor's pass in flight on this chunk?
        ///
        /// @details ACQUIRE, not relaxed. start()'s heavy barrier publishes the
        ///          WRITERS' announces to the compressor; it does not push the
        ///          compressor's own mark store into a writer already in flight.
        ///          The mark travels compressor -> writer and needs its own
        ///          release/acquire pair, or a writer can read it clear after it
        ///          was set and write while the scan reads.
        ///
        ///          Read once per write: an ldar in place of an ldr on AArch64.
        [[nodiscard]] bool steal_marked() const noexcept
        {
            return steal_mark_.load(std::memory_order_acquire) != 0;
        }
        /// @brief Compressor side, before start(): claim this chunk for the pass.
        /// @details RELEASE, pairing with steal_marked()'s acquire: a writer that
        ///          sees the mark sees everything the compressor did before
        ///          claiming. Written once per pass.
        void steal_mark() noexcept
        {
            steal_mark_.store(1, std::memory_order_release);
        }
        /// @brief Compressor side, AFTER start() returned true (check builds
        ///        only): the window is shut, no writer holds a flag on a marked
        ///        chunk -- commit the claim. A writer's store_value() on a chunk
        ///        in this state is a violation of the handshake; on a chunk merely
        ///        marked (1) it is not: the compressor may have marked it after the
        ///        writer's check #2, and is then waiting on the writer's flag.
        void steal_commit() noexcept
        {
            steal_mark_.store(2, std::memory_order_seq_cst);
        }
        /// @brief The claim was committed: the compressor is past its window.
        [[nodiscard]] bool steal_committed() const noexcept
        {
            return steal_mark_.load(std::memory_order_seq_cst) == 2;
        }
        /// @brief Compressor side: the pass is done with this chunk (scanned and
        ///        left alone, or stolen). Release: a writer that then reads 0 sees
        ///        the chunk's new state (constant pointer, metadata).
        void steal_unmark() noexcept
        {
            steal_mark_.store(0, std::memory_order_release);
        }
#else
        // No mark in a serial build (no concurrent compressor): the write gate
        // is the global one.
        /// @brief No per-chunk mark in this configuration: never marked.
        [[nodiscard]] static constexpr bool steal_marked() noexcept
        {
            return false;
        }

        /// @brief No per-chunk mark in this configuration: no-op.
        static void steal_mark() noexcept
        {
        }

        /// @copydoc steal_mark()
        static void steal_commit() noexcept
        {
        }

        /// @brief No per-chunk mark in this configuration: never committed.
        [[nodiscard]] static constexpr bool steal_committed() noexcept
        {
            return false;
        }

        /// @copydoc steal_mark()
        static void steal_unmark() noexcept
        {
        }
#endif

    private:
        /// The buffer is words of bits (Bit), not an array of T.
        static constexpr bool is_packed = is_packed_bit_v<T>;

        static constexpr bool use_mm_protect = build_config::use_mm_protect;

        /// @brief Elements per branch-free block of the constant scans.
        ///        A quarter of a 256-element chunk: four early-exit points, and a
        ///        block long enough for the vector loop to matter.
        static constexpr unsigned int scan_block = internal::constant_walk_block;

        /// @brief Where walk_constant() stopped, and whether the run held (constant_walk.h).
        using ConstantWalk = internal::ConstantWalk;

        /// @brief The constant walk of is_constant_to(), from element @p from:
        ///        branch-free blocks of scan_block, an exit between them.
        /// @pre Not packed (Bit): @p vals is an array of T.
        [[nodiscard]] static ConstantWalk
        walk_constant(const T* vals, InT<T> value, unsigned int from, unsigned int count) noexcept;

        /// @brief Whether this chunk is currently materialised (not compressed
        ///        to a constant), at the granularity Derived supports.
        /// @param offset Element offset; used only when Derived distinguishes
        ///          writtenness per-offset (e.g. zero_or_value/zero_any's second-value
        ///          slot); ignored otherwise (falls back to derived().written()).
        /// @return true if the chunk (or @p offset) holds real, materialised data.
        [[nodiscard]] bool is_written_at(int offset) const noexcept;

        /**
         * @brief The element at @p offset, whatever the chunk's state.
         *
         * @details The single point every element READ goes through. A zero_any
         *          chunk compressed to a second constant points at an identifier
         *          slot that holds nothing (second_value_registry.h), so its value
         *          comes from the registry: one pointer range test on the read
         *          path, in this one place rather than seven.
         *
         * @note NOT used by operator()(int): it hands out a mutable reference
         *       into the buffer, which a registry lookup cannot stand in for.
         *
         * @tparam Relaxed read the element through a relaxed atomic_ref: for an
         *         element another thread may be writing (relaxed_element.h).
         */
        template <bool Relaxed = false>
        [[nodiscard]] CHUNK_FORCE_INLINE T element_at(int offset) const noexcept;

        /**
         * @brief element_at() for a member with the motif state, given the chunk's
         *        second-value slot @p offset_slot, where a motif chunk keeps its offset.
         * @details The readers that know the chunk's index (the array's accessors,
         *          its iterator and bulk reads, the proxy) call this one: a motif
         *          chunk reads motif[offset] + *offset_slot, any other chunk as
         *          element_at(offset). The ONE load of `values` is kept.
         */
        template <bool Relaxed = false>
        [[nodiscard]] T element_at(int offset, const T* offset_slot) const noexcept
            requires has_motif_state_v<Derived>;

        /// @brief element_at(offset, slot) without the read section.
        template <bool Relaxed>
        [[nodiscard]] T element_at_unguarded(int offset, const T* offset_slot) const noexcept
            requires has_motif_state_v<Derived>;

        /// @brief element_at() without the read section: the load of `values` and
        ///        the element, nothing else.
        template <bool Relaxed>
        [[nodiscard]] T element_at_unguarded(int offset, std::uintptr_t dep = 0) const noexcept;

        /// @brief Return @p ptr to the allocator instance that carved it, found
        ///        through its slab (TCAllocator::owner / owner_rank), never
        ///        through the caller's rank.
        /// @details A slab chain may only be mutated by the rank that owns it while
        ///          a region is open. So the block is freed directly when it is
        ///          ours, unranked (serial pools), or when no region is open; a
        ///          foreign block inside a region is parked on OUR list under ITS
        ///          affinity key, where this rank may reuse it for that array and
        ///          the next drain routes it home. Never free through the caller's
        ///          instance (get_chunk_allocator(thr_rank)): for a foreign block
        ///          that mutates another rank's chains from the wrong thread.
        /// @pre fast-alloc build.
        void release_to_owner(int thr_rank, T* ptr);

        template <bool Relaxed>
        [[nodiscard]] static T load_at(const T* vals, int offset) noexcept;
        /// @brief load_at() for element_at_unguarded: under chunk_config::optimistic_int_load
        ///        a pure read's 8-byte element is loaded as an integer (memcpy into a
        ///        std::uint64_t), then bit_cast, so that the re-check's dependency comes
        ///        from an integer register. The block reads keep load_at() (vectorised).
        template <bool Relaxed>
        [[nodiscard]] static T load_element(const T* vals, int offset) noexcept;
    };
} // namespace shrink_array

#include "chunk/internal/chunk_base_inline.h" // the template bodies
