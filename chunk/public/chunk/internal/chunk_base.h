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
#include <cstdio>      // stderr
#include <cstdlib>     // std::abort
#include <cstring>     // std::memset, std::strerror
#include <memory>      // std::unique_ptr, std::make_unique
#include <optional>    // std::optional (constant_value)
#include <print>       // std::println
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

// The vendored unordered_dense.h keeps upstream's include guard: a user's copy
// included first is the one compiled here. Another major than 5 is refused by name.
static_assert(ANKERL_UNORDERED_DENSE_VERSION_MAJOR == 5,
              "chunk needs ankerl::unordered_dense 5.x: another major version of "
              "ankerl/unordered_dense.h was included before chunk's headers");

// Included in serial builds too (no _OPENMP dependency): ChunkDeferredOpsPolicy names it.
#include "chunk/internal/deferred_ops_storage.h" // DeferredOpsStorage
#include "chunk/internal/immortal.h"             // Immortal / LazyImmortal: statics safe for global arrays

namespace shrink_array
{
// Defined in chunk/internal/compression_manager.h (comes with the _inline tails).
template <typename T, typename ChunkT>
struct CompressionManager;

// STAYS a directive. Load-bearing: in a SERIAL build this incomplete declaration
// deliberately SHADOWS the real per-rank fast_alloc::TCTypeCAllocator, so the
// threaded-only pool below (allocator_pool_, alloc_chunk_allocator_thr) parses
// against a type never completed nor instantiated. No `if constexpr` can do that.
#if !FAST_ALLOC_PMP_THREADED
template <typename T>
class TCTypeCAllocator;
#else
using fast_alloc::TCTypeCAllocator;
#endif
// The serial allocator, by its short name in this file (both builds).
using fast_alloc::TCTypeAllocator;


// ============================================================================
// DeferredReadGate: read-side visibility gate (reader_sync + sync_chunk) as a
// CRTP policy. Not `if constexpr`: a discarded branch would still look up
// members that exist in some builds only.
//   None    (serial, or no embedded compression): no-op
//   precise (threaded + per-chunk pending_ops_): load of pending_ops_
// ============================================================================
enum class DeferReadGate : std::uint8_t
{
    none,
    precise
};

inline constexpr DeferReadGate defer_read_gate_mode =
    chunk_config::concurrent_passes ? DeferReadGate::precise : DeferReadGate::none;

template <typename Derived, DeferReadGate Mode = defer_read_gate_mode>
class DeferredReadGate; // primary left undefined: only the 2 specializations exist

// ── Pending-visibility protocol: THE invariants ──────────────────────────────
// Only this policy touches pending_ops_ (stored in ChunkBase, so that the object
// layout does not depend on the policy).
//   pending_publish()   +1 RELEASE, BEFORE the map insert (to_be_queued), so
//                       pending_any() spans a pending op's ENTIRE lifetime. The
//                       op itself reaches flushers via the Dekker write flag.
//   pending_retire(n)   -n RELEASE, AFTER the ops' write bodies ran
//                       (flush_deferred / flush_chunk_all_ranks / erase_own_rank_op),
//                       so a reader seeing the decrement sees the results.
//   pending_any()       ACQUIRE load > 0; pairs with the publish.
//   read_gate_should_wait(i) / reader_sync(i)   read-side gates on the above.
//   precise             true iff the counter exists (for `if constexpr`).
// ─────────────────────────────────────────────────────────────────────────────

// Serial build: nothing is ever pending, the gate is a no-op.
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
    static void reader_sync([[maybe_unused]] int offset) noexcept {}

    /// @brief No-op: no per-chunk pending counter exists in a serial build.
    /// @param thr Calling thread's rank; unused.
    static void pending_publish([[maybe_unused]] int thr) noexcept {}

    /// @brief No-op: no per-chunk pending counter exists in a serial build.
    /// @param count Number of operations retired; unused.
    static void pending_retire([[maybe_unused]] int32_t count) noexcept {}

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

// Threaded + per-chunk counter: precise gate.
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
    void pending_publish(this Derived& self, [[maybe_unused]] int thr) noexcept;
    /// @brief Retire `count` deferred ops that have now been applied: decrement
    ///        the per-chunk pending count (clearing the owner once it
    ///        reaches <= 0).
    /// @param count Number of operations being retired.
    void pending_retire(this Derived& self, int32_t count) noexcept;
    /// @brief Whether anything is currently pending on this chunk (count
    ///        sign-extended from the packed [owner|count] word).
    /// @return true if the (sign-extended) pending count is > 0.
    [[nodiscard]] bool pending_any(this const Derived& self) noexcept
    {
        const auto raw = self.pending_ops_.load(std::memory_order_acquire);
        return sign_extend_count(static_cast<uint32_t>(raw)) > 0;
    }

    /// @brief Is a FOREIGN thread's op pending on this chunk right now?
    /// @param thr Calling (writing) thread's rank.
    /// @param offset Element offset being written; unused (the check is per-chunk).
    /// @return true iff something is pending and it was not published by `thr`.
    /// @note owner_multi is several ranks, or one past the owner field (pending_publish):
    ///       foreign for every rank, 4094 included, whose rank + 1 is that very value.
    [[nodiscard]] bool
    foreign_pending(this const Derived& self, [[maybe_unused]] int thr, [[maybe_unused]] int offset) noexcept
    {
        const auto     packed = static_cast<uint32_t>(self.pending_ops_.load(std::memory_order_acquire));
        const uint32_t owner  = packed >> count_bits;
        return sign_extend_count(packed) > 0 && (owner == owner_multi || owner != static_cast<uint32_t>(thr) + 1u);
    }

    /// @brief Read-side gate check: does a reader need to wait/drain before
    ///        reading element `i`?
    /// @details Through pending_any(), never a raw `pending_ops_.load() > 0`: with
    ///          owner_multi (0xFFF) bit 31 is set, the raw int32 is NEGATIVE, and
    ///          the gate would open while ops are pending (stale read).
    /// @return pending_any(). (`i` unused: the check is per-chunk.)
    [[nodiscard]] bool read_gate_should_wait(this const Derived& self, int /*i*/) noexcept
    {
        return self.pending_any();
    }

    /// @brief Drain this chunk across all ranks if anything is pending on it.
    /// @param offset Element offset being read.
    void reader_sync(this const Derived& self, int offset) noexcept
    {
        if (self.pending_any()) [[unlikely]]
        {
            self.wait_for_availability(offset);
        }
    }

  private:
    // ── Pending word ────────────────────────────────────────────────────────
    // [owner:12|count:20]. owner = publishing rank + 1, owner_multi once a second
    // rank publishes while count > 0, cleared when count drops to <= 0. count is
    // two's complement in 20 bits (sign_extend_count()): an over-retire goes
    // negative and self-heals at the next publish. Never let it wrap as an unsigned
    // count: the gates would stay poisoned for good.
    static constexpr uint32_t count_bits  = 20;
    static constexpr uint32_t count_mask  = (uint32_t{1} << count_bits) - 1;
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
// ChunkAllocPolicy: threaded vs serial chunk allocation; only the threaded one
// tries the per-thread free list first. static_cast<Derived&> and not an explicit
// object parameter: sibling policies call Base::allocate_chunk_internal(), and
// their *this is not a Derived.
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
template <typename T, typename Derived, bool Threaded = build_config::threaded>
struct ChunkAllocPolicy; // primary left undefined: only the 2 specializations exist

// Threaded: thread-local free-list reuse first, fresh allocation otherwise.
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
    /// @note Two functors because of zero: it compresses only all-zero chunks, so a
    ///       reused buffer is already zero and need not be re-filled (hot path).
    ///       zero_or_value/zero_any use the single-functor overload below.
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

// Serial: always allocate fresh, there is no free list.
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
    T* allocate_chunk_internal([[maybe_unused]] int        thr_rank,
                               [[maybe_unused]] InitReused init_reused,
                               InitFresh                   init_fresh);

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
// ChunkDeferredOpsPolicy: the OpenMP-only deferred-write subsystem (types, CAS,
// free-list plumbing, enqueue/flush/read gate; bodies in chunk_base_inline.h).
// The threaded specialization is never instantiated in a serial build. `values`
// and `pending_ops_` stay on ChunkBase for layout stability; static_cast and not
// an explicit object parameter, as above.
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
    /// A relaxed load first skips the CAS when the chunk has obviously left the
    /// expected state (no exclusive line transfer, which matters on AArch64).
    ///
    /// Weak memory models: the relaxed value is only compared, never dereferenced;
    /// a stale "match" is caught by the strong CAS, a stale "mismatch" is a benign
    /// failure (the caller re-checks). The acq_rel CAS is the only ordering relied on.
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
    void to_be_queued_for_deferred_processing(int                                                thr_rank,
                                              int                                                elem_offset,
                                              CompressionManager<T, Derived>::CmpDeferredOpBase* op) const;

    /// @brief Block until every deferred operation pending on this chunk has
    ///        been applied (drains this chunk across all thread ranks).
    /// @param elem_offset Unused (the drain is per-chunk); kept so that the
    ///            DeferredReadGate modes share one signature.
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

// Serial: none of the above exists.
template <typename T, typename Derived>
class ChunkDeferredOpsPolicy<T, Derived, false>
{
};

// ============================================================================
// ChunkDynamicAllocPolicy: the CHUNK_DYNAMIC per-size allocator pools and their
// registration (static members: no object-layout cost), reached through
// route_omp_dynamic_alloc() / route_serial_dynamic_alloc().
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

    /// @brief Does no allocator of the set (@p key, @p size) hold a live block? True when the
    ///        set is not registered. Sequential context only.
    [[nodiscard]] static bool keyed_set_idle(unsigned int key, unsigned int size) noexcept;

    /// @brief Destroy the allocator set (@p key, @p size), key != 0: its empty slabs go back
    ///        to the value arena, resident.
    /// @details Sequential context only. A slab names its allocator (TCSlab::owner), so a
    ///          live block would be left pointing at freed memory.
    /// @pre keyed_set_idle(@p key, @p size)
    static void unregister_keyed_set(unsigned int key, unsigned int size);

    /// @brief Register (create + init) the single allocator for `size`, once.
    /// @details Mirrors the serial init_allocator() convention:
    ///          init(storage_units(size), block_size, value_slab_reserve), size being
    ///          the chunk's element count; value_slab_reserve -1 = never munmap a
    ///          value slab.
    /// @param size Chunk element count this allocator serves.
    /// @param block_size Slab byte budget.
    static void register_chunk_size_serial(unsigned int size, int block_size);

    // ── Routing ──
    // Here and not in get_chunk_allocator(): allocator_pool_ exists only in this
    // specialization.

    /// @brief Route to the allocator for this thread's active chunk size. The
    ///        size must have been registered (set_chunk_size) beforehand.
    /// @param thr_rank Calling thread's rank.
    /// @param key      Affinity key of the array (0: the rank's shared pool).
    /// @return Reference to the per-thread allocator for the active size, or
    ///         to the legacy single allocator (Derived::allocator_data) if
    ///         the active size was never registered.
    static auto& route_omp_dynamic_alloc(int thr_rank, unsigned int key = 0) noexcept;

    /// @brief Serial mirror of route_omp_dynamic_alloc(); no per-thread dimension.
    /// @return Reference to the allocator for the active size, or to the
    ///         legacy single allocator (Derived::allocator_data) if
    ///         unregistered.
    static auto& route_serial_dynamic_alloc() noexcept;

  private:
    // ---------------------------------------------------------------------
    // Per-thread allocator arrays, keyed by chunk size. register_chunk_size() (from
    // the sequential set_chunk_size, before any parallel alloc) is the ONLY writer,
    // so parallel regions never read a map being mutated. std::map: references stay
    // valid across inserts, as a new size may be added while others are in use.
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

    // Serial counterpart of allocator_pool_ (unique_ptr: TCTypeAllocator is
    // non-movable). Needed for a re-chunk: old and new sizes coexist during
    // rechunk_refill.
    static inline constinit internal::LazyImmortal<std::map<unsigned int, std::unique_ptr<TCTypeAllocator<T>>>>
        allocator_pool_serial_;
};

// Static builds: one fixed geometry, allocator_data is the only allocator.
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
class ChunkBase : public DeferredReadGate<Derived>,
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

    // Stand-in for `allocator_data` in std-alloc builds: no-op stubs so that shared
    // manager code compiles. std-alloc allocates through svalloc.
    struct NullValueAllocator
    {
        /// @brief No pool to set up.
        static void init(int /*element_size*/, int /*block_size*/, int /*munmap_flag*/) noexcept {}

        /// @brief No pool to tear down.
        static void destroy() noexcept {}

        /// @brief Never allocates: std-alloc buffers come from svalloc.
        [[nodiscard]] static T* alloc() noexcept
        {
            return nullptr;
        }

        /// @brief Nothing to return to a pool.
        static void free_elem_pow2(const T* /*ptr*/) noexcept {}

        /// @brief No-op counterpart to TCTypeAllocator::set_arena.
        static void set_arena(fast_alloc::ArenaKind /*k*/) noexcept {}
    };

    using AllocatorType = std::conditional_t<
        build_config::use_fast_alloc,
        std::conditional_t<build_config::threaded, std::vector<TCTypeCAllocator<T>>, TCTypeAllocator<T>>,
        NullValueAllocator>;

    /// @brief Outcome of scan_constants(): which hypothesis survived the walk.
    struct ConstantScan
    {
        bool first  = false; ///< every element equals the first constant
        bool second = false; ///< every element equals the second constant -- never together with `first`
    };

    using FirstValueBuffer = std::conditional_t<build_config::use_mm_protect, T*, std::array<T, const_buffer_size>>;

    ChunkBase()                                = default;
    ~ChunkBase()                               = default;
    ChunkBase(const ChunkBase&)                = default;
    ChunkBase& operator=(const ChunkBase&)     = default;
    ChunkBase(ChunkBase&&) noexcept            = default;
    ChunkBase& operator=(ChunkBase&&) noexcept = default;

    // ========================================================================
    // Atomic / Non-atomic pointer management
    // ========================================================================

    /// @brief Load the values pointer with appropriate memory ordering
    /// @return Pointer to the chunk data
    [[nodiscard]] T* values_load() const noexcept;

    /// @brief values_load() for a pure read (element_at): acquire, or a relaxed load
    ///        whose users must reach memory only THROUGH the returned pointer --
    ///        under optimistic_dep_entry at an address offset by @p dep
    ///        (ReadSection::dep(): 0, ordered after the epoch's load), under
    ///        read_dep_order (experimental, AArch64) plain.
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

    /// @brief Element read by an INTERNAL compression scan, counted apart from the
    ///        application reads (it would swamp the read hit-rate).
    /// @param offset Index in the chunk.
    /// @return Value at index i.
    [[nodiscard]] T read_value_scan(this const Derived& self, int offset) noexcept
    {
        if constexpr (chunk_config::stats)
        {
            inc_chunk_scan_read<Derived>();
        }
        return self.element_at(offset);
    }

    /// @brief read_value_scan() of an element another thread may be writing:
    ///        a relaxed atomic load (relaxed_element.h). The marking filter's.
    /// @pre internal::relaxed_parts_access_v<T> (part by part: may be torn, a hint only).
    [[nodiscard]] T read_value_scan_relaxed(this const Derived& self, int offset) noexcept
    {
        if constexpr (chunk_config::stats)
        {
            inc_chunk_scan_read<Derived>();
        }
        return self.template element_at<true>(offset);
    }

    /**
     * @brief One walk over the materialised buffer against two constants.
     *
     * @details Stops as soon as both hypotheses are disproved. When the two
     *          constants coincide, a constant run is reported as `first` ONLY
     *          (compress_int must not clear it twice). Loads the values pointer
     *          once; reads count as scan work.
     *
     *          THE constant test of the library.
     *
     * @param first_v  first hypothesis, usually first_value
     * @param second_v second hypothesis
     * @param count        elements to scan -- the chunk's OWN geometry, never the
     *                 ambient size (a candidate is scanned by whichever thread
     *                 drains it, whose ambient size may differ after a re-chunk)
     * @pre The chunk is materialised: `values` points at a real buffer.
     */
    [[nodiscard]] ConstantScan
    scan_constants(this const Derived& self, InT<T> first_v, InT<T> second_v, unsigned int count) noexcept;

    /// @brief Is the materialised buffer all @p value over its first @p count elements?
    /// @pre The chunk is materialised.
    [[nodiscard]] bool is_constant_to(this const Derived& self, InT<T> value, unsigned int count) noexcept;

    /// @brief The one value the materialised buffer holds over @p count elements, if any.
    /// @return that value, or nullopt when at least two elements differ
    /// @pre The chunk is materialised and @p count > 0.
    [[nodiscard]] std::optional<T> constant_value(this const Derived& self, unsigned int count) noexcept
    {
        if (const InT<T> v0 = self.element_at(0); self.is_constant_to(v0, count))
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
    [[nodiscard]] T read_value(this const Derived& self, int offset, const T* offset_slot) noexcept
        requires has_motif_state_v<Derived>;

    /// @brief Read a value at given index with statistics tracking
    /// @param offset Index in the chunk
    /// @return Value at index i
    [[nodiscard]] T read_value(this const Derived& self, int offset) noexcept;
    /// @brief read_value() for a caller inside its WRITE SESSION: no ReadSection.
    /// @details The write/compress handshake keeps every pass off a chunk while a
    ///          writer is in it, so the buffer cannot be released under this read
    ///          (read-modify-write body, marking after a store).
    [[nodiscard]] T read_value_in_session(this const Derived& self, int offset) noexcept;

    // reader_sync(i) is inherited from DeferredReadGate<Derived>.

    // ========================================================================
    // Read-only operator[]
    // ========================================================================

    /// @brief Read-only access to chunk elements with optional NaN checking
    /// @param offset Index in the chunk
    /// @return Value at index i
    T operator[](this const Derived& self, int offset) noexcept;

    /**
     * @brief Copy elements [@p first, @p first + @p count) into @p out under ONE
     *        read section.
     *
     * @details One read_reclaim::ReadSection for @p count elements: `values` is
     *          loaded once. A compression pass of the region waits for the copy
     *          (bounded, no caller code inside) before releasing the buffer. The
     *          block is what the chunk held at that load.
     *
     *          Raw like element_at(): no stats, no NaN check; the bulk reads use it
     *          only in builds without those.
     * @param first first offset in the chunk
     * @param count number of elements, first + count <= chunk size
     * @param out   destination, @p count elements
     */
    // Forced: gcc 16 keeps it out of line otherwise, a call per bulk block (up to +32 %).
    CHUNK_FORCE_INLINE void
    read_block(this const Derived& self, int first, int count, T* out) noexcept; // NOSONAR(cpp:S3548): forced on both

    /// @brief read_block() for a member with the motif state, given the chunk's
    ///        second-value slot @p offset_slot (a motif chunk reads motif + offset).
    void read_block(this const Derived& self, int first, int count, T* out, const T* offset_slot) noexcept
        requires has_motif_state_v<Derived>;

    /// @brief read_block_or_constant() for a member with the motif state, given
    ///        the chunk's second-value slot: a motif chunk is no constant, its
    ///        block is read as motif + offset (returns false).
    bool read_block_or_constant(this const Derived& self,
                                int                 first,
                                int                 count,
                                T*                  out,
                                T&                  constant,
                                const T*            offset_slot) noexcept
        requires has_motif_state_v<Derived>;

    /**
     * @brief read_block(), unless the chunk is compressed: then its constant.
     *
     * @details Same single load of `values` under one read section. A chunk
     *          compressed to the first constant -- or, zero_any, to its second --
     *          sets @p constant and leaves @p out untouched. A zero_or_value chunk
     *          on its second constant points at a filled buffer, read as a block.
     * @return true when @p constant was set, false when @p out was filled
     */
    bool read_block_or_constant(this const Derived& self, int first, int count, T* out, T& constant) noexcept;

    /// @brief Proxy access for read-write operations
    /// @param offset Index in the chunk
    /// @return Proxy object for lazy write
    ProxyType operator[](this Derived& self, int offset) noexcept
    {
        return ProxyType(self.values_, offset, self);
    }

    // ========================================================================
    // operator() - Direct access without checks
    // ========================================================================

    /// @brief Direct read-write access to chunk elements without safety checks
    /// @param offset Index in the chunk
    /// @return Reference to value at index i
    T& operator()(this const Derived& self, int offset) noexcept;

    // ========================================================================
    // Block initialization
    // ========================================================================

    /// @brief Initialize the current chunk's memory block
    void init_block() noexcept
    {
        T* const val = values_load();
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
    void free_values(this Derived& self, T* ptr, [[maybe_unused]] int thr_rank = 0);

    /// @brief Free this chunk's current values buffer.
    /// @param thr_rank Calling thread's rank; forwarded to free_values(T*, int).
    void free_values(this Derived& self, [[maybe_unused]] int thr_rank = 0)
    {
        T* const ptr = self.values_load();
        self.free_values(ptr, thr_rank);
    }

    /// @brief Get the allocator to use for the current thread and active
    ///        chunk size.
    /// @details Aborts unless build_config::use_fast_alloc.
    /// @param thr_rank Calling thread's rank; only meaningful in OpenMP
    ///                 builds (ignored in serial builds).
    /// @return Reference to the allocator to use for this thread/build mode.
    /// @param key Affinity key of the array being served (0 = shared rank pool);
    ///            only the dynamic OpenMP registry honours it.
    static auto& get_chunk_allocator([[maybe_unused]] int          thr_rank,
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
     * @details One per element: element i is values[i]. A chunk of Bit (bit.h,
     *          8 bools per byte) needs fewer (bits::bytes_for(n) / sizeof(T)), and every
     *          allocation, allocator geometry and byte count goes through
     *          Derived::storage_units(), never through the element count alone.
     */
    [[nodiscard]] static constexpr std::size_t storage_units(std::size_t n_elems) noexcept;

    /// @brief init_block() over the active geometry's storage.
    static void init_block(T* values_loc) noexcept;

    static inline constinit internal::LazyImmortal<AllocatorType> allocator_data;

    /// First constant value for compression: T{}, not 0, everywhere in the library,
    /// so that an aggregate (struct, std::array) is a first-class element type.
    static inline T first_value{};

    // MM_PROTECT: the read-only mapping that first_value_ptr() returns, mapped once.
    static T* map_first_value_buffer();

    // alignas: compressed Bit chunks point here and load 64-bit words. constinit:
    // a global array reaches it before dynamic initialisation. Unused under
    // MM_PROTECT (null; see first_value_ptr()). const: lands in .rodata, so a write
    // through arr(i) into a compressed chunk faults instead of silently changing
    // every such chunk.
    alignas(bits::WordT) static inline constinit const FirstValueBuffer first_value_buffer_{};

  protected:
    /**
     * @brief The rank sweep of the compression passes (compress_queued of every
     *        chunk type): each rank drains ITS OWN candidate list.
     *
     * @details Inside a parallel region: @p in_region(rank) for the calling rank
     *          only (opening a region there would make every thread sweep every
     *          list). Outside: one region where each rank runs @p sweep(rank), then,
     *          when @p mop_up, @p sweep serially for the ranks beyond the team (the
     *          lists are sized by the thread capacity). The OMPT callbacks are
     *          disarmed meanwhile.
     * @param in_region the calling rank's pass inside a region (int rank)
     * @param sweep     one rank's pass outside a region (int rank)
     * @param mop_up    sweep the ranks beyond the team too
     */
    template <typename InRegion, typename Sweep>
    static void sweep_every_rank(InRegion&& in_region, Sweep&& sweep, bool mop_up = true);

    // Type traits
    // bool and Bit (bit.h) share zero_or_value's bool path: one second value, true.
    static constexpr bool is_bool     = is_bool_like_v<T>;
    static constexpr bool is_not_bool = !is_bool;

    constexpr static T zero{};

    /// @brief Debug-only assertion: abort if offset j is not currently
    ///        written (a clear on an unwritten offset is a bug). Compiled
    ///        out entirely when build_config::any_check is off.
    /// @param offset Element offset expected to be written.
    void debug_check_written(this const Derived& self, int offset) noexcept;

    /// @brief Debug-only assertion: abort if this chunk is not currently
    ///        written. Compiled out entirely when build_config::any_check is
    ///        off.
    void debug_check_written(this const Derived& self) noexcept;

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
    void free_block_to_pool(this Derived& self, [[maybe_unused]] int thr_rank, T* val);

    /// @brief free_block_to_pool() for a buffer a scoped pass collected
    ///        (read_reclaim::PassScope): released after the grace period.
    static void release_deferred_block(void* self, int thr_rank, void* val) noexcept
    {
        static_cast<Derived*>(self)->free_block_to_pool(thr_rank, static_cast<T*>(val));
    }

    // ========================================================================
    // Member variables
    // ========================================================================

    /// Pointer to chunk data (atomic if OpenMP enabled)
    alignas(std::atomic<T*>) AtomicPtrT values_;

  public:
#if FAST_ALLOC_PMP_THREADED
    /// Count of deferred ops pending on this chunk, plus its owner tag: protocol
    /// in DeferredReadGate. Threaded builds only.
    ///
    /// A `#if`, not `if constexpr`: gcc still looks up a member named in a
    /// discarded branch.
    std::atomic<int32_t> pending_ops_{0};

  private:
    /// @brief "A compressor is about to scan and may steal this chunk's
    ///        buffer": the per-chunk half of the write/compress handshake.
    ///
    /// Set (release) by a compressor on every chunk of its candidate list BEFORE
    /// its start(), cleared (release) per chunk after the scan or the CAS-steal. A
    /// writer reads it (acquire, after its own announce_write) and waits, then
    /// defers, ONLY when its chunk is marked.
    ///
    /// In the padding after pending_ops_ (8 + 4 + 4: the chunk stays at 16 bytes).
    /// Same \#if as pending_ops_ (chunk_config::use_chunk_steal_mark).
    std::atomic<uint32_t> steal_mark_{0};

  public:
    /// @brief Is a compressor's pass in flight on this chunk?
    ///
    /// @details ACQUIRE, not relaxed: start()'s heavy barrier publishes the
    ///          WRITERS' announces to the compressor, not the compressor's mark to
    ///          a writer in flight. The mark needs its own release/acquire pair,
    ///          or a writer can write while the scan reads.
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
    // No mark in a serial build: no concurrent compressor.
    /// @brief No per-chunk mark in this configuration: never marked.
    [[nodiscard]] static constexpr bool steal_marked() noexcept
    {
        return false;
    }

    /// @brief No per-chunk mark in this configuration: no-op.
    static void steal_mark() noexcept {}

    /// @copydoc steal_mark()
    static void steal_commit() noexcept {}

    /// @brief No per-chunk mark in this configuration: never committed.
    [[nodiscard]] static constexpr bool steal_committed() noexcept
    {
        return false;
    }

    /// @copydoc steal_mark()
    static void steal_unmark() noexcept {}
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
    [[nodiscard]] bool is_written_at(this const Derived& self, int offset) noexcept;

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
    [[nodiscard]] CHUNK_FORCE_INLINE T element_at(this const Derived& self, int offset) noexcept;

    /**
     * @brief element_at() for a member with the motif state, given the chunk's
     *        second-value slot @p offset_slot, where a motif chunk keeps its offset.
     * @details The readers that know the chunk's index (the array's accessors,
     *          its iterator and bulk reads, the proxy) call this one: a motif
     *          chunk reads motif[offset] + *offset_slot, any other chunk as
     *          element_at(offset). The ONE load of `values` is kept.
     */
    template <bool Relaxed = false>
    [[nodiscard]] T element_at(this const Derived& self, int offset, const T* offset_slot) noexcept
        requires has_motif_state_v<Derived>;

    /// @brief element_at(offset, slot) without the read section.
    template <bool Relaxed>
    [[nodiscard]] T element_at_unguarded(this const Derived& self, int offset, const T* offset_slot) noexcept
        requires has_motif_state_v<Derived>;

    /// @brief element_at() without the read section: the load of `values` and
    ///        the element, nothing else.
    template <bool Relaxed>
    [[nodiscard]] T element_at_unguarded(this const Derived& self, int offset, std::uintptr_t dep = 0) noexcept;

    /// @brief Return @p ptr to the allocator instance that carved it, found through
    ///        its slab (InPayloadSlab::owner / owner_rank), never through the
    ///        caller's rank.
    /// @details Only the owning rank may mutate a slab chain while a region is open.
    ///          The block is freed directly when ours, unranked (serial pools), or
    ///          outside a region; a foreign block inside a region is parked on OUR
    ///          list under ITS affinity key, and the next drain routes it home.
    ///          Freeing through get_chunk_allocator(thr_rank) would mutate another
    ///          rank's chains from the wrong thread.
    /// @pre fast-alloc build.
    void release_to_owner(this Derived& self, int thr_rank, T* ptr);

    template <bool Relaxed>
    [[nodiscard]] static T load_at(const T* vals, int offset) noexcept;
    /// @brief load_at() for element_at_unguarded: under optimistic_int_load a pure
    ///        read's 8-byte element is loaded as an integer then bit_cast, so that
    ///        the re-check's dependency comes from an integer register. Block reads
    ///        keep load_at() (vectorised).
    template <bool Relaxed>
    [[nodiscard]] static T load_element(const T* vals, int offset) noexcept;
};
} // namespace shrink_array

#include "chunk/internal/chunk_base_inline.h" // the template bodies
