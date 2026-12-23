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

#include <cstddef>          // std::size_t
#include <cstdint>          // std::uint8_t, std::uint32_t (reclaim_second_values' mark)
#include <iostream>         // for cout, ostream
#include <expected>         // std::expected (try_reclaim_second_values)
#include <utility>          // std::swap (swap)
#include <vector>           // for vector, swap
#include <unordered_set>    // for the second-value GC live set
#include <initializer_list> // the {a, b, c} constructor
#include <iterator>         // std::forward_iterator, std::distance -- the (first, last) constructor
#include <type_traits>      // std::is_same_v (reclaim_second_values: bool has no registry)
#include <concepts>         // std::convertible_to (the CompressOnly constructor)
#include <memory>           // std::make_shared (the CompressOnly list)
#include <span>             // std::span (compress_only_values)

#include "chunk/bit.h"                                  // is_packed_bit_v: refused here
#include "chunk/internal/second_value_array_base.h"     // for SecondValueArrayBase
#include "chunk/internal/array_chunk_parallel_common.h" // ParallelSupport -- threaded-only mixin
#include "chunk/internal/array_chunk_rechunk_hooks.h"   // RechunkHooks — CHUNK_DYNAMIC-only mixin
#include "chunk/internal/array_chunk_base.h"            // for ArrayChunkBase
#include "chunk/internal/concept_array_chunk_element.h" // for ArrayChunkElement
#include "chunk/config.h"                               // for threaded, g_in_rechunk_rebuild
#include "chunk/internal/pmp_chunk.h"             // CHUNK_PMP_IN_PARALLEL_REGION (reclaim_second_values), pmp::Team
#include "chunk/internal/second_value_registry.h" // for GlobalVecHolder (second-value GC)
#include "chunk/internal/write_compress_sync_policy.h" // for WriteCompressSyncPolicy
#include "chunk/internal/array_chunk_core.h"           // the core the bases share
#include "chunk/internal/zero_any_proxy.h"             // zero_any::Proxy<T> and its tables
#include "chunk/internal/zero_any_chunk.h"             // zero_any::Chunk<T>
#include "chunk/log.h"                                 // CHUNK_LOG, CHUNK_LOG_ALWAYS (the second values)
#include "chunk/internal/same_value.h"                 // same_value
#include "chunk/internal/compress_only_filter.h"       // CompressOnlyFilter: the CompressOnly list
#include "chunk/internal/compress_only.h"              // CompressOnly

namespace shrink_array
{

template <template <typename> class ChunkT, typename T>
class TypeState;

/// @brief Why zero_any::Array<T>::try_reclaim_second_values() refuses to run.
enum class ReclaimRefusal : std::uint8_t
{
    parallel_region,     ///< called inside a parallel region
    rechunk_in_progress, ///< called while a re-chunk rebuilds an array
    degraded_index,      ///< the type's second-value index is degraded: a value unfindable by value could be freed
};

/// @brief The reason @p r, in words.
[[nodiscard]] constexpr const char* to_string(ReclaimRefusal r) noexcept
{
    switch (r)
    {
        case ReclaimRefusal::parallel_region:
            return "inside a parallel region";
        case ReclaimRefusal::rechunk_in_progress:
            return "during a re-chunk rebuild";
        case ReclaimRefusal::degraded_index:
            return "the second-value index is degraded";
    }
    return "?";
}

namespace zero_any
{

/// @brief reclaim_second_values(): identifier @p id is still referenced.
inline void mark_second_value_id(std::vector<std::uint8_t>& referenced, std::uint32_t id) noexcept
{
    if (id != 0 && id < referenced.size())
    {
        referenced[id] = 1;
    }
}

/**
 * @brief The mark of one member of the zero_any family, for reclaim_second_values():
 *        sets in @p referenced every second-value identifier its live arrays name.
 * @details Over every array of the member, whatever its index type:
 *            - a chunk compressed to a second value: its values pointer is the slot;
 *            - a per-chunk second-value slot (ProxyT's table) naming a registered value
 *              (init_values_const_val() finds the slot from it by value).
 *          Members with the same element type share one registry (GlobalVecHolder<T>):
 *          each registers this function (GlobalVecHolder::register_marker(), from
 *          acquire_second_value_registry()), and a reclaim runs all the marks.
 * @tparam T      Element type (not bool: bool has no registry).
 * @tparam ProxyT The member's proxy: its registry of arrays and second-value table.
 * @tparam ChunkT The member's chunk type: the registry's keys.
 * @param referenced One flag per identifier.
 */
template <typename T, typename ProxyT, typename ChunkT>
void mark_second_values(std::vector<std::uint8_t>& referenced)
{
    using Gvh = GlobalVecHolder<T>;

    // Chunks compressed to a second value.
    ProxyT::array_registry->for_each_key(
        [&referenced](ArrayKey<ChunkT> arr)
        {
            if (arr == nullptr)
            {
                return;
            }
            // The key is the array's core, whatever its index type.
            const int nc = arr->chunk_count();
            for (int j = 0; j < nc; ++j)
            {
                const T* vals = arr->chunk_ref(static_cast<std::size_t>(j)).values_load();
                if (Gvh::region_contains(vals))
                {
                    mark_second_value_id(referenced, Gvh::slot_id(vals));
                }
            }
        });

    // Every slot of every row: a released row is empty, a stale entry only keeps a
    // value one pass longer.
    using Spec              = ProxyT::BaseSpec;
    const std::size_t nrows = Spec::second_value_row_count();
    for (std::size_t r = 0; r < nrows; ++r)
    {
        const auto& row = Spec::get_array_second_value(static_cast<int>(r));
        for (const auto& slot : row)
        {
            if constexpr (SecondValueTraits<T>::indexed)
            {
                mark_second_value_id(referenced, slot); // the identifier itself; 0 = none
            }
            else if (!same_value(static_cast<T>(slot), T{}))
            {
                if (const T* hit = Gvh::index_lookup(slot))
                {
                    mark_second_value_id(referenced, Gvh::slot_id(hit));
                }
            }
        }
    }
}

/**
 * @brief The body of zero_any::Array, shared by the zero_any family (chunk_traits.h): a
 *        member's array class derives from ArrayImpl<itself>.
 * @details Element, index, chunk, proxy and manager types come from
 *          ArrayChunkTraits<Derived>, so a member gets its own registry, metadata tables
 *          and candidate lists. The constructors, destructor and assignments stay in the
 *          final class, built on init_storage() and destroy_storage().
 * @tparam Derived The member's array class.
 */
template <typename Derived>
class ArrayImpl : public SecondValueArrayBase<Derived>, public ParallelSupport<Derived>, public RechunkHooks<Derived>
{
  public:
    using SecondValueBase =
        SecondValueArrayBase<Derived>;       ///< Second-value common base (dirty bitset, second-value plumbing).
    using Base    = ArrayChunkBase<Derived>; ///< Base shared by every variant.
    using Hooks2A = RechunkHooks<Derived>;   ///< Re-chunk hooks (dynamic geometry).

    friend SecondValueBase; ///< The CRTP base reaches this class's private members.
    friend Base;            ///< For swap_identity().

    // Re-declared: the mixins declare them too, so `Arr::ChunkType` would be ambiguous.
    using Traits      = SecondValueBase::Traits;      ///< ArrayChunkTraits<Derived>.
    using T           = SecondValueBase::T;           ///< Stored element type.
    using IntType     = SecondValueBase::IndexType;   ///< Index type used for sizes and element positions.
    using ChunkType   = SecondValueBase::ChunkType;   ///< The chunk type held in chunk_list_ (zero_any::Chunk<T>).
    using ManagerType = SecondValueBase::ManagerType; ///< The per-type manager (TypeState<zero_any::Chunk, T>).
    using ProxyType  = SecondValueBase::ProxyType; ///< The write proxy of the non-const accessors (zero_any::Proxy<T>).
    using value_type = T;                          ///< Stored element type.

    using Manager = ManagerType; ///< Same type as ManagerType.

    using SecondValueBase::chunk_count_;
    using SecondValueBase::chunk_list_;
    using SecondValueBase::m_size_;
    using SecondValueBase::motif_offset_slot; // has_motif_state_v members: the advisor reads a motif chunk's offset
    using SecondValueBase::resize;

    using Base::array_id_;
    using Base::size_policy_;

    // Required: ArrayChunkBase re-exports RechunkSupport's hook defaults under these names,
    // so a hook call through self() would be ambiguous.
    using Hooks2A::rechunk_drain_reuse_list;
    using Hooks2A::rechunk_drop_candidates;
    using Hooks2A::rechunk_swap_identity;

    using Base::assign; // the (first, last) overload, hidden by the one below otherwise

    // The final class's copy and move build an empty array, then copy or exchange.
    ArrayImpl(const ArrayImpl&) = delete ("the implementation base: copy or move the zero_any::Array itself");
    ArrayImpl(ArrayImpl&&)      = delete ("the implementation base: copy or move the zero_any::Array itself");
    ArrayImpl&
    operator=(const ArrayImpl&)       = delete ("the implementation base: copy or move the zero_any::Array itself");
    ArrayImpl& operator=(ArrayImpl&&) = delete ("the implementation base: copy or move the zero_any::Array itself");

    /**
     * @brief The values this array may compress a chunk to besides T{} (its CompressOnly
     *        list, duplicates dropped); empty when any value is.
     */
    [[nodiscard]] std::span<const T> compress_only_values() const noexcept;

  protected:
    // ── What the final class's constructors and destructor are built on ──────

    ArrayImpl()  = default;
    ~ArrayImpl() = default;

    /**
     * @brief Restrict the second values to @p values (CompressOnly); an empty list lifts it.
     * @details Sequential context, by the array's owner: the constructors and assignments.
     */
    template <typename U>
    void set_compress_only(const std::vector<U>& values);

    /// @brief Take @p from's CompressOnly list (the same list, shared).
    void adopt_compress_only(const ArrayImpl& from)
    {
        if (&from != this)
        {
            ProxyType::compress_only_filters[static_cast<std::size_t>(array_id_)] =
                ProxyType::compress_only_filters[static_cast<std::size_t>(from.array_id_)];
        }
    }

    /// @brief Forget this array's CompressOnly list: any value is allowed again.
    void drop_compress_only() noexcept
    {
        ProxyType::compress_only_filters[static_cast<std::size_t>(array_id_)].reset();
    }

  public:
    /// @brief Re-chunk hook: the temporary takes this array's CompressOnly list before its
    ///        refill compresses. import_array() seeds its fresh array with it too.
    void rechunk_seed_settings(Derived& tmp)
    {
        tmp.adopt_compress_only(*this);
    }

  protected:
    /**
     * @brief The constructors' body: build the storage for @p sz elements at
     *        the current active geometry, and claim the array's identity.
     * @param sz initial element count
     */
    void init_storage(this Derived& self, IntType sz)
    {
        if constexpr (build_config::threaded)
        {
            WriteCompressSyncPolicy<ProxyType>::ensure_initialized();
        }

        self.create(sz);
    }

    /**
     * @brief The destructor's body: release the storage, then the registry entry.
     * @warning The erase() is required: a later array at this address (e.g. rechunk_to()'s
     *          @c tmp) would inherit the stale array_id (get_array_id() returns the first
     *          match) and corrupt another array's metadata.
     */
    void destroy_storage();

  public:
    /**
     * @brief Has the chunk holding element @p index been materialised?
     * @param index element index
     * @return false while that chunk is still compressed to a constant
     */
    [[nodiscard]] bool written(IntType index) const noexcept
    {
        return chunk_list_[this->chunk_index_of(index)].written();
    }

    /**
     * @brief Resize the array, preserving the elements that still fit.
     * @param newsz new element count
     * @note A sequential point. Inside a parallel region: by the thread that owns the
     *       array, or on a shared array from one thread while the team waits
     *       (`omp single`). Only this array's candidates are drained
     *       (drain_own_candidates()).
     * @note Shrinking releases the dropped chunks' buffers (release_chunk_range());
     *       chunk_list_ keeps its capacity.
     */
    void resize(this Derived& self, const IntType newsz) post(self.size() == newsz);

  private:
    /// @brief Release the buffers of chunks [@p first, @p last) (a shrinking resize()), as
    ///        clear_core(): freed serially; in a threaded build parked in this geometry's reuse
    ///        list, chunk set to first_value. Sequential point; no candidate list may hold them.
    void release_chunk_range(int first, int last);

  public:
    /**
     * @brief Resize to @p count elements, all set to @p val.
     * @param count new element count
     * @param val   value every element takes
     *
     * @note Fills [0, count), not only the new elements (unlike resize(count, val), which
     *       has std::vector semantics).
     */
    void assign(IntType count, T val) // T, not InT<T>: see ArrayChunkBase::assign
    {
        Base::assign(count, val);
    }

    /**
     * @brief Element-wise equality.
     * @param other array to compare against
     * @return true if both arrays have the same size and the same values
     * @note Compares decompressed values. Takes a const ArrayImpl&, not the final type:
     *       C++20's reversed candidate would make `a == b` ambiguous. Parallel on a team
     *       of its own for a large array outside a region
     *       (parallel_storage_init::for_each_chunk). Neither array may be written meanwhile.
     */
    bool operator==(this const Derived& self, const Derived& other) noexcept;

    /**
     * @brief Release all storage and report end-of-life statistics.
     * @details invalidate_proxies(), the size predictor (advisor=info), then clear_core().
     * @see clear_core
     */
    void clear() post(this->empty());

    /**
     * @brief Compress now every chunk that is uniform: the queued ones, then, outside a
     *        parallel region, those found by a scan of the whole array.
     * @details The scan takes the chunks no write queued (two threads completing a uniform
     *          chunk together). Inside a region, only this array's chunks that the calling
     *          thread queued, and nothing in a build without compression inside the
     *          regions (config.h). compress_all() is the pass without the scan, on every array.
     */
    void compress();

    /// @brief The report of `CHUNK_LOG=compress=info`: this array's chunks constant and still
    ///        materialised, scanned by every thread of @p team. Compresses nothing.
    void compress_int(pmp::Team& team);

    /// @brief compress_int() on the calling thread's current team
    ///        (pmp::current_team(): the caller's region, or a team of one).
    void compress_int()
    {
        pmp::Team team = pmp::current_team();
        compress_int(team);
    }

    /// @brief Read-only access to the underlying chunk list.
    /// @return const reference to the chunks backing this array
    [[nodiscard]] const Base::ChunkListType& get_chunk_list() const noexcept
    {
        return chunk_list_;
    }

    /**
     * @brief Report how many second values a sweep could reclaim.
     * @details Runs gc_collect_live() and compares the live count with GlobalVecHolder's
     *          total. The mark covers this member's arrays only, the total every member of
     *          the family with element type T. Diagnostic only (written whatever CHUNK_LOG
     *          says, channel compress; shrink_bench calls it at compress=info); frees nothing.
     */
    static void gc_mark_report()
    {
        std::unordered_set<const void*> live;
        gc_collect_live(live);
        const std::size_t held = GlobalVecHolder<T>::count_entries();
        CHUNK_LOG_ALWAYS(compress, "second-value-gc: live={} / holder={}  (reclaimable={})", live.size(), held,
                         held > live.size() ? held - live.size() : 0);
    }

    /**
     * @brief Free the second values that no chunk of any array of the zero_any family with
     *        element type T (zero_any::Array<T>, pattern::Array<T>) refers to, so that the
     *        registry reuses their identifiers.
     *
     * @details The registry (GlobalVecHolder) forgets nothing on its own: drifting constants
     *          register new values until the identifiers run out
     *          (CHUNK_SECOND_VALUE_MAX_IDS); past that, a chunk at a new constant stays
     *          materialised. This marks what is referenced over every live array of the
     *          family (mark_second_values(), GlobalVecHolder::mark_all()) and frees the rest.
     *          O(chunks of every such array) + O(registered values).
     * @return How many identifiers were freed; 0 when refused: inside a parallel region,
     *         during a re-chunk rebuild, or with a degraded index (the mark could miss a
     *         value unfindable by value). A refusal is counted by cause in
     *         second_value_stats(), which tells it from a call with nothing to free.
     * @throws std::bad_alloc nothing is freed then, and the call can be made again.
     *
     * @pre   A sequential point over the whole TYPE, not one array: no thread writes to or
     *        compresses any zero_any::Array<T> or pattern::Array<T> of the program from the
     *        call to its return, nor holds the result of a second-value lookup it has not recorded yet.
     *        Guarded by contract only (no epoch, no reader count): docs/api.md, section 3.
     * @warning Out of contract the failure is SILENT: the mark misses a slot a chunk is
     *          about to adopt, its identifier goes to another value, and that chunk reads
     *          the other value. The refusals above see the calling thread only: a
     *          std::thread / TBB pool or a team started by another host thread is not
     *          detected -- except under the std backend between a begin_parallel_phase()
     *          and its finalize_parallel_phase(), where in_parallel() is true on every
     *          thread (docs/threading_backends.md step 7c; std_thread_validation checks
     *          the refusal). Check builds fail an invariant on any lookup or registration
     *          overlapping the reclaim (GlobalVecHolder's LookupGuard / ReclaimScope);
     *          release builds check nothing.
     */
    static std::expected<std::size_t, ReclaimRefusal> try_reclaim_second_values();

    /**
     * @brief try_reclaim_second_values(), 0 for a refusal (the counts of
     *        second_value_stats() tell it from a call with nothing to free).
     * @details A degraded index is written on the log once (channel compress,
     *          warning): sticky until the last array of the type goes, the run
     *          would otherwise end on the identifier exhaustion with no cause.
     * @pre   As try_reclaim_second_values().
     */
    static std::size_t reclaim_second_values();

    /**
     * @brief Where this type's second-value identifiers stand: in use against
     *        the capacity, the reclaims run and refused, the degradation.
     *
     * @details Past the capacity, a chunk at a new constant stays materialised (exhausted
     *          counts those refusals): in_use() / capacity is the early warning, and
     *          refused() tells a reclaim that could not run. Covers every
     *          array of the family with element type T, like reclaim_second_values().
     *          Relaxed reads, from any thread at any time: exact at a sequential point.
     *          All zero for bool.
     */
    [[nodiscard]] static SecondValueStats second_value_stats() noexcept;

    /// @brief Compress every chunk currently queued as a candidate, on every thread's list.
    /// @note A sequential point: refused inside a parallel region (see
    ///       block_pass_refused_in_region()).
    static void make_block_compression();

  private:
    /// @brief The pass behind make_block_compression(), and resize_common()'s drain
    ///        outside a region: every thread's list.
    static void drain_candidates();

    /// @brief resize_common()'s drain inside a region: the pass on this array's candidates
    ///        only, under a read_reclaim::PassScope -- the calling thread's list, or every
    ///        rank's when other ranks queued chunks of it (a shared array, the team
    ///        waiting). Other arrays' candidates stay queued (internal/own_candidates.h).
    void drain_own_candidates();

    /// @brief compress()'s drain inside a region: this array's candidates in the calling
    ///        thread's list only, several threads possibly each on its own array (as
    ///        zero::Array's).
    void drain_calling_rank_candidates();

    /// @brief compress()'s scan, outside a region: every thread of @p team compresses the
    ///        uniform chunks of its share that no write had queued.
    /// @pre The candidate lists were drained; no thread reads or writes the array.
    void compress_unqueued(pmp::Team& team);

    /**
     * @brief Claim this array's identity before its storage is built.
     * @details Called by create() through ArrayChunkBase: registers the address.
     * @param array_id The id taken for this array.
     * @post array_id_ is valid and the array is discoverable by address.
     */
    void pre_create_hook(int array_id)
    {
        array_id_ = array_id;
        ProxyType::array_registry->insert(this->registry_key(), array_id);
    }

    /**
     * @brief (Re)allocate storage at the current active geometry.
     *
     * @details create()'s allocation without identity/registration; rechunk_to() also uses
     *          it to rebuild a torn-down array at a new geometry under the same array_id.
     *
     * @param sz element count to allocate for
     */
    void rebuild_storage(this Derived& self, IntType sz);

    /// @brief Size this array's per-chunk tables from @p old_chunk_count to @p chunk_count
    ///        chunks, and take the second-value registry's reference.
    void size_chunk_tables(int old_chunk_count, int chunk_count);

    /// @brief Construct chunk @p chunk_index, at the first value, and its table slots.
    void init_new_chunk(int chunk_index);

    /**
     * @brief Second value registered for the chunk holding element @p index.
     * @param index element index
     * @return this chunk's own second value (zero_any registers one per chunk)
     */
    auto get_metadata(IntType index) const noexcept
    {
        return ProxyType::BaseSpec::get_array_second_value(array_id_, this->chunk_index_of(index));
    }

    /// @brief Storage teardown shared by clear() and rechunk_to().
    ///
    /// Everything clear() does except the size predictor: drain, stats (exit_census_ only),
    /// terminal compression, buffer release, metadata reset. Of the shared second-value
    /// registry it gives back this array's reference only: other arrays are not affected.
    void clear_core();

    /**
     * @brief Print this array's compression ratio and verdict.
     * @param os destination stream
     */
    void print_compression_stats(std::ostream& os = std::cout) const;

    /**
     * @brief Take this array's reference on the second-value registry, once, as soon
     *        as it has chunks.
     * @details The registry is shared by every array of the zero_any family with element
     *          type T and reference-counted. Given back in clear_core() only if taken: an
     *          array built empty and grown by resize() needs one, and an empty array's
     *          teardown must not drop one it never took. Also registers this member's mark,
     *          for reclaim_second_values().
     */
    void acquire_second_value_registry();

    /// @brief The identity step of swap(): array_id and the registry entry (the
    ///        per-chunk metadata rows follow the chunks), the second-value registry
    ///        reference (it goes with the chunks that need it).
    void swap_identity(Derived& other)
    {
        using std::swap;
        swap(this->array_id_, other.array_id_);
        swap(holds_second_value_registry_, other.holds_second_value_registry_);
        ProxyType::array_registry->swap_keys(this->registry_key(), other.registry_key());
    }

    // ── second-value mark-sweep GC: read-only mark + report ──────────────────────────

    /**
     * @brief Mark phase of the second-value garbage collection: collect the live slots.
     *
     * @details Inserts, for every live array of this member (zero_any or pattern) with
     *          element type T, the slot pointer of each chunk compressed to its second value.
     *          Read-only: safe at any quiescent point.
     *
     * @param[out] live set the referenced slot pointers are inserted into
     * @see gc_mark_report for the reporting counterpart
     */
    static void gc_collect_live(std::unordered_set<const void*>& live);

    /// @brief This array holds one reference on the chunk type's second-value registry
    ///        (SecondValueRegistry). See acquire_second_value_registry().
    bool holds_second_value_registry_ = false;
};

/**
 * @brief Chunked array whose chunks may each compress to their OWN second value.
 *
 * @details Same layout as zero_or_value::Array, but every chunk registers its own second value
 *          (find-or-set), so a chunk can compress when all its elements equal any one
 *          constant. Costs a per-chunk second-value table (zero_any::ProxySpec),
 *          garbage-collected through GlobalVecHolder.
 *
 *          The array's address is registered in zero_any::Proxy::array_registry for an
 *          array_id, the index into every per-array metadata table: taken in
 *          pre_create_hook(), exchanged by rechunk_swap_identity(), released in the
 *          destructor.
 *
 *          ArrayImpl holds the body; this class adds the constructors, the destructor and
 *          the assignments.
 *
 * @tparam T        stored element type
 * @tparam IntType index type used for sizes and element positions
 */
template <ArrayChunkElement T, typename IntType>
class Array : public ArrayImpl<Array<T, IntType>>
{
    static_assert(!is_packed_bit_v<T>,
                  "zero_any::Array<Bit> is not supported: its chunks are filled as T objects, eight times the size "
                  "of a buffer of bits. Use BitArray (chunk/bit_array.h)");

  public:
    /**
     * @brief Build an array of @p sz elements at the current active geometry.
     * @param sz initial element count; 0 by default, as std::vector (a fresh
     *           array is empty, so a push_back on it yields one element)
     * @note May run inside a parallel region, for a work array of the calling thread:
     *       construction and destruction take the cold-path lock (internal/cold_path_lock.h).
     */
    explicit Array(IntType sz = 0)
    {
        this->init_storage(sz);
    }

    // ── The copy family: deep, element by element ────────────────────────────
    //
    // All sequential. zero_any finds each chunk's second value by itself: only the
    // CompressOnly list is carried over.

    /**
     * @brief Build an array of @p sz elements whose chunks compress only to T{}
     *        or to a value of @p only (see CompressOnly).
     * @param sz initial element count
     * @param only the allowed second values; empty: any value, as Array(sz)
     */
    template <typename U>
        requires std::convertible_to<const U&, T>
    Array(IntType sz, const CompressOnly<U>& only) : Array(sz)
    {
        this->set_compress_only(only.values);
    }

    /// @brief Deep copy: from.size() elements read from @p from, and its
    ///        CompressOnly list. Sequential context.
    /// @param from Source array.
    Array(const Array& from) : Array(from.size())
    {
        this->adopt_compress_only(from);
        this->copy_from(from);
    }

    /**
     * @brief Move-construct: takes @p other's chunks, geometry and identity, as swap();
     *        @p other is left empty and valid.
     * @details O(1) in the elements. Must be user-declared, or a move would copy.
     *          Sequential context.
     * @note noexcept, so std::vector moves arrays on reallocation. Only memory exhaustion
     *       or a corrupt registry can fail here: std::terminate.
     */
    Array(Array&& other) noexcept : Array(0)
    {
        this->swap_storage_and_identity(other);
    }

    /// @brief Build an array of std::distance(@p first, @p last) elements and assign them from the range.
    /// @param first Start of the source range.
    /// @param last End of the source range.
    template <std::forward_iterator It>
    Array(It first, It last) : Array(static_cast<IntType>(std::distance(first, last)))
    {
        this->assign(first, last);
    }

    /// @brief Build an array holding the elements of @p il.
    /// @details Not explicit, as std::vector's.
    /// @param il Source values.
    Array(std::initializer_list<T> il) : Array(il.begin(), il.end()) {}

    /// @brief Release the storage, then the registry entry (ArrayImpl::destroy_storage()).
    ~Array()
    {
        this->destroy_storage();
    }

    /**
     * @brief Move-assign: releases this array's contents (clear()), then takes @p other's
     *        chunks, geometry and identity, as swap(); @p other is left empty and valid.
     *        This array takes @p other's CompressOnly list, and @p other keeps none.
     * @details The moved chunks keep their metadata rows (array_id). Sequential context.
     * @note noexcept, as the move constructor: a failure here terminates.
     */
    Array& operator=(Array&& other) noexcept;

    /// @brief Deep copy-assignment (see the copy constructor), the CompressOnly list
    ///        with it. Self-assignment is a no-op; array_id is not copied, identity
    ///        stays with the address.
    Array& operator=(const Array& from);
};

} // namespace zero_any

} // namespace shrink_array

// Template method bodies, after the class definition.

#include "chunk/internal/zero_any_array_inline.h" // the template bodies

// Bodies of the two mode-specific mixins. After zero_any_array_inline.h, so their
// CRTP self() sees a complete zero_any::Array.
#include "chunk/internal/array_chunk_parallel_common_inline.h" // flush_pending_deferred_ops
#include "chunk/internal/array_chunk_rechunk_hooks_inline.h"   // RechunkHooks' bodies
