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
 * @brief The mark of one member of the zero_any family, for
 *        reclaim_second_values(): every second-value identifier its live
 *        arrays still name, set in @p referenced.
 * @details Over every array of the member, whatever its index type (the keys of
 *          ProxyT's registry of arrays):
 *            - a chunk compressed to a second value: its values pointer is the slot;
 *            - a per-chunk second-value slot (ProxyT's table) naming a registered value
 *              (init_values_const_val() finds the slot from it by value).
 *          The members with the same element type share one registry
 *          (GlobalVecHolder<T>): each registers this function for itself
 *          (GlobalVecHolder::register_marker(), from acquire_second_value_registry()), and
 *          a reclaim on any of them runs all the marks.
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
 * @brief The body of zero_any::Array, shared by the zero_any family
 *        (chunk_traits.h): a member's array class derives from
 *        ArrayImpl<itself>.
 * @details Everything that names the element, index, chunk, proxy or manager
 *          type takes it from ArrayChunkTraits<Derived>, so a member gets its
 *          own registry (ProxyType::array_registry), metadata tables and
 *          candidate lists. The constructors, the destructor and the
 *          assignments stay in the final class -- a constructor is not
 *          inherited, and the copy and move ones name that class -- built on
 *          init_storage() and destroy_storage(). zero_any::Array<T, IntType>
 *          derives from ArrayImpl<Array<T, IntType>> and adds only those.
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

    // Re-declared (not only inherited): the mixins declare them too, so an outside
    // `Arr::ChunkType` would be ambiguous between base subobjects (lookup precedes access).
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

    // Mode-specific members of the mixins. Required: ArrayChunkBase re-exports RechunkSupport's
    // hook DEFAULTS under these names, so a hook call through self() would be ambiguous.
    using Hooks2A::rechunk_drain_reuse_list;
    using Hooks2A::rechunk_drop_candidates;
    using Hooks2A::rechunk_swap_identity;

    using Base::assign; // the (first, last) overload, hidden by the one above otherwise

    // Never copied or moved as such: the final class's copy and move operations
    // build an empty array and then copy the elements or exchange the storage.
    ArrayImpl(const ArrayImpl&)            = delete;
    ArrayImpl(ArrayImpl&&)                 = delete;
    ArrayImpl& operator=(const ArrayImpl&) = delete;
    ArrayImpl& operator=(ArrayImpl&&)      = delete;

    /**
     * @brief The values this array may compress a chunk to besides T{}
     *        (its constructor's CompressOnly list, duplicates dropped);
     *        empty when any value is.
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
    /// @brief Re-chunk hook: the temporary takes this array's CompressOnly list
    ///        before its refill compresses (it becomes this array's identity at the swap).
    ///        import_array() seeds its fresh array with it too.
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
     * @warning The erase() is required: a later array at this address (common for stack
     *          arrays, e.g. rechunk_to()'s @c tmp) would inherit the stale array_id
     *          (get_array_id() returns the FIRST match) and corrupt another array's metadata.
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
     * @note A sequential point. Inside a parallel region: by the thread that
     *       owns the array (a work array of its own), or on a shared array
     *       from one thread while the team waits (`omp single`). The drain
     *       covers this array's candidates alone (drain_own_candidates()) --
     *       in the calling thread's list, or in every rank's for a shared
     *       array -- not the other arrays' the threads have also written.
     * @note Shrinking releases the dropped chunks' buffers (release_chunk_range():
     *       freed serially, parked in the geometry's reuse list under OpenMP);
     *       chunk_list_ keeps its capacity.
     */
    void resize(this Derived& self, IntType newsz);

  private:
    /// @brief Release the buffers of chunks [@p first, @p last) (a shrinking resize()). Same
    ///        release as clear_core(): freed serially; under OpenMP parked in this geometry's
    ///        reuse list, chunk set to first_value. Sequential point; no candidate list may hold them.
    void release_chunk_range(int first, int last);

  public:
    /**
     * @brief Resize to @p count elements, all set to @p val.
     * @param count new element count
     * @param val   value every element takes
     *
     * @note Fills [0, count), not only the new elements: SecondValueBase::resize(count, val) has
     *       std::vector::resize semantics, so this goes through ArrayChunkBase::assign.
     */
    void assign(IntType count, T val) // T, not InT<T>: see ArrayChunkBase::assign
    {
        Base::assign(count, val);
    }

    /**
     * @brief Element-wise equality.
     * @param other array to compare against
     * @return true if both arrays have the same size and the same values
     * @note Compares decompressed values, so two arrays that are equal but
     *       compressed differently still compare equal. Both operands the final
     *       type, the object one explicit: an implicit `const ArrayImpl&` object
     *       against a `const Derived&` operand would make C++20's reversed
     *       candidate ambiguous (one derived-to-base conversion each way). Chunk by chunk, on a
     *       team of its own for a large array outside a region
     *       (parallel_storage_init::for_each_chunk); a difference found stops
     *       the chunks not yet started. Neither array may be written meanwhile.
     */
    bool operator==(this const Derived& self, const Derived& other) noexcept;

    /**
     * @brief Release all storage and report end-of-life statistics.
     * @details invalidate_proxies(), the size predictor (advisor=info), then clear_core(),
     *          which prints the compression stats when exit_census_ is set.
     * @see clear_core
     */
    void clear();

    /**
     * @brief Compress now every chunk that is uniform: the queued ones, then, outside a
     *        parallel region, those found by a scan of the whole array.
     * @details The scan takes the chunks no write queued (two threads completing a uniform
     *          chunk together on its first and last elements). Inside a region (each thread on
     *          an array of its own), the chunks of this array that the calling thread queued,
     *          and no scan; nothing in a build without compression inside the regions
     *          (config.h). compress_all() is the pass without the scan, on every array.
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
     * @brief Report how many second-value buffers a sweep could reclaim.
     * @details Runs gc_collect_live() and compares the live count with
     *          GlobalVecHolder's total; the difference is the reclaimable set.
     *          Diagnostic only -- a report the caller asked for (written in
     *          full whatever CHUNK_LOG says, channel compress; shrink_bench
     *          calls it at compress=info) -- and frees nothing.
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
     * @brief Free the second values that no chunk of any array of the
     *        zero_any family with element type T (zero_any::Array<T>,
     *        pattern::Array<T>) refers to any more, so that the registry
     *        reuses their identifiers instead of carving new ones.
     *
     * @details The registry (GlobalVecHolder) forgets nothing on its own: drifting constants
     *          register new values until the identifiers run out (CHUNK_SECOND_VALUE_MAX_IDS);
     *          past that, a chunk at a new constant stays materialised (it costs its buffer,
     *          not the run). This marks what is referenced, over every live array of
     *          every member of the family sharing the registry, whatever its index type
     *          (mark_second_values(), one per member, GlobalVecHolder::mark_all()), and
     *          frees the rest. O(chunks of every such array) + O(registered values).
     *
     * @return How many identifiers were freed, or why the call was refused
     *         (ReclaimRefusal): inside a parallel region, during a re-chunk
     *         rebuild, or with a degraded index (the mark could miss a value
     *         unfindable by value). A refusal is also counted by cause in
     *         second_value_stats(). Writes no message: the caller decides
     *         (reclaim_second_values() returns 0 and says a degraded index once).
     *
     * @pre   A sequential point over the whole TYPE, not one array: no thread
     *        writes to or compresses ANY zero_any::Array<T> of the program
     *        (whatever its index type, whoever owns it) from the call to its
     *        return, nor holds the result of a second-value lookup it has not
     *        recorded yet. A hard precondition, guarded by contract only (no
     *        epoch, no reader count): docs/api.md, section 3.
     * @warning Out of contract the failure is SILENT: the mark misses a slot a
     *          chunk is about to adopt, frees it, take_free_slot() hands its
     *          identifier to another value, and that chunk reads the other
     *          value. The refusals above see the CALLING thread only: a
     *          std::thread / TBB pool or a team started by another host thread
     *          is not detected -- except under the std backend between a
     *          begin_parallel_phase() and the finalize_parallel_phase() of the
     *          phase contract, where in_parallel() is true on every thread
     *          (the application phase, docs/threading_backends.md step 7c;
     *          std_thread_validation checks the refusal). Check builds fail an
     *          invariant on any lookup or registration overlapping the reclaim
     *          (GlobalVecHolder's LookupGuard / ReclaimScope); release builds
     *          check nothing.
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
     * @details Past the capacity, a chunk at a new constant stays materialised
     *          (exhausted counts those refusals); sampled at the application's own
     *          checkpoints, in_use() / capacity is the early warning, and
     *          refused() tells a reclaim that freed
     *          nothing because it could not run. Covers every zero_any::Array<T>,
     *          whatever its index type, like reclaim_second_values(). Relaxed
     *          reads, callable at any time, from any thread: exact at a
     *          sequential point. All zero for bool (no registry).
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

    /// @brief resize_common()'s drain inside a region: the pass on this array's
    ///        candidates only, under a read_reclaim::PassScope -- in the calling
    ///        thread's list (an array resized by its owning thread), or in every
    ///        rank's when other ranks queued chunks of it (a shared array, the
    ///        team waiting). The other arrays' candidates stay queued, untouched
    ///        (internal/own_candidates.h).
    void drain_own_candidates();

    /// @brief compress()'s drain inside a region: this array's candidates in the calling
    ///        thread's list only, shared array or not -- several threads may be there at once,
    ///        each on its own array (as zero::Array's).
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
     * @details create()'s allocation WITHOUT identity/registration. Used by create(), and
     *          by rechunk_to() to rebuild a registered, torn-down array at a new geometry
     *          under the same array_id.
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
    /// terminal compression, buffer release, metadata reset. rechunk_to() must release storage through this same
    /// (ledger-correct) path. In non-OMP builds it does NOT tear down the shared second_value
    /// holder, so it does not affect other arrays.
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
     *          type T and reference-counted (the last release frees everything). Given back
     *          in clear_core() only if taken: an array built empty and grown by resize()
     *          needs one too, and an empty array's teardown must not drop one it never took.
     *          Registers this member's mark with the registry on the way, for
     *          reclaim_second_values().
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
     * @brief Mark phase of the second-value garbage collection: collect live buffers.
     *
     * @details Scans every live zero_any::Array<T> through the shared registry and inserts the
     *          second-value buffer pointer of each chunk compressed to its second value. Read-only:
     *          safe at any quiescent point.
     *
     * @param[out] live set the referenced second-value buffer pointers are inserted into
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
 * @details Same layout as zero_or_value::Array, but where zero_or_value::Array shares a SINGLE second value
 *          across the array, here every chunk registers its own (find-or-set), so a chunk
 *          compresses as soon as all its elements equal any one constant. Costs a per-chunk
 *          second-value table (zero_any::ProxySpec), garbage-collected through GlobalVecHolder.
 *
 *          Each array registers its address in zero_any::Proxy::array_registry to get a array_id,
 *          the index into every per-array metadata table. That registration is the array's
 *          identity: taken in pre_create_hook(), exchanged by rechunk_swap_identity(),
 *          released in the destructor.
 *
 *          All of it is ArrayImpl's, shared by the zero_any family; this class adds the
 *          constructors, the destructor and the assignments.
 *
 * @tparam T        stored element type
 * @tparam IntType index type used for sizes and element positions
 */
template <ArrayChunkElement T, typename IntType>
class Array : public ArrayImpl<Array<T, IntType>>
{
  public:
    /**
     * @brief Build an array of @p sz elements at the current active geometry.
     * @param sz initial element count; 0 by default, as std::vector (a fresh
     *           array is empty, so a push_back on it yields one element)
     * @note May run inside a parallel region, for a work array of the calling
     *       thread: construction and destruction take the library's cold-path
     *       lock (internal/cold_path_lock.h), one array at a time.
     */
    explicit Array(IntType sz = 0)
    {
        this->init_storage(sz);
    }

    // ── The copy family: deep, element by element ────────────────────────────
    //
    // Never an alias of the source's buffers: ArrayChunkBase::copy_from reads every element
    // through the source's gate and writes it through this array's proxy. All sequential.
    // zero_any finds each chunk's second value by itself: only the CompressOnly list
    // is carried over.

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
     * @brief Move-construct: an empty array at the active geometry takes
     *        @p other's chunks, geometry and identity -- the exchange of
     *        swap() -- and @p other is left empty and valid.
     * @details O(1) in the elements. Must be user-declared: the copy constructor and
     *          move-assignment suppress the implicit one. Sequential context.
     * @note noexcept, so std::vector moves arrays on reallocation. What can fail (the
     *       registration, the deferred-write drain) fails only on memory exhaustion or a
     *       corrupt registry, already fatal: std::terminate.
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
    /// @details Not explicit, as std::vector's: `Array<T> a = {1, 2, 3};`, and a
    ///          braced list as an argument or a return value.
    /// @param il Source values.
    Array(std::initializer_list<T> il) : Array(il.begin(), il.end()) {}

    /// @brief Release the storage, then the registry entry (ArrayImpl::destroy_storage()).
    ~Array()
    {
        this->destroy_storage();
    }

    /**
     * @brief Move-assign: this array's own contents are released (clear()),
     *        then it takes @p other's -- chunks, geometry and identity, by the
     *        same exchange as swap(); @p other is left empty and valid.
     *        This array takes @p other's CompressOnly list, and @p other keeps none
     *        (the exchange would hand it this array's old one).
     * @details This array's old chunks are released first (candidates purged); the moved
     *          chunks keep their metadata rows (array_id). Sequential context, as clear().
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
