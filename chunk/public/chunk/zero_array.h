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

#include <iostream> // std::cout: print_compression_stats' default stream
#include <utility>  // std::swap
#include <vector>   // std::vector

#include <initializer_list> // the {a, b, c} constructor
#include <iterator>         // std::forward_iterator, std::distance -- the (first, last) constructor

#include "chunk/bit.h"                          // is_packed_bit_v: refused here
#include "chunk/internal/zero_chunk.h"          // Chunk<T>
#include "chunk/internal/read_reclaim.h"        // read_reclaim::PassScope (perform_compression / compress in a region)
#include "chunk/internal/array_chunk_base.h"    // ArrayChunkBase
#include "chunk/internal/zero_array_parallel.h" // FastBlockSupport -- fast-block-only mixin
#include "chunk/internal/array_chunk_parallel_common.h" // ParallelSupport
#include "chunk/internal/array_chunk_rechunk_hooks.h"   // RechunkHooks — CHUNK_DYNAMIC-only mixin
#include "chunk/internal/pmp_chunk.h"                   // CHUNK_PMP_IN_PARALLEL_REGION, pmp::team / Team
#include "chunk/internal/concept_array_chunk_element.h" // ArrayChunkElement
#include "chunk/config.h"                               // build_config::threaded
#include "chunk/internal/write_compress_sync_policy.h"  // WriteCompressSyncPolicy
#include "chunk/internal/zero_proxy.h"                  // Proxy<T>: the element proxy and its registry

namespace shrink_array
{

template <template <typename> typename ChunkT, typename T>
class TypeState;

namespace zero
{

/**
 * @brief Compressed array: chunks of @p T that each compress to the first
 *        value (zero::Chunk, variant zero).
 *
 * @tparam T        stored element type
 * @tparam IntType index type used for sizes and element positions
 */
template <ArrayChunkElement T, typename IntType>
class Array : public ArrayChunkBase<Array<T, IntType>>,
              public ParallelSupport<Array<T, IntType>>,
              public FastBlockSupport<Array<T, IntType>>,
              public RechunkHooks<Array<T, IntType>>
{
    static_assert(!is_packed_bit_v<T>,
                  "zero::Array<Bit> is not supported: its chunks are filled as T objects, eight times the size "
                  "of a buffer of bits. Use BitArray (chunk/bit_array.h)");

  private:
    friend ArrayChunkBase<Array>; // swap_identity()

    using Base     = ArrayChunkBase<Array>;
    using Parallel = ParallelSupport<Array>;
    using Hooks    = RechunkHooks<Array>;

    /// @brief Claim this array's identity before its storage is built:
    ///        register its address under @p array_id, which
    ///        every per-array metadata table is then indexed by. Called by
    ///        create() through ArrayChunkBase.
    void pre_create_hook(int array_id)
    {
        this->array_id_ = array_id;
        Proxy<T>::array_registry->insert(this->registry_key(), array_id);
    }

    /// @brief Storage (re)allocation at the current active geometry, WITHOUT
    ///        the identity work create_common() does. Called by create().
    /// @param sz element count to allocate for
    void rebuild_storage(IntType sz);

    /// @brief Size this array's per-chunk tables (the candidate flags) for @p chunk_count chunks.
    void size_chunk_tables(int chunk_count);

    /// @brief Storage teardown: everything clear() does except invalidating the
    ///        proxies and the pre-drain stats. Parks buffers by THIS
    ///        array's geometry and removes this array's compression candidates
    ///        by array_id.
    void clear_core();

    /// @brief compress()'s scan, outside a region: every thread of @p team compresses the
    ///        constant chunks of its share that no write had queued.
    /// @pre The candidate lists were drained; no thread reads or writes the array.
    void compress_unqueued(pmp::Team& team, bool verbose);

    /// @brief Per-array compression stats + "would zero_or_value have helped?" probe.
    /// Plain Chunk compresses a block only when it is constant to first_value;
    /// this reports the compression ratio (vs a plain std::vector) and scans the
    /// materialised (uncompressed) blocks for ones that are in fact constant to
    /// some OTHER value — those a zero_or_value/zero_any would have captured. Read at the
    /// start of clear(), before the drain mutates chunk state.
    void print_compression_stats(std::ostream& os = std::cout) const;

    /// @brief The identity step of swap(): array_id and the registry entry, so
    ///        the per-array_id tables follow the chunks.
    void swap_identity(Array& other)
    {
        using std::swap;
        swap(this->array_id_, other.array_id_);
        Proxy<T>::array_registry->swap_keys(this->registry_key(), other.registry_key());
    }

  public:
    using Traits      = Base::Traits;      ///< ArrayChunkTraits<zero::Array>.
    using ChunkType   = Base::ChunkType;   ///< Chunk<T>, the chunk type held in chunk_list_.
    using ManagerType = Base::ManagerType; ///< TypeState<Chunk, T>, the per-type manager.
    using ProxyType   = Base::ProxyType;   ///< Proxy<T>, the write proxy of the non-const accessors.
    using value_type  = T;                 ///< Stored element type.

    using Base::chunk_count_;
    using Base::chunk_list_;
    using Base::m_size_;
    using Base::size_policy_;
    using Manager = TypeState<Chunk, T>; ///< Same type as ManagerType.

    // Mode-specific members live in the mixins above. Do not drop these
    // using-declarations: ArrayChunkBase re-exports RechunkSupport's hook
    // DEFAULTS under the same names, so a hook call through the CRTP self()
    // would be ambiguous. Naming them here hides both bases' versions.
    using Parallel::flush_pending_deferred_ops;

    using Hooks::rechunk_drain_reuse_list;
    using Hooks::rechunk_drop_candidates;
    using Hooks::rechunk_swap_identity;

    // make_block_compression() comes from FastBlockSupport (a no-op outside
    // fast-block compression), re-exported as part of the array's public surface
    // (resize() uses drain_candidates()).
    using FastBlockSupport<Array>::make_block_compression;

    /**
     * @brief Build an array of @p sz elements.
     * @param sz initial element count; 0 by default, as std::vector (a fresh
     *           array is empty, so a push_back on it yields one element)
     * @note May run inside a parallel region, for a work array of the calling
     *       thread: construction and destruction take the library's cold-path
     *       lock (internal/cold_path_lock.h), one array at a time. Destroying
     *       an array several threads have written is a sequential point.
     */
    explicit Array(IntType sz = 0)
    {
        if constexpr (build_config::threaded)
        {
            WriteCompressSyncPolicy<Proxy<T>>::ensure_initialized();
        }

        this->create(sz);
    }

    // ── The copy family: deep, element by element ────────────────────────────
    //
    // A copy is a copy, never an alias of the source's buffers: built on
    // ArrayChunkBase::copy_from (sized to the source, every element read
    // through the source's gate and written through this array's proxy);
    // the (first, last) and initializer-list constructors are the same loop
    // over an iterator. All at a sequential point, like resize().
    /// @brief Deep copy: an array of from.size() elements, each read from @p from. Sequential context.
    /// @param from Source array.
    Array(const Array& from) : Array(from.size())
    {
        this->copy_from(from);
    }

    /**
     * @brief Move-construct: an empty array at the active geometry takes
     *        @p other's chunks, geometry and identity -- the exchange of
     *        swap() -- and @p other is left empty and valid.
     * @details O(1) in the elements. Must be user-declared: with the copy
     *          constructor and move-assignment declared, none is generated and
     *          a move would run the element-by-element copy. Sequential
     *          context, as the constructors.
     * @note noexcept, so that std::vector moves arrays when it reallocates.
     *       What can fail here (the empty array's registration, the drain)
     *       fails only on memory exhaustion or a corrupt registry, already
     *       fatal in the library: std::terminate.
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

    /// @brief clear() the array, then erase its entry from Proxy<T>::array_registry.
    ~Array();

    /**
     * @brief Move-assign: this array's own contents are released (clear()),
     *        then it takes @p other's -- chunks, geometry and identity, by the
     *        same exchange as swap(); @p other is left empty and valid.
     * @details Not just a steal of @p other's chunk list: this array's old
     *          chunks are released first (their candidates purged), the moved
     *          chunks keep their metadata rows (array_id) with them, and
     *          @p other is left with chunk_count 0. Sequential context, as clear().
     * @note noexcept, as the move constructor: a failure here terminates.
     */
    Array& operator=(Array&& other) noexcept;

    /// @brief Deep copy-assignment (see the copy constructor). Self-assignment
    ///        is a no-op.
    Array& operator=(const Array<T, IntType>& from)
    {
        if (this != &from)
        {
            this->copy_from(from);
        }
        return *this;
    }

    /// @brief Has the chunk holding element @p index been materialised?
    [[nodiscard]] bool written(IntType index) const noexcept
    {
        return chunk_list_[this->chunk_index_of(index)].written();
    }

    /// @brief Materialise the chunk holding element @p index if it is still
    ///        compressed; a no-op otherwise.
    void alloc_chunk(IntType index) noexcept
    {
        this->pin_alloc_geometry();
        chunk_list_[this->chunk_index_of(index)].alloc_chunk();
    }

    /// @brief alloc_chunk(), taking the buffer from rank @p thr_rank's pool.
    void alloc_chunk(IntType index, int thr_rank) noexcept
    {
        this->pin_alloc_geometry();
        chunk_list_[this->chunk_index_of(index)].alloc_chunk(thr_rank);
    }

    /// @brief Resize to @p newsz elements; new elements read the first
    ///        constant. A sequential point: the candidates are compressed
    ///        and the deferred ops drained first.
    /// @note Inside a parallel region: by the thread that owns the array (a
    ///       work array of its own), or on a shared array from one thread
    ///       while the team waits (`omp single`). The drain covers this
    ///       array's candidates alone (drain_own_candidates()) -- in the
    ///       calling thread's list, or in every rank's for a shared array --
    ///       not the other arrays' the threads have also written.
    /// @note Shrinking releases the dropped chunks' buffers (release_chunk_range():
    ///       freed in a serial build, parked in the geometry's reuse list in a threaded one);
    ///       chunk_list_ keeps its capacity.
    void resize(const IntType newsz) post(this->size() == newsz);

  private:
    /// @brief Release the buffers of chunks [@p first, @p last) -- the chunks
    ///        a shrinking resize() drops. Same release as clear_core(): freed
    ///        in place in a serial build; in a threaded one parked in this array's
    ///        geometry's reuse list and the chunk neutralised to first_value. Sequential
    ///        point; the candidate lists must hold none of them.
    void release_chunk_range(int first, int last);

  public:
    using Base::resize; // resize(newsz, val), ArrayChunkBase's

    /// @brief Release the storage and report this array's end-of-life stats.
    void clear() post(this->empty());

    /// @brief The report behind compress(verbose) inside a region, shared over @p team: the
    ///        chunks constant at the first value and still materialised. Compresses nothing;
    ///        nothing at all without @p verbose.
    void compress_int(pmp::Team& team, bool verbose);

    /// @brief compress_int() on the calling thread's current team
    ///        (pmp::current_team(): the caller's region, or a team of one).
    void compress_int(bool verbose)
    {
        pmp::Team team = pmp::current_team();
        compress_int(team, verbose);
    }

    /// @brief Compress now every chunk that is constant at the first value: the queued ones,
    ///        then, outside a parallel region, those found by a scan of the whole array.
    /// @details Inside a region (each thread on an array of its own), the chunks of this array
    ///          that the calling thread queued, and no scan. compress_all() is the pass without
    ///          the scan, on every array.
    /// @param verbose report what the queues had missed, on stderr
    void compress(bool verbose = false);

    /// @brief Read-only access to the underlying chunk list.
    [[nodiscard]] const Base::ChunkListType& get_chunk_list() const noexcept
    {
        return chunk_list_;
    }
};

} // namespace zero

} // namespace shrink_array

// Template method bodies. Included here (after the class definition) so that
// every translation unit using zero::Array<T> sees the definitions and can
// auto-instantiate the exact T it needs.
#include "chunk/internal/zero_array_inline.h" // the template bodies

// Bodies of the two mode-specific mixins. After zero_array_inline.h, so their
// CRTP self() sees a complete zero::Array.
#include "chunk/internal/zero_array_parallel_inline.h"       // FastBlockSupport's bodies
#include "chunk/internal/array_chunk_rechunk_hooks_inline.h" // RechunkHooks' bodies
