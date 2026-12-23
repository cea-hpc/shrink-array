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
 * @file array_chunk_core.h
 * @brief The part of a chunked array that does not depend on its index type.
 *
 * @details zero::Array*<T, IntType> are distinct types for every IntType, but
 *          the machinery around them -- proxies, chunks, managers, the per-T
 *          registries (<tt>Proxy*\<T\>\::array_registry</tt>) -- is templated on T alone
 *          and reaches the array through a type-erased pointer (the proxy's
 *          ptr_on_array, the registries' keys). Do not cast that pointer back to
 *          `zero::Array*<T, int>`: on a `<T, long>` array the fields sit elsewhere.
 *
 *          ArrayChunkCore<ChunkType> is what that code may see: everything it
 *          reads, laid out identically whatever the index type. The pointer
 *          handed out is the address of THIS subobject (registry_key()), so a
 *          static_cast from the void* back to ArrayChunkCore is well-defined.
 *          The index-typed part (m_size, the element API) stays in ArrayChunkBase.
 *
 *          The per-T counters array_count (source of array_id) and next_alloc_key_ live
 *          here too: they must be shared by `<T, int>` and `<T, long>` arrays, or
 *          two arrays of one process get the same array_id.
 *
 * @see array_chunk_base.h, which derives from it
 * @see array_chunk_for.h, which maps a chunk type to it for the proxies
 */

#include <atomic>      // std::atomic (next_alloc_key_)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint64_t
#include <memory>      // std::construct_at (construct_chunk), std::unique_ptr (SizeCell)
#include <string>      // std::string (debug_name_)
#include <type_traits> // std::conditional_t
#include <utility>     // std::move (set_debug_name)
#include <vector>      // std::vector (chunk_list_)

#include "chunk/config.h"                            // build_config::alloc_affinity_min_bytes, build_config::any_check
#include "chunk/internal/chunk_traits.h"             // ChunkTraits (ProxyType, ManagerType)
#include "chunk/internal/chunk_size_policy.h"        // ActiveSizePolicy, ChunkElems (scan_elems)
#include "chunk/internal/array_chunk_dirty_bitset.h" // DirtyBitsetSupport
#include "chunk/internal/array_chunk_for.h"          // ArrayKey (registry_key)
#include "chunk/internal/parallel_storage_init.h"    // NoInitAllocator (chunk_list_)

namespace shrink_array
{

namespace internal
{
/// Eager (an allocator set per large array at creation) or lazy (only the
/// storage a re-chunk builds gets one, see assign_alloc_key()) -- eager by
/// default for zero, lazy for zero_or_value / zero_any, fixed at build time.
/// zero's memory is mostly data and its rebuild is sliced: from the shared pool,
/// whose slabs mix several arrays' blocks, no slab empties during the first
/// re-chunk, so eager lowers its peak. zero_or_value / zero_any are metadata-heavy:
/// lazy saves them the per-array slabs. Their rebuilds are sliced too, but eager
/// zero_or_value did no better on x86-64 (2 threads, 10^8 elements, November 2026:
/// peak 1,732 MB against 1,724 lazy, end 1,495 against 1,511). Measured on Milan
/// (shrink_bench int64 dyn, 64 threads, three runs each, October 2026): zero lazy
/// costs +9.8% of time, +14.6% at the peak and +11.8% at the end; zero_any eager
/// +7.4% at the peak; zero_or_value is the same either way.
inline constexpr bool g_eager = chunk_config::use_zero;

/// True while rechunk_to() constructs its new storage (tmp): the storage that
/// assign_alloc_key() gives an allocator set of its own. Set and reset at a
/// quiescent serial point, around one constructor call.
inline bool g_building_rechunk_storage = false;

/// @brief RAII scope for g_building_rechunk_storage.
struct RechunkStorageScope
{
    /// @brief Set g_building_rechunk_storage.
    RechunkStorageScope() noexcept
    {
        g_building_rechunk_storage = true;
    }
    /// @brief Reset g_building_rechunk_storage to false.
    ~RechunkStorageScope()
    {
        g_building_rechunk_storage = false;
    }
    RechunkStorageScope(const RechunkStorageScope&) =
        delete ("a scope guard: the re-chunk storage flag is set and reset once per scope");
    RechunkStorageScope& operator=(const RechunkStorageScope&) =
        delete ("a scope guard: the re-chunk storage flag is set and reset once per scope");
    RechunkStorageScope(RechunkStorageScope&&) =
        delete ("a scope guard: the re-chunk storage flag is set and reset once per scope");
    RechunkStorageScope& operator=(RechunkStorageScope&&) =
        delete ("a scope guard: the re-chunk storage flag is set and reset once per scope");
};
} // namespace internal

// chunk_list_'s allocator is NoInitAllocator (parallel_storage_init.h): resize() only
// reserves, and the init loops construct each chunk (ArrayChunkCore::construct_chunk) on
// the thread that initialises it -- first touch and NUMA placement there, not a serial
// value-init sweep on the calling thread. The resize sites and their init loops:
// zero::Array*::create (through acquire_chunk_list) and zero::Array*::resize.

namespace internal
{

/// @brief An array's size, in a cell of its own on the heap (ArrayChunkCore::size_cell()).
/// @details Copying copies the value into a new cell; swap() exchanges the cells.
class SizeCell // NOSONAR(cpp:S3624): the cell is the unique_ptr's; a copy makes a cell of its own
{
  public:
    SizeCell() : cell_(std::make_unique<std::atomic<long long>>(0)) {}
    SizeCell(const SizeCell& other) : cell_(std::make_unique<std::atomic<long long>>(other.load())) {}
    SizeCell& operator=(const SizeCell& other) noexcept
    {
        store(other.load());
        return *this;
    }
    SizeCell(SizeCell&&)            = delete ("copied, not moved: a moved-from array would have no size cell");
    SizeCell& operator=(SizeCell&&) = delete ("copied, not moved: a moved-from array would have no size cell");
    ~SizeCell()                     = default;

    /// @brief The size.
    [[nodiscard]] long long load() const noexcept
    {
        return cell_->load(std::memory_order_relaxed);
    }
    /// @brief The size becomes @p n.
    void store(long long n) noexcept
    {
        cell_->store(n, std::memory_order_relaxed);
    }
    /// @brief The cell's address, stable for the cell's life.
    [[nodiscard]] const std::atomic<long long>* get() const noexcept
    {
        return cell_.get();
    }
    /// @brief Exchange the cells (not the values): each one goes with its chunks.
    friend void swap(SizeCell& a, SizeCell& b) noexcept
    {
        a.cell_.swap(b.cell_);
    }

  private:
    std::unique_ptr<std::atomic<long long>> cell_;
};

} // namespace internal

namespace internal
{
/// @brief The next InstanceSerial (0 is never handed out).
inline std::atomic<std::uint64_t> g_next_instance_serial{1};

/**
 * @brief A number no other array object of the process ever had: what tells
 *        an array from a later one built at the same address.
 * @details It names the OBJECT, not its contents: a copy or a move
 *          construction takes a new number, an assignment (copy, move, swap,
 *          rechunk_to()) leaves both numbers where they are.
 */
class InstanceSerial
{
  public:
    InstanceSerial() noexcept : value_(g_next_instance_serial.fetch_add(1, std::memory_order_relaxed)) {}
    InstanceSerial(const InstanceSerial& /*other*/) noexcept : InstanceSerial() {}
    InstanceSerial(InstanceSerial&& /*other*/) noexcept : InstanceSerial() {}
    InstanceSerial& operator=(const InstanceSerial& /*other*/) noexcept // NOLINT(cert-oop54-cpp): nothing to copy
    {
        return *this;
    }
    InstanceSerial& operator=(InstanceSerial&& /*other*/) noexcept
    {
        return *this;
    }
    ~InstanceSerial() = default;

    /// @brief The number.
    [[nodiscard]] std::uint64_t value() const noexcept
    {
        return value_;
    }

  private:
    std::uint64_t value_;
};
} // namespace internal

/// @brief The index-type-independent part of a chunked array of ChunkT (see the description at the top of
///        this file).
template <typename ChunkT>
class ArrayChunkCore : public DirtyBitsetSupport<ArrayChunkCore<ChunkT>>
{
  public:
    using ChunkType = ChunkT; ///< Chunk type held in chunk_list_.

    /// @brief chunk_list_'s type: a std::vector that constructs nothing when it is sized.
    /// @details std::vector<ChunkType>(n) would run n constructors on one thread: a serial
    ///          creation, and every page on that thread's NUMA node. Here the init loop
    ///          (construct_chunk() from for_each_chunk()) is the first write, by a team for a
    ///          large array, and constructs the chunk and points it at the first constant in
    ///          one pass. The benchmark's BaselineVector (examples/common/baseline_vector.h)
    ///          does not fit: it zeroes simple types in parallel, but a type with a
    ///          constructor, as a chunk, is constructed by the calling thread.
    using ChunkListType = std::vector<ChunkType, NoInitAllocator<ChunkType>>;

    using ProxyType   = ChunkTraits<ChunkT>::ProxyType;   ///< Proxy type owning the per-T registry.
    using ManagerType = ChunkTraits<ChunkT>::ManagerType; ///< Per-T manager owning the allocators.

    /// @brief The chunk geometry: elements per chunk.
    [[nodiscard]] unsigned int chunk_size() const noexcept
    {
        return size_policy_.size();
    }
    /// @brief This array's slab-affinity key (0 = shared pool). See alloc_key_.
    [[nodiscard]] unsigned int alloc_key() const noexcept
    {
        return alloc_key_;
    }
    /// @brief A number unique to this array object in the process: an array
    ///        built later at the same address has another (RechunkDecider).
    [[nodiscard]] std::uint64_t instance_serial() const noexcept
    {
        return instance_serial_.value();
    }
    /// @brief Number of live chunks.
    [[nodiscard]] int chunk_count() const noexcept
    {
        return chunk_count_;
    }
    /// @brief The elements of chunk @p chunk_index below size(): chunk_size(), except
    ///        for a partial last chunk; a chunk wholly past size() (reserve()'s) also
    ///        gives chunk_size(), its scan unchanged. ChunkElems::scan_count().
    [[nodiscard]] unsigned int scan_elems(int chunk_index) const noexcept
    {
        return ChunkElems{chunk_size(), size_cell()}.at(chunk_index).scan_count();
    }
    /// @brief size(), as a queued candidate reads it (ChunkElems::at()): the cell
    ///        moves with chunk_list_ (swap(), rechunk_to()), as the chunks a
    ///        candidate points to do, and lives as long as they do.
    [[nodiscard]] const std::atomic<long long>* size_cell() const noexcept
    {
        return elem_count_.get();
    }

    /**
     * @brief Name this array in the end-of-life stats line, next to its table
     *        number: `[array_quant #20 double]` instead of `[array_20 double]`.
     * @details Every re-chunk gives the array a new table number, so the number
     *          alone does not identify the variable. The name stays with the object
     *          (re-chunk and swap() move storage, not it). Empty: the number alone.
     * @param name the name to print
     */
    void set_debug_name(std::string name)
    {
        debug_name_ = std::move(name);
    }
    /// @brief The name set by set_debug_name(), empty if none.
    [[nodiscard]] const std::string& debug_name() const noexcept
    {
        return debug_name_;
    }

    /**
     * @brief Direct access to one chunk, for bulk range operations.
     *
     * @details NOT part of the container interface: it exposes the chunked
     *          representation, for the bulk operations of range_ops.h
     *          (one decision per chunk, not per element). Everything else goes
     *          through operator[].
     *
     * @param index chunk index; the caller guarantees 0 <= index < chunk_count
     */
    [[nodiscard]] auto& chunk_ref(this auto& self, std::size_t index) noexcept
    {
        return self.chunk_list_[index]; // const on a const array (deducing this)
    }

    /**
     * @brief Re-chunk this array to @p new_size, whatever its index type.
     * @details For the per-T registry walks (rechunk_all_to), whose keys may be
     *          arrays of different index types: calls the derived rechunk_to()
     *          through the pointer its constructor installed.
     */
    void rechunk_erased(unsigned int new_size)
    {
        rechunk_fn_(*this, new_size);
    }

  protected:
    /**
     * @brief The identity under which this array is known outside its own type
     *        (ArrayKey): the proxies' ptr_on_array_ and every
     *        <tt>Proxy*\<T\>\::array_registry</tt> key.
     * @details Always this subobject, never the derived array: the same core
     *          for every index type of the array.
     */
    [[nodiscard]] ArrayKey<ChunkT> registry_key() const noexcept
    {
        return this;
    }

    /**
     * @brief Does the teardown of array @p array_id walk the calling thread's
     *        per-rank structures only?
     * @details True inside a parallel region (an inactive one too: a team of
     *          one thread), for an array no other rank has
     *          queued a chunk of or deferred a write to (internal::ArrayUsers): a
     *          work array of the calling thread. Its teardown then drains this
     *          rank's deferred writes and candidate list, and runs no pass over
     *          the other arrays. False at a sequential point, and for any array
     *          another rank has used: the teardown walks every rank, which
     *          requires that no other thread be writing.
     * @param array_id The array's table number.
     */
    [[nodiscard]] static bool teardown_on_own_rank(int array_id) noexcept;

    /**
     * @brief Inside a region, wait until no other thread can still be reading
     *        one of this array's chunks through a pointer it loaded earlier.
     * @details Call before chunk_list_'s buffer is freed or reallocated. The
     *          owner no longer writes, so no new pointer to a chunk is
     *          published; a compressor's start() may still hold the one it read
     *          from this thread's writer flag (its scan is a read section). One
     *          grace period of read_reclaim. Nothing at a sequential point.
     */
    void await_chunk_readers() const noexcept;

    /// @brief Give this array its own allocator set if it is worth a slab per
    ///        rank; registers allocators, reuse lists and their budget with the
    ///        manager. Call from rebuild_storage() once chunk_count is known
    ///        (sequential). Idempotent for an array that already has a key.
    void assign_alloc_key();

    /**
     * @brief Size chunk_list_ to @p count chunks (reserve only: see construct_chunk()).
     *
     * @details Always a buffer of its own: a re-chunk's new storage no longer takes
     *          the buffer the previous re-chunk's old storage left. That spare (the
     *          former CHUNK_RECHUNK_REUSE_LIST) outlived the re-chunk, one per chunk
     *          type, and a coarsening -- which needs a SMALLER list -- took a buffer
     *          up to four times too large and kept it resident whole: the old
     *          geometry's chunk_list_ never came back.
     * @param count the chunk count
     */
    void acquire_chunk_list(std::size_t count);

    /**
     * @brief Construct chunk @p index of chunk_list_ in place, value-initialised.
     * @details For the init loops after a growing resize(), so that the chunk
     *          is first written by the thread that initialises it.
     * @param index the chunk index, below chunk_list_.size()
     * @return the chunk
     */
    ChunkType& construct_chunk(int index) noexcept
    {
        return *std::construct_at(&chunk_list_[static_cast<std::size_t>(index)]);
    }

    /**
     * @brief Empty chunk_list_ at the end of a teardown (its chunks destroyed;
     *        the buffer goes with the vector).
     */
    void release_chunk_list();

    /**
     * @brief At the end of a teardown, after release_chunk_list(): an array with
     *        its own allocator set (alloc_key_) gives its memory back now.
     * @details Every buffer parked by the teardown (own rank) or by another rank
     *          (foreign, under this array's key) goes home to its allocator set,
     *          whose slabs hold nothing else and so empty -- and the sweep
     *          madvises them away. At a sequential point only (destructor,
     *          rechunk_to): the drain opens its own region. Key 0 (the shared
     *          pool): nothing to give back per array.
     * @param retire destroy the set too (TypeState::retire_alloc_key()). The key stays the
     *          array's: a resize() after a clear() registers it again. False for the old
     *          storage of a re-chunk, whose slabs rechunk_to() sweeps first.
     */
    void drain_own_reuse_list(bool retire) noexcept;

    /**
     * @brief Chunk-size policy — the single home for chunk geometry.
     *
     * @details Shared by all containers that derive from ArrayChunkBase
     *          (zero::Array, zero_or_value::Array, zero_any::Array). Geometry use-sites go
     *          through size_policy_.shift()/modulo()/size().
     */
    [[no_unique_address]] ActiveSizePolicy size_policy_{};

    ChunkListType chunk_list_;     ///< The chunks, in index order.
    int           chunk_count_{0}; ///< Number of live chunks in `chunk_list_`.
    /// size(), index-type free, for the scans of a partial last chunk (size_cell()):
    /// written next to m_size_ by ArrayChunkBase::set_element_count(), exchanged
    /// with chunk_list_ (swap(), rechunk_to()). On the heap so that it does not move
    /// with the array object: a queued candidate keeps its address. Relaxed: a pass
    /// that reads it is ordered with the write that follows a push_back() by the
    /// chunk's claim, as the element itself is.
    internal::SizeCell elem_count_;

    int array_id_{0}; ///< Identity of this array in the per-type registries.
    /// This object's number (instance_serial()): never exchanged, never copied.
    internal::InstanceSerial instance_serial_{};
    /// @brief Number of arrays of this element type created so far (source of
    ///        array_id), all index types together: array_id indexes the per-T
    ///        tables of the proxies.
    static inline int array_count{0};
    /// @brief Slab-affinity key: 0 = the rank's shared allocator pool; otherwise
    ///        this array's own allocator set (rank x size), so re-chunking or
    ///        destroying it empties whole slabs. Assigned by assign_alloc_key()
    ///        (build_config::alloc_affinity_min_bytes); swapped with the geometry
    ///        at a re-chunk (the old key's slabs die with tmp).
    unsigned int alloc_key_ = 0;
    /// @brief Source of affinity keys, shared by every array of this element type
    ///        whatever its index type (keys of the per-T manager).
    static inline std::atomic<unsigned int> next_alloc_key_{1};

    /// @brief The derived array's rechunk_to(), installed by ArrayChunkBase.
    void (*rechunk_fn_)(ArrayChunkCore&, unsigned int) = nullptr;

    /// @brief See set_debug_name().
    std::string debug_name_;
};

/**
 * @brief Check builds only: puts ArrayChunkCore at a nonzero offset in the
 *        array, so the derived address and registry_key() differ.
 * @details A key made from the derived `this` instead of registry_key() would
 *          work by accident while the core sits at offset 0. With this in front
 *          it is a different address, and the lookup fails loudly ("key NOT
 *          FOUND") in the check suite.
 */
class RegistryKeyCanary
{
  private:
    [[maybe_unused]] std::uint64_t registry_key_canary_{0};
};
/// @brief Empty stand-in for RegistryKeyCanary when any_check is off.
struct NoRegistryKeyCanary
{
};
/// @brief ArrayChunkBase's canary base: RegistryKeyCanary in check builds, else the empty stand-in.
using RegistryKeyCanaryBase = std::conditional_t<build_config::any_check, RegistryKeyCanary, NoRegistryKeyCanary>;

} // namespace shrink_array

#include "chunk/internal/array_chunk_core_inline.h" // the template bodies
