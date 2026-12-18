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

#include <array>       // std::array (PoolBlock)
#include <cassert>     // assert
#include <cstddef>     // std::byte, std::size_t
#include <cstdint>     // std::uintptr_t (the block probe)
#include <memory>      // std::unique_ptr
#include <mutex>       // std::mutex, std::scoped_lock (the pools of exited threads)
#include <type_traits> // std::conditional_t (DeferredByteAllocSlot)
#include <utility>     // std::move
#include <vector>      // std::vector

#include "fast_allocators/internal/raw_memory.h" // address_bits
#include "chunk/config.h"                   // build_config::use_fast_alloc, build_config::deferred_pool_granularity
#include "chunk/internal/env_parse.h"       // env_number (CHUNK_DEFERRED_POOL_KB)
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED (the block probe)
#include "chunk/internal/pool_ledger.h"     // pool_ledger::on_op_alloc / on_ctx_alloc and the frees
#include "chunk/internal/ring_log_debug.h"  // ring_log_op, dump_ring_for_addr, EventCode::op_alloc / EventCode::op_free
#include "fast_allocators/internal/pmp_runtime.h" // fast_alloc::pmp::backend (the pools of exited threads)

#if CHUNK_OPT_FAST_ALLOC
    #include "fast_allocators/slab_arena.h"   // fast_alloc::ArenaKind
    #include "fast_allocators/tc_allocator.h" // TCTypeAllocator<std::byte>
#else
/**
 * @brief Fallback definitions when FAST_ALLOC is disabled.
 * Ensures the template signatures in this file remain valid.
 */
namespace fast_alloc
{
/// @brief Fallback arena kinds (op, ctx, value), matching the names of the fast allocator's enum.
enum class ArenaKind
{
    op,
    ctx,
    value
};

/// @brief std-alloc stand-in for the fast allocator: operator new/delete
///        behind the same call surface (init/set_arena no-ops, every
///        element "free-able").
template <typename T>
class TCTypeAllocator
{
  public:
    /// @brief No-op.
    static void init(size_t, size_t, size_t) noexcept {}
    /// @brief No-op.
    static void set_arena(fast_alloc::ArenaKind) noexcept {}
    /// @brief Always true.
    static bool is_free_able_elem(std::byte*) noexcept
    {
        return true;
    }

    /// @brief Allocate sizeof(T) bytes with the global operator new.
    std::byte* alloc()
    {
        return static_cast<std::byte*>(::operator new(sizeof(T)));
    }

    /// @brief Always false: every element is free-able here, none goes back to an owner.
    static bool free_to_owner(std::byte*) noexcept
    {
        return false;
    }
    /// @brief Always false: no other thread hands blocks back.
    static bool has_remote() noexcept
    {
        return false;
    }
    /// @brief nullptr: no list of blocks handed back.
    static void* take_remote() noexcept
    {
        return nullptr;
    }
    /// @brief nullptr: the end of the (empty) list.
    static void* next_remote(void*) noexcept
    {
        return nullptr;
    }
};
} // namespace fast_alloc
#endif

namespace shrink_array
{

// ============================================================================
// Base class for deferred operations
// ============================================================================

/// @brief A queued write, type-erased: replayed by write_body(), returned to
///        its pool by destroy().
struct DeferredOperationBase
{
    DeferredOperationBase()                   = default;
    virtual ~DeferredOperationBase() noexcept = default;

    DeferredOperationBase(const DeferredOperationBase&) =
        delete ("polymorphic, and returned to its pool by destroy(): never copied or moved");
    DeferredOperationBase& operator=(const DeferredOperationBase&) =
        delete ("polymorphic, and returned to its pool by destroy(): never copied or moved");
    DeferredOperationBase(DeferredOperationBase&&) =
        delete ("polymorphic, and returned to its pool by destroy(): never copied or moved");
    DeferredOperationBase& operator=(DeferredOperationBase&&) =
        delete ("polymorphic, and returned to its pool by destroy(): never copied or moved");

    /// @brief Replay the write.
    virtual void write_body() = 0;
    /// @brief Run the destructor and hand the block back to its pool.
    virtual void destroy() noexcept = 0;
};

/// @brief Deleter of DeferredOpPtr: does nothing with the pointer.
struct DeferredOpDeleter
{
    /// @brief No-op: the operation is not destroyed or freed here.
    static void operator()(const DeferredOperationBase* op) noexcept
    {
        (void)op;
    }
};

/// @brief Non-owning handle on a queued op (destroy() releases it, not the pointer).
using DeferredOpPtr = std::unique_ptr<DeferredOperationBase, DeferredOpDeleter>;

// The per-thread deferred-op / ctx pools. Only the OpenMP write path allocates
// from them, but they compile in every build: serially the thread_local
// registries stay empty and the reset entry points are no-ops.

// ============================================================================
// Polymorphic allocator base
// ============================================================================

/// @brief Type-erased pool of one block size (a FastAllocatorConcrete per
///        object type, found by AllocatorRegistry).
struct FastAllocatorBase
{
    /// @param block_bytes bytes per block
    explicit FastAllocatorBase(size_t block_bytes) noexcept : block_size(block_bytes) {}
    virtual ~FastAllocatorBase() = default;

    FastAllocatorBase(const FastAllocatorBase&) =
        delete ("polymorphic, held by unique_ptr in the allocator registry: never copied or moved");
    FastAllocatorBase& operator=(const FastAllocatorBase&) =
        delete ("polymorphic, held by unique_ptr in the allocator registry: never copied or moved");
    FastAllocatorBase(FastAllocatorBase&&) =
        delete ("polymorphic, held by unique_ptr in the allocator registry: never copied or moved");
    FastAllocatorBase& operator=(FastAllocatorBase&&) =
        delete ("polymorphic, held by unique_ptr in the allocator registry: never copied or moved");

    /// @brief Take a block (uninitialised).
    virtual void* allocate_raw() = 0;
    /// @brief Return a block to the pool.
    virtual void recycle(void* block) = 0;
    /// @brief The slab the blocks come from (the ledger's identity).
    [[nodiscard]] virtual const void* slab_addr() const noexcept = 0;

    size_t block_size = 0; ///< bytes per block
};

// ============================================================================
// Concrete allocator for a given type T
// ============================================================================

/**
 * @brief Std backend: the op / ctx pools of a thread outlive it, until the
 *        next phase end.
 * @details An application thread under the std backend (a std::thread, docs/
 *          threading_backends.md step 7c) may exit with writes still queued on
 *          its rank: the serial contract joins the writers, THEN calls
 *          finalize_parallel_phase(), which replays them. Its thread_local
 *          allocator would hand its slabs back to the Op / Ctx arena at the
 *          exit, where another thread's next slab takes them and overwrites the
 *          queued ops. So, under the std backend, the allocator lives on the
 *          heap, an exiting thread hands it to exited_thread_pools(), and
 *          finalize_parallel_phase() destroys those after its flush
 *          (retire_exited_thread_pools()). OpenMP's threads live as long as the
 *          runtime: their pools stay in the thread_local, as before.
 */
inline constexpr bool deferred_pools_outlive_thread =
    build_config::use_fast_alloc && ::fast_alloc::pmp::backend == ::fast_alloc::pmp::BackendKind::std_threads;

namespace internal
{
/// @brief The op / ctx byte allocators of the threads that exited since the
///        last phase end (std backend; see deferred_pools_outlive_thread).
struct ExitedThreadPools
{
    std::mutex                                           mutex; ///< guards list
    std::vector<fast_alloc::TCTypeAllocator<std::byte>*> list;  ///< owned, destroyed by retire_exited_thread_pools()
};

/// @brief The process-wide list (immortal: threads add to it from their thread_local destructors).
[[nodiscard]] inline ExitedThreadPools& exited_thread_pools()
{
    static auto* const pools = new ExitedThreadPools; // NOLINT(cppcoreguidelines-owning-memory): immortal
    return *pools;
}

/// @brief In place of the inline allocator when it lives on the heap.
struct NoInlineAlloc
{
};
} // namespace internal

/**
 * @brief Per-element-type storage slot for the byte allocator of allocator().
 *
 * Do not hold a plain `thread_local TCTypeAllocator<std::byte>` in allocator():
 * that type does not depend on T, so for two same-sized types (a 56-byte ctx and
 * a 56-byte op) the allocator() bodies are byte-identical and GCC's -fipa-icf (on
 * at -O2, target-dependent) folds them into ONE function sharing ONE pool: the
 * ctx and op pools alias and hand out a live ctx's block to a new op.
 *
 * Wrapping the thread_local in a T-parameterised type gives each element type
 * disjoint storage and makes the bodies non-identical, so ICF cannot fold them,
 * without relying on -fno-ipa-icf in the build.
 */
template <typename T>
struct DeferredByteAllocSlot
{
    using Alloc = fast_alloc::TCTypeAllocator<std::byte>;
    /// deferred_pools_outlive_thread, made dependent on T: the branch not
    /// taken below is then not checked (it names the other member's type).
    // NOLINTNEXTLINE(bugprone-sizeof-expression): only there to depend on T
    static constexpr bool on_heap = deferred_pools_outlive_thread && sizeof(T) > 0;

    DeferredByteAllocSlot() = default;
    DeferredByteAllocSlot(const DeferredByteAllocSlot&) =
        delete ("owns this thread's allocator (inline or on the heap): a copy would free it twice");
    DeferredByteAllocSlot& operator=(const DeferredByteAllocSlot&) =
        delete ("owns this thread's allocator (inline or on the heap): a copy would free it twice");
    DeferredByteAllocSlot(DeferredByteAllocSlot&&) =
        delete ("owns this thread's allocator (inline or on the heap): a copy would free it twice");
    DeferredByteAllocSlot& operator=(DeferredByteAllocSlot&&) =
        delete ("owns this thread's allocator (inline or on the heap): a copy would free it twice");

    /// Std backend: the thread exits; its allocator waits for the phase end.
    ~DeferredByteAllocSlot();

    /// @brief This thread's byte allocator for T.
    [[nodiscard]] Alloc& alloc();

    bool initialized = false; ///< alloc set up (allocator())

  private:
    /// The allocator, in the thread_local itself (OpenMP, serial).
    [[no_unique_address]] std::conditional_t<on_heap, internal::NoInlineAlloc, Alloc> inline_{};
    Alloc* heap_ = nullptr; ///< std backend: the allocator, on the heap
};

/**
 * @brief Std backend: destroy the op / ctx allocators of the threads that
 *        exited (deferred_pools_outlive_thread). At a phase end, after the
 *        flush: no op of theirs is queued any more. A no-op otherwise.
 */
inline void retire_exited_thread_pools()
{
    if constexpr (deferred_pools_outlive_thread)
    {
        std::vector<fast_alloc::TCTypeAllocator<std::byte>*> retired;
        {
            auto&                  ex = internal::exited_thread_pools();
            const std::scoped_lock lock(ex.mutex);
            retired.swap(ex.list);
        }
        for (const auto* alloc : retired)
        {
            delete alloc; // NOLINT(cppcoreguidelines-owning-memory): owned by the list
        }
    }
}

/**
 * @brief Per-element-type free-list slot.
 *
 * Same -fipa-icf hazard as DeferredByteAllocSlot: std::vector<T*> code is
 * identical for every T, and a folded free_list() would recycle a ctx block into
 * the op pool (and vice versa). The T-parameterised wrapper keeps them disjoint.
 */
template <typename T>
struct DeferredFreeListSlot
{
    DeferredFreeListSlot() = default;
    // Owns the parked blocks in std-alloc builds (see the destructor): a copy
    // would delete them twice.
    DeferredFreeListSlot(const DeferredFreeListSlot&) =
        delete ("owns the parked blocks in std-alloc builds: a copy would delete them twice");
    DeferredFreeListSlot& operator=(const DeferredFreeListSlot&) =
        delete ("owns the parked blocks in std-alloc builds: a copy would delete them twice");
    DeferredFreeListSlot(DeferredFreeListSlot&&) =
        delete ("owns the parked blocks in std-alloc builds: a copy would delete them twice");
    DeferredFreeListSlot& operator=(DeferredFreeListSlot&&) =
        delete ("owns the parked blocks in std-alloc builds: a copy would delete them twice");

    // std-alloc only: the blocks parked in `fl` come from ::operator new and
    // nothing else owns them, so they are deleted here (else a bounded leak at
    // thread exit). Under fast-alloc `fl` owns nothing: ~TCTypeAllocator frees
    // the slabs. Under CHUNK_POOL_NO_REUSE recycle() deletes at once, `fl` stays
    // empty and this loop is a no-op (no double free).
    ~DeferredFreeListSlot();

    std::vector<T*> fl; ///< recycled blocks, reused by allocate_raw()
};

/**
 * @brief Per-thread pool allocator for objects of type T.
 * Uses a calculated number of blocks based on the global granularity config.
 */
template <typename T, fast_alloc::ArenaKind Arena = fast_alloc::ArenaKind::op>
class FastAllocatorConcrete : public FastAllocatorBase
{
  public:
    using ByteAlloc = fast_alloc::TCTypeAllocator<std::byte>;

    /// @brief Set block_size to sizeof(T) and, under fast-alloc, create this thread's allocator.
    FastAllocatorConcrete() : FastAllocatorBase(sizeof(T))
    {
        if constexpr (build_config::use_fast_alloc)
        {
            (void)allocator();
        }
    }

  private:
    // Aliasing check (POOL_LEDGER): identity of this (size, arena, thread) pool --
    // the byte-slab address under fast-alloc, else the free-list address. An op
    // and a ctx pool share it iff -fipa-icf folded their allocator()/free_list().
    [[nodiscard]] const void* slab_addr() const noexcept override;

    /**
     * @brief Allocates raw memory for one object of type T.
     */
    void* allocate_raw() override;

    /**
     * @brief Recycles a raw memory block back into the per-thread free list.
     *
     * CROSS-THREAD SAFETY: a block may reach recycle() on a thread other than
     * the one that allocated it (destroy_after_flush()'s defensive drain runs
     * another thread's ops here; see TypeState::destroy_after_flush and
     * reset_all). A foreign block pushed on THIS thread's free_list would outlive
     * its owner's thread_local TCTypeAllocator, which munmap()s its slabs: a later
     * allocate_raw() would hand out an unmapped pointer.
     *
     * So only blocks of THIS thread's slab go on this thread's free list
     * (TCTypeAllocator::is_free_able_elem); a foreign one is handed back to the
     * thread whose slab it is (TCTypeAllocator::free_to_owner: a lock-free push on
     * the owner's remote list, which its allocate_raw() empties into its own free
     * list when that is empty). It was dropped before, which is no bounded leak:
     * the owner never got the block back (its slabs are never released) and took
     * a new slab for it, in proportion to the ops a reader replayed for another
     * rank. The owner's slab must outlive the call: the same assumption as
     * is_free_able_elem()'s read of the slab header.
     */
    void recycle(void* block) override;

    /**
     * @brief Target slab size of the op / ctx pools, in bytes: the build's
     *        deferred_pool_granularity (64 KiB), or CHUNK_DEFERRED_POOL_KB KiB.
     * @details Read once. The knob is for measuring: the pools are per thread,
     *          per object size and per op/ctx arena (PoolBlock), and op slabs are never
     *          returned, so the slab size trades allocator traffic against
     *          resident memory -- the more so under transparent huge pages
     *          (`always`), where a fresh 2 MiB-aligned slab can fault a whole
     *          huge page in at its first object.
     */
    [[nodiscard]] static uintptr_t deferred_pool_slab_granularity() noexcept;

    /**
     * @brief Returns the per-thread byte allocator for type T.
     * @details Slabs of deferred_pool_slab_granularity() bytes, at least 64
     *          objects (TCSlabPool rounds the size up to a power of two).
     */
    static ByteAlloc& allocator();

    /**
     * @brief Per-thread free list of recycled memory blocks.
     */
    static std::vector<T*>& free_list()
    {
        // T-tagged storage against -fipa-icf folding: see DeferredFreeListSlot.
        thread_local DeferredFreeListSlot<T> slot;
        return slot.fl;
    }

    // Do NOT discriminate on the address range: map_anonymous() uses
    // mmap(nullptr, ...), so a valid slab may sit high in the 0xffff... band (with
    // thread stacks). msync() asks the kernel instead: ENOMEM if unmapped, never faults.
    /// @brief Check-only: fail the invariant if @p ptr, returned by @p path,
    ///        is null, misaligned or not a mapped page.
    static void probe_returned_block(const void* ptr, const char* path) noexcept;
};

// ============================================================================
// Allocator Registry and Tags
// ============================================================================

/// @brief Registry tag of the deferred-op allocators (OpRegistry).
struct OpTag
{
};
/// @brief Registry tag of the context allocators (CtxRegistry).
struct CtxTag
{
};

/// @brief The arena of a registry tag, so op and ctx pools allocate slabs
///        from disjoint address spaces.
template <typename Tag>
struct arena_of_tag;
/// @brief Op allocators: the Op arena.
template <>
struct arena_of_tag<OpTag>
{
    static constexpr fast_alloc::ArenaKind value = fast_alloc::ArenaKind::op;
};
/// @brief Context allocators: the Ctx arena.
template <>
struct arena_of_tag<CtxTag>
{
    static constexpr fast_alloc::ArenaKind value = fast_alloc::ArenaKind::ctx;
};

/**
 * @brief The block type a pool is keyed on: one per (object size, arena), so
 *        every type of that size shares one pool, whatever the order types come in.
 * @details The registry hands one allocator to every type of a size. Keyed on the
 *          first type a thread used, the pool changed with the order: after a
 *          reset() (every phase end) the thread's first op of that size could be
 *          of another type, which bound a new pool, and the blocks parked in the
 *          old one (its free list, and those other threads handed back to it) sat
 *          unused while the thread cut a new slab. The arena is part of the key:
 *          op and ctx pools of one size stay distinct types, which -fipa-icf
 *          cannot fold (DeferredByteAllocSlot).
 */
template <std::size_t Size, fast_alloc::ArenaKind Arena>
struct PoolBlock
{
    std::array<std::byte, Size> bytes; ///< the storage: sizeof(PoolBlock) == Size
};

/**
 * @brief One thread's cached answer of AllocatorRegistry<Tag>::get_or_create<T>().
 * @details T-tagged storage, as DeferredByteAllocSlot: the get_or_create<T>()
 *          bodies of two same-sized types stay distinct, so -fipa-icf cannot
 *          fold them onto one slot.
 */
template <typename Tag, typename T>
struct CachedAllocatorSlot
{
    FastAllocatorBase* alloc      = nullptr; ///< the allocator found, or nullptr
    unsigned int       generation = 0;       ///< the registry generation it was found in
};

/**
 * @brief Registry that manages a collection of FastAllocators, one per object size.
 */
template <typename Tag>
class AllocatorRegistry
{
  public:
    /// @brief This thread's allocator for objects of sizeof(T) bytes, created on first request.
    /// @tparam T Object type; every type of a size shares one pool (PoolBlock).
    /// @return The allocator whose block_size is sizeof(T).
    template <typename T>
    static FastAllocatorBase* get_or_create();

    /// @brief Destroy this thread's allocators (teardown).
    static void reset()
    {
        allocs().clear();
        ++generation(); // the cached answers point at the destroyed descriptors
    }

  private:
    /// @brief The registry scan behind get_or_create(): this thread's allocator
    ///        for objects of sizeof(T) bytes, created on first request.
    template <typename T>
    static FastAllocatorBase* find_or_create();

    /// @brief This thread's registry generation: moved on by reset(), it
    ///        invalidates every cached answer of get_or_create().
    /// @note Two tags may share it (identical bodies, -fipa-icf): a reset of
    ///       one then also invalidates the other's cache, which only costs a
    ///       rescan.
    static unsigned int& generation()
    {
        thread_local unsigned int gen = 0;
        return gen;
    }

    /// @brief This thread's allocators (one per object size seen so far).
    static std::vector<std::unique_ptr<FastAllocatorBase>>& allocs()
    {
        thread_local std::vector<std::unique_ptr<FastAllocatorBase>> allocators;
        return allocators;
    }
};

using OpRegistry  = AllocatorRegistry<OpTag>;  ///< the deferred-op allocators
using CtxRegistry = AllocatorRegistry<CtxTag>; ///< the context allocators

// ============================================================================
// Allocation API
// ============================================================================

/// @brief CHUNK_ALIGN_CHECK builds (CMake option): print and abort if pooled
///        block @p mem is misaligned for the T about to be constructed on it.
/// @details On aarch64 a misaligned atomic access (LDAR/STLR/LDXR) faults.
template <typename T>
void chunk_align_probe([[maybe_unused]] const char* site, [[maybe_unused]] void* mem) noexcept
{
    if constexpr (build_config::align_check)
    {
        if ((::fast_alloc::address_bits(mem) & (alignof(T) - 1)) != 0)
        {
            CHUNK_INVARIANT_FAILED("[SLAB MISALIGN] {}: ptr={} alignof={} sizeof={} (block from slab is under-aligned "
                                   "for T)",
                                   site, mem, alignof(T), sizeof(T));
        }
    }
}

/**
 * @brief Allocates and constructs a deferred operation of type T.
 */
template <typename T, typename... Args>
[[nodiscard]] T* pool_new_op(Args&&... args)
{
    FastAllocatorBase* const alloc = OpRegistry::get_or_create<T>();
    void* const              mem   = alloc->allocate_raw();
    assert(mem && "OpRegistry allocator returned null");
    chunk_align_probe<T>("op", mem);
    // Check builds: the block must not be live as a ctx or an op already.
    if constexpr (pool_ledger::pool_ledger_enabled)
    {
        // slab_addr() is virtual: not called at all when the ledger is off.
        pool_ledger::on_op_alloc(mem, sizeof(T), alloc->slab_addr());
    }
    T* const constructed = std::construct_at(static_cast<T*>(mem), std::forward<Args>(args)...);
    // Debug ring log AFTER construct_at, so OP_ALLOC marks a fully-built op
    // (vptr written).
    if constexpr (chunk_config::ring_log_debug || chunk_config::ring_log_op_only)
    {
        ring_log_op(get_tid(), EventCode::op_alloc, 0, mem);
    }
    return constructed;
}

/**
 * @brief Allocates and constructs a context of type T.
 */
template <typename T, typename... Args>
[[nodiscard]] T* pool_new_ctx(Args&&... args)
{
    FastAllocatorBase* const alloc = CtxRegistry::get_or_create<T>();
    void* const              mem   = alloc->allocate_raw();
    assert(mem && "CtxRegistry allocator returned null");
    chunk_align_probe<T>("ctx", mem);
    if constexpr (pool_ledger::pool_ledger_enabled)
    {
        pool_ledger::on_ctx_alloc(mem, sizeof(T), alloc->slab_addr()); // virtual: only when the ledger is on
    }
    return std::construct_at(static_cast<T*>(mem), std::forward<Args>(args)...);
}

// ============================================================================
// Deallocation API
// ============================================================================

/// @brief Record the release in the pool ledger and recycle @p op into its
///        OpRegistry allocator.
/// @param op Operation block to recycle; not destroyed here.
template <typename T>
void free_op(T* op)
{
    // Debug ring log: which thread recycles this op block, so dump_ring_for_addr
    // can show a free while the op was still referenced by op_map.
    if constexpr (chunk_config::ring_log_debug || chunk_config::ring_log_op_only)
    {
        ring_log_op(get_tid(), EventCode::op_free, 0, static_cast<const void*>(op));
    }
    pool_ledger::on_op_free(static_cast<void*>(op));
    FastAllocatorBase* const alloc = OpRegistry::get_or_create<T>();
    alloc->recycle(static_cast<void*>(op));
}

/// @brief Record the release in the pool ledger and recycle @p context into its CtxRegistry allocator.
/// @param context Context block to recycle; not destroyed here.
template <typename T>
void free_ctx(T* context)
{
    pool_ledger::on_ctx_free(static_cast<void*>(context));
    FastAllocatorBase* const alloc = CtxRegistry::get_or_create<T>();
    alloc->recycle(static_cast<void*>(context));
}

/// @brief Destroy the calling thread's op allocators (OpRegistry::reset()).
inline void reset_op_allocators()
{
    OpRegistry::reset();
}
/// @brief Destroy the calling thread's context allocators (CtxRegistry::reset()).
inline void reset_ctx_allocators()
{
    CtxRegistry::reset();
}

/**
 * @brief Clears the allocator REGISTRY of the CALLING thread only.
 *
 * @warning This does NOT free or recycle any pool memory:
 *  - allocs() is thread_local: only the calling thread's descriptor
 *    vector is cleared. Worker threads' registries are untouched.
 *  - FastAllocatorConcrete descriptors do not own the memory:
 *    allocator() (InPayloadSlab pool) and free_list() are STATIC
 *    thread_local, independent of descriptor lifetime. Destroying
 *    descriptors releases nothing; blocks live for program lifetime.
 *
 * DO NOT make descriptors own their pools: a block may still be referenced from
 * another thread (destroy_after_flush's defensive drain hands other threads'
 * blocks back to their owners' remote lists, recycle()), and their slabs must
 * outlive that: this call would become a deferred use-after-free.
 */
inline void reset_all()
{
    reset_op_allocators();
    reset_ctx_allocators();
}

} // namespace shrink_array

#include "chunk/internal/deferred_op_pool_inline.h" // the template bodies
