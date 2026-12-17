/*
 * Copyright 2026 CEA (www.cea.fr)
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
 * @file slab_meta_heap_inline.h
 * @brief The bodies of slab_meta_heap.h.
 */

#include <pthread.h>  // pthread_key_create, pthread_setspecific, pthread_mutex_t
#include <sys/mman.h> // mmap
#include <array>      // std::array (the free lists)
#include <atomic>     // std::atomic (n_chunks_mapped)
#include <cerrno>     // errno (a failed mmap)
#include <cstddef>    // std::size_t, std::byte
#include <cstring>    // std::memset, std::strerror
#include <new>        // std::nothrow, std::align_val_t, placement new

#include "fast_allocators/internal/fatal.h"          // FAST_ALLOC_FATAL
#include "fast_allocators/internal/slab_meta_heap.h" // allocate, deallocate, unit, max_bytes

namespace fast_alloc::slab_meta
{

namespace detail
{

/// @brief A freed object, while it waits on a list.
struct FreeNode
{
    FreeNode* next       = nullptr; ///< The next freed object of the same batch.
    FreeNode* next_batch = nullptr; ///< In the depot, a batch's first object: the next batch.
};
static_assert(sizeof(FreeNode) <= unit, "a freed object must hold its links");

/// @brief A thread's freed objects of one size: the batch being filled or
///        emptied, and a full one. Two, so that a thread freeing and allocating
///        around a batch's end does not go to the depot each time.
struct FreeList
{
    FreeNode*   head  = nullptr; ///< The current batch.
    FreeNode*   spare = nullptr; ///< A full batch, or null.
    std::size_t count = 0;       ///< Objects at #head, at most batch_objects().
};

/// @brief One list per size: #unit, 2 #unit, ... #max_bytes.
inline constexpr std::size_t n_sizes = max_bytes / unit;

/// @brief A thread's state, at the start of its first chunk.
struct ThreadCache
{
    std::byte*                    cur = nullptr;         ///< Next free byte of the current chunk.
    std::byte*                    end = nullptr;         ///< End of the current chunk.
    std::array<FreeList, n_sizes> free_lists{};          ///< Freed objects, by size.
    ThreadCache*                  next_orphan = nullptr; ///< The next cache waiting for a thread.
};

/// @brief The caches of the threads that exited, until a new thread takes one.
/// @details Trivially destructible, never destroyed: a thread may exit after
///          the static destructors. The lock is held for a few instructions,
///          at a thread's first use and at its exit only. A mutex, not a spin
///          lock: with more threads than cores (or under ThreadSanitizer) a
///          holder that loses the processor left the others spinning on it,
///          and a run of std_thread_validation hung that way.
struct OrphanCaches
{
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER; ///< Guards #head.
    ThreadCache*    head = nullptr;                   ///< The most recently left cache.

    /// @brief Leave @p cache for the next thread.
    void push(ThreadCache* cache) noexcept
    {
        (void)::pthread_mutex_lock(&lock); // cannot fail: a default mutex, never locked twice by a thread
        cache->next_orphan = head;
        head               = cache;
        (void)::pthread_mutex_unlock(&lock);
    }

    /// @brief Take a cache a thread left; null when there is none.
    [[nodiscard]] ThreadCache* pop() noexcept
    {
        (void)::pthread_mutex_lock(&lock); // cannot fail: a default mutex, never locked twice by a thread
        ThreadCache* const cache = head;
        if (cache != nullptr)
        {
            head               = cache->next_orphan;
            cache->next_orphan = nullptr;
        }
        (void)::pthread_mutex_unlock(&lock);
        return cache;
    }
};

inline constinit OrphanCaches orphan_caches{};

/// @brief The full batches the threads had no room for, by size.
/// @details Trivially destructible and behind a mutex, as OrphanCaches. The lock
///          is taken once per batch, and by an allocation only when a batch is
///          seen there.
struct Depot
{
    pthread_mutex_t                             lock = PTHREAD_MUTEX_INITIALIZER; ///< Guards the lists.
    std::array<std::atomic<FreeNode*>, n_sizes> heads{};                          ///< First batch of each size.

    /// @brief Leave @p batch, full, of size index @p idx.
    void push(std::size_t idx, FreeNode* batch) noexcept
    {
        (void)::pthread_mutex_lock(&lock); // cannot fail: a default mutex, never locked twice by a thread
        batch->next_batch = heads[idx].load(std::memory_order_relaxed);
        heads[idx].store(batch, std::memory_order_relaxed);
        (void)::pthread_mutex_unlock(&lock);
    }

    /// @brief Take a batch of size index @p idx; null when there is none (or when
    ///        one just left is not seen yet: new objects are cut instead).
    [[nodiscard]] FreeNode* pop(std::size_t idx) noexcept
    {
        if (heads[idx].load(std::memory_order_relaxed) == nullptr)
        {
            return nullptr;
        }
        (void)::pthread_mutex_lock(&lock); // cannot fail: a default mutex, never locked twice by a thread
        FreeNode* const batch = heads[idx].load(std::memory_order_relaxed);
        if (batch != nullptr)
        {
            heads[idx].store(batch->next_batch, std::memory_order_relaxed);
        }
        (void)::pthread_mutex_unlock(&lock);
        return batch;
    }
};

inline constinit Depot depot{};

/// @brief Chunks mapped so far, by every thread.
inline constinit std::atomic<std::size_t> n_chunks_mapped{0};

/// @brief This thread's cache; null until its first allocation or free.
///        Trivially destructible on purpose (see the file comment).
inline thread_local constinit ThreadCache* tls_cache = nullptr;

/// @brief A thread exits: its cache, with its lists and the rest of its chunk,
///        waits for the next thread. The destructor of exit_key().
extern "C" inline void fast_alloc_slab_meta_thread_exit(void* cache) noexcept
{
    tls_cache = nullptr; // a later destructor of this thread starts again
    orphan_caches.push(static_cast<ThreadCache*>(cache));
}

/// @brief The key whose destructor runs at a thread's exit.
struct ExitKey
{
    pthread_key_t key{};         ///< The key, when #valid.
    bool          valid = false; ///< pthread_key_create() succeeded.
};

/// @brief The process's exit key, created at the first cache. Without one
///        (no key left) a thread's cache is left behind when it exits.
[[nodiscard]] inline const ExitKey& exit_key() noexcept
{
    static const ExitKey made = []() noexcept
    {
        ExitKey out;
        out.valid = ::pthread_key_create(&out.key, &fast_alloc_slab_meta_thread_exit) == 0;
        return out;
    }();
    return made;
}

/// @brief @p bytes rounded up to #unit; 0 counts as 1.
[[nodiscard]] constexpr std::size_t rounded(std::size_t bytes) noexcept
{
    return (bytes == 0 ? unit : (bytes + unit - 1) / unit * unit);
}

/// @brief A fresh chunk of #chunk_bytes: zeroed, as anonymous memory is. Null,
///        with errno set, when it cannot be mapped.
[[nodiscard]] inline std::byte* map_chunk() noexcept
{
    void* const base =
        ::mmap(nullptr, chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED)
    {
        return nullptr;
    }
    n_chunks_mapped.fetch_add(1, std::memory_order_relaxed);
    return static_cast<std::byte*>(base);
}

/// @brief allocate() has no memory for a new chunk: report it and abort.
/// @param err errno as mmap() left it.
[[noreturn]] inline void chunk_refused(int err) noexcept
{
    FAST_ALLOC_FATAL("slab metadata: mmap of {} bytes failed ({}); {} chunk(s) mapped before", chunk_bytes,
                     std::strerror(err), n_chunks_mapped.load(std::memory_order_relaxed));
}

/// @brief This thread's cache on first use: the one an exited thread left,
///        or a new one at the start of a first chunk. Null, with errno set,
///        when that chunk cannot be mapped.
[[nodiscard]] inline ThreadCache* thread_cache() noexcept
{
    if (tls_cache == nullptr) [[unlikely]]
    {
        ThreadCache* cache = orphan_caches.pop();
        if (cache == nullptr)
        {
            std::byte* const chunk = map_chunk();
            if (chunk == nullptr)
            {
                return nullptr;
            }
            cache      = new (chunk) ThreadCache{};
            cache->cur = chunk + rounded(sizeof(ThreadCache));
            cache->end = chunk + chunk_bytes;
        }
        tls_cache = cache;
        if (const ExitKey& exit = exit_key(); exit.valid)
        {
            // A failure (no memory for the key's slot) only leaves this
            // cache behind when the thread exits.
            (void)::pthread_setspecific(exit.key, cache);
        }
    }
    return tls_cache;
}

} // namespace detail

inline std::size_t chunks_mapped() noexcept
{
    return detail::n_chunks_mapped.load(std::memory_order_relaxed);
}

inline void* allocate(std::size_t bytes) noexcept
{
    // Tested before rounding: a request near SIZE_MAX would round to 0.
    if (use_global || bytes > max_bytes) [[unlikely]]
    {
        void* const object = ::operator new(bytes, std::align_val_t{unit}, std::nothrow);
        if (object == nullptr)
        {
            FAST_ALLOC_FATAL("slab metadata: allocation of {} bytes failed", bytes);
        }
        std::memset(object, 0, bytes); // allocate() promises zeroed memory
        return object;
    }
    detail::ThreadCache* const own = detail::thread_cache();
    if (own == nullptr) [[unlikely]]
    {
        detail::chunk_refused(errno);
    }
    detail::ThreadCache& cache = *own;
    const std::size_t    size  = detail::rounded(bytes);
    const std::size_t    idx   = (size / unit) - 1;
    detail::FreeList&    list  = cache.free_lists[idx];
    if (list.head == nullptr)
    {
        // The spare batch, else one another thread had too many of.
        list.head  = list.spare != nullptr ? list.spare : detail::depot.pop(idx);
        list.spare = nullptr;
        list.count = list.head != nullptr ? batch_objects(size) : 0;
    }
    if (detail::FreeNode* const node = list.head; node != nullptr)
    {
        list.head = node->next;
        --list.count;
        std::memset(static_cast<void*>(node), 0, size); // allocate() promises zeroed memory
        return node;
    }
    if (static_cast<std::size_t>(cache.end - cache.cur) < size)
    {
        // The rest of the old chunk is left unused: under #max_bytes, and
        // never touched, so never resident.
        std::byte* const chunk = detail::map_chunk();
        if (chunk == nullptr) [[unlikely]]
        {
            detail::chunk_refused(errno);
        }
        cache.cur = chunk;
        cache.end = chunk + chunk_bytes;
    }
    void* const object = cache.cur;
    cache.cur += size;
    return object;
}

inline void deallocate(void* ptr, std::size_t bytes) noexcept
{
    if (ptr == nullptr)
    {
        return;
    }
    if (use_global || bytes > max_bytes) [[unlikely]] // as allocate(): before rounding
    {
        // Clang before 19 (AOCC 5) leaves sized deallocation off by default,
        // and libstdc++ then does not declare the sized overloads.
#if defined(__cpp_sized_deallocation)
        ::operator delete(ptr, bytes, std::align_val_t{unit});
#else
        ::operator delete(ptr, std::align_val_t{unit});
#endif
        return;
    }
    detail::ThreadCache* cache = detail::tls_cache;
    if (cache == nullptr) [[unlikely]]
    {
        cache = detail::thread_cache();
        if (cache == nullptr)
        {
            return; // no chunk for this thread's lists: the object stays unused
        }
    }
    const std::size_t size = detail::rounded(bytes);
    const std::size_t idx  = (size / unit) - 1;
    detail::FreeList& list = cache->free_lists[idx];
    if (list.count == batch_objects(size))
    {
        if (list.spare != nullptr)
        {
            detail::depot.push(idx, list.spare);
        }
        list.spare = list.head;
        list.head  = nullptr;
        list.count = 0;
    }
    list.head = new (ptr) detail::FreeNode{list.head, nullptr};
    ++list.count;
}

} // namespace fast_alloc::slab_meta
