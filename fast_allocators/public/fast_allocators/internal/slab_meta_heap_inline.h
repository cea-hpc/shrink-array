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

#include <sys/mman.h> // mmap
#include <array>      // std::array (the free lists)
#include <cstddef>    // std::size_t, std::byte
#include <cstring>    // std::memset
#include <new>        // std::bad_alloc, std::align_val_t, placement new

#include "fast_allocators/internal/slab_meta_heap.h" // allocate, deallocate, unit, max_bytes

namespace fast_alloc::slab_meta
{

namespace detail
{

/// @brief A freed object, while it waits on a list.
struct FreeNode
{
    FreeNode* next; ///< The next freed object of the same size.
};

/// @brief One list per size: #unit, 2 #unit, ... #max_bytes.
inline constexpr std::size_t n_sizes = max_bytes / unit;

/// @brief A thread's state, at the start of its first chunk.
struct ThreadCache
{
    std::byte*                     cur = nullptr; ///< Next free byte of the current chunk.
    std::byte*                     end = nullptr; ///< End of the current chunk.
    std::array<FreeNode*, n_sizes> free_lists{};  ///< Freed objects, by size.
};

/// @brief This thread's cache; null until its first allocation or free.
///        Trivially destructible on purpose (see the file comment).
inline thread_local constinit ThreadCache* tls_cache = nullptr;

/// @brief @p bytes rounded up to #unit; 0 counts as 1.
[[nodiscard]] constexpr std::size_t rounded(std::size_t bytes) noexcept
{
    return (bytes == 0 ? unit : (bytes + unit - 1) / unit * unit);
}

/// @brief A fresh chunk of #chunk_bytes: zeroed, as anonymous memory is.
[[nodiscard]] inline std::byte* map_chunk()
{
    void* const base =
        ::mmap(nullptr, chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED)
    {
        throw std::bad_alloc();
    }
    return static_cast<std::byte*>(base);
}

/// @brief This thread's cache, made in a first chunk on first use.
[[nodiscard]] inline ThreadCache& thread_cache()
{
    if (tls_cache == nullptr) [[unlikely]]
    {
        std::byte* const chunk = map_chunk();
        auto* const      cache = new (chunk) ThreadCache{};
        cache->cur             = chunk + rounded(sizeof(ThreadCache));
        cache->end             = chunk + chunk_bytes;
        tls_cache              = cache;
    }
    return *tls_cache;
}

} // namespace detail

inline void* allocate(std::size_t bytes)
{
    // Tested before rounding: a request near SIZE_MAX would round to 0.
    if (use_global || bytes > max_bytes) [[unlikely]]
    {
        void* const object = ::operator new(bytes, std::align_val_t{unit});
        std::memset(object, 0, bytes); // allocate() promises zeroed memory
        return object;
    }
    const std::size_t    size  = detail::rounded(bytes);
    detail::ThreadCache& cache = detail::thread_cache();
    if (detail::FreeNode*& head = cache.free_lists[(size / unit) - 1]; head != nullptr)
    {
        detail::FreeNode* const node = head;
        head                         = node->next;
        std::memset(static_cast<void*>(node), 0, size); // allocate() promises zeroed memory
        return node;
    }
    if (static_cast<std::size_t>(cache.end - cache.cur) < size)
    {
        // The rest of the old chunk is left unused: under #max_bytes, and
        // never touched, so never resident.
        cache.cur = detail::map_chunk();
        cache.end = cache.cur + chunk_bytes;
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
        try
        {
            cache = &detail::thread_cache();
        }
        catch (...)
        {
            return; // no chunk for this thread's lists: the object stays unused
        }
    }
    detail::FreeNode*& head = cache->free_lists[(detail::rounded(bytes) / unit) - 1];
    head                    = new (ptr) detail::FreeNode{head};
}

} // namespace fast_alloc::slab_meta
