/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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

/**
 * @file svalloc.h
 * @brief Checked malloc / calloc / free, plain and aligned on fast_alloc::alignment.
 *
 * Shared with the chunk library, which includes it from here: a std-alloc
 * build, which has no fast_allocators library, still has fast_allocators'
 * headers on chunk's include path for this one, singleton.h, log_core.h,
 * fatal.h, raw_memory.h and the threading backend (see chunk/CMakeLists.txt).
 *
 * Each allocation asserts a non-zero count (debug builds). An allocation that
 * fails -- or whose byte count would overflow size_t -- prints what was asked
 * and aborts, in EVERY build (the library's policy). Callers never see null,
 * and none of them tests for it.
 *
 * posix_memalign writes into a real `void*` here. Do not pass it
 * `(void**)&var` with `var` a `type*`: that breaks strict aliasing, and under
 * -O2 gcc may then use a stale `var` (heap corruption invisible to ASan/TSan).
 */
#pragma once

#include <cassert> // assert (the non-zero counts)
#include <cerrno>  // errno, ENOMEM: the failure message
#include <cstddef> // std::size_t
#include <cstdint> // SIZE_MAX
#include <cstdlib> // std::malloc, std::calloc, std::free
#include <cstring> // std::memset, std::strerror

#ifdef _WIN32
    #include <malloc.h> // _aligned_malloc, _aligned_free
#else
    #include <stdlib.h> // posix_memalign (POSIX: <cstdlib> need not declare it)
#endif

#include "fast_allocators/internal/abi_settings.h" // FAST_ALLOC_SIMD_SZ
#include "fast_allocators/internal/fatal.h"        // FAST_ALLOC_FATAL (out_of_memory)

namespace fast_alloc
{

/// @brief The alignment of the aligned allocations and of the aligned bucket
///        ladder: FAST_ALLOC_SIMD_SZ bytes (a build may define FAST_ALLOC_SIMD_SZ itself).
inline constexpr std::size_t alignment = FAST_ALLOC_SIMD_SZ;

/**
 * @brief Report a failed allocation and stop -- the library's policy on
 *        allocation failure, in every build.
 * @param what  the allocating function, for the message
 * @param count elements requested
 * @param elem  bytes per element
 * @param err   the error (errno, or posix_memalign's result); 0 when count * elem
 *              overflows size_t
 */
[[noreturn]] [[gnu::cold]] [[gnu::noinline]] inline void
out_of_memory(const char* what, std::size_t count, std::size_t elem, int err) noexcept
{
    if (err != 0)
    {
        FAST_ALLOC_FATAL("{}: allocation of {} x {} bytes failed ({})", what, count, elem, std::strerror(err));
    }
    FAST_ALLOC_FATAL("{}: {} x {} bytes overflows size_t", what, count, elem);
}

/// @brief @p count * @p elem, or out_of_memory() when the product overflows.
[[nodiscard]] inline std::size_t checked_bytes(const char* what, std::size_t count, std::size_t elem) noexcept
{
    if (elem != 0 && count > SIZE_MAX / elem) [[unlikely]]
    {
        out_of_memory(what, count, elem, 0);
    }
    return count * elem;
}

namespace detail
{
// Windows frees an aligned block with its own function, and the library frees every
// block with one: all of them are "aligned" blocks there.
#ifdef _WIN32
/// @brief malloc(), for release().
[[nodiscard]] inline void* acquire(std::size_t bytes) noexcept
{
    return ::_aligned_malloc(bytes, alignof(std::max_align_t));
}

/// @brief calloc(), for release(). @p count * @p elem must not overflow.
[[nodiscard]] inline void* acquire_zeroed(std::size_t count, std::size_t elem) noexcept
{
    void* const ptr = acquire(count * elem);
    if (ptr != nullptr)
    {
        std::memset(ptr, 0, count * elem);
    }
    return ptr;
}

/// @brief posix_memalign(), for release().
[[nodiscard]] inline int acquire_aligned(void** out, std::size_t align, std::size_t bytes) noexcept
{
    *out = ::_aligned_malloc(bytes, align);
    return *out == nullptr && bytes != 0 ? ENOMEM : 0;
}

/// @brief free().
inline void release(void* ptr) noexcept
{
    ::_aligned_free(ptr);
}
#else
/// @brief malloc(), for release().
[[nodiscard]] inline void* acquire(std::size_t bytes) noexcept
{
    return std::malloc(bytes);
}

/// @brief calloc(), for release(). @p count * @p elem must not overflow.
[[nodiscard]] inline void* acquire_zeroed(std::size_t count, std::size_t elem) noexcept
{
    return std::calloc(count, elem);
}

/// @brief posix_memalign(), for release().
[[nodiscard]] inline int acquire_aligned(void** out, std::size_t align, std::size_t bytes) noexcept
{
    return ::posix_memalign(out, align, bytes);
}

/// @brief free().
inline void release(void* ptr) noexcept
{
    std::free(ptr);
}
#endif

/// @brief The alignment of a buffer of T: #alignment, or T's own when it asks for more.
template <typename T>
inline constexpr std::size_t buffer_alignment = alignof(T) > alignment ? alignof(T) : alignment;

/// @brief @p count elements of @p elem bytes aligned on @p align (a power of two, at least
///        a pointer's size); never null for a non-zero size (out_of_memory() otherwise).
[[nodiscard]] inline void*
aligned_or_die(const char* what, std::size_t count, std::size_t elem, std::size_t align) noexcept
{
    const std::size_t bytes = checked_bytes(what, count, elem);
    void*             ptr   = nullptr; // the only object posix_memalign may legally write
    if (const int rc = acquire_aligned(&ptr, align, bytes); rc != 0 || (ptr == nullptr && bytes != 0)) [[unlikely]]
    {
        out_of_memory(what, count, elem, rc != 0 ? rc : ENOMEM);
    }
    return ptr;
}

/// @brief Abort with the message when malloc/calloc returned null for a
///        non-zero size.
inline void check_malloc(const void* ptr, const char* what, std::size_t count, std::size_t elem) noexcept
{
    if (ptr == nullptr && count != 0 && elem != 0) [[unlikely]]
    {
        out_of_memory(what, count, elem, errno != 0 ? errno : ENOMEM);
    }
}
} // namespace detail

/// @brief @p count elements of T, uninitialised, aligned on fast_alloc::alignment, or on
///        alignof(T) when it is larger.
///        Release with svfree_align(). Never null: aborts on failure.
template <typename T>
[[nodiscard]] T* svalloc_align(std::size_t count) noexcept
{
    assert(count != 0);
    return static_cast<T*>(
        fast_alloc::detail::aligned_or_die("svalloc_align", count, sizeof(T), detail::buffer_alignment<T>));
}

/// @brief svalloc_align(), every byte zero. The fill is a raw memset: every T
///        used here is zero-initialisable through all-bits-zero.
template <typename T>
[[nodiscard]] T* svcalloc_align(std::size_t count) noexcept
{
    assert(count != 0);
    void* const ptr =
        fast_alloc::detail::aligned_or_die("svcalloc_align", count, sizeof(T), detail::buffer_alignment<T>);
    std::memset(ptr, 0, count * sizeof(T)); // count * sizeof(T) checked by aligned_or_die
    return static_cast<T*>(ptr);
}

/// @brief Release a buffer from svalloc_align() / svcalloc_align().
inline void svfree_align(const void* ptr) noexcept
{
    assert(ptr != nullptr);
    detail::release(const_cast<void*>(ptr)); // NOSONAR(cpp:S859)
}

/// @brief @p count elements of T, uninitialised (malloc). Release with svfree().
///        Never null: aborts on failure.
template <typename T>
[[nodiscard]] T* svalloc(std::size_t count) noexcept
{
    assert(count != 0);
    void* const ptr = fast_alloc::detail::acquire(fast_alloc::checked_bytes("svalloc", count, sizeof(T)));
    fast_alloc::detail::check_malloc(ptr, "svalloc", count, sizeof(T));
    return static_cast<T*>(ptr);
}

/// @brief @p count elements of T, zeroed (calloc). Release with svfree().
///        Never null: aborts on failure.
template <typename T>
[[nodiscard]] T* svcalloc(std::size_t count) noexcept
{
    assert(count != 0);
    (void)fast_alloc::checked_bytes("svcalloc", count, sizeof(T)); // the overflow message, before calloc's null
    void* const ptr = fast_alloc::detail::acquire_zeroed(count, sizeof(T));
    fast_alloc::detail::check_malloc(ptr, "svcalloc", count, sizeof(T));
    return static_cast<T*>(ptr);
}

/// @brief Release a buffer from svalloc() / svcalloc().
inline void svfree(const void* ptr) noexcept
{
    assert(ptr != nullptr);
    detail::release(const_cast<void*>(ptr)); // NOSONAR(cpp:S859)
}

} // namespace fast_alloc
