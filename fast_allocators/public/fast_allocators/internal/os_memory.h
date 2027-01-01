/*
 * Copyright 2026-2027 CEA (www.cea.fr)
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
 * @file os_memory.h
 * @brief The virtual memory calls of the library, named by what they are for:
 *        the only file that calls mmap, mprotect, madvise, munmap, msync and
 *        mincore.
 *
 * Windows has its own version of the functions (os_memory_windows.h). What another
 * system has to keep, and what is not obvious there:
 *
 * - discard_pages() gives the memory back but KEEPS the addresses: a concurrent
 *   read of the range never faults (it gets the old bytes or zeros), and the
 *   next access finds zeros. The optimistic reads (chunk's read_reclaim.h) rest
 *   on the first point. On Windows MEM_DECOMMIT breaks it (a read faults), and
 *   MEM_RESET or DiscardVirtualMemory give no zeros.
 * - reserve_pages(Access::read_write) can be written at once, page by page,
 *   without a separate commit, and only the pages written take memory. On Windows
 *   all of it counts at once: a large range that fills up slowly goes through
 *   reserve_growing_pages() and commit_pages().
 * - unmap_pages() takes any whole pages of a mapping, not only all of it:
 *   FixedGeometrySlab trims a mapping to an aligned block.
 *
 * A failure is returned, with errno set: the message, or the choice to go on,
 * is the caller's. Standard library and POSIX only: chunk's std-alloc build
 * installs it (chunk/CMakeLists.txt).
 */

#include <algorithm> // std::min
#include <array>     // std::array (resident_bytes)
#include <cstddef>   // std::size_t, std::byte
#include <cstdint>   // std::uint8_t
#ifndef _WIN32
    #include <sys/mman.h> // mmap, mprotect, madvise, munmap, msync, mincore
    #include <unistd.h>   // sysconf(_SC_PAGESIZE)
#endif

#include "fast_allocators/internal/raw_memory.h" // address_bits

namespace fast_alloc::os
{

/// @brief What a page allows.
enum class Access : std::uint8_t
{
    none,      ///< any access faults
    read,      ///< a write faults
    read_write ///< both
};

} // namespace fast_alloc::os

#ifdef _WIN32
    #include "fast_allocators/internal/os_memory_windows.h" // the functions, on Windows
#else
namespace fast_alloc::os
{

/// @brief The system page size, read once; never 0.
[[nodiscard]] inline std::size_t page_size() noexcept
{
    static const std::size_t page = []() noexcept
    {
        const long size = ::sysconf(_SC_PAGESIZE); // long: sysconf's result
        return size > 0 ? static_cast<std::size_t>(size) : std::size_t{4096};
    }();
    return page;
}

namespace detail
{
/// @brief The PROT_* bits of @p access.
[[nodiscard]] constexpr int protection(Access access) noexcept
{
    switch (access)
    {
        case Access::none:
            return PROT_NONE;
        case Access::read:
            return PROT_READ;
        case Access::read_write:
            break;
    }
    return PROT_READ | PROT_WRITE;
}

    /// @brief The flag of a mapping without a file, whose pages are zeros (mmap(2)).
    #ifdef MAP_ANONYMOUS
inline constexpr int anonymous = MAP_ANONYMOUS;
    #else
inline constexpr int anonymous = MAP_ANON; // the older BSD spelling
    #endif

/// @brief A private anonymous mapping; null, with errno set, on a failure.
[[nodiscard]] inline void* map(std::size_t bytes, Access access, int more_flags) noexcept
{
    void* const ptr = ::mmap(nullptr, bytes, protection(access), MAP_PRIVATE | anonymous | more_flags, -1, 0);
    return ptr == MAP_FAILED ? nullptr : ptr;
}
} // namespace detail

/// @brief Map @p bytes of zeroed memory, readable and writable, for use now.
/// @details The pages are placed (NUMA) by their first write.
/// @return The page-aligned mapping; null, with errno set, on a failure.
[[nodiscard]] inline void* map_pages(std::size_t bytes) noexcept
{
    return detail::map(bytes, Access::read_write, 0);
}

/// @brief Reserve @p bytes of address space, most of which may never be used:
///        not counted against the system's memory (MAP_NORESERVE).
/// @return The page-aligned range, zeros where @p access allows a read; null,
///         with errno set, on a failure.
[[nodiscard]] inline void* reserve_pages(std::size_t bytes, Access access) noexcept
{
    return detail::map(bytes, access, MAP_NORESERVE);
}

/// @brief reserve_pages() for a range that grows: commit_pages() opens each part
///        before its first use, so that Windows counts the parts opened alone.
/// @return As reserve_pages().
[[nodiscard]] inline void* reserve_growing_pages(std::size_t bytes, Access access) noexcept
{
    return reserve_pages(bytes, access);
}

/// @brief Open the pages of [@p ptr, @p ptr + @p bytes), a part of a
///        reserve_growing_pages() range, for @p access (the one of the
///        reservation). Pages already open keep their contents.
/// @return false, with errno set, when the system has no memory for them. Here
///         always true: the pages take memory at their first write.
[[nodiscard]] inline bool commit_pages(void* /*ptr*/, std::size_t /*bytes*/, Access /*access*/) noexcept
{
    return true;
}

/// @brief Change what the whole pages [@p ptr, @p ptr + @p bytes) allow.
/// @return false, with errno set, on a failure.
[[nodiscard]] inline bool protect_pages(void* ptr, std::size_t bytes, Access access) noexcept
{
    return ::mprotect(ptr, bytes, detail::protection(access)) == 0;
}

/// @brief Give the memory of whole pages back and keep their addresses (see
///        the file comment for what a reader may count on).
/// @return false on a failure: the pages kept their memory and their contents.
///         Often ignored: it costs memory, not a wrong value.
inline bool discard_pages(void* ptr, std::size_t bytes) noexcept
{
    return ::madvise(ptr, bytes, MADV_DONTNEED) == 0;
}

/// @brief Unmap whole pages, all of a mapping or a part of it.
/// @return false, with errno set, on a failure: they stay mapped.
inline bool unmap_pages(void* ptr, std::size_t bytes) noexcept
{
    return ::munmap(ptr, bytes) == 0;
}

/// @brief Is the page of @p ptr mapped? Never faults (debug probes).
[[nodiscard]] inline bool is_mapped(const void* ptr) noexcept
{
    // msync(MS_ASYNC) only reads the VMA table: 0 = mapped, -1/ENOMEM = not.
    // The page's base by pointer arithmetic, not an int -> pointer cast
    // (performance-no-int-to-ptr).
    const void* const base = static_cast<const std::byte*>(ptr) - (address_bits(ptr) & (page_size() - 1));
    return ::msync(const_cast<void*>(base), 1, MS_ASYNC) == 0; // NOSONAR(cpp:S859)
}

/// @brief Bytes of the pages [@p ptr, @p ptr + @p bytes) in memory right now;
///        a part the system cannot answer for counts for 0.
/// @details No allocation: a window of pages at a time, on the stack.
[[nodiscard]] inline std::size_t resident_bytes(void* ptr, std::size_t bytes) noexcept
{
    const std::size_t               page = page_size();
    std::array<unsigned char, 4096> states{};
    const std::size_t               window = states.size() * page;
    auto* const                     base   = static_cast<std::byte*>(ptr);
    std::size_t                     res    = 0;
    for (std::size_t off = 0; off < bytes; off += window)
    {
        const std::size_t len = std::min(bytes - off, window);
        if (::mincore(base + off, len, states.data()) != 0)
        {
            continue;
        }
        const std::size_t pages = (len + page - 1) / page;
        for (std::size_t i = 0; i < pages; ++i)
        {
            res += (states[i] & 1u) != 0u ? page : 0;
        }
    }
    return res;
}

} // namespace fast_alloc::os
#endif

namespace fast_alloc::os
{

/// @brief @p bytes rounded up to whole pages.
[[nodiscard]] inline std::size_t round_up_to_pages(std::size_t bytes) noexcept
{
    const std::size_t page = page_size();
    return (bytes + page - 1) / page * page;
}

} // namespace fast_alloc::os
