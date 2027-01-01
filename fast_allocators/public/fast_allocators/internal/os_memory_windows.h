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
 * @file os_memory_windows.h
 * @brief os_memory.h's functions on Windows. Included by it, never directly.
 *
 * What differs from the POSIX version:
 *
 * - Memory is committed at the mapping, not at the first write: Windows counts
 *   all of it against its commit limit at once, but a page takes physical memory
 *   only when written. Access::none reserves addresses only; protect_pages()
 *   commits them.
 * - discard_pages() decommits the pages and commits them again, which gives the
 *   memory back and leaves zeros. A read BETWEEN the two faults: the optimistic
 *   reads must stay off here (chunk's config.h).
 * - A mapping is released whole or not at all: unmap_pages() of a part decommits
 *   it, and the addresses are released with the last committed page.
 */

#include <algorithm> // std::min
#include <array>     // std::array (resident_bytes)
#include <cerrno>    // errno, ENOMEM
#include <cstddef>   // std::size_t, std::byte
#include <cstdlib>   // std::abort
#include <io.h>      // _write (discard_pages, out of memory)

#include "fast_allocators/internal/os_windows.h" // VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery

#include <psapi.h> // QueryWorkingSetEx

namespace fast_alloc::os
{

/// @brief The system page size, read once; never 0.
[[nodiscard]] inline std::size_t page_size() noexcept
{
    static const std::size_t page = []() noexcept
    {
        SYSTEM_INFO info{};
        ::GetSystemInfo(&info);
        return static_cast<std::size_t>(info.dwPageSize);
    }();
    return page;
}

namespace detail
{
/// @brief The PAGE_* value of @p access.
[[nodiscard]] constexpr DWORD protection(Access access) noexcept
{
    switch (access)
    {
        case Access::none:
            return PAGE_NOACCESS;
        case Access::read:
            return PAGE_READONLY;
        case Access::read_write:
            break;
    }
    return PAGE_READWRITE;
}

/// @brief @p ok, with errno set when false (every failure here is a lack of memory or of addresses).
[[nodiscard]] inline bool checked(bool ok) noexcept
{
    if (!ok)
    {
        errno = ENOMEM;
    }
    return ok;
}

/// @brief Call @p body(begin, length, info) for each run of pages of
///        [@p ptr, @p ptr + @p bytes) in one state; stops, false, at the first false.
template <typename Body>
[[nodiscard]] bool for_each_region(void* ptr, std::size_t bytes, const Body& body) noexcept
{
    auto*            cursor = static_cast<std::byte*>(ptr);
    std::byte* const end    = cursor + bytes;
    while (cursor < end)
    {
        MEMORY_BASIC_INFORMATION info{};
        if (::VirtualQuery(cursor, &info, sizeof(info)) == 0)
        {
            return false;
        }
        std::byte* const  region_end = static_cast<std::byte*>(info.BaseAddress) + info.RegionSize;
        const std::size_t length     = static_cast<std::size_t>(std::min(region_end, end) - cursor);
        if (!body(cursor, length, info))
        {
            return false;
        }
        cursor += length;
    }
    return true;
}
} // namespace detail

/// @brief Map @p bytes of zeroed memory, readable and writable, for use now.
/// @return The page-aligned mapping; null, with errno set, on a failure.
[[nodiscard]] inline void* map_pages(std::size_t bytes) noexcept
{
    void* const ptr = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    (void)detail::checked(ptr != nullptr);
    return ptr;
}

/// @brief Reserve @p bytes of address space, most of which may never be used.
/// @details Access::none is not counted against the system's memory; the others are
///          (the file comment).
/// @return The page-aligned range, zeros where @p access allows a read; null,
///         with errno set, on a failure.
[[nodiscard]] inline void* reserve_pages(std::size_t bytes, Access access) noexcept
{
    const DWORD how = access == Access::none ? MEM_RESERVE : (MEM_RESERVE | MEM_COMMIT);
    void* const ptr = ::VirtualAlloc(nullptr, bytes, how, detail::protection(access));
    (void)detail::checked(ptr != nullptr);
    return ptr;
}

/// @brief Reserve the addresses of a range that grows: commit_pages() opens each part
///        before its first use, and only the parts opened count against the system's memory.
/// @return The page-aligned range, no page of it usable yet; null, with errno set, on a failure.
[[nodiscard]] inline void* reserve_growing_pages(std::size_t bytes, Access /*access*/) noexcept
{
    return reserve_pages(bytes, Access::none);
}

/// @brief Open the pages of [@p ptr, @p ptr + @p bytes), a part of a
///        reserve_growing_pages() range, for @p access. Pages already open keep their contents.
/// @return false, with errno set, when the system has no memory for them.
[[nodiscard]] inline bool commit_pages(void* ptr, std::size_t bytes, Access access) noexcept
{
    return detail::checked(::VirtualAlloc(ptr, bytes, MEM_COMMIT, detail::protection(access)) != nullptr);
}

/// @brief Change what the whole pages [@p ptr, @p ptr + @p bytes) allow, committing those only reserved.
/// @return false, with errno set, on a failure.
[[nodiscard]] inline bool protect_pages(void* ptr, std::size_t bytes, Access access) noexcept
{
    return detail::checked(detail::for_each_region(
        ptr, bytes,
        [access](void* begin, std::size_t length, const MEMORY_BASIC_INFORMATION& info) noexcept
        {
            if (info.State == MEM_RESERVE)
            {
                return access == Access::none ||
                       ::VirtualAlloc(begin, length, MEM_COMMIT, detail::protection(access)) != nullptr;
            }
            DWORD before = 0;
            return ::VirtualProtect(begin, length, detail::protection(access), &before) != 0;
        }));
}

/// @brief Give the memory of whole pages back and keep their addresses, which
///        then read as zeros (the file comment: not under a concurrent read).
/// @return false on a failure: the pages kept their memory and their contents.
///         Often ignored: it costs memory, not a wrong value.
inline bool discard_pages(void* ptr, std::size_t bytes) noexcept
{
    return detail::for_each_region(ptr, bytes,
                                   [](void* begin, std::size_t length, const MEMORY_BASIC_INFORMATION& info) noexcept
                                   {
                                       if (info.State != MEM_COMMIT)
                                       {
                                           return true; // no memory to give back
                                       }
                                       if (::VirtualFree(begin, length, MEM_DECOMMIT) == 0)
                                       {
                                           return false;
                                       }
                                       if (::VirtualAlloc(begin, length, MEM_COMMIT, info.Protect) == nullptr)
                                       {
                                           // Another process took the memory in between: the pages are gone, and the
                                           // next access would fault without a word.
                                           static constexpr char text[] =
                                               "fast_allocators: no memory to commit a discarded page again\n";
                                           (void)::_write(2, text, sizeof(text) - 1);
                                           std::abort();
                                       }
                                       return true;
                                   });
}

/// @brief Unmap whole pages, all of a mapping or a part of it.
/// @details A range reserved with Access::none must be unmapped in one call: its pages not
///          committed yet cannot be told from pages unmapped before.
/// @return false, with errno set, on a failure: they stay mapped.
inline bool unmap_pages(void* ptr, std::size_t bytes) noexcept
{
    MEMORY_BASIC_INFORMATION info{};
    if (!detail::checked(::VirtualQuery(ptr, &info, sizeof(info)) != 0 && info.State != MEM_FREE))
    {
        return false;
    }
    void* const mapping = info.AllocationBase;
    if (info.State == MEM_COMMIT && !detail::checked(::VirtualFree(ptr, bytes, MEM_DECOMMIT) != 0))
    {
        return false;
    }
    // The addresses go with the last committed page of the mapping.
    auto* cursor = static_cast<std::byte*>(mapping);
    while (::VirtualQuery(cursor, &info, sizeof(info)) != 0 && info.AllocationBase == mapping && info.State != MEM_FREE)
    {
        if (info.State == MEM_COMMIT)
        {
            return true;
        }
        cursor += info.RegionSize;
    }
    return detail::checked(::VirtualFree(mapping, 0, MEM_RELEASE) != 0);
}

/// @brief Is the page of @p ptr mapped? Never faults (debug probes).
[[nodiscard]] inline bool is_mapped(const void* ptr) noexcept
{
    MEMORY_BASIC_INFORMATION info{};
    return ::VirtualQuery(ptr, &info, sizeof(info)) != 0 && info.State == MEM_COMMIT;
}

/// @brief Bytes of the pages [@p ptr, @p ptr + @p bytes) in memory right now;
///        a part the system cannot answer for counts for 0.
/// @details No allocation: a window of pages at a time, on the stack.
[[nodiscard]] inline std::size_t resident_bytes(void* ptr, std::size_t bytes) noexcept
{
    const std::size_t                                 page = page_size();
    std::array<PSAPI_WORKING_SET_EX_INFORMATION, 256> states{};
    const std::size_t                                 window = states.size() * page;
    auto* const                                       base   = static_cast<std::byte*>(ptr);
    std::size_t                                       res    = 0;
    for (std::size_t off = 0; off < bytes; off += window)
    {
        const std::size_t pages = (std::min(bytes - off, window) + page - 1) / page;
        for (std::size_t i = 0; i < pages; ++i)
        {
            states[i].VirtualAddress = base + off + (i * page);
        }
        const auto size = static_cast<DWORD>(pages * sizeof(states[0]));
        if (::QueryWorkingSetEx(::GetCurrentProcess(), states.data(), size) == 0)
        {
            continue;
        }
        for (std::size_t i = 0; i < pages; ++i)
        {
            res += states[i].VirtualAttributes.Valid != 0 ? page : 0;
        }
    }
    return res;
}

} // namespace fast_alloc::os
