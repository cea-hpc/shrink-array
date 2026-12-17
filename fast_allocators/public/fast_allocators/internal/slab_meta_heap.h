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
 * @file slab_meta_heap.h
 * @brief Where slab headers and side-link arrays come from in threaded builds:
 *        per-thread chunks and free lists, not glibc.
 *
 * Each new slab of a value pool made two glibc allocations: its header (a
 * 64-byte aligned TCSlab) and, with side links, its link array (up to 64 KiB).
 * glibc grows a thread's heap a little at a time, one mprotect per step, and
 * on Linux 4.18 mprotect takes the process's mmap lock for writing: every
 * page fault of every other thread waits behind it. Milan, `zero@dyn` at 128
 * threads: 82 000 such mprotect, 20 ms each, and the fill that takes the new
 * slabs 4x slower than with glibc heap steps of 16 MiB.
 *
 * Here a thread maps fast_alloc::slab_meta::chunk_bytes at a time and cuts
 * objects from it in steps of fast_alloc::slab_meta::unit bytes; a freed object
 * goes on the FREEING thread's list for its size, and the next allocation of
 * that size there takes it back. A thread keeps at most two batches of
 * fast_alloc::slab_meta::batch_objects() per size; the batches past them go to
 * a depot every thread takes from before it cuts new objects. Without it, one
 * thread freeing what the others allocated (an allocator set destroyed at a
 * re-chunk) kept it all, and the others mapped new chunks, without bound.
 * Nothing is unmapped. A thread that exits
 * leaves the rest of its chunk and its lists to the next thread that needs
 * them, so a program that keeps starting threads maps no more chunks than it
 * has threads alive at once (before: 4 MiB of address space per thread that
 * made or freed one slab header, and 2 MiB resident with transparent huge
 * pages). The hand-over is a pthread key's destructor, set at the thread's
 * first use here: no thread_local destructor, whose registration takes a
 * process-wide lock on every thread's first use.
 *
 * Objects above fast_alloc::slab_meta::max_bytes go to the aligned global
 * operator new, and so does every object under AddressSanitizer
 * (fast_alloc::slab_meta::use_global), which then still sees a slab header or
 * link array used after its free.
 */

#include <cstddef> // std::size_t

#ifdef __has_feature
    #if __has_feature(address_sanitizer)
        #define FAST_ALLOC_SLAB_META_GLOBAL 1
    #endif
#elif defined(__SANITIZE_ADDRESS__)
    #define FAST_ALLOC_SLAB_META_GLOBAL 1
#endif
#ifndef FAST_ALLOC_SLAB_META_GLOBAL
    #define FAST_ALLOC_SLAB_META_GLOBAL 0
#endif

namespace fast_alloc::slab_meta
{

/// @brief Every object from the aligned global operator new: AddressSanitizer
///        builds, so that it still checks them.
inline constexpr bool use_global = FAST_ALLOC_SLAB_META_GLOBAL != 0;

/// @brief Size step and alignment of every object served here.
inline constexpr std::size_t unit = 64;

/// @brief Largest object served from the chunks: a side-link array of 32 766
///        two-byte links, rounded up.
inline constexpr std::size_t max_bytes = static_cast<std::size_t>(64) << 10U;

/// @brief What a thread maps at a time.
inline constexpr std::size_t chunk_bytes = static_cast<std::size_t>(4) << 20U;

/// @brief What a batch holds at least: one object, or this many bytes of them.
inline constexpr std::size_t batch_bytes = static_cast<std::size_t>(64) << 10U;

/// @brief Objects of @p size bytes (a multiple of #unit, at most #max_bytes) that
///        go to the depot, and come back from it, together.
[[nodiscard]] constexpr std::size_t batch_objects(std::size_t size) noexcept
{
    return size >= batch_bytes ? 1 : batch_bytes / size;
}

/**
 * @brief @p bytes of zeroed memory aligned on #unit; never null.
 * @details Out of memory is fatal, with a report (FAST_ALLOC_FATAL), as in the
 *          arenas and in svalloc.h: the callers are noexcept, and a
 *          std::bad_alloc through them ended the process without saying why.
 *          With vm.overcommit_memory=2 a chunk is charged whole when it is
 *          mapped, so this can happen with memory still free.
 */
[[nodiscard]] void* allocate(std::size_t bytes) noexcept;

/**
 * @brief Take back what allocate(@p bytes) returned, on any thread.
 * @details On a thread without a cache yet and with no memory left to make one,
 *          the object is given up: never reused, the process goes on.
 * @param ptr The object; null is a no-op.
 * @param bytes The size given to allocate().
 */
void deallocate(void* ptr, std::size_t bytes) noexcept;

/// @brief Chunks of #chunk_bytes mapped so far, by every thread (never unmapped).
[[nodiscard]] std::size_t chunks_mapped() noexcept;

} // namespace fast_alloc::slab_meta

#include "fast_allocators/internal/slab_meta_heap_inline.h" // the bodies
