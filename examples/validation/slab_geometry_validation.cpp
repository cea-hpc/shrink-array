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

// ============================================================================
// Slab geometry of the zeroed value allocator (TCTypeCAllocator), across
// element sizes. No array, no variant: the allocator alone.
// ============================================================================
//
// A chunk buffer is freed through ChunkBase::release_to_owner(), which resolves
// the buffer's slab with slab_of() of the allocator the calling thread's
// AMBIENT chunk size selects -- then frees through the slab's stamped owner.
// That is only right if every allocator of one element type cuts its slabs at
// the same size whatever the chunk size: after a re-chunk, a buffer of the old
// size is freed while the ambient size may already be the new one.
//
// SideLinkSlab::slab_bytes_for() must not shrink a slab whose capacity exceeds
// what the unsigned-short free list can index: for small elements (a chunk of
// bools is a few bytes) that would make the geometry depend on the element
// size (8- and 16-byte elements in one 2 MiB budget getting 256 KiB and
// 512 KiB slabs), and slab_of() from the other size would mask the pointer at
// the wrong boundary.
//
// Checks, for pairs of element sizes sharing one budget: the slab found for a
// block through the OTHER allocator is the block's own slab, owned by the
// allocator that handed it out. Pointers are only compared, never followed, so
// a wrong geometry fails the check instead of crashing on it.
//
// Then, alone: a 4 GiB slab of 1-byte elements has a positive capacity;
// TCTypeAllocator counts its footprint in bytes; the arena logs outside its
// lock, so that a program's sink may call it.
//
// OpenMP builds with the fast allocators only (CMakeLists.txt). Exit 0 = every
// check holds, 1 otherwise.

#ifndef _WIN32
    #include <unistd.h> // alarm (a deadlock ends the test; Windows: ctest's time limit)
#endif
#include <array>   // std::array
#include <cstddef> // std::size_t
#include <cstdint> // std::uintptr_t
#include <format>  // std::format
#include <string>  // std::string

#include "fast_allocators/internal/log_core.h" // set_sink, Record
#include "fast_allocators/slab_arena.h"        // SlabArena
#include "fast_allocators/tc_allocator.h"      // TCTypeCAllocator, TCTypeAllocator, SideLinkSlab
#include "chunk/print.h"                       // shrink_array::println

using shrink_array::println;

namespace
{

/// "(nil)" for a null pointer, 0x... otherwise.
std::string ptr_text(const void* ptr)
{
    return ptr ? std::format("{}", ptr) : std::string("(nil)");
}

int check_pair(int small_bytes, int large_bytes, std::uintptr_t budget)
{
    fast_alloc::TCTypeCAllocator<char> a_small;
    fast_alloc::TCTypeCAllocator<char> a_large;
    a_small.init(static_cast<size_t>(small_bytes), budget, -1);
    a_large.init(static_cast<size_t>(large_bytes), budget, -1);

    int bad = 0;
    for (auto* alloc : {&a_small, &a_large})
    {
        const auto* const               other = (alloc == &a_small) ? &a_large : &a_small;
        const char*                     block = alloc->alloc();
        const fast_alloc::SideLinkSlab* own   = alloc->slab_of(block);
        const fast_alloc::SideLinkSlab* seen  = other->slab_of(block);
        const bool ok = own != nullptr && seen == own && own->owner == static_cast<const void*>(alloc);
        if (!ok)
        {
            println("FAIL budget {}: {}-byte block, slab {} from its allocator, {} through the {}-byte one",
                    static_cast<std::size_t>(budget), alloc == &a_small ? small_bytes : large_bytes, ptr_text(own),
                    ptr_text(seen), alloc == &a_small ? large_bytes : small_bytes);
            ++bad;
        }
        alloc->free_elem_pow2(block);
    }
    if (!bad)
    {
        println("OK: {}- and {}-byte elements in a {}-byte budget share one slab geometry", small_bytes, large_bytes,
                static_cast<std::size_t>(budget));
    }
    return bad;
}

/// A slab whose element count passes an int: the capacity is the index's, not a wrapped one.
int check_huge_slab()
{
    if constexpr (fast_alloc::alloc_config::use_std_alloc || sizeof(void*) < 8)
    {
        return 0; // no slab
    }
    else
    {
        fast_alloc::TCTypeCAllocator<char> alloc;
        alloc.init(1, std::uintptr_t{1} << 32U, -1); // reserved, not touched
        const char* const first  = alloc.alloc();
        const char* const second = alloc.alloc();
        const auto* const slab   = alloc.slab_of(first);
        const bool        ok     = slab != nullptr && slab->block_size > 0 && first != second;
        println("{}: a 4 GiB slab of 1-byte elements holds {}", ok ? "OK" : "FAIL", slab ? slab->block_size : 0);
        alloc.free_elem_pow2(first);
        alloc.free_elem_pow2(second);
        return ok ? 0 : 1;
    }
}

/// The footprint of a TCTypeAllocator is in bytes, as the ladder's it is added to.
int check_footprint_bytes()
{
    if constexpr (fast_alloc::alloc_config::use_std_alloc)
    {
        return 0;
    }
    else
    {
        constexpr std::size_t             size = 256;
        constexpr std::uintptr_t          slab = std::uintptr_t{64} * 1024;
        fast_alloc::TCTypeAllocator<char> alloc;
        alloc.init(size, slab, -1);
        const char* const block = alloc.alloc();
        std::size_t       used  = 0;
        std::size_t       live  = 0;
        std::size_t       held  = 0;
        static_cast<const fast_alloc::VTCTypeAllocator&>(alloc).add_allocated_size(used, live, held);
        const bool ok = held == slab && live == size && used >= live && used <= held;
        println("{}: one 64 KiB slab: used {}, live {}, held {} B", ok ? "OK" : "FAIL", used, live, held);
        alloc.free_elem_pow2(block);
        return ok ? 0 : 1;
    }
}

int g_reported = 0; ///< Messages arena_sink() got.

/// A program's sink that asks the arena a question: the arena's lock must be free.
void arena_sink(const fast_alloc::logging::Record& /*record*/, void* user) noexcept
{
    ++g_reported;
    (void)static_cast<const fast_alloc::SlabArena*>(user)->mapped_bytes();
}

/// The arena logs outside its lock. A deadlock is the failure: SIGALRM ends it.
int check_log_outside_lock()
{
    constexpr std::size_t slab = std::size_t{64} * 1024;
    fast_alloc::SlabArena arena("test");
    void* const           freed    = arena.allocate(slab, slab);
    void* const           recycled = arena.allocate(slab, slab);
#ifndef _WIN32
    ::alarm(60);
#endif
    fast_alloc::logging::set_sink(arena_sink, &arena);
    arena.deallocate(freed, 2 * slab);              // the wrong size: warned, freed at its own
    arena.deallocate(freed, slab);                  // twice: warned, ignored
    arena.recycle_batch(&recycled, 1, 2 * slab, 0); // the wrong size
    std::array<void*, 20> again{};
    again.fill(recycled); // unknown, 20 times in one batch
    arena.recycle_batch(again.data(), again.size(), slab, 0);
    const int warned = g_reported;
    arena.report("test");
    fast_alloc::logging::set_sink(nullptr);
#ifndef _WIN32
    ::alarm(0);
#endif
    const bool ok = warned >= 4 && g_reported == warned + 1;
    println("{}: a sink that uses the arena: {} messages", ok ? "OK" : "FAIL", g_reported);
    return ok ? 0 : 1;
}

} // namespace

int main()
{
    println("=== slab_geometry_validation ===");
    int fails = 0;
    // 1.875 MiB (Runtime::init(true) at one thread: 15 MiB, an eighth of it for a
    // 1-byte type) -> 2 MiB slabs: 64 and 128 bools as bits (8 and 16 bytes), and
    // as bytes (64 and 128).
    fails += check_pair(8, 16, std::uintptr_t{15} * 1024 * 1024 / 8);
    fails += check_pair(64, 128, std::uintptr_t{15} * 1024 * 1024 / 8);
    // Runtime::init()'s floor, reached with a large team.
    fails += check_pair(8, 16, std::uintptr_t{240} * 1024);
    fails += check_huge_slab();
    fails += check_footprint_bytes();
    fails += check_log_outside_lock();

    println("\n{}", fails ? "=== SLAB GEOMETRY FAILED ===" : "=== SLAB GEOMETRY OK ===");
    return fails ? 1 : 0;
}
