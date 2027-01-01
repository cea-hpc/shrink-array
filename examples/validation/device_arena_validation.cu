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

/**
 * @file device_arena_validation.cu
 * @brief device::DeviceArena (chunk/device/arena.h) on the device: concurrent takes hand
 *        out each buffer once, exhaustion returns nullptr exactly past the last buffer,
 *        given-back buffers are taken again, growth adds an arena tried first, a take goes
 *        to its home shard first, and the buffers handed out do not overlap. Then VmRange and
 *        the arena that grows in place in one (DeviceArena::in_place()), where the device has
 *        the API and CHUNK_VM_ARENA is not 0; a first growth larger than the range, which leaves
 *        an ordinary arena first, never grown in place. And compact_in_place() of a range
 *        with a buffer in use past the cut that no descriptor names (a parked buffer of a
 *        phase not finished): no cut, and no free buffer lost -- every free buffer past the
 *        cut stayed out of the stacks, 4095 of 5120.
 *
 * @details Built with -DCHUNK_DEVICE_CORE_CHECK=ON, as device_core_validation. Every case
 *          launches more takers than buffers, so the shards run out under contention and
 *          the failed pops push the tops below zero (normalise() must repair them).
 */

#include <algorithm> // std::sort, std::count, std::all_of, std::none_of
#include <cstddef>   // std::size_t
#include <stdexcept> // std::runtime_error
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <set>       // std::set
#include <vector>    // std::vector

#include "chunk/device/arena.h"   // DeviceArena, ArenaRef
#include "chunk/device/backend.h" // allocate, copy, synchronize

namespace sd = shrink_array::device;

namespace
{

constexpr unsigned int S = 1024;
using T                  = double;
using Arena              = sd::DeviceArena<T, S>;
using Ref                = sd::ArenaRef<T, S>;

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-62s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief Taker t takes a buffer for home chunk t (+ @p home_offset) and fills it with t.
__global__ void take_kernel(Ref r, int n_takers, long long home_offset, T** out)
{
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_takers)
    {
        return;
    }
    __shared__ T* buf;
    if (threadIdx.x == 0)
    {
        buf    = r.take(t + home_offset);
        out[t] = buf;
    }
    __syncthreads();
    if (buf != nullptr)
    {
        for (unsigned int k = threadIdx.x; k < S; k += blockDim.x)
        {
            buf[k] = static_cast<T>(t);
        }
    }
}

__global__ void give_back_kernel(Ref r, T* const* bufs, int n)
{
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n && bufs[i] != nullptr)
    {
        r.give_back(bufs[i]);
    }
}

/// @brief @p n_takers concurrent takes (one block each); the buffers, nullptr where none.
std::vector<T*> take(Arena& arena, int n_takers, long long home_offset = 0)
{
    T** d_out = sd::allocate<T*>(static_cast<std::size_t>(n_takers));
    take_kernel<<<static_cast<unsigned>(n_takers), 128>>>(arena.ref(), n_takers, home_offset, d_out);
    sd::synchronize();
    std::vector<T*> out(static_cast<std::size_t>(n_takers));
    sd::copy(out.data(), d_out, out.size());
    sd::release(d_out);
    return out;
}

void give_back(Arena& arena, const std::vector<T*>& bufs)
{
    T** d_bufs = sd::allocate<T*>(bufs.size());
    sd::copy(d_bufs, bufs.data(), bufs.size());
    arena.normalise();
    give_back_kernel<<<static_cast<unsigned>((bufs.size() + 255) / 256), 256>>>(arena.ref(), d_bufs,
                                                                                static_cast<int>(bufs.size()));
    sd::synchronize();
    sd::release(d_bufs);
}

std::vector<T*> non_null(const std::vector<T*>& v)
{
    std::vector<T*> out;
    for (T* p : v)
    {
        if (p != nullptr)
        {
            out.push_back(p);
        }
    }
    return out;
}

bool distinct(std::vector<T*> v)
{
    std::sort(v.begin(), v.end());
    return std::adjacent_find(v.begin(), v.end()) == v.end();
}

/// @brief Every buffer of @p got lies in [@p base, @p base + n * S) on a buffer boundary.
bool in_arena(const std::vector<T*>& got, const T* base, unsigned long long n)
{
    return std::all_of(got.begin(), got.end(),
                       [&](const T* p) { return p >= base && p < base + n * S && (p - base) % S == 0; });
}

/// @brief Each buffer taken by taker t holds t everywhere: no two takers shared memory.
bool filled_by_owner(const std::vector<T*>& by_taker)
{
    std::vector<T> h(S);
    for (std::size_t t = 0; t < by_taker.size(); ++t)
    {
        if (by_taker[t] == nullptr)
        {
            continue;
        }
        sd::copy(h.data(), by_taker[t], S);
        if (std::count(h.begin(), h.end(), static_cast<T>(t)) != static_cast<long>(S))
        {
            return false;
        }
    }
    return true;
}

/// @brief The arena's first buffer: the lowest address handed out from a fresh arena.
const T* lowest(const std::vector<T*>& got)
{
    return *std::min_element(got.begin(), got.end());
}

void take_give_grow()
{
    std::printf("[take, give back, grow] S=%u, 1000 buffers, 4096 takers\n", S);
    Arena arena(1000);
    char  line[128];

    const std::vector<T*> first = take(arena, 4096);
    const std::vector<T*> got   = non_null(first);
    const T*              base  = lowest(got);
    std::snprintf(line, sizeof line, "exhaustion: %zu of 4096 takers served", got.size());
    expect(got.size() == 1000, line);
    expect(distinct(got), "each buffer handed out once");
    expect(in_arena(got, base, 1000), "every buffer in the arena, on a buffer boundary");
    expect(filled_by_owner(first), "no overlap: each buffer holds its taker's value");
    expect(arena.in_use() == 1000, "in_use() == 1000 (after failed pops: normalised)");

    // Every other buffer back, then 4096 takers again: exactly those, and nothing else.
    std::vector<T*> back;
    for (std::size_t k = 0; k < got.size(); k += 2)
    {
        back.push_back(got[k]);
    }
    give_back(arena, back);
    expect(arena.in_use() == 500, "500 given back: in_use() == 500");
    const std::vector<T*> again = non_null(take(arena, 4096));
    expect(again.size() == 500, "500 takers served from the free stacks");
    expect(std::set<T*>(again.begin(), again.end()) == std::set<T*>(back.begin(), back.end()),
           "the buffers given back, and only those");

    // Growth: a second arena, tried first.
    arena.grow(300);
    const std::vector<T*> grown = non_null(take(arena, 4096));
    expect(arena.arenas() == 2 && arena.buffers() == 1300, "grow(300): two arenas, 1300 buffers");
    expect(grown.size() == 300, "300 takers served after growth");
    const bool none_old =
        std::none_of(grown.begin(), grown.end(), [&](const T* p) { return p >= base && p < base + 1000 * S; });
    expect(in_arena(grown, lowest(grown), 300) && none_old, "all from the new arena");
    expect(arena.in_use() == 1300, "in_use() == 1300");

    // Everything back, then everything taken again: the free stacks of both arenas.
    std::vector<T*> all = got;
    all.insert(all.end(), grown.begin(), grown.end());
    give_back(arena, all);
    expect(arena.in_use() == 0, "all given back: in_use() == 0");
    const std::vector<T*> last     = take(arena, 4096);
    const std::vector<T*> last_got = non_null(last);
    expect(last_got.size() == 1300 && distinct(last_got), "1300 distinct buffers taken again");
    expect(filled_by_owner(last), "no overlap after a full cycle");
}

void release_free()
{
    std::printf("[release_free] S=%u, arenas of 1000, 300 and 2000 buffers\n", S);
    Arena arena(1000);
    arena.grow(300);
    arena.grow(2000);
    const std::vector<T*> got = non_null(take(arena, 4096)); // the three arenas exhausted
    char                  line[160];
    expect(got.size() == 3300 && distinct(got), "3300 distinct buffers over three arenas");
    expect(arena.release_free() == 0 && arena.arenas() == 3, "every arena in use: none freed");

    // Every buffer back but 100 of the arena at the lowest address: the two others are free,
    // the reserve (100 / 8) is met whichever of the three that is, both freed.
    std::vector<T*> keep, back;
    const T*        first_base = nullptr;
    for (T* p : got)
    {
        first_base = (first_base == nullptr || p < first_base) ? p : first_base;
    }
    for (T* p : got)
    {
        (p >= first_base && p < first_base + 1000 * S && keep.size() < 100 ? keep : back).push_back(p);
    }
    give_back(arena, back);
    const unsigned long long freed = arena.release_free();
    std::snprintf(line, sizeof line, "%llu buffers freed, %d arena(s) left, %llu buffers, %llu in use", freed,
                  arena.arenas(), arena.buffers(), arena.in_use());
    const bool one_left = arena.arenas() == 1 && arena.buffers() + freed == 3300 && arena.in_use() == 100;
    expect(one_left, line);

    // The arena left still serves: its 900 free buffers, none of the ones kept.
    const std::vector<T*> again = non_null(take(arena, 4096));
    const std::set<T*>    kept(keep.begin(), keep.end());
    const bool none_kept = std::none_of(again.begin(), again.end(), [&](T* p) { return kept.count(p) != 0; });
    std::snprintf(line, sizeof line, "after release: %zu buffers taken again, distinct, none of the 100 kept",
                  again.size());
    expect(again.size() == arena.buffers() - 100 && distinct(again) && none_kept, line);

    // A last arena never goes: everything back, release_free leaves one.
    std::vector<T*> all = keep;
    all.insert(all.end(), again.begin(), again.end());
    give_back(arena, all);
    expect(arena.release_free() == 0 && arena.arenas() == 1 && arena.in_use() == 0, "the last arena is kept");
}

void home_shards()
{
    std::printf("[home shard] S=%u, %d buffers (4 per shard), one taker per shard\n", S, 4 * sd::n_shards);
    Arena                 arena(4 * sd::n_shards);
    const std::vector<T*> got  = take(arena, sd::n_shards, 3 * sd::n_shards); // homes 384..511
    const T*              base = lowest(got); // shard 0's first buffer: the arena's base
    bool                  home = true;
    for (int t = 0; t < sd::n_shards; ++t)
    {
        // Interleaved shards (arena.h): buffer i is shard i % n_shards's, the first bump of
        // shard t is buffer t.
        home =
            home && got[static_cast<std::size_t>(t)] != nullptr && (got[static_cast<std::size_t>(t)] - base) / S == t;
    }
    expect(home, "each take served by its home shard (home % n_shards)");
}

void small_arena()
{
    std::printf("[small arena] S=%u, 5 buffers (fewer than the shards), 256 takers\n", S);
    Arena                 arena(5);
    const std::vector<T*> first = take(arena, 256);
    const std::vector<T*> got   = non_null(first);
    expect(got.size() == 5 && distinct(got), "5 distinct buffers, then nullptr");
    expect(filled_by_owner(first), "no overlap");
    Arena empty(0);
    expect(non_null(take(empty, 64)).empty() && empty.in_use() == 0, "an arena of 0 buffers: nullptr only");
}

/// @brief Writes @p v to the @p n elements at @p p.
__global__ void fill_kernel(T* p, std::size_t n, T v)
{
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        p[i] = v;
    }
}

/// @brief Whether the @p n elements at @p p all hold @p v.
bool holds(const T* p, std::size_t n, T v)
{
    std::vector<T> h(n);
    sd::copy(h.data(), p, n);
    return std::all_of(h.begin(), h.end(), [&](T x) { return x == v; });
}

void vm_range()
{
    const std::size_t g = sd::VmRange::granularity();
    std::printf("[VmRange] granule %zu bytes\n", g);
    if (g == 0)
    {
        std::printf("  no virtual memory management here: skipped\n");
        return;
    }
    char        line[160];
    sd::VmRange r(8 * g - 1);
    expect(r.base() != nullptr && r.reserved() == 8 * g && r.mapped() == 0 && r.pieces() == 0,
           "reserve 8 g - 1 bytes: 8 granules, nothing mapped");
    r.map_to(1);
    expect(r.mapped() == g && r.pieces() == 1, "map_to(1): one granule, one piece");
    T* const          base = static_cast<T*>(r.base());
    const std::size_t per  = g / sizeof(T);
    fill_kernel<<<64, 256>>>(base, per, 1.0);
    sd::synchronize();
    r.map_to(3 * g + 1);
    std::snprintf(line, sizeof line, "map_to(3 g + 1): %zu granules, %zu pieces, the base kept", r.mapped() / g,
                  r.pieces());
    expect(r.mapped() == 4 * g && r.pieces() == 2 && r.piece_begin(1) == g && r.base() == base, line);
    fill_kernel<<<64, 256>>>(base + per, 3 * per, 2.0);
    sd::synchronize();
    expect(holds(base, per, 1.0) && holds(base + per, 3 * per, 2.0), "the first piece unmoved, the second usable");
    r.map_to(2 * g);
    expect(r.mapped() == 4 * g && r.pieces() == 2, "map_to() under mapped(): nothing");
    bool threw = false;
    try
    {
        r.map_to(8 * g + 1);
    }
    catch (const std::runtime_error&)
    {
        threw = true;
    }
    expect(threw && r.mapped() == 4 * g && r.pieces() == 2, "past the reservation: throws, nothing changed");
    expect(r.unmap_to(2 * g) == 4 * g && r.pieces() == 2, "unmap_to(2 g): no piece starts past it, nothing");
    expect(r.unmap_to(g) == g && r.pieces() == 1 && holds(base, per, 1.0),
           "unmap_to(g): the piece from g goes, the first holds");
    r.map_to(8 * g);
    fill_kernel<<<64, 256>>>(base + per, 7 * per, 3.0);
    sd::synchronize();
    expect(r.mapped() == 8 * g && r.pieces() == 2 && holds(base + per, 7 * per, 3.0),
           "mapped again to the reservation's end");
    expect(r.unmap_to(0) == 0 && r.pieces() == 0, "unmap_to(0): nothing mapped");
    sd::VmRange moved(std::move(r));
    expect(r.base() == nullptr && moved.base() == base, "moved: the range follows, the source is empty");
}

/// @brief Index of buffer @p p from @p base.
long long index_of(const T* p, const T* base)
{
    return static_cast<long long>((p - base) / S);
}

/// A hint of 2^15 buffers of 8 KiB (256 MiB): over vm_min_granules granules of 2 MiB.
constexpr unsigned long long vm_hint = 1ULL << 15;

void in_place()
{
    Arena arena(1000, sd::Memory::device, false, vm_hint);
    std::printf("[in place] S=%u, 1000 buffers, at most 2^15: in_place() %d\n", S, arena.in_place() ? 1 : 0);
    if (!arena.in_place())
    {
        std::printf("  no virtual range (no API, or CHUNK_VM_ARENA=0): skipped\n");
        return;
    }
    const unsigned long long per = sd::VmRange::granularity() / (S * sizeof(T)); // buffers per granule
    const auto               up  = [&](unsigned long long b) { return (b + per - 1) / per * per; };
    char                     line[200];

    const std::vector<T*>    first = take(arena, 4096);
    const std::vector<T*>    got   = non_null(first);
    const unsigned long long n0    = arena.buffers();
    std::snprintf(line, sizeof line, "1000 asked: %llu buffers (whole granules), %zu taken", n0, got.size());
    expect(n0 == up(1000) && got.size() == n0 && distinct(got), line);
    const T* const base = lowest(got);
    expect(in_arena(got, base, n0) && filled_by_owner(first), "one range, no overlap");

    arena.grow(300);
    const unsigned long long n1 = arena.buffers();
    std::snprintf(line, sizeof line, "grow(300): %d arena(s), %llu buffers", arena.arenas(), n1);
    expect(arena.arenas() == 1 && n1 == up(n0 + 300), line);
    expect(filled_by_owner(first), "the old buffers unmoved, their contents kept");
    const std::vector<T*> grown = non_null(take(arena, 4096));
    const bool tail = std::all_of(grown.begin(), grown.end(),
                                  [&](const T* p) { return index_of(p, base) >= static_cast<long long>(n0); });
    expect(grown.size() == n1 - n0 && distinct(grown) && in_arena(grown, base, n1) && tail,
           "the new buffers, past the old ones, in the same range");

    // Everything back but one buffer of the new piece: it stays.
    std::vector<T*> back = got;
    back.insert(back.end(), grown.begin() + 1, grown.end());
    give_back(arena, back);
    unsigned long long used = 0;
    expect(arena.release_free(0, &used) == 0 && used == 1 && arena.buffers() == n1,
           "a buffer in use in the newest piece: nothing given back");
    give_back(arena, {grown.front()});
    const unsigned long long freed = arena.release_free(0, &used);
    std::snprintf(line, sizeof line, "all free: %llu buffers given back, %llu left, %llu in use", freed,
                  arena.buffers(), used);
    expect(freed == n1 - n0 && arena.buffers() == n0 && used == 0 && arena.in_use() == 0, line);
    const std::vector<T*> again     = take(arena, 4096);
    const std::vector<T*> again_got = non_null(again);
    expect(again_got.size() == n0 && distinct(again_got) && in_arena(again_got, base, n0) && filled_by_owner(again),
           "the first piece serves its buffers again, none past it");
    expect(arena.release_free() == 0 && arena.buffers() == n0, "the first piece is kept");

    // Past the reservation (twice the hint): an arena behind the range; freed, the range grows again.
    give_back(arena, again_got);
    arena.grow(2 * vm_hint);
    std::snprintf(line, sizeof line, "grow(2^16), past the reservation: %d arenas, %llu buffers", arena.arenas(),
                  arena.buffers());
    expect(arena.arenas() == 2 && arena.buffers() == n0 + 2 * vm_hint && arena.in_place(), line);
    const std::vector<T*> big = non_null(take(arena, 1024));
    expect(big.size() == 1024 && distinct(big), "the arena behind serves");
    give_back(arena, big);
    expect(arena.release_free() == 2 * vm_hint && arena.arenas() == 1, "the arena behind freed, the range kept");
    arena.grow(300);
    expect(arena.arenas() == 1 && arena.buffers() == up(n0 + 300), "the range grows in place again");
    const std::vector<T*> last = take(arena, 4096);
    expect(non_null(last).size() == arena.buffers() && distinct(non_null(last)) && filled_by_owner(last),
           "every buffer of the range taken once");
}

/// @brief A zero_fill range: its new buffers read zero bytes, also where a piece given back,
///        dirty, is mapped again.
void in_place_zero_fill()
{
    Arena arena(1000, sd::Memory::device, true, vm_hint);
    if (!arena.in_place())
    {
        return;
    }
    std::printf("[in place, zero_fill] S=%u\n", S);
    const auto zeros = [](const T* base, unsigned long long from, unsigned long long to)
    {
        bool ok = true;
        for (unsigned long long i = from; i < to; ++i)
        {
            ok = ok && holds(base + i * S, S, 0.0);
        }
        return ok;
    };
    const std::vector<T*>    a    = non_null(take(arena, 4096)); // every buffer, written by its taker
    const T* const           base = lowest(a);
    const unsigned long long n0   = arena.buffers();
    arena.grow(300);
    const unsigned long long n1 = arena.buffers();
    expect(zeros(base, n0, n1), "the grown piece reads zero bytes");
    // The new piece dirtied (never taken: its bumps untouched), the first one cleared as givers
    // back do, everything back: the new piece goes.
    fill_kernel<<<64, 256>>>(const_cast<T*>(base) + n0 * S, (n1 - n0) * S, 5.0);
    fill_kernel<<<64, 256>>>(const_cast<T*>(base), n0 * S, 0.0);
    sd::synchronize();
    give_back(arena, a);
    const unsigned long long freed = arena.release_free();
    expect(freed == n1 - n0 && arena.buffers() == n0, "the dirty piece given back");
    arena.grow(300);
    expect(arena.buffers() == n1 && zeros(base, n0, n1), "mapped again: zero bytes");
}

/// @brief An arena made with no buffer, its first growth past the range's reservation: ordinary
///        arenas from then on. Once the largest had gone, the one left was grown as the range: its
///        length went past its allocation.
void in_place_outgrown()
{
    Arena arena(0, sd::Memory::device, false, vm_hint);
    if (!arena.in_place())
    {
        return;
    }
    std::printf("[in place, outgrown at once] S=%u\n", S);
    char line[200];
    arena.grow(2 * vm_hint + 1);
    expect(arena.arenas() == 1 && !arena.in_place(), "grow() past the reservation: an ordinary arena first");
    arena.grow(200);
    const unsigned long long freed = arena.release_free();
    expect(freed == 2 * vm_hint + 1 && arena.arenas() == 1 && arena.buffers() == 200,
           "the large arena freed, 200 left");
    arena.grow(100);
    std::snprintf(line, sizeof line, "grow(100): %d arenas, %llu buffers", arena.arenas(), arena.buffers());
    const bool sized = arena.arenas() == 2 && arena.buffers() == 300;
    expect(sized, line);
    if (sized) // else the takers would write past the allocation
    {
        const std::vector<T*> all = take(arena, 1024);
        expect(non_null(all).size() == 300 && distinct(non_null(all)) && filled_by_owner(all),
               "every buffer its taker's");
    }
}

/// @brief What compact_in_place() repoints: a chunk descriptor's buffer.
struct NamedBuffer
{
    T* buf;
};

/// @brief compact_in_place() of a range of five pieces with 150 buffers in use, 50 of them in
///        the last piece: cut to one piece. Then the same with one more buffer in use there
///        that no descriptor names (@p unnamed): nothing cut, and once everything is given
///        back every buffer is taken again.
void compact_disagree(bool unnamed)
{
    Arena arena(1000, sd::Memory::device, false, vm_hint);
    if (!arena.in_place())
    {
        std::printf("[compact_in_place] no virtual range: skipped\n");
        return;
    }
    for (int g = 0; g < 4; ++g)
    {
        arena.grow(1000);
    }
    const unsigned long long total = arena.buffers();
    std::vector<T*>          all   = non_null(take(arena, static_cast<int>(total + 8)));
    std::sort(all.begin(), all.end());
    std::vector<T*> named(all.begin(), all.begin() + 100);
    named.insert(named.end(), all.end() - 50, all.end());
    T* const lone = *(all.end() - 51);
    give_back(arena, std::vector<T*>(all.begin() + 100, all.end() - (unnamed ? 51 : 50)));
    std::vector<NamedBuffer> h(named.size());
    for (std::size_t i = 0; i < named.size(); ++i)
    {
        h[i].buf = named[i];
    }
    NamedBuffer* const d = sd::allocate<NamedBuffer>(h.size());
    sd::copy(d, h.data(), h.size());
    const unsigned long long gone = arena.compact_in_place(d, static_cast<long long>(h.size()));
    const unsigned long long used = arena.in_use();
    sd::copy(h.data(), d, h.size());
    sd::release(d);
    std::vector<T*> rest;
    for (const NamedBuffer& b : h)
    {
        rest.push_back(b.buf);
    }
    if (unnamed)
    {
        rest.push_back(lone);
    }
    give_back(arena, rest);
    const unsigned long long left  = arena.in_use();
    std::vector<T*>          again = non_null(take(arena, static_cast<int>(arena.buffers() + 8)));
    std::sort(again.begin(), again.end());
    const bool distinct = std::adjacent_find(again.begin(), again.end()) == again.end();
    char       line[200];
    std::snprintf(line, sizeof line,
                  "compact_in_place%s: %llu of %llu buffers gone, %llu in use; all given back: %llu in use, %zu taken",
                  unnamed ? ", one buffer in use unnamed" : "", gone, total, used, left, again.size());
    expect((unnamed ? gone == 0 && used == 151 : gone > 0 && used == 150) && left == 0 && distinct &&
               again.size() == arena.buffers() && arena.buffers() == total - gone,
           line);
}

} // namespace

int main()
{
    std::printf("device_arena_validation: device::DeviceArena under concurrent takes\n");
    try
    {
        take_give_grow();
        release_free();
        home_shards();
        small_arena();
        vm_range();
        in_place();
        in_place_zero_fill();
        in_place_outgrown();
        compact_disagree(false);
        compact_disagree(true);
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
