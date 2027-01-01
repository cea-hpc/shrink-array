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
 * @file device_resize_validation.cu
 * @brief The sizing of the GPU arrays (chunk/device/array.h): resize(n, v), reserve(n),
 *        clear(), shrink_to_fit(), capacity(), empty(), against a host mirror resized as a
 *        std::vector.
 * @details For zero, zero_or_value, zero_any (int and double) and pattern (int), S = 256 and
 *          1024:
 *          - Array(0) grown to a size off the chunk boundary with a value: every element reads
 *            it; the chunks hold no buffer where the variant holds the value, one each in the
 *            others;
 *          - a ramp written, then a growth from inside a chunk: the old elements kept, the
 *            new ones the value (the old last chunk's tail included);
 *          - a shrink to inside a chunk: the buffers past it back to the arena (in use ==
 *            materialised), then a growth with T{}: the cut chunk's tail reads T{}, not what
 *            it held;
 *          - reserve(): capacity, size and elements unchanged; a negative size: length_error,
 *            in resize(), reserve() and the constructors;
 *          - a size grown one element at a time over three chunks (push_back's way): every
 *            element, the arenas within max_arenas;
 *          - Array(S) grown to 200 chunks, then assign() of every element: nothing appended
 *            (Array(n)'s arena of a buffer per chunk kept by resize);
 *          - clear(): empty, no buffer in use, capacity kept; shrink_to_fit(): the uniform
 *            chunks folded, capacity() the size's chunks;
 *          - an Array(n) large enough for a virtual range (64 granules of buffers), one chunk
 *            in four written across it, then shrink_to_fit(): the buffers in use moved to the
 *            range's start (DeviceArena::compact_in_place), the arena down to those in use and
 *            an eighth plus a piece, every element kept; then another chunk in four written
 *            (the free buffers stacked again, then a growth): every element;
 *          - an Array(n) as large, one chunk folded by compress(), then every element written
 *            by one assign() phase: no write lost, nothing appended (the pass had left the arena
 *            a 16th of its buffers); the same after shrink_to_fit(), whose arena a fill_range()
 *            leaves small and the next writer() grows back;
 *          - every allocation of a construction, a resize(), a reserve() and a
 *            shrink_to_fit() made to fail in turn (the AllocHook of backend.h, built in
 *            this target only): the exception reaches the caller, no block is left
 *            allocated nor given back twice, and an array whose growth failed keeps its
 *            size and elements, and grows on the next call.
 *          - every allocation of a finish(f) made to fail in turn, then finish(f) again: a
 *            phase of Writer::write spans on an arena of 4 buffers (60 spans fail), then
 *            Writer::assign to elements of those spans (late writes: they must read back, not
 *            the spans' values). The second call writes the spans and keeps the late writes --
 *            it dropped their list (the first call had settled the bits it is read from, or
 *            unpacked the append-buffer's entries), and 1200 elements read the spans' values
 *            with nothing reported.
 *          Built with -DCHUNK_DEVICE_CORE_CHECK=ON, CUDA or HIP.
 */

#include <algorithm> // std::fill
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <stdexcept> // std::length_error, std::runtime_error
#include <string>    // std::string
#include <vector>    // std::vector

#include "chunk/device/arena.h"               // max_arenas, vm_min_granules
#include "chunk/device/backend.h"             // VmRange
#include "chunk/device/pattern_array.h"       // pattern::DeviceArray
#include "chunk/device/range_ops.h"           // fill_range, copy_range
#include "chunk/device/dyn_array.h"           // zero_any::DeviceDynArray
#include "chunk/device/rechunk.h"             // rechunked
#include "chunk/device/rechunk_decider.h"     // RechunkDecider, RechunkPolicy
#include "chunk/device/zero_any_array.h"      // zero_any::DeviceArray
#include "chunk/device/zero_array.h"          // zero::DeviceArray
#include "chunk/device/zero_or_value_array.h" // zero_or_value::DeviceArray

namespace sa = shrink_array;
namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

template <typename Arr, typename T>
long wrong(const Arr& a, const std::vector<T>& mirror)
{
    const std::vector<T> got = a.to_host();
    long                 bad = got.size() == mirror.size() ? 0 : 1;
    for (std::size_t i = 0; i < got.size() && i < mirror.size(); ++i)
    {
        bad += got[i] == mirror[i] ? 0 : 1;
    }
    return bad;
}

/// @brief w.assign(i, v(i)) for every i of [0, n).
template <typename WriterT, typename T>
__global__ void assign_all(WriterT w, std::int64_t n)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n; i += stride)
    {
        w.assign(i, static_cast<T>(1 + i % 5));
    }
}

template <typename Arr>
void run(const char* name)
{
    using T          = typename Arr::value_type;
    constexpr auto S = Arr::chunk_size();
    constexpr auto V = Arr::variant;
    constexpr auto s = static_cast<std::int64_t>(S);
    std::printf("[%s, %s, S=%u]\n", name, sizeof(T) == 8 ? "double" : "int", S);
    char line[200];

    Arr            a(0);
    std::vector<T> mirror;
    expect(a.empty() && a.size() == 0 && a.capacity() == 0, "Array(0): empty, capacity 0");
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(T{7});
    }

    // Grown with 7, off the chunk boundary.
    {
        const std::int64_t n = 5 * s + 3;
        a.resize(n, T{7});
        mirror.resize(static_cast<std::size_t>(n), T{7});
        const unsigned long long want = V == sd::Variant::zero ? 6 : 0;
        std::snprintf(line, sizeof line, "resize(5S + 3, 7): reads 7, %llu chunks hold a buffer (want %llu)",
                      a.materialised(), want);
        expect(wrong(a, mirror) == 0 && a.materialised() == want && a.capacity() >= n && !a.empty(), line);
    }

    // A ramp, then a growth from inside a chunk.
    {
        std::vector<T> ramp(static_cast<std::size_t>(a.size()));
        for (std::size_t i = 0; i < ramp.size(); ++i)
        {
            ramp[i] = static_cast<T>(10 + i % 9);
        }
        T* const d = sd::allocate<T>(ramp.size());
        sd::copy(d, ramp.data(), ramp.size());
        sd::copy_range(a, 0, a.size(), d);
        sd::release(d);
        mirror = ramp;
        a.resize(9 * s + 17, T{3});
        mirror.resize(static_cast<std::size_t>(9 * s + 17), T{3});
        expect(wrong(a, mirror) == 0, "a ramp, resize(9S + 17, 3): the ramp kept, the new elements 3");
    }

    // A shrink to inside a chunk, then a growth with T{}.
    {
        a.resize(2 * s + 5);
        mirror.resize(static_cast<std::size_t>(2 * s + 5));
        const unsigned long long mats   = a.materialised();
        const unsigned long long in_use = a.arena().in_use();
        std::snprintf(line, sizeof line, "resize(2S + 5): %llu chunks hold a buffer, %llu buffers in use", mats,
                      in_use);
        expect(wrong(a, mirror) == 0 && mats <= 3 && in_use == mats, line);
        a.resize(4 * s);
        mirror.resize(static_cast<std::size_t>(4 * s), T{});
        expect(wrong(a, mirror) == 0, "resize(4S): the cut chunk's tail reads T{}, not what it held");
    }

    // reserve(), negative sizes.
    {
        const std::int64_t cap = a.capacity();
        a.reserve(40 * s + 1);
        expect(a.capacity() >= 41 * s && a.capacity() > cap && a.size() == 4 * s && wrong(a, mirror) == 0,
               "reserve(40S + 1): capacity 41S at least, size and elements unchanged");
        int thrown = 0;
        try
        {
            a.resize(-1);
        }
        catch (const std::length_error&)
        {
            ++thrown;
        }
        try
        {
            a.reserve(-1);
        }
        catch (const std::length_error&)
        {
            ++thrown;
        }
        expect(thrown == 2 && a.size() == 4 * s, "resize(-1), reserve(-1): length_error, nothing changed");
        thrown = 0;
        for (const std::int64_t n : {std::int64_t{-1}, std::int64_t{-1} << 40})
        {
            try
            {
                Arr b(n); // failed in an allocation before, under another name
            }
            catch (const std::length_error&)
            {
                ++thrown;
            }
            try
            {
                Arr b(n, 4);
            }
            catch (const std::length_error&)
            {
                ++thrown;
            }
        }
        expect(thrown == 4, "Array(n), Array(n, arena) with n < 0: length_error");
    }

    // One element at a time over three chunks.
    {
        Arr            b(0);
        std::vector<T> bm;
        for (std::int64_t i = 0; i < 3 * s; ++i)
        {
            b.resize(i + 1, static_cast<T>(1 + i % 4));
            bm.push_back(static_cast<T>(1 + i % 4));
        }
        std::snprintf(line, sizeof line, "3S resizes by one element: every element, %d arena(s) (max %d)",
                      b.arena().arenas(), sd::max_arenas);
        expect(wrong(b, bm) == 0 && b.arena().arenas() <= sd::max_arenas, line);
    }

    // Array(S) grown to 200 chunks keeps a buffer per chunk: assign() of every element appends
    // nothing.
    {
        Arr                c(s);
        const std::int64_t n = 200 * s;
        c.resize(n);
        assign_all<decltype(c.writer()), T><<<256, 256>>>(c.writer(), n);
        c.finish();
        std::vector<T> cm(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i)
        {
            cm[static_cast<std::size_t>(i)] = static_cast<T>(1 + i % 5);
        }
        std::snprintf(line, sizeof line, "Array(S).resize(200S), assign() of every element: %llu appended",
                      c.appended());
        expect(wrong(c, cm) == 0 && c.appended() == 0, line);
    }

    // clear(), shrink_to_fit().
    {
        const std::int64_t cap = a.capacity();
        a.clear();
        mirror.clear();
        expect(a.empty() && a.materialised() == 0 && a.arena().in_use() == 0 && a.capacity() == cap,
               "clear(): empty, no buffer in use, capacity kept");
        a.resize(7 * s + 1, T{2});
        mirror.resize(static_cast<std::size_t>(7 * s + 1), T{2});
        sd::fill_range(a, 0, 3 * s, T{});
        std::fill(mirror.begin(), mirror.begin() + 3 * s, T{});
        a.shrink_to_fit();
        std::snprintf(line, sizeof line, "shrink_to_fit(): %llu chunks hold a buffer, capacity %lld (8S)",
                      a.materialised(), static_cast<long long>(a.capacity()));
        // zero, zero_or_value (second value 7): the five chunks at 2 keep their buffers.
        const unsigned long long want = V == sd::Variant::zero || V == sd::Variant::zero_or_value ? 5 : 0;
        expect(wrong(a, mirror) == 0 && a.materialised() == want && a.capacity() == 8 * s, line);
    }
}

/// @brief The device array holding @p mirror: copied to the device, then copy_range().
template <typename Arr, typename T>
void put(Arr& a, const std::vector<T>& mirror, std::int64_t first, std::int64_t last)
{
    T* const d = sd::allocate<T>(static_cast<std::size_t>(last - first));
    sd::copy(d, mirror.data() + first, static_cast<std::size_t>(last - first));
    sd::copy_range(a, first, last, d);
    sd::release(d);
}

/// @brief shrink_to_fit() of an Array(n) whose chunks in use are spread over its range.
template <typename Arr>
void run_compaction(const char* name)
{
    using T          = typename Arr::value_type;
    constexpr auto S = Arr::chunk_size();
    constexpr auto s = static_cast<std::int64_t>(S);
    std::printf("[%s compaction, %s, S=%u]\n", name, sizeof(T) == 8 ? "double" : "int", S);
    const std::size_t gran = sd::VmRange::granularity();
    if (gran == 0)
    {
        std::printf("  no virtual memory API on this device: skipped\n");
        return;
    }
    char               line[200];
    const auto         chunks = static_cast<std::int64_t>(sd::vm_min_granules * gran / Arr::slot_bytes) + 64;
    const std::int64_t n      = chunks * s;
    Arr                a(n);
    std::vector<T>     mirror(static_cast<std::size_t>(n), T{});
    const auto         fill_quarter = [&](std::int64_t which, int salt)
    {
        for (std::int64_t c = which; c < chunks; c += 4)
        {
            for (std::int64_t e = 0; e < s; ++e)
            {
                // No motif either (pattern): a value of no period, nor a chunk another's shifted.
                mirror[static_cast<std::size_t>(c * s + e)] = static_cast<T>(1 + (e * e + 31 * c + salt) % 1009);
            }
        }
        put(a, mirror, 0, n);
    };
    fill_quarter(1, 0);
    a.compress();
    const unsigned long long before = a.arena().buffers();
    const bool               range  = a.arena().in_place();
    a.shrink_to_fit();
    const unsigned long long in_use = a.arena().in_use();
    const unsigned long long after  = a.arena().buffers();
    // A piece of the range: a 32nd of its reservation (twice the chunks' buffers), rounded up
    // to the granule (DeviceArena::grow_in_place).
    const std::size_t reserved     = (2 * static_cast<std::size_t>(chunks) * Arr::slot_bytes + gran - 1) / gran * gran;
    const unsigned long long piece = (reserved / 32 + gran - 1) / gran * gran / Arr::slot_bytes + 1;
    std::snprintf(line, sizeof line, "shrink_to_fit(): arena %llu -> %llu buffers, %llu in use (range: %s)", before,
                  after, in_use, range ? "yes" : "no");
    expect(wrong(a, mirror) == 0 && in_use == a.materialised() && (!range || after <= in_use + in_use / 8 + piece),
           line);
    fill_quarter(3, 2);
    a.compress();
    std::snprintf(line, sizeof line, "another chunk in four written: %llu chunks hold a buffer, %llu in use",
                  a.materialised(), a.arena().in_use());
    expect(wrong(a, mirror) == 0 && a.arena().in_use() == a.materialised(), line);
}

/// @brief Array(n)'s promise, no phase loses a write, after a compress() that folded one chunk
///        and after a shrink_to_fit(): a whole assign() phase each time.
/// @brief An array that learns its size after its construction has its arena in a virtual
///        range as Array(n) has (DeviceArena::move_in_place, from resize()): Array(0) then
///        resize(n), and the destination of a re-chunk (rechunked(): Array(0, buffers), then
///        resize). Before, neither ever was: every growth another arena, no memory back but
///        by whole arenas. The values through it.
void run_late_size()
{
    using A = sa::zero_any::DeviceArray<double, 1024>;
    std::printf("[an array sized after its construction: the arena in a virtual range]\n");
    const std::size_t gran = sd::VmRange::granularity();
    if (gran == 0)
    {
        std::printf("  no virtual memory API on this device: skipped\n");
        return;
    }
    const auto n = static_cast<std::int64_t>(sd::vm_min_granules * gran / sizeof(double));
    const A    whole(n);
    A          late(0);
    late.resize(n);
    sd::fill_range(late, 0, 3000, 2.0);
    sd::fill_range(late, n - 1500, n, 5.0);
    std::vector<double> mirror(static_cast<std::size_t>(n), 0.0);
    std::fill(mirror.begin(), mirror.begin() + 3000, 2.0);
    std::fill(mirror.end() - 1500, mirror.end(), 5.0);
    const auto re = sd::rechunked<256>(late, static_cast<unsigned long long>(late.materialised()) * 4 + 1);
    char       line[200];
    std::snprintf(line, sizeof line, "in_place(): Array(n) %d, Array(0) resize(n) %d, its re-chunk to 256 %d",
                  whole.arena().in_place() ? 1 : 0, late.arena().in_place() ? 1 : 0, re->arena().in_place() ? 1 : 0);
    expect(late.arena().in_place() == whole.arena().in_place() && re->arena().in_place() == whole.arena().in_place() &&
               wrong(late, mirror) == 0 && wrong(*re, mirror) == 0 &&
               re->arena().in_use() == static_cast<unsigned long long>(re->materialised()),
           line);
    // Emptied then sized again: the arena it has, kept.
    late.resize(0);
    late.resize(5000);
    sd::fill_range(late, 0, 5000, 7.0);
    expect(wrong(late, std::vector<double>(5000, 7.0)) == 0 && late.arena().in_place() == whole.arena().in_place(),
           "resize(0), resize(5000), a fill: the values, the range kept");
}

template <typename Arr>
void run_full_arena(const char* name)
{
    using T          = typename Arr::value_type;
    constexpr auto s = static_cast<std::int64_t>(Arr::chunk_size());
    std::printf("[%s full arena, %s, S=%u]\n", name, sizeof(T) == 8 ? "double" : "int", Arr::chunk_size());
    const std::size_t gran = sd::VmRange::granularity();
    if (gran == 0)
    {
        std::printf("  no virtual memory API on this device: skipped\n");
        return;
    }
    char               line[200];
    const auto         chunks = static_cast<std::int64_t>(sd::vm_min_granules * gran / Arr::slot_bytes) + 64;
    const auto         full   = static_cast<unsigned long long>(chunks);
    const std::int64_t n      = chunks * s;
    Arr                a(n);
    std::vector<T>     mirror(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = static_cast<T>(1 + i % 5);
    }
    const auto whole_phase = [&](const char* after)
    {
        std::string what;
        try
        {
            assign_all<decltype(a.writer()), T><<<512, 256>>>(a.writer(), n);
            a.finish();
        }
        catch (const std::exception& e)
        {
            what = e.what();
        }
        std::snprintf(line, sizeof line, "every element written after %s: %s", after,
                      what.empty() ? "no write lost" : what.c_str());
        expect(what.empty() && wrong(a, mirror) == 0 && a.appended() == 0, line);
    };

    assign_all<decltype(a.writer()), T><<<1, 256>>>(a.writer(), 256); // the first chunk's phase
    a.finish();
    sd::fill_range(a, 0, s, T{});
    const unsigned long long folded = a.compress();
    std::snprintf(line, sizeof line, "compress(): %llu chunk folded, %llu buffers for %llu chunks", folded,
                  a.arena().buffers(), full);
    expect(folded >= 1 && a.arena().buffers() >= full, line);
    whole_phase("a compress()");

    sd::fill_range(a, 0, n, T{});
    a.shrink_to_fit();
    const unsigned long long shrunk = a.arena().buffers();
    sd::fill_range(a, 0, n, T{});
    const unsigned long long filled = a.arena().buffers();
    std::snprintf(line, sizeof line, "shrink_to_fit(): %llu buffers, %llu after a fill_range()", shrunk, filled);
    expect((!a.arena().in_place() || shrunk < full / 8) && filled == shrunk, line);
    whole_phase("a shrink_to_fit()");
}

/// @brief Runs @p f with the allocation numbered @p k from now made to fail; true if it threw
///        that failure (any other exception goes on).
template <typename F>
bool fails_at(long long k, F&& f)
{
    sd::AllocHook& h = sd::alloc_hook();
    h.fail_at        = h.count + k;
    try
    {
        f();
    }
    catch (const std::runtime_error& e)
    {
        h.fail_at = -1;
        if (std::string(e.what()).find("test hook") == std::string::npos)
        {
            throw;
        }
        return true;
    }
    h.fail_at = -1;
    return false;
}

/// @brief assign(state) with each of its allocations made to fail in turn: the array as it was
///        (it released its buffers first, then failed to grow the arena or to take its staging
///        buffers: descriptors without a buffer, neither the old contents nor the new), then,
///        with none failing, the state's contents.
template <typename Arr>
void run_assign_failures(const char* name)
{
    using T          = typename Arr::value_type;
    constexpr auto s = static_cast<std::int64_t>(Arr::chunk_size());
    std::printf("[%s assign(state) under allocation failures, S=%u]\n", name, Arr::chunk_size());
    const std::int64_t n = 40 * s + 11;
    std::vector<T>     old_m(static_cast<std::size_t>(n), T{});
    std::vector<T>     new_m(static_cast<std::size_t>(n), T{});
    for (std::int64_t i = 0; i < n; ++i)
    {
        old_m[static_cast<std::size_t>(i)] = i < 3 * s ? static_cast<T>(1 + i % 7) : T{};
        new_m[static_cast<std::size_t>(i)] = i >= 5 * s ? static_cast<T>(2 + i % 11) : T{};
    }
    Arr src(n);
    put(src, new_m, 0, n);
    const auto img = src.image();
    Arr        a(n, 4); // an arena of 4 buffers: the state's 36 chunks grow it
    put(a, old_m, 0, n);
    (void)a.compress();
    long      kept = 0;
    long      bad  = 0;
    long long k    = 0;
    bool      done = false;
    for (; k < 64 && !done; ++k)
    {
        if (fails_at(k, [&] { a.assign(img.state); }))
        {
            ++kept;
            bad += wrong(a, old_m) == 0 ? 0 : 1;
        }
        else
        {
            done = true;
        }
    }
    char line[200];
    std::snprintf(line, sizeof line, "%ld failure points: the array as it was after %ld of them; then the state", kept,
                  kept - bad);
    expect(done && kept > 0 && bad == 0 && wrong(a, new_m) == 0, line);
}

/// @brief RechunkDecider::consider() with each allocation of its analysis and of its re-chunk
///        made to fail in turn: the array at its size with its values, and the decider as if
///        the tick had not been -- the next tick decides the move again and makes it. Before, a
///        move that failed was recorded: the cooldown held the array at its size for
///        cooldown_ticks, and the size it never left was in the anti-reversal ring.
void run_decider_failures()
{
    using A = sa::zero_any::DeviceDynArray<int>;
    std::printf("[RechunkDecider::consider() under allocation failures]\n");
    const std::int64_t n = std::int64_t{1} << 18;
    std::vector<int>   m(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] =
            i < n / 2 ? static_cast<int>((i / 256) % 7) : static_cast<int>(i * 7919 % 1000);
    }
    sd::RechunkPolicy pol;
    pol.stability_ticks = 1;
    pol.cooldown_ticks  = 10;
    pol.min_gain_bytes  = 0;
    pol.min_gain_frac   = 0;
    long points         = 0;
    long kept           = 0;
    long again          = 0;
    bool done           = false;
    for (long long k = 0; k < 200 && !done; ++k)
    {
        A    a(n, 1024);
        int* d = sd::allocate<int>(static_cast<std::size_t>(n));
        sd::copy(d, m.data(), static_cast<std::size_t>(n));
        sd::copy_range(a, 0, n, d);
        (void)a.compress();
        sd::release(d);
        sd::RechunkDecider dec(pol);
        if (!fails_at(k, [&] { (void)dec.consider(a, 0, "a"); }))
        {
            done = true;
            continue;
        }
        ++points;
        kept += a.chunk_size() == 1024 && a.to_host() == m && dec.events().empty() ? 1 : 0;
        again += dec.consider(a, 1, "a") && a.chunk_size() != 1024 && a.to_host() == m ? 1 : 0;
    }
    char line[200];
    std::snprintf(line, sizeof line,
                  "%ld failure points: the array kept after %ld, the move made at the next tick after %ld", points,
                  kept, again);
    expect(done && points > 0 && kept == points && again == points, line);
}

/// @brief Each allocation of a construction, then of a growth, made to fail in turn.
template <typename Arr>
void run_alloc_failures(const char* name)
{
    using T          = typename Arr::value_type;
    constexpr auto S = Arr::chunk_size();
    constexpr auto s = static_cast<std::int64_t>(S);
    std::printf("[%s allocation failures, %s, S=%u]\n", name, sizeof(T) == 8 ? "double" : "int", S);
    char            line[200];
    const long long live0 = sd::alloc_hook().live;

    // The construction: Array(n), every allocation of it failing in turn.
    long long k     = 0;
    bool      leaks = false;
    while (fails_at(k, [&] { Arr a(40 * s); }))
    {
        leaks = leaks || sd::alloc_hook().live != live0;
        ++k;
    }
    std::snprintf(line, sizeof line, "Array(40S): %lld allocations failed in turn, live blocks %lld (want %lld)", k,
                  sd::alloc_hook().live, live0);
    expect(k > 0 && !leaks && sd::alloc_hook().live == live0, line);

    // A growth, then a reserve() and a shrink_to_fit(), every allocation failing in turn: the
    // array as before the call each time, then the call done without failure.
    {
        Arr            a(4 * s);
        std::vector<T> mirror(static_cast<std::size_t>(4 * s));
        for (std::size_t i = 0; i < mirror.size(); ++i)
        {
            mirror[i] = static_cast<T>(1 + (i * i) % 97);
        }
        put(a, mirror, 0, 4 * s);
        long long  calls = 0;
        long long  bad   = 0;
        const auto sweep = [&](auto&& call, std::int64_t size_after)
        {
            for (long long j = 0; fails_at(j, call); ++j)
            {
                ++calls;
                bad += a.size() == static_cast<std::int64_t>(mirror.size()) && wrong(a, mirror) == 0 ? 0 : 1;
            }
            mirror.resize(static_cast<std::size_t>(size_after), T{});
        };
        sweep([&] { a.resize(300 * s); }, 300 * s);
        sweep([&] { a.reserve(900 * s); }, 300 * s);
        sweep([&] { a.resize(5 * s); }, 5 * s);
        sweep([&] { a.shrink_to_fit(); }, 5 * s);
        std::snprintf(line, sizeof line, "resize, reserve, shrink_to_fit: %lld failures, %lld left the array changed",
                      calls, bad);
        expect(calls > 0 && bad == 0 && wrong(a, mirror) == 0, line);
    }
    std::snprintf(line, sizeof line, "the arrays destroyed: live blocks %lld (want %lld)", sd::alloc_hook().live,
                  live0);
    expect(sd::alloc_hook().live == live0, line);
}

template <unsigned int S>
void run_sizes()
{
    run<sa::zero::DeviceArray<int, S>>("zero");
    run<sa::zero::DeviceArray<double, S>>("zero");
    run<sa::zero_or_value::DeviceArray<int, S>>("zero_or_value");
    run<sa::zero_or_value::DeviceArray<double, S>>("zero_or_value");
    run<sa::zero_any::DeviceArray<int, S>>("zero_any");
    run<sa::zero_any::DeviceArray<double, S>>("zero_any");
    run<sa::pattern::DeviceArray<int, S>>("pattern");
}

/// @brief f(i) = 1 + i: a function of i, the same in a span's second pass.
struct Ramp
{
    __device__ double operator()(std::int64_t i) const noexcept
    {
        return static_cast<double>(1 + i);
    }
};

/// @brief Writer::write of the first half of every chunk, a block a chunk.
template <unsigned int S>
__global__ void __launch_bounds__(256) write_halves(sd::Writer<double, S, sd::Variant::zero_any> w, std::int64_t chunks)
{
    for (std::int64_t c = blockIdx.x; c < chunks; c += gridDim.x)
    {
        w.template write<256>(c, c * S, c * S + S / 2, Ramp{});
    }
}

/// @brief Writer::assign of 5 + i to @p per elements of each chunk, three apart.
template <unsigned int S>
__global__ void assign_some(sd::Writer<double, S, sd::Variant::zero_any> w, std::int64_t chunks, int per)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t k = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; k < chunks * per;
         k += stride)
    {
        const std::int64_t i = (k / per) * S + (k % per) * 3;
        w.assign(i, 5.0 + static_cast<double>(i));
    }
}

/// @brief Every allocation of a finish(f) made to fail in turn, then finish(f) again (the
///        file's details). @p spans_first: the spans' kernel before the assign() calls (late
///        writes), or after them.
void run_finish_failures(bool spans_first)
{
    constexpr unsigned int S      = 256;
    constexpr std::int64_t chunks = 64;
    constexpr std::int64_t n      = chunks * S;
    constexpr int          per    = 20;
    using Arr                     = sd::Array<double, S, sd::Variant::zero_any>;
    std::vector<double> want(static_cast<std::size_t>(n), 0.0);
    for (std::int64_t c = 0; c < chunks; ++c)
    {
        for (std::int64_t i = c * S; i < c * S + S / 2; ++i)
        {
            want[static_cast<std::size_t>(i)] = static_cast<double>(1 + i);
        }
        for (int k = 0; k < per; ++k)
        {
            const std::int64_t i = c * S + k * 3;
            if (spans_first || i >= c * S + S / 2)
            {
                want[static_cast<std::size_t>(i)] = 5.0 + static_cast<double>(i);
            }
        }
    }
    long long   k   = 0;
    long        bad = 0;
    std::string error;
    for (;; ++k)
    {
        Arr a(n, 4, 0.0, 1ULL << 15);
        if (!spans_first)
        {
            assign_some<S><<<8, 256>>>(a.writer(), chunks, per);
            sd::synchronize();
        }
        write_halves<S><<<16, 256>>>(a.writer(), chunks);
        sd::synchronize();
        if (spans_first)
        {
            assign_some<S><<<8, 256>>>(a.writer(), chunks, per);
            sd::synchronize();
        }
        const bool failed = fails_at(k, [&] { a.template finish<256>(Ramp{}); });
        if (failed)
        {
            try
            {
                a.template finish<256>(Ramp{});
            }
            catch (const std::exception& e)
            {
                error = e.what();
            }
        }
        bad += a.to_host() == want ? 0 : 1;
        if (!failed || k > 200)
        {
            break;
        }
    }
    char line[200];
    std::snprintf(line, sizeof line, "finish(f), %s: %lld failures, finish(f) again: %ld wrong arrays%s%s",
                  spans_first ? "spans then assign()" : "assign() then spans", k, bad,
                  error.empty() ? "" : ", error: ", error.c_str());
    expect(k > 0 && k <= 200 && bad == 0 && error.empty(), line);
}

} // namespace

int main()
{
    try
    {
        run_sizes<256>();
        run_sizes<1024>();
        run_compaction<sa::zero_any::DeviceArray<double, 256>>("zero_any");
        run_compaction<sa::zero::DeviceArray<int, 1024>>("zero");
        run_compaction<sa::zero_or_value::DeviceArray<double, 256>>("zero_or_value");
        run_compaction<sa::pattern::DeviceArray<int, 256>>("pattern");
        run_full_arena<sa::zero_any::DeviceArray<double, 1024>>("zero_any");
        run_full_arena<sa::zero::DeviceArray<int, 256>>("zero");
        run_full_arena<sa::pattern::DeviceArray<int, 1024>>("pattern");
        run_alloc_failures<sa::zero_any::DeviceArray<double, 256>>("zero_any");
        run_alloc_failures<sa::zero_or_value::DeviceArray<int, 1024>>("zero_or_value");
        run_alloc_failures<sa::pattern::DeviceArray<int, 256>>("pattern");
        run_late_size();
        run_decider_failures();
        run_assign_failures<sa::zero_any::DeviceArray<double, 256>>("zero_any");
        run_assign_failures<sa::zero_or_value::DeviceArray<int, 1024>>("zero_or_value");
        run_assign_failures<sa::pattern::DeviceArray<int, 256>>("pattern");
        run_finish_failures(true);
        run_finish_failures(false);
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
