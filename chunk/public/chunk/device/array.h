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
 * @file array.h
 * @brief device::Array, the host side of a device zero_any, zero_or_value or zero array: its descriptors,
 *        its arena, and the write phases of the chunk-aligned path (block_write.h).
 *
 * @details Stage 1, experimental (see chunk_desc.h). What it does now:
 *          - view(): the read path (view.h), for read kernels, between write phases.
 *          - parallel_for_chunks(lo, hi, f): a(i) = f(i) for i in [lo, hi), one block per
 *            chunk, then finish(f).
 *          - writer() and finish(f): for a kernel of the caller's that calls Writer::write
 *            itself (several spans per kernel, the same f in every call), then finish(f):
 *            fresh buffers settled, spans the arena could not serve written again after it
 *            grew, lost buffers given back.
 *          - writer() and finish(): for a kernel of the caller's that calls Writer::assign
 *            (docs/gpu_assign.md), then finish(): the append-buffer replayed, fresh buffers
 *            settled, spare and lost buffers given back.
 *          - compress(): the fold-back pass (compress.h), between phases.
 *          - assign(state) and image(): the host <-> device conversion, through the
 *            ArrayState of chunk_exchange.h (chunk/internal/chunk_state.h). A program calls
 *            export_array() / import_array() on its host array in a C++ translation unit
 *            and assign() / image() in its device one: nvcc cannot compile the host arrays'
 *            headers (docs/gpu_design.md, section 14). Only the materialised chunks move,
 *            in batches of 64 MiB; a compressed chunk is its descriptor.
 *          - resize(n, v), reserve(n), clear(), shrink_to_fit(), capacity(), empty(): the host
 *            arrays' sizing, between phases. The chunk tables (descriptors, bitmaps) grow
 *            geometrically; the chunks past the size give their buffers back.
 */

#include <cstddef>      // std::size_t, std::ptrdiff_t
#include <cstdint>      // std::int64_t
#include <algorithm>    // std::clamp, std::copy, std::equal, std::fill_n, std::find, std::stable_sort
#include <bit>          // std::bit_ceil (spare_slots_for), std::bit_width (index_bits)
#include <cstring>      // std::memcpy (Bit chunks of a state)
#include <cstdio>       // std::fprintf, std::snprintf (internal::device_warning)
#include <cstdlib>      // std::getenv (internal::device_warnings_on)
#include <exception>    // std::exception_ptr, std::current_exception, std::rethrow_exception (FinishErrors)
#include <string_view>  // std::string_view (CHUNK_LOG)
#include <atomic>       // std::atomic_ref, std::atomic_thread_fence (HostWriter)
#include <memory>       // std::unique_ptr, std::make_unique, std::make_unique_for_overwrite
#include <mutex>        // std::mutex, std::lock_guard (HostWriter)
#include <shared_mutex> // std::shared_mutex, std::shared_lock (HostWriter)
#include <numeric>      // std::iota
#include <ranges>       // std::ranges::input_range (set_compress_only)
#include <span>         // std::span (compress_only_values)
#include <stdexcept>    // std::runtime_error, std::invalid_argument, std::length_error, std::logic_error
#include <string>       // std::to_string
#include <type_traits>  // std::is_trivially_copyable_v, std::is_same_v, std::remove_cv_t, std::remove_pointer_t
#include <vector>       // std::vector

#include "chunk/device/arena.h"           // DeviceArena
#include "chunk/device/backend.h"         // allocate, release, zero, copy, synchronize, Memory
#include "chunk/device/block_write.h"     // Writer, Span, WriteCounters, kernels
#include "chunk/device/chunk_desc.h"      // ChunkDesc
#include "chunk/device/compress.h"        // kernels::compress_chunks
#include "chunk/device/motif.h"           // kernels::compress_pattern, make_motif, MotifTable, MotifRepeats
#include "chunk/device/packed.h"          // unit_t, units_v, buffer_bytes_v, elem_load, unit_of
#include "chunk/device/view.h"            // View
#include "chunk/internal/chunk_state.h"   // ArrayState, ArrayImage, ChunkKind, shrink_array::internal::motif_element
#include "chunk/internal/compress_only.h" // CompressOnly
#include "chunk/internal/compress_only_filter.h" // CompressOnlyFilter: the list sorted, duplicates dropped
#include "chunk/internal/same_value.h"           // same_value
#include "chunk/internal/wrapping.h"             // shrink_array::internal::wrapping_sub (state_motif)

namespace shrink_array::device
{

/// @brief f(i) = v: the function of a fill by parallel_for_chunks (resize, fill_range).
template <typename T>
struct FillWith
{
    T v;

    CHUNK_HD T operator()(std::int64_t /*i*/) const noexcept
    {
        return v;
    }
};

namespace kernels
{

/// @brief Every descriptor {nullptr, @p constant} (zero: {nullptr}).
template <typename T, Variant V>
__global__ void init_desc(ChunkDesc<T, V>* desc, std::int64_t n_chunks, T constant)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; c < n_chunks; c += stride)
    {
        desc[c].buf = nullptr;
        if constexpr (V != Variant::zero)
        {
            desc[c].constant = constant;
        }
        if constexpr (V == Variant::pattern)
        {
            desc[c].motif = nullptr;
        }
    }
}

/// @brief Every element into a flat buffer.
template <typename T, unsigned int S, Variant V>
__global__ void expand(View<T, S, V> v, T* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        out[i] = v(i);
    }
}

/// @brief Chunks holding a buffer.
template <typename T, Variant V>
__global__ void count_materialised(const ChunkDesc<T, V>* desc, std::int64_t n_chunks, unsigned long long* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    unsigned long long mine   = 0;
    for (std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; c < n_chunks; c += stride)
    {
        mine += desc[c].buf != nullptr ? 1 : 0;
    }
    fetch_add(out, mine);
}

/// @brief Chunks of @p chunks with no buffer, added to @p out.
template <typename T, Variant V>
__global__ void
count_compressed(const ChunkDesc<T, V>* desc, const std::int64_t* chunks, unsigned long long m, unsigned long long* out)
{
    const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
    unsigned long long       mine   = 0;
    for (unsigned long long k = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x; k < m;
         k += stride)
    {
        mine += desc[chunks[k]].buf == nullptr ? 1 : 0;
    }
    fetch_add(out, mine);
}

/// @brief Chunks with an append (Writer::note_append in @p appended) and no buffer, added to @p out.
template <typename T, Variant V>
__global__ void count_appended_compressed(const ChunkDesc<T, V>* desc,
                                          const unsigned*        appended,
                                          std::int64_t           n_chunks,
                                          unsigned long long*    out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    unsigned long long mine   = 0;
    for (std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; c < n_chunks; c += stride)
    {
        if (((appended[c >> 4] >> (2 * (c & 15))) & 1U) != 0 && desc[c].buf == nullptr)
        {
            ++mine;
        }
    }
    fetch_add(out, mine);
}

/// @brief Every buffer back to the arena (after normalise()), every descriptor compressed.
template <typename T, unsigned int S, Variant V>
__global__ void release_all(ChunkDesc<T, V>* desc, std::int64_t n_chunks, ArenaRef<unit_t<T>, slot_units_v<T, S>> arena)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t c = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; c < n_chunks; c += stride)
    {
        if (desc[c].buf != nullptr)
        {
            unit_t<T>* const buf = untag(desc[c].buf);
            if constexpr (zero_filled_v<T, S, V>)
            {
                clear_elements(buf, 0, S); // the arena's free buffers are zero bytes
            }
            arena.give_back(buf);
            desc[c].buf = nullptr;
        }
    }
}

/// @brief Entry k: a buffer for chunk chunks[k], filled with staging[k * units, (k + 1) * units)
///        (the units of a buffer, packed.h), published. One block per entry, grid-stride; @p fail
///        set if the arena runs out.
template <typename T, unsigned int S, Variant V>
__global__ void upload_chunks(ChunkDesc<T, V>*                        desc,
                              ArenaRef<unit_t<T>, slot_units_v<T, S>> arena,
                              const std::int64_t*                     chunks,
                              const unit_t<T>*                        staging,
                              unsigned long long                      count,
                              unsigned long long*                     fail)
{
    constexpr unsigned int units = units_v<T, S>;
    __shared__ unit_t<T>* buf;
    for (unsigned long long k = blockIdx.x; k < count; k += gridDim.x)
    {
        __syncthreads(); // every thread has read buf of the previous entry
        if (threadIdx.x == 0)
        {
            buf = arena.take(chunks[k]);
        }
        __syncthreads();
        if (buf == nullptr)
        {
            if (threadIdx.x == 0)
            {
                fetch_add(fail, 1ULL);
            }
            continue;
        }
        for (unsigned int e = threadIdx.x; e < units; e += blockDim.x)
        {
            buf[e] = staging[k * units + e];
        }
        if (threadIdx.x == 0)
        {
            desc[chunks[k]].buf = buf;
        }
    }
}

/// @brief Entry k: the buffer of chunk chunks[k] into staging[k * units, (k + 1) * units) (the
///        units of a buffer, packed.h).
template <typename T, unsigned int S, Variant V>
__global__ void
gather_chunks(const ChunkDesc<T, V>* desc, const std::int64_t* chunks, unit_t<T>* staging, unsigned long long count)
{
    constexpr unsigned int units = units_v<T, S>;
    for (unsigned long long k = blockIdx.x; k < count; k += gridDim.x)
    {
        const unit_t<T>* buf = desc[chunks[k]].buf;
        for (unsigned int e = threadIdx.x; e < units; e += blockDim.x)
        {
            staging[k * units + e] = buf[e];
        }
    }
}

/// Arrays whose counters one gather_counters launch copies (finish_all()).
inline constexpr int gather_max = 16;

/// @brief Where gather_counters reads and writes: n pairs.
template <typename C>
struct CounterGather
{
    const C* src[gather_max];
    C*       dst[gather_max];
    int      n;
};

/// @brief Copies the counters of up to gather_max arrays into pinned host memory: one launch
///        instead of a copy per array (on the MI300A an asynchronous copy is about 5 us of host
///        time and a blit kernel each).
template <typename C>
__global__ void gather_counters(CounterGather<C> g)
{
    for (int k = static_cast<int>(threadIdx.x); k < g.n; k += static_cast<int>(blockDim.x))
    {
        *g.dst[k] = *g.src[k];
    }
}

} // namespace kernels

/// @brief An array's counters on the device and their pinned host copy (finish_all()).
struct CounterSlot
{
    const WriteCounters* device;
    WriteCounters*       host;
};

using kernels::FoldCounts;

/// @brief An array's counts of folded chunks on the device and their pinned host copy
///        (compress_all()).
struct FoldSlot
{
    const FoldCounts* device;
    FoldCounts*       host;
};

namespace internal
{
/// @brief Whether the device arrays' warnings go to stderr: CHUNK_LOG (the host log's
///        variable, read once) below warn for its default level or for the compress channel
///        ("error", "fatal", "off"; "warn,compress=off") silences them.
[[nodiscard]] inline bool device_warnings_on() noexcept
{
    static const bool on = []
    {
        const char* const env = std::getenv("CHUNK_LOG");
        if (env == nullptr)
        {
            return true;
        }
        const auto quiet = [](std::string_view level)
        { return level == "error" || level == "fatal" || level == "off"; };
        const std::string_view all(env);
        bool                   by_default = true;
        int                    by_channel = -1; // -1: compress= not given
        for (std::size_t pos = 0; pos <= all.size();)
        {
            std::size_t end             = all.find(',', pos);
            end                         = end == std::string_view::npos ? all.size() : end;
            const std::string_view item = all.substr(pos, end - pos);
            const std::size_t      eq   = item.find('=');
            if (eq == std::string_view::npos)
            {
                by_default = !quiet(item);
            }
            else if (item.substr(0, eq) == "compress")
            {
                by_channel = quiet(item.substr(eq + 1)) ? 0 : 1;
            }
            pos = end + 1;
        }
        return by_channel < 0 ? by_default : by_channel == 1;
    }();
    return on;
}

/// @brief One warning line on stderr, the first few times only (the device arrays of a
///        program share the count).
inline void device_warning(const char* text) noexcept
{
    static std::atomic<int> seen{0};
    const int               k = seen.fetch_add(1, std::memory_order_relaxed);
    if (k < 4)
    {
        std::fprintf(stderr, "shrink_array::device warning: %s\n", text);
    }
    if (k == 3)
    {
        std::fprintf(stderr, "shrink_array::device warning: further warnings suppressed\n");
    }
}
} // namespace internal

/**
 * @brief A device array of @p T in chunks of @p S, every element @p constant at first.
 * @tparam T element type, trivially copyable
 * @tparam S chunk size, a power of two, 32 at least (S = 1024 on GPU, docs/gpu_design.md 13)
 * @tparam V the variant (chunk_desc.h): zero_any; zero_or_value (a chunk folds back only to
 *           T{} or the second value, set_second_value()); or zero (the constant is T{}, a
 *           chunk folds back only to it, and the descriptor is its pointer alone)
 */
template <typename T, unsigned int S, Variant V>
class HostWriter;

template <typename T, unsigned int S, Variant V = Variant::zero_any>
class Array
{
    static_assert(std::is_trivially_copyable_v<T>, "device::Array: trivially copyable elements");
    static_assert(V != Variant::pattern || (std::is_integral_v<T> && !std::is_same_v<T, bool>),
                  "device::Array: the pattern variant holds integers (a motif plus an offset, wrapping)");
    static_assert(!is_packed_bit_v<T> || (V == Variant::zero_or_value && S % 64 == 0),
                  "device::Array<Bit>: the BitArray (zero_or_value, second value true), S a multiple of 64 "
                  "(a whole number of the host's 64-bit words per chunk)");

    /// The unit of a buffer (packed.h): T, or a word of 32 elements for Bit.
    using P = unit_t<T>;
    /// Units of a buffer.
    static constexpr unsigned int units = units_v<T, S>;

  public:
    using value_type                 = T; ///< The element type, as the host arrays'.
    static constexpr Variant variant = V; ///< The variant (chunk_desc.h).

    /// Bytes of a chunk's buffer: S elements of T, S / 8 for Bit (packed.h).
    static constexpr std::size_t buffer_bytes = buffer_bytes_v<T, S>;

    /// Bytes of an arena slot: a buffer and its `written` bits behind it (packed.h, mark_units_v).
    static constexpr std::size_t slot_bytes = static_cast<std::size_t>(slot_units_v<T, S>) * sizeof(unit_t<T>);

    /// Threads per block of the write kernels: 256, or S below it.
    static constexpr int default_block = static_cast<int>(S < 256 ? S : 256);

    /// Spare slots of the write path at most: more than the warps resident on an H100 or an
    ///        MI300A. An array has a power of two of them, twice its chunks (64 at least):
    ///        a write path that parks a buffer per chunk, at most, in a slot per warp (any two
    ///        warps sharing one: the evicted buffer goes to the lost list, as it did).
    static constexpr unsigned long long max_spare_slots = 1ULL << 14;

    /// @brief Spare slots of an array of @p chunks chunks: see max_spare_slots.
    [[nodiscard]] static constexpr unsigned long long spare_slots_for(std::int64_t chunks) noexcept
    {
        const unsigned long long want = chunks > 0 ? 2 * static_cast<unsigned long long>(chunks) : 0;
        return want <= 64 ? 64 : (want >= max_spare_slots ? max_spare_slots : std::bit_ceil(want));
    }

    /// @brief The append-buffer's entries by default: 1% of the first arena's elements, and at
    ///        least @p n clamped to [1024, 4096] (4096 before, whatever the size: 64 KiB of a
    ///        small array of double).
    [[nodiscard]] static constexpr unsigned long long default_append(std::int64_t       n,
                                                                     unsigned long long arena_buffers) noexcept
    {
        const unsigned long long floor = n < 1024 ? 1024ULL : (n > 4096 ? 4096ULL : static_cast<unsigned long long>(n));
        const unsigned long long pct   = arena_buffers * S / 100;
        return pct > floor ? pct : floor;
    }

    /// pattern: entries of the motif table (S elements each); a motif past them is not admitted.
    static constexpr int max_motifs = 64;

    /// pattern: repeated shapes one pass records (motif.h), one per hash; past them a shape
    ///          waits for the next pass. More than max_motifs: the rest are collisions or extra.
    static constexpr unsigned long long motif_repeats = 1ULL << 10;

    /// @brief @p n elements reading @p constant; an arena of @p arena_buffers buffers to start;
    ///        an append-buffer of @p append_capacity entries (0: 1% of the arena's elements,
    ///        4096 at least), for Writer::assign when the arena runs out. zero_or_value: a
    ///        @p constant other than T{} is also the second value (set_second_value()).
    /// @throws std::length_error if @p n is negative (Array(n), Array(n, where) and
    ///         Array(state) too), as resize() and reserve(): before, the negative chunk count
    ///         reached the allocations and failed there, under another name.
    /// @throws std::invalid_argument in the zero variant if @p constant is not T{}.
    ///        @p where: the descriptors, the buffers and the motif table in device memory, or in
    ///        shared memory for the host's accesses too (host_view(), host_writer()).
    Array(std::int64_t       n,
          unsigned long long arena_buffers,
          T                  constant        = T{},
          unsigned long long append_capacity = 0,
          Memory             where           = Memory::device);

    /// @brief @p n elements at T{}, the default first arena (default_arena()), grown by the
    ///        phases that need more: the host arrays' Array(n).
    explicit Array(std::int64_t n) : Array(n, default_arena(n))
    {
        full_arena_ = true;
    }

    /// @brief Array(n) in @p where memory (Memory::shared: the hybrid mode, host_view() and
    ///        host_writer() between phases).
    Array(std::int64_t n, Memory where) : Array(n, default_arena(n), T{}, 0, where)
    {
        full_arena_ = true;
    }

    /// @brief The array @p state describes (export_array() of a host array at chunk size S,
    ///        or image().state of a device one): Array(state.size), then assign(state).
    /// @throws std::runtime_error if @p state is at another chunk size.
    explicit Array(const ArrayState<T>& state, Memory where = Memory::device)
        : Array(static_cast<std::int64_t>(state.size), where)
    {
        assign(state);
    }

    /// @brief zero_any: Array(n, where) whose chunks fold only to T{} and the values of
    ///        @p only (the host zero_any::Array(n, CompressOnly{...})); a chunk uniform at
    ///        another value stays materialised. An empty list is plain zero_any.
    template <typename U>
        requires(V == Variant::zero_any)
    Array(std::int64_t n, const CompressOnly<U>& only, Memory where = Memory::device) : Array(n, where)
    {
        set_compress_only(only.values);
    }

    /// @brief The first arena of Array(n): one buffer per chunk (one at least), so that no
    ///        phase can exhaust it: no write goes to the append-buffer, none is lost, as with
    ///        the host arrays' Array(n). It reserves the flat array's memory from the start;
    ///        Array(n, arena_buffers, ...) starts smaller (kokkos_shrink_bench: a buffer per
    ///        64 chunks) at the price of an append-buffer sized for the assign() phases --
    ///        with a 4-buffer arena and the default append-buffer, `w(i) = 3` over 257 chunks
    ///        of a zero array lost 254029 writes (GH200, kokkos_validation).
    [[nodiscard]] static constexpr unsigned long long default_arena(std::int64_t n) noexcept
    {
        const std::int64_t chunks = n > 0 ? (n + S - 1) / S : 0;
        return chunks > 0 ? static_cast<unsigned long long>(chunks) : 1ULL;
    }

  private:
    /// @brief @p n, the constructor's size, if not negative.
    /// @throws std::length_error otherwise.
    [[nodiscard]] static std::int64_t checked_size(std::int64_t n)
    {
        if (n < 0)
        {
            throw std::length_error("shrink_array::device::Array: a negative size");
        }
        return n;
    }

  public:
    ~Array();
    Array(const Array&)            = delete;
    Array& operator=(const Array&) = delete;
    Array(Array&&)                 = delete;
    Array& operator=(Array&&)      = delete;

    /// @brief For a read kernel, between write phases.
    [[nodiscard]] View<T, S, V> view() const noexcept
    {
        return View<T, S, V>{desc_.get(), n_};
    }

    /// @brief For a write kernel of the caller's that calls Writer::write (then finish(f)) or
    ///        Writer::assign (then finish()). The start of a write phase: grows the arena to
    ///        the free buffers the largest phase needed and a quarter more, counting those a
    ///        compress() since the last phase gave back (keep_headroom); to a buffer per chunk
    ///        if full_arena(). Take it again for
    ///        each phase: a Writer kept from an earlier phase sees neither that growth nor
    ///        the arena's.
    /// @throws std::logic_error while Writer::write spans of an earlier phase wait for
    ///         finish(f) (spans_pending()): a new phase's finish(f2) would write them with f2,
    ///         over the newer writes.
    [[nodiscard]] Writer<T, S, V> writer();

    /// @brief Writer::write spans a finish() without f left to write: finish(f), with the
    ///        phase's own f, writes them; until then writer() and host_writer() refuse.
    [[nodiscard]] unsigned long long spans_pending() const noexcept
    {
        return spans_pending_;
    }

    /// @brief Whether the arena is kept at a buffer per chunk for the Writer::assign phases, so
    ///        that none can exhaust it and lose a write: an array made by Array(n) or
    ///        Array(state), or keep_full_arena(). compress() leaves it whole; after a
    ///        shrink_to_fit(), the next writer() or host_writer() grows it back.
    [[nodiscard]] bool full_arena() const noexcept
    {
        return full_arena_;
    }

    /// @brief full_arena() from now on: the next writer() grows the arena to a buffer per chunk
    ///        (a re-chunk hands the promise of Array(n) on: rechunked()).
    void keep_full_arena() noexcept
    {
        full_arena_ = true;
    }

    /// @brief The entries the append-buffer holds (the constructor's append_capacity).
    [[nodiscard]] unsigned long long append_capacity() const noexcept
    {
        return append_capacity_;
    }

    /// @brief The next write phases may each take up to @p buffers buffers (chunks they
    ///        materialise): the next writer() keeps that many free and a quarter more, as if a
    ///        phase had needed them (keep_headroom), so that the first of those phases does not
    ///        find the arena short and send its writes to the append-buffer. Never more than
    ///        the chunks without a buffer.
    void expect_phase_demand(unsigned long long buffers) noexcept
    {
        peak_demand_  = buffers > peak_demand_ ? buffers : peak_demand_;
        headroom_due_ = true;
    }

    /// @brief The most buffers one write phase of this array has needed (expect_phase_demand()
    ///        included): what writer() keeps free, a quarter more. rechunk_copy() hands it on.
    [[nodiscard]] unsigned long long phase_demand() const noexcept
    {
        return peak_demand_;
    }

    /// @brief a(i) = f(i) for i in [@p lo, @p hi) by the chunk-aligned loop, then finish(f).
    ///        f: `T operator()(std::int64_t) const`, a function of i.
    /// @throws std::out_of_range if the range is not empty and not within [0, size()).
    template <int BLOCK = default_block, typename F>
    void parallel_for_chunks(std::int64_t lo, std::int64_t hi, const F& f, unsigned int grid = 4096);

    /// @brief The end of a write phase whose kernels called Writer::write with @p f: settles
    ///        the fresh buffers, writes the spans the arena could not serve again after
    ///        growing it (as often as needed), gives the lost buffers back. Waits.
    /// @throws std::runtime_error if the kernels failed more spans than their list holds (two
    ///         per chunk): those past it are not written. The phase is finished as after an
    ///         overflow of the append-buffer (finish()), and the arena has grown by more than a
    ///         buffer per chunk: the same phase run again fits.
    template <int BLOCK = default_block, typename F>
    void finish(const F& f);

    /// @brief The end of a write phase whose kernels called Writer::assign: replays the
    ///        append-buffer (growing the arena), settles the fresh buffers, gives the spare
    ///        and lost buffers back. Waits.
    /// @throws std::runtime_error if the append-buffer overflowed (writes lost), or if a
    ///         Writer::write span failed (it needs finish(f)). After an overflow the array
    ///         is whole and usable: the phase is finished (the entries the buffer held
    ///         replayed, the buffers settled), only the writes past the buffer are missing, and
    ///         the next finish() does not report them again. Failed spans are finished
    ///         likewise and kept for finish(f), which writes them (spans_pending()); one
    ///         message says both.
    void finish();

    /// @brief For finish_all(): where the counters are and where their copy goes.
    [[nodiscard]] CounterSlot counter_slot() const noexcept
    {
        return {counters_, seen_};
    }

    /// @brief finish() from the counters finish_all() copied into counter_slot().host, after a
    ///        synchronize(). Waits only for the steps that need it (appends, failed spans,
    ///        parked buffers).
    void finish_end();

    /// @brief For finish_all(), after the synchronize(): the fresh buffers whose settle it
    ///        may launch with the other arrays' in one kernel, when the phase did nothing
    ///        else (no append, no failed span, no parked buffer, the fresh list not
    ///        overflowed); 0 otherwise -- then finish_end(), as before.
    [[nodiscard]] unsigned long long batch_settle_count() const noexcept;

    /// @brief For finish_all(): the Writer its batched settle kernel takes for this array.
    [[nodiscard]] Writer<T, S, V> settle_writer() const noexcept
    {
        return make_writer();
    }

    /// @brief For finish_all(): the end of finish_end() for an array whose @p count fresh
    ///        buffers its batched kernel settles (batch_settle_count()).
    void batch_settle_done(unsigned long long count);

    /// @brief For compress_all(): where the counts of folded chunks are and where their copy goes.
    [[nodiscard]] FoldSlot fold_slot() const noexcept
    {
        return {folds_, folded_seen_};
    }

    /// @brief compress()'s first half, with no wait: the fresh buffers counter_slot().host says
    ///        are pending settled, then the pass launched over the chunks [@p c_begin,
    ///        @p c_end), all of them by default (compress_all(); compress_range()). pattern:
    ///        always all of them (its motifs are found over the whole array).
    void compress_begin(std::int64_t c_begin = 0, std::int64_t c_end = -1);

    /// @brief compress()'s second half, from the counts @p counts (read after a synchronize()):
    ///        the emptied arenas back to the device, the transient chunks counted (and a
    ///        warning when they are more than a quarter of the array: transient_chunks()).
    ///        Returns the chunks folded back.
    unsigned long long compress_end(FoldCounts counts);

    /// @brief The compression pass (section 7), between phases: every materialised chunk
    ///        whose elements below size() are one value folds back to it (zero_or_value: if
    ///        it is T{} or the second value; zero: if it is T{}), its buffer back to the
    ///        arena; the arenas left with no buffer in use go back to the device
    ///        (DeviceArena::release_free), but a buffer per chunk if full_arena()
    ///        (shrink_to_fit() gives those back). Returns the chunks folded back. Waits.
    unsigned long long compress();

    /// @brief compress() of the chunks that hold an element of [@p lo, @p hi) only: a pass in
    ///        proportion to the range, not to the array (a loop split into phases, each followed
    ///        by the compression of its own range: the facades' parallel_for_in_steps).
    ///        pattern: compress(). Returns the chunks folded back.
    unsigned long long compress_range(std::int64_t lo, std::int64_t hi);

    /// @brief zero_or_value: the value other than T{} that the chunks may fold to from now on
    ///        (T{}: none), between phases. The chunks already compressed to an earlier second
    ///        value keep reading it, as on the host (its registry block never moves).
    void set_second_value(T second) noexcept
        requires(V == Variant::zero_or_value && !is_packed_bit_v<T>)
    {
        second_ = second;
    }

    /// @brief zero_or_value: the second value, T{} while none is declared (Bit: always true,
    ///        the host BitArray's one second value).
    [[nodiscard]] T second_value() const noexcept
        requires(V == Variant::zero_or_value)
    {
        return second_;
    }

    /// @brief zero_any: the values other than T{} the chunks may fold to from now on, by the
    ///        passes, the whole-chunk writes and a re-chunk (the host CompressOnly list), between
    ///        phases; empty: any value. Duplicates (same_value()) dropped. The chunks already
    ///        compressed to another value keep reading it. resize(), assign() and a re-chunk keep
    ///        the list; image() does not carry it (the host import_array() applies its target's).
    template <std::ranges::input_range R>
        requires(V == Variant::zero_any)
    void set_compress_only(const R& values);

    /// @brief zero_any: set_compress_only(@p only.values).
    template <typename U>
        requires(V == Variant::zero_any)
    void set_compress_only(const CompressOnly<U>& only)
    {
        set_compress_only(only.values);
    }

    /// @brief zero_any: the CompressOnly list (sorted past CompressOnlyFilter::scan_max values,
    ///        as on the host); empty: no restriction.
    [[nodiscard]] std::span<const T> compress_only_values() const noexcept
        requires(V == Variant::zero_any)
    {
        return {only_host_.get(), only_n_};
    }

    /// @brief The list as the kernels read it (in device memory; list nullptr: none).
    [[nodiscard]] FoldOnly<T> fold_only() const noexcept
    {
        return only_n_ == 0 ? FoldOnly<T>{} : FoldOnly<T>{only_dev_.get(), static_cast<unsigned>(only_n_)};
    }

    /// @brief Makes this array the one @p state describes (export_array() of a host array
    ///        of size() elements at chunk size S): what it held goes back to the arena, the
    ///        arena grows if the materialised chunks need it. Between phases. Waits. In the
    ///        zero variant a chunk compressed to another value than T{} gets a buffer; in
    ///        zero_or_value, @p state's second value (if it declares one) becomes this array's,
    ///        and a chunk compressed to a value neither T{} nor the second gets a buffer, as
    ///        import_array() fills it on a host zero_or_value array. In pattern, a whole motif
    ///        chunk stays one, its motif in the table (which @p state's motifs replace, up to
    ///        max_motifs); in the other variants it gets a buffer.
    /// @throws std::runtime_error if @p state has another size or chunk size.
    void assign(const ArrayState<T>& state);

    /// @brief This array as an ArrayState that owns the materialised chunks' elements, for
    ///        import_array() on a host array. A compressed chunk is first_value if its
    ///        constant is T{}, second_value otherwise. zero_or_value: the state declares the
    ///        second value unless it is T{}. Between phases. Waits.
    [[nodiscard]] ArrayImage<T> image() const;

    /// @brief pattern: motifs in the table (admitted by the passes, never removed yet).
    [[nodiscard]] int motif_count() const noexcept
        requires(V == Variant::pattern)
    {
        return n_motifs_;
    }

    /// @brief pattern: bytes of the motif table's entries in use.
    [[nodiscard]] std::size_t motif_bytes() const noexcept
        requires(V == Variant::pattern)
    {
        return static_cast<std::size_t>(n_motifs_) * slot_bytes;
    }

    /// @brief Bytes of the tables besides the descriptors and the buffers: the `written`
    ///        bitmap (a bit per element, whatever S), the failed-span list (two spans per
    ///        chunk), the appended and born bits, the lost and fresh lists, the spare slots,
    ///        the append-buffer, the counters, in pattern the motif hashes and the pass's sets,
    ///        and the arena's bookkeeping (DeviceArena::table_bytes()). Capacities, not use.
    [[nodiscard]] std::size_t table_bytes() const noexcept
    {
        const auto  cap = static_cast<std::size_t>(cap_chunks_);
        std::size_t b   = cap * Writer<T, S, V>::table_words * sizeof(unsigned) +     // written_ (Bit)
                          static_cast<std::size_t>(failed_capacity_) * sizeof(Span) + // failed_
                          Writer<T, S, V>::note_words(cap) * sizeof(unsigned) +       // appended_
                          ((cap + 31) / 32 + 1) * sizeof(unsigned) +                  // born_
                          static_cast<std::size_t>(spare_slots_) * sizeof(P*) +       // spare_
                          static_cast<std::size_t>(append_capacity_) * (sizeof(std::int64_t) + sizeof(T)) +
                          sizeof(WriteCounters) + sizeof(FoldCounts) + sizeof(unsigned long long);
        if (lost_.get() != nullptr)
        {
            b += static_cast<std::size_t>(lost_capacity_) * (sizeof(P*) + sizeof(std::int64_t)); // lost_, fresh_list_
        }
        if constexpr (V == Variant::pattern)
        {
            b += static_cast<std::size_t>(max_motifs + seen_slots_ + 1) * sizeof(unsigned long long) +
                 static_cast<std::size_t>(motif_repeats) * (sizeof(std::int64_t) + sizeof(unsigned long long));
        }
        return b + arena_.table_bytes();
    }

    /// @brief Elements.
    [[nodiscard]] std::int64_t size() const noexcept
    {
        return n_;
    }

    /// @brief Chunks.
    [[nodiscard]] std::int64_t n_chunks() const noexcept
    {
        return n_chunks_;
    }

    /// @brief No element.
    [[nodiscard]] bool empty() const noexcept
    {
        return n_ == 0;
    }

    /// @brief Elements the chunk tables hold without growing: whole chunks, as the host
    ///        arrays' capacity().
    [[nodiscard]] std::int64_t capacity() const noexcept
    {
        return cap_chunks_ * static_cast<std::int64_t>(S);
    }

    /**
     * @brief @p n elements, between phases: the new ones, [size(), n), read @p value
     *        (std::vector's resize); past @p n, the chunks give their buffers back to the arena.
     *        Beyond capacity() the chunk tables grow, to 1.5 times the capacity at least. An
     *        array made by Array(n) or Array(state) grows its arena to a buffer per chunk, as
     *        Array(n) would (no write lost by a phase; doubled at least, so that a size grown a
     *        chunk at a time stays within max_arenas); Array(n, arena_buffers) leaves it to the
     *        phases. Invalidates the views and writers taken before. Waits.
     * @details The new chunks start compressed to T{}; @p value is then written by
     *          parallel_for_chunks over [old size, n) (a whole chunk folds to it with no buffer
     *          where the variant holds it), the tail of the old last chunk included.
     * @throws std::length_error if @p n is negative.
     */
    void resize(std::int64_t n, T value = T{});

    /// @brief capacity() of @p n elements at least, size() unchanged: resize()'s growth of the
    ///        tables, done now. Invalidates the views and writers. Waits.
    /// @throws std::length_error if @p n is negative.
    void reserve(std::int64_t n);

    /// @brief resize(0): every buffer back to the arena, capacity() kept.
    void clear()
    {
        resize(0);
    }

    /// @brief The host arrays' shrink_to_fit(): compress() (every chunk that became uniform
    ///        folds), the buffers in use moved to the start of a virtual range and the range
    ///        past them, but an eighth of them, back to the device (Arena::compact_in_place();
    ///        with no virtual range, the arenas with no buffer in use), and the chunk tables
    ///        fitted to size(). An Array(n) gives its flat memory back here, until the next
    ///        writer() (full_arena()); fill_range() and the other parallel_for_chunks() loops
    ///        do not need it back. Invalidates the views and writers. Waits.
    void shrink_to_fit();

    /// @brief Where the descriptors and buffers live (Memory::shared: the hybrid mode).
    [[nodiscard]] Memory memory() const noexcept
    {
        return where_;
    }

    /**
     * @brief The read access of a HOST phase (docs/gpu_design.md 11, stage 6): view() after a
     *        wait for the device, its operator() called on the host, on the very descriptors
     *        and buffers the kernels use -- no copy. Valid until the next write phase (device
     *        or host) or sizing.
     * @throws std::logic_error unless memory() is Memory::shared.
     */
    [[nodiscard]] View<T, S, V> host_view() const;

    /**
     * @brief The write access of a HOST phase: HostWriter::assign(i, v) from any host thread
     *        (distinct elements), after a wait for the device; end_host_write() after the last
     *        write, before the next kernel on the array. No kernel runs on the array meanwhile.
     * @throws std::logic_error unless memory() is Memory::shared.
     */
    [[nodiscard]] HostWriter<T, S, V> host_writer();

    /// @brief The end of a host write phase: the host's stores ordered before what follows, the
    ///        arena's free count to be counted again.
    void end_host_write();


    /// @brief Chunks holding a buffer (waits).
    [[nodiscard]] unsigned long long materialised() const;

    /// @brief Elements per chunk: S (the host arrays' chunk_size()).
    [[nodiscard]] static constexpr unsigned int chunk_size() noexcept
    {
        return S;
    }

    /// @brief Chunks holding a buffer, as the host arrays' written_chunk_count() (waits).
    [[nodiscard]] unsigned long long written_chunk_count() const
    {
        return materialised();
    }

    /// @brief Percentage of the chunks holding a buffer, 0 with no chunk: the host arrays'
    ///        stats() (waits).
    [[nodiscard]] double stats() const
    {
        return n_chunks_ != 0 ? 100.0 * static_cast<double>(materialised()) / static_cast<double>(n_chunks_) : 0.0;
    }

    /// @brief Publications that lost their CAS since the array was made.
    [[nodiscard]] unsigned long long cas_lost() const;

    /// @brief The write path's counters since the array was made (cas_lost, claim_wait,
    ///        claim_spin; the list counters are reset by finish()).
    [[nodiscard]] WriteCounters write_counters() const;

    /// @brief Entries the append-buffer received since the array was made, the replays' own
    ///        included (the waits given up, the arena exhausted, and the constants appended
    ///        after them).
    [[nodiscard]] unsigned long long appended() const noexcept
    {
        return appended_total_;
    }

    /// @brief Chunks a compression folded back right after the phases that materialised them,
    ///        counted when they were more than a quarter of the array at once (pattern: none
    ///        counted). Such a phase held a buffer for every chunk it reached only to give it
    ///        back: an arena peak the size of what it wrote, where a uniform write takes no
    ///        buffer by fill_range / parallel_for_chunks, and a loop through the proxy holds
    ///        1.25/K of it by the facades' parallel_for_in_steps (docs/gpu_design.md 7.3).
    ///        The first such compression of 64 MiB or more writes a warning to stderr (CHUNK_LOG
    ///        "compress=error" silences it).
    [[nodiscard]] unsigned long long transient_chunks() const noexcept
    {
        return transient_total_;
    }

    /// @brief Every element, on the host (waits).
    [[nodiscard]] std::vector<T> to_host() const;

    /// @brief The arena.
    [[nodiscard]] DeviceArena<P, slot_units_v<T, S>>& arena() noexcept
    {
        return arena_;
    }

    /// @brief The arena, read only.
    [[nodiscard]] const DeviceArena<P, slot_units_v<T, S>>& arena() const noexcept
    {
        return arena_;
    }

  private:
    struct NoFunction
    {
    };
    template <int BLOCK, typename F>
    void finish_impl(const F* f);
    template <int BLOCK, typename F>
    void                             finish_from(const WriteCounters& first, const F* f);
    [[nodiscard]] unsigned long long replay_appends(unsigned long long spans);
    [[nodiscard]] unsigned long long
         replay_round_on_device(unsigned long long m, unsigned long long spans, const unsigned* before);
    void keep_late(unsigned long long spans, unsigned long long appends, const unsigned* before);
    /// @brief Writer::index_bits: those of size(), so that an entry's index is never all ones.
    [[nodiscard]] unsigned index_bits() const noexcept
    {
        return static_cast<unsigned>(std::bit_width(static_cast<unsigned long long>(n_)));
    }
    [[nodiscard]] unsigned long long replay_late();
    [[nodiscard]] unsigned long long admit_motifs();
    [[nodiscard]] static int         state_motif(const T* motif, std::vector<T>& table, std::vector<const T*>& sources);
    void                             compress_begin_pattern();
    [[nodiscard]] Writer<T, S, V>    make_writer() const noexcept;
    void                             refuse_pending_spans(const char* who) const;
    void                             keep_headroom(unsigned long long taken, unsigned long long demand, bool exact);
    void                             ensure_headroom();
    void                             restore_full_arena();
    [[nodiscard]] unsigned long long headroom() const noexcept
    {
        return peak_demand_ + peak_demand_ / 4;
    }
    [[nodiscard]] unsigned long long count_compressed(const std::vector<std::int64_t>& chunks);
    void                             note_transient(unsigned long long transient);
    void                             fit_lost_list();
    void                             grow_arena(unsigned long long more, bool host_phase = false);
    void                             settle();
    void                             settle_listed(unsigned long long count);
    void                             reclaim_lost();
    void                             set_table_capacity(std::int64_t chunks);
    [[nodiscard]] std::size_t        batch_chunks() const noexcept
    {
        constexpr std::size_t batch_bytes = std::size_t{64} << 20;
        return batch_bytes / buffer_bytes > 0 ? batch_bytes / buffer_bytes : 1;
    }

    Memory                        where_; ///< the descriptors', buffers' and motifs' memory
    std::int64_t                  n_;
    std::int64_t                  n_chunks_;
    std::int64_t                  cap_chunks_;         ///< chunks the tables hold (capacity())
    bool                          full_arena_ = false; ///< full_arena()
    DeviceBuffer<ChunkDesc<T, V>> desc_;
    DeviceBuffer<unsigned>        written_;
    DeviceBuffer<Span>            failed_;
    DeviceBuffer<P*>              lost_;
    DeviceBuffer<std::int64_t>    fresh_list_; ///< as many entries as the arena has buffers (fit_lost_list)
    WriteCounters*                counters_    = nullptr;
    WriteCounters*                seen_        = nullptr; ///< pinned host copy of the counters (finish_all)
    FoldCounts*                   folds_       = nullptr; ///< compress()'s counts (device)
    FoldCounts*                   folded_seen_ = nullptr; ///< their pinned host copy (compress_all)
    /// One counter for compress() and materialised(), allocated once instead of a device
    /// allocation and free per call.
    unsigned long long* scratch_ = nullptr;
    unsigned long long  failed_capacity_;
    unsigned long long  lost_capacity_;
    P**                 spare_        = nullptr;
    std::int64_t*       append_index_ = nullptr;
    T*                  append_value_ = nullptr;
    /// counters_, folds_, scratch_, spare_, append_index_ and append_value_: one allocation
    /// (their sizes never change), one cudaMalloc / hipMalloc and one free instead of six.
    DeviceBuffer<unsigned char> fixed_;
    /// seen_ and folded_seen_: one pinned allocation.
    PinnedBuffer<unsigned char> pinned_;
    unsigned long long          spare_slots_ = 0; ///< spare_slots_for(the chunks at construction)
    unsigned long long          append_capacity_;
    unsigned long long          cas_lost_seen_ = 0;  ///< cas_lost when finish() last gave the parked buffers back
    T                           second_{};           ///< zero_or_value's second value, T{} while none
    std::unique_ptr<T[]>        only_host_;          ///< zero_any's CompressOnly list (no std::vector: bool)
    std::size_t                 only_n_ = 0;         ///< its length (0: none)
    DeviceBuffer<T>             only_dev_;           ///< its copy the kernels read (fold_only())
    DeviceBuffer<unsigned>      appended_;           ///< Writer::appended, two bits per chunk
    unsigned long long          appended_total_ = 0; ///< appended()
    unsigned long long          appends_lost_   = 0; ///< writes past the append-buffer, reported by finish_from()
    unsigned long long          spans_pending_  = 0; ///< spans_pending()
    DeviceBuffer<std::int64_t>  late_index_;         ///< keep_late()
    /// How far a round of replay_appends() went, for a finish() called again after an allocation
    /// or a growth failed in it: each step changes the append-buffer or reads bits a later step
    /// clears, and none can run twice. Cleared with the round's entries.
    struct ReplayProgress
    {
        bool                   unpacked = false; ///< unpack_appends ran: the entries are indices
        DeviceBuffer<unsigned> before;           ///< its output: per entry, the spans failed before it
        bool                   deduped = false;  ///< the dropped entries are -1
        unsigned long long     kept    = 0;      ///< the entries the deduplication kept
    };
    ReplayProgress         replay_progress_;
    bool                   late_kept_ = false;        ///< keep_late() listed this phase's late writes: not again
    DeviceBuffer<T>        late_value_;               ///< keep_late()
    unsigned long long     n_late_ = 0;               ///< entries of late_index_, late_value_
    DeviceBuffer<unsigned> born_;                     ///< Writer::born, a bit per chunk (not pattern)
    unsigned long long     transient_total_  = 0;     ///< transient_chunks()
    bool                   warned_transient_ = false; ///< this array's warning written
    unsigned long long     peak_demand_      = 0;     ///< most buffers one phase needed (keep_headroom)
    /// The constructor's arena_buffers: what finish() counts of failed spans at most.
    unsigned long long               first_arena_  = 0;
    unsigned long long               cycle_demand_ = 0;     ///< buffers the phases since the last pass needed
    unsigned long long               peak_cycle_   = 0;     ///< most buffers the phases between two passes needed
    unsigned long long               free_hint_    = 0;     ///< free buffers at most, while free_known_
    bool                             free_known_   = false; ///< free_hint_ counted since the last in_use()
    bool                             headroom_due_ = false; ///< a phase ended: the next writer() checks the headroom
    DeviceBuffer<T>                  motifs_;               ///< pattern: max_motifs entries of S elements
    DeviceBuffer<unsigned long long> motif_hash_;           ///< pattern: their hashes (device)
    std::vector<unsigned long long>  motif_hash_host_;      ///< pattern: the same, n_motifs_ of them
    int                              n_motifs_ = 0;
    DeviceBuffer<unsigned long long> seen_hash_;      ///< pattern: the pass's set of hashes (MotifRepeats::seen)
    unsigned long long               seen_slots_ = 0; ///< a power of two, twice the chunks (1024 to 2^21)
    DeviceBuffer<std::int64_t>       rep_chunk_;      ///< pattern: the pass's repeated shapes (motif.h)
    DeviceBuffer<unsigned long long> rep_hash_;
    DeviceBuffer<unsigned long long> rep_count_;
    /// host_writer(): the takes share it, growing the arena holds it alone.
    std::shared_mutex                  host_grow_;
    std::mutex                         host_lost_mutex_; ///< host_lost_
    std::vector<P*>                    host_lost_; ///< buffers of lost publications, given back at end_host_write()
    DeviceArena<P, slot_units_v<T, S>> arena_;

    friend class HostWriter<T, S, V>;
    [[nodiscard]] P* host_take(std::int64_t c);
    void             host_give_back(P* buf);
};

// ---------------------------------------------------------------------------

/// @details The failed-span list holds two spans per chunk (a chunk-aligned loop fails once
///          per chunk at most; a caller's kernel may have more spans per chunk, past that
///          finish() reports the spans lost). The lost list holds one buffer per buffer of the
///          arena: a buffer is lost at most once per take (fit_lost_list() follows the arena's growth).
template <typename T, unsigned int S, Variant V>
Array<T, S, V>::Array(std::int64_t       n,
                      unsigned long long arena_buffers,
                      T                  constant,
                      unsigned long long append_capacity,
                      Memory             where)
    : where_(where)
    , n_(checked_size(n)) // first of the members computed from n
    , n_chunks_((n + S - 1) / S)
    , cap_chunks_(n_chunks_)
    , failed_capacity_(2 * static_cast<unsigned long long>(n_chunks_) + 1)
    , lost_capacity_(0)
    , append_capacity_(append_capacity != 0 ? append_capacity : default_append(n, arena_buffers))
    , first_arena_(arena_buffers)
    , arena_(arena_buffers,
             where,
             zero_filled_v<T, S, V> || mark_units_v<T, S> != 0, // the bits behind a buffer start clear
             static_cast<unsigned long long>(n_chunks_))        // a buffer per chunk at most: a large
                                                                // array's arena grows in place
{
    if (V == Variant::zero && !same_value(constant, T{}))
    {
        throw std::invalid_argument("shrink_array::device::Array: the zero variant reads T{}, no other constant");
    }
    if constexpr (is_packed_bit_v<T>)
    {
        second_ = Bit(true); // the BitArray's one second value
    }
    else if constexpr (V == Variant::zero_or_value)
    {
        second_ = constant; // T{}: none
    }
    const auto nc = static_cast<std::size_t>(n_chunks_);
    desc_         = DeviceBuffer<ChunkDesc<T, V>>(nc, where_);
    written_      = DeviceBuffer<unsigned>(nc * Writer<T, S, V>::table_words);
    failed_       = DeviceBuffer<Span>(static_cast<std::size_t>(failed_capacity_));
    spare_slots_  = spare_slots_for(n_chunks_);
    {
        // One block: counters_, folds_, scratch_, spare_ (zeroed with one memset), then the
        // append-buffer (reset_append below). Each part aligned to 256 bytes, as an allocation.
        constexpr std::size_t al        = 256;
        const auto            up        = [](std::size_t b) { return (b + al - 1) / al * al; };
        const std::size_t     cap       = static_cast<std::size_t>(append_capacity_);
        const std::size_t     o_folds   = up(sizeof(WriteCounters));
        const std::size_t     o_scratch = o_folds + up(sizeof(FoldCounts));
        const std::size_t     o_spare   = o_scratch + up(sizeof(unsigned long long));
        const std::size_t     o_index   = o_spare + up(static_cast<std::size_t>(spare_slots_) * sizeof(P*));
        const std::size_t     o_value   = o_index + up(cap * sizeof(std::int64_t));
        fixed_                          = DeviceBuffer<unsigned char>(o_value + up(cap * sizeof(T)));
        counters_                       = reinterpret_cast<WriteCounters*>(fixed_.get());
        folds_                          = reinterpret_cast<FoldCounts*>(fixed_.get() + o_folds);
        scratch_                        = reinterpret_cast<unsigned long long*>(fixed_.get() + o_scratch);
        spare_                          = reinterpret_cast<P**>(fixed_.get() + o_spare);
        append_index_                   = reinterpret_cast<std::int64_t*>(fixed_.get() + o_index);
        append_value_                   = reinterpret_cast<T*>(fixed_.get() + o_value);
        zero(fixed_.get(), o_index); // counters_ and spare_ (folds_ and scratch_ too: written before read)
        const std::size_t o_folded = up(sizeof(WriteCounters));
        pinned_                    = PinnedBuffer<unsigned char>(o_folded + sizeof(FoldCounts));
        seen_                      = reinterpret_cast<WriteCounters*>(pinned_.get());
        folded_seen_               = reinterpret_cast<FoldCounts*>(pinned_.get() + o_folded);
    }
    appended_ = DeviceBuffer<unsigned>(Writer<T, S, V>::note_words(nc));
    born_     = DeviceBuffer<unsigned>((nc + 31) / 32 + 1);
    zero(written_.get(), nc * Writer<T, S, V>::table_words);
    zero(appended_.get(), Writer<T, S, V>::note_words(nc));
    zero(born_.get(), (nc + 31) / 32 + 1);
    if constexpr (V == Variant::pattern)
    {
        motifs_     = DeviceBuffer<T>(static_cast<std::size_t>(max_motifs) * S, where_);
        motif_hash_ = DeviceBuffer<unsigned long long>(static_cast<std::size_t>(max_motifs));
        seen_slots_ = 1024;
        while (seen_slots_ < 2 * static_cast<unsigned long long>(nc) && seen_slots_ < (1ULL << 21))
        {
            seen_slots_ *= 2;
        }
        seen_hash_ = DeviceBuffer<unsigned long long>(static_cast<std::size_t>(seen_slots_));
        rep_chunk_ = DeviceBuffer<std::int64_t>(static_cast<std::size_t>(motif_repeats));
        rep_hash_  = DeviceBuffer<unsigned long long>(static_cast<std::size_t>(motif_repeats));
        rep_count_ = DeviceBuffer<unsigned long long>(1);
        zero(rep_count_.get(), 1);
    }
    kernels::reset_append<<<256, 256>>>(append_index_, append_capacity_);
    fit_lost_list();
    if (n_chunks_ > 0)
    {
        kernels::init_desc<<<256, 256>>>(desc_.get(), n_chunks_, constant);
    }
    synchronize();
}

template <typename T, unsigned int S, Variant V>
Array<T, S, V>::~Array() = default; // the owners give their blocks back

template <typename T, unsigned int S, Variant V>
[[nodiscard]] Writer<T, S, V> Array<T, S, V>::writer()
{
    refuse_pending_spans("writer");
    restore_full_arena();
    ensure_headroom();
    return make_writer();
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::refuse_pending_spans(const char* who) const
{
    if (spans_pending_ != 0)
    {
        throw std::logic_error(std::string("shrink_array::device::Array::") + who + ": " +
                               std::to_string(spans_pending_) +
                               " Writer::write spans of an earlier phase not written: finish(f) first");
    }
}

/// @details The steps of finish() and compress() launch their kernels with it: the headroom is
///          the next phase's business, not theirs.
template <typename T, unsigned int S, Variant V>
[[nodiscard]] Writer<T, S, V> Array<T, S, V>::make_writer() const noexcept
{
    Writer<T, S, V> w;
    w.desc            = desc_.get();
    w.n               = n_;
    w.arena           = arena_.ref();
    w.written         = written_.get();
    w.lost            = lost_.get();
    w.lost_capacity   = lost_capacity_;
    w.fresh_list      = fresh_list_.get();
    w.fresh_capacity  = lost_capacity_;
    w.failed          = failed_.get();
    w.failed_capacity = failed_capacity_;
    w.counters        = counters_;
    w.spare           = spare_;
    w.spare_slots     = spare_slots_;
    w.append_index    = append_index_;
    w.append_value    = append_value_;
    w.append_capacity = append_capacity_;
    w.index_bits      = index_bits();
    w.second          = second_;
    w.only            = fold_only();
    w.appended        = appended_.get();
    w.born            = V == Variant::pattern ? nullptr : born_.get();
    return w;
}

template <typename T, unsigned int S, Variant V>
template <int BLOCK, typename F>
void Array<T, S, V>::parallel_for_chunks(std::int64_t lo, std::int64_t hi, const F& f, unsigned int grid)
{
    if (hi > lo)
    {
        if (lo < 0 || hi > n_)
        {
            // The kernel indexes the descriptors by chunk: past the table, a device fault at best.
            throw std::out_of_range("shrink_array::device::Array::parallel_for_chunks: [" + std::to_string(lo) + ", " +
                                    std::to_string(hi) + ") outside an array of " + std::to_string(n_));
        }
        grid                      = grid > 0 ? grid : 1; // a grid of 0 is no launch: an error of the device
        const std::int64_t chunks = (hi + S - 1) / S - lo / S;
        const auto         blocks = static_cast<unsigned int>(chunks < grid ? chunks : grid);
        // As writer(), without restore_full_arena(): the spans a short arena refuses are written
        // again by finish(f), no write is lost.
        refuse_pending_spans("parallel_for_chunks");
        ensure_headroom();
        kernels::for_each_chunk<BLOCK><<<blocks, BLOCK>>>(make_writer(), lo, hi, f);
    }
    finish<BLOCK>(f);
}

/// @details A failed span's chunk was compressed and needed a buffer: at most one buffer per
///          failed span, plus an eighth for the CAS the second pass may lose (more: one more round). The spans are
///          read from a copy: the second pass may fail again into the emptied list.
template <typename T, unsigned int S, Variant V>
template <int BLOCK, typename F>
void Array<T, S, V>::finish(const F& f)
{
    finish_impl<BLOCK>(&f);
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::finish()
{
    finish_impl<default_block>(static_cast<const NoFunction*>(nullptr));
}

/// @details The appends first: their replay skips the elements marked in a fresh buffer, and
///          settle_fresh clears the marks (docs/gpu_assign.md 3.4, 3.5).
/// @details One read of the counters first: a phase that left no append, no failed span, no lost
///          or parked buffer (cas_lost unchanged) and published no fresh buffer has nothing to
///          finish -- a phase that only wrote into materialised chunks, or the constant onto its
///          chunks. The full path read them, synchronised and scanned every chunk some eight
///          times: about 115 us a call on the T1000, which made the small windows of
///          kokkos_shrink_bench 12x to 38x their flat time.
template <typename T, unsigned int S, Variant V>
template <int BLOCK, typename F>
void Array<T, S, V>::finish_impl(const F* f)
{
    synchronize();
    WriteCounters first{};
    copy(&first, counters_, 1);
    finish_from<BLOCK>(first, f);
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::finish_end()
{
    const WriteCounters first = *seen_;
    finish_from<default_block>(first, static_cast<const NoFunction*>(nullptr));
}

template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::batch_settle_count() const noexcept
{
    const WriteCounters& c      = *seen_;
    const bool           parked = c.n_lost != 0 || c.cas_lost != cas_lost_seen_;
    const bool only_fresh = c.n_append == 0 && c.n_failed == 0 && !parked && c.fresh != 0 && c.fresh <= lost_capacity_;
    return only_fresh ? c.fresh : 0;
}

/// @details What finish_from() does after settle_listed() on that path.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::batch_settle_done(unsigned long long count)
{
    keep_headroom(count, count, false);
}

/// @details Every step from @p first, the counters read once after the phase's kernels.
template <typename T, unsigned int S, Variant V>
template <int BLOCK, typename F>
void Array<T, S, V>::finish_from(const WriteCounters& first, const F* f)
{
    const bool parked = first.n_lost != 0 || first.cas_lost != cas_lost_seen_;
    if (first.n_append == 0 && first.n_failed == 0 && !parked && first.fresh == 0)
    {
        return;
    }
    // Each step from that one read: a phase that only published fresh buffers (the writes of
    // kokkos_shrink_bench's windows) costs one copy, the settle and one synchronisation, not
    // the five copies, three kernels and three synchronisations of every step in turn (MI300A:
    // 37x to 57x the flat time for those phases).
    unsigned long long demand = first.fresh; // the buffers this phase needed (keep_headroom)
    // The spans this phase left; not those an earlier finish() did, whose late writes are kept.
    const unsigned long long listed     = first.n_failed < failed_capacity_ ? first.n_failed : failed_capacity_;
    const unsigned long long spans      = spans_pending_ == 0 ? listed : 0;
    const unsigned long long spans_lost = first.n_failed - listed; // never stored
    if (spans_lost != 0)
    {
        // As the append-buffer's overflow: the spans listed are written, the others reported at
        // the end. Thrown from here, the count stayed past the capacity and every later finish()
        // threw again.
        WriteCounters c{};
        copy(&c, counters_, 1);
        c.n_failed = listed;
        copy(counters_, &c, 1);
    }
    if (spans != 0 && first.n_append == 0 && !late_kept_)
    {
        keep_late(spans, 0, nullptr);
    }
    if (first.n_append != 0)
    {
        demand += replay_appends(spans); // its assign() calls may publish fresh buffers: settled just below
    }
    if (first.n_append != 0)
    {
        settle(); // the replay may have published fresh buffers: not counted in `first`
    }
    else if (first.fresh != 0)
    {
        settle_listed(first.fresh);
    }
    unsigned long long spans_seen = 0; // the failed spans written again, every round
    while (first.n_failed != 0)        // left by its break once the spans are all written
    {
        WriteCounters c{};
        copy(&c, counters_, 1);
        if (c.n_failed == 0)
        {
            spans_pending_ = 0; // every span written, those of an earlier finish() included
            break;
        }
        const unsigned long long n_spans = c.n_failed;
        // Pending from here, with f too: the growth or the allocation below may throw, after
        // the settle above cleared the bits keep_late() read. A finish(f) called again then
        // listed no late write and dropped the list: the spans went over the assign() calls
        // that came after them, the older value read back and nothing reported. Pending, the
        // list is kept, and a new phase is refused until the spans are written.
        spans_pending_ = n_spans;
        if constexpr (std::is_same_v<F, NoFunction>)
        {
            // Kept in the list for finish(f); the rest of the phase is finished below, and
            // the exception comes at the end. Thrown from here, the lost and parked buffers
            // stayed out of the arena, and nothing stopped a new phase whose finish(f2)
            // would write these spans with f2.
            break;
        }
        spans_seen += n_spans;
        reclaim_lost();
        grow_arena(n_spans + n_spans / 8 + 1);
        const DeviceBuffer<Span> spans(static_cast<std::size_t>(n_spans));
        copy(spans.get(), failed_.get(), static_cast<std::size_t>(n_spans));
        copy(&c, counters_, 1);
        c.n_failed = 0;
        copy(counters_, &c, 1);
        zero(appended_.get(), Writer<T, S, V>::note_words(static_cast<std::size_t>(n_chunks_))); // note_failed
        const auto blocks = static_cast<unsigned int>(n_spans < 4096 ? n_spans : 4096);
        if constexpr (!std::is_same_v<F, NoFunction>)
        {
            kernels::rewrite_spans<BLOCK><<<blocks, BLOCK>>>(make_writer(), spans.get(), n_spans, *f);
        }
        synchronize();
        settle();
    }
    if (n_late_ != 0 && spans_pending_ == 0)
    {
        demand += replay_late();
    }
    late_kept_ = late_kept_ && spans_pending_ != 0; // the next phase lists its own
    if (parked || first.n_failed != 0 || first.n_append != 0)
    {
        reclaim_lost(); // the lost list and the spare slots back to the arena
        WriteCounters c{};
        copy(&c, counters_, 1);
        cas_lost_seen_ = c.cas_lost;
    }
    // The failed spans count too, up to the arena the constructor was given: a fill that
    // overran it (zero_or_value's chunk-aligned fill of kokkos_shrink_bench, 53000 chunks an
    // array for an arena of 8256) left no demand, the next phase found the arena nearly full
    // and appended 3.5 million writes (windows of 10^7 elements: the rewrite 40x flat on the
    // GH200, 130x on the MI300A). Not all of them: that headroom, kept by every compress(),
    // would be the whole fill.
    demand += spans_seen < first_arena_ ? spans_seen : first_arena_;
    keep_headroom(first.fresh, demand, first.n_append != 0 || first.n_failed != 0 || parked);
    // Reported once the phase is finished, not when the replay meets them: thrown from there,
    // the count stayed past the capacity and every later finish() threw again, nothing settled.
    // Both in one message: the spans' exception hid the lost writes until the next finish().
    std::string what;
    if (first.n_append != 0 && spans > Writer<T, S, V>::max_spans(index_bits()))
    {
        // 2^23 spans and more for 2^40 elements: an entry cannot say which of the later spans it follows.
        what = std::to_string(spans) +
               " failed spans with assign() calls in one phase: an element written both ways may hold the older value";
    }
    if (appends_lost_ != 0)
    {
        what += (what.empty() ? "" : "; ") + std::to_string(appends_lost_) +
                " writes lost (append-buffer full: a larger one, or a larger arena); the array holds the others";
        appends_lost_ = 0;
    }
    if (spans_lost != 0)
    {
        what += (what.empty() ? "" : "; ") + std::to_string(spans_lost) +
                " Writer::write spans lost (the arena exhausted, more failed spans than their list holds); the array "
                "holds the others";
    }
    if (spans_pending_ != 0)
    {
        what += (what.empty() ? "" : "; ") + std::to_string(spans_pending_) +
                " Writer::write spans to write again: call finish(f)";
    }
    if (!what.empty())
    {
        throw std::runtime_error("shrink_array::device::Array::finish: " + what);
    }
}

/**
 * @details The arena grows between phases only: a phase that finds it empty appends every
 *          write left to a chunk without a buffer, each one after a claim and a scan of every
 *          shard (the claim's waiters behind it), and finish() deduplicates and replays them.
 *          Grown by what that phase needed, the arena was empty again at the next window
 *          (kokkos_shrink_bench, GH200, windows of 10^7 elements: 1.2 x 10^8 appends, the
 *          rewrite 545x flat). Kept instead with free buffers for the largest phase seen and a
 *          quarter more: @p demand, the buffers this phase took or would have taken (@p taken
 *          its fresh publications; the failed spans of Writer::write up to the constructor's
 *          arena only, since a chunk-aligned fill of the whole array leaves them once and
 *          finish(f) grows for them). The free count is followed on the host from
 * those publications, and counted again (in_use(), a kernel and a wait) only when it falls below that or the phase was
 * @p exact: appends, failed spans, parked buffers.
 *
 *          The growth itself waits for the next writer() (ensure_headroom): a compress() between
 *          the phases gives back the buffers of the chunks that folded, and growing at the end of
 *          the phase, before them, kept the phase's buffers and as many again free (a loop split
 *          into K phases with compress() between them: a peak of 2.25/K of the array, 1.25/K now;
 *          T1000, 2^26 doubles).
 */
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::keep_headroom(unsigned long long taken, unsigned long long demand, bool exact)
{
    peak_demand_ = demand > peak_demand_ ? demand : peak_demand_;
    cycle_demand_ += demand;
    free_hint_ = free_hint_ > taken ? free_hint_ - taken : 0;
    if (exact)
    {
        free_known_ = false;
    }
    headroom_due_ = true;
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::ensure_headroom()
{
    if (!headroom_due_)
    {
        return;
    }
    headroom_due_ = false;
    if (free_known_ && free_hint_ >= headroom())
    {
        return;
    }
    const unsigned long long in_use = arena_.in_use();
    const unsigned long long free   = arena_.buffers() - in_use;
    // No more than the chunks without a buffer: a roomy arena does not grow.
    const auto               chunks = static_cast<unsigned long long>(n_chunks_);
    const unsigned long long room   = chunks > in_use ? chunks - in_use : 0;
    const unsigned long long want   = headroom() < room ? headroom() : room;
    if (free < want)
    {
        grow_arena(want - free);
    }
    free_hint_  = arena_.buffers() - in_use;
    free_known_ = true;
}

/// @details full_arena(): a buffer per chunk. Writer::assign publishes one buffer per compressed
///          chunk at most, so a phase cannot find the arena empty, whatever the earlier phases
///          needed. The headroom alone follows those: an Array(n) of 2^25 doubles that had folded
///          one chunk kept 2268 buffers of 32768, and the next whole write lost 31 million
///          elements past the append-buffer. Nothing to do, and nothing read on the device, while
///          the arena is whole.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::restore_full_arena()
{
    const auto chunks = static_cast<unsigned long long>(n_chunks_);
    if (!full_arena_ || arena_.buffers() >= chunks)
    {
        return;
    }
    arena_.grow(chunks - arena_.buffers()); // exactly: the flat array's memory, no more
    fit_lost_list();
    free_known_ = false;
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::settle()
{
    if (n_chunks_ > 0)
    {
        const std::int64_t warps_per_block = 256 / warp_size;
        const std::int64_t blocks          = (n_chunks_ + warps_per_block - 1) / warps_per_block;
        kernels::settle_fresh<<<static_cast<unsigned int>(blocks < 65536 ? blocks : 65536), 256>>>(make_writer(),
                                                                                                   n_chunks_);
    }
    synchronize();
    zero(&counters_->fresh, 1); // every fresh buffer settled (a device address, not read here)
}

/// @details The chunks of the first @p count fresh publications only, from the fresh list (a
///          scan if it overflowed). No synchronisation: the next kernels, the library's and
///          Kokkos's (its streams wait for the default one), run after it on the device, and a
///          read on the host copies after it.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::settle_listed(unsigned long long count)
{
    if (count > lost_capacity_)
    {
        settle();
        return;
    }
    const unsigned long long warps_per_block = 256 / warp_size;
    const unsigned long long blocks          = (count + warps_per_block - 1) / warps_per_block;
    kernels::settle_listed<<<static_cast<unsigned int>(blocks < 65536 ? blocks : 65536), 256>>>(make_writer(), count);
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::reclaim_lost()
{
    WriteCounters c{};
    copy(&c, counters_, 1);
    if (c.n_lost > lost_capacity_)
    {
        throw std::runtime_error("shrink_array::device::Array: " + std::to_string(c.n_lost) +
                                 " lost buffers, past the capacity of the list");
    }
    arena_.normalise();
    kernels::reclaim_lost<<<64, 256>>>(make_writer(), c.n_lost); // the spare slots too
    synchronize();
    if (c.n_lost > 0)
    {
        c.n_lost = 0;
        copy(counters_, &c, 1);
    }
}

/// @details By @p more buffers, or an eighth of the arena if that is more: a phase that misses a
///          few buffers would otherwise add an arena each time, and an array whose chunks stay
///          materialised (the zero variant under constants other than T{}) reached max_arenas
///          after about 200 small phases (kokkos_shrink_bench). Geometric, the arenas stay
///          O(log) of the growth. The step is the free memory an array may hold at its end,
///          its newest arena's unused tail: a quarter held 0.47 GB free against 1.51 GB in use
///          (zero_any) and 3.1 against 19.2 (zero) on the MI300A, an eighth halves the bound for
///          twice the arenas (max_arenas 64). An eighth at a time from a small arena reaches
///          them all the same (a host phase from one buffer: at 9755 chunks), so the arena
///          doubles in the last quarter of the slots, up to a buffer per chunk: sixteen
///          doublings, past any memory. Between phases, or under host_grow_ with
///          @p host_phase true (DeviceArena::grow).
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::grow_arena(unsigned long long more, bool host_phase)
{
    const unsigned long long held = arena_.buffers();
    unsigned long long       step = held / 8;
    if (arena_.arenas() >= max_arenas - max_arenas / 4)
    {
        const auto               chunks  = static_cast<unsigned long long>(n_chunks_);
        const unsigned long long missing = chunks > held ? chunks - held : 0;
        const unsigned long long twice   = missing < held ? missing : held;
        step                             = twice > step ? twice : step;
    }
    arena_.grow(more > step ? more : step, host_phase);
    fit_lost_list();
}

/// @details The lost list holds as many buffers as the arena: called after every growth.
///          The entries the lists hold go to the new ones: a growth may come while a phase is
///          open -- a kernel, then expect_phase_demand() and writer() again, or a resize(),
///          before finish() or compress() -- and the counters still count them. Without the
///          copy, compress() settled chunk numbers read from an uninitialised list (a device
///          fault), and finish() gave back the lost buffers of one.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::fit_lost_list()
{
    if (lost_capacity_ >= arena_.buffers() && lost_.get() != nullptr)
    {
        return;
    }
    const unsigned long long   capacity = arena_.buffers() > 0 ? arena_.buffers() : 1;
    DeviceBuffer<P*>           lost(static_cast<std::size_t>(capacity));
    DeviceBuffer<std::int64_t> fresh(static_cast<std::size_t>(capacity)); // both, or neither
    if (lost_.get() != nullptr && lost_capacity_ > 0)
    {
        const auto held = static_cast<std::size_t>(lost_capacity_ < capacity ? lost_capacity_ : capacity);
        synchronize(); // a kernel still filling the lists
        copy(lost.get(), lost_.get(), held);
        copy(fresh.get(), fresh_list_.get(), held);
    }
    lost_          = std::move(lost);
    fresh_list_    = std::move(fresh);
    lost_capacity_ = capacity;
}

/// @brief Chunks of @p chunks whose descriptor holds no buffer (between phases).
template <typename T, unsigned int S, Variant V>
[[nodiscard]] unsigned long long Array<T, S, V>::count_compressed(const std::vector<std::int64_t>& chunks)
{
    if (chunks.empty())
    {
        return 0;
    }
    const DeviceBuffer<std::int64_t> d_chunks(chunks.size());
    copy(d_chunks.get(), chunks.data(), chunks.size());
    zero(scratch_, 1);
    kernels::count_compressed<<<256, 256>>>(desc_.get(), d_chunks.get(), static_cast<unsigned long long>(chunks.size()),
                                            scratch_);
    synchronize();
    unsigned long long h = 0;
    copy(&h, scratch_, 1);
    return h;
}

/// @details For each element the last append (the highest index: one thread's appends are in
///          its program order); the arena grows only if the chunks still compressed need more
///          buffers than it has free (one claim, one buffer per chunk). The replay may append
///          again (to the emptied buffer): repeat. Deduplicated on the device
///          (replay_round_on_device); on the host past kernels::dedup_max_chunk elements a chunk
///          or 2^32 - 1 appends, with a stable sort: an array's first overrun of its arena
///          appended up to 8 x 10^6 entries a phase (kokkos_shrink_bench, windows of 10^7), and
///          that sort made the rewrite 40x flat.
/// @details Returns the buffers the replays needed: the appended chunks still compressed.
template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::replay_appends(unsigned long long spans)
{
    unsigned long long needed_all = 0;
    for (;; spans = 0) // the entries of the next rounds are the replay's own
    {
        WriteCounters c{};
        copy(&c, counters_, 1);
        if (c.n_append > append_capacity_)
        {
            // The entries past the capacity were never stored: counted for finish_from() to
            // report, and the buffer's own replayed as if it had not overflowed.
            // Before the test of an empty buffer: past it m > 0, and gcc 14 sees no
            // make_unique_for_overwrite<Bit[]>(0) to warn about (stringop-overflow).
            appends_lost_ += c.n_append - append_capacity_;
            c.n_append = append_capacity_;
            copy(counters_, &c, 1);
        }
        if (c.n_append == 0)
        {
            return needed_all;
        }
        const auto m = static_cast<std::size_t>(c.n_append);
        appended_total_ += c.n_append;
        DeviceBuffer<unsigned>& before = replay_progress_.before; // per entry, the spans failed before it
        if (c.n_failed != 0 && !replay_progress_.unpacked)        // else the entries are their indices
        {
            if (spans != 0)
            {
                before = DeviceBuffer<unsigned>(m);
            }
            kernels::unpack_appends<<<256, 256>>>(append_index_, m, index_bits(), before.get());
            replay_progress_.unpacked = true; // unpacked twice, an entry lost the spans before it
        }
        if constexpr (S <= kernels::dedup_max_chunk)
        {
            if (c.n_append < 0xFFFFFFFFULL) // an entry and entry + 1 in 32 bits
            {
                needed_all += replay_round_on_device(c.n_append, spans, before.get());
                continue;
            }
        }
        std::vector<std::int64_t> idx(m);
        const auto                val = std::make_unique_for_overwrite<T[]>(m);
        copy(idx.data(), append_index_, m);
        copy(val.get(), append_value_, m);
        std::vector<std::size_t> order(m);
        std::iota(order.begin(), order.end(), std::size_t{0});
        // The entries an earlier attempt of this round dropped (-1) are not entries.
        std::erase_if(order, [&](std::size_t j) { return idx[j] < 0; });
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return idx[a] < idx[b]; });
        std::vector<std::int64_t> last_idx;
        std::vector<std::int64_t> chunks;
        std::vector<std::size_t>  dropped;
        const auto                last_val = std::make_unique_for_overwrite<T[]>(m);
        for (std::size_t k = 0; k < order.size(); ++k)
        {
            const std::size_t j = order[k];
            if (k + 1 < order.size() && idx[order[k + 1]] == idx[j])
            {
                dropped.push_back(j);
                continue; // a later append of the same element
            }
            if (chunks.empty() || chunks.back() != idx[j] / S)
            {
                chunks.push_back(idx[j] / S);
            }
            last_val[last_idx.size()] = val[j];
            last_idx.push_back(idx[j]);
        }
        if (spans != 0)
        {
            for (const std::size_t j : dropped) // as kernels::dedup_appends leaves them
            {
                idx[j] = -1;
            }
            copy(append_index_, idx.data(), m);
            if (!late_kept_)
            {
                keep_late(spans, c.n_append, before.get());
            }
        }
        kernels::reset_append<<<256, 256>>>(append_index_, m); // before the replay appends again
        reclaim_lost();
        // Room for the chunks still compressed: an append whose wait was given up (MI300A) or
        // whose chunk was published later finds a buffer, and growing for it piled up arenas.
        const unsigned long long needed = count_compressed(chunks);
        needed_all += needed;
        const unsigned long long free = arena_.buffers() - arena_.in_use();
        if (needed > free)
        {
            grow_arena(needed - free + needed / 8 + 1);
        }
        const std::size_t                u = last_idx.size();
        const DeviceBuffer<std::int64_t> d_index(u); // before the count is reset: may throw
        const DeviceBuffer<T>            d_value(u);
        copy(&c, counters_, 1);
        c.n_append = 0;
        copy(counters_, &c, 1);
        replay_progress_ = ReplayProgress{};
        // The chunks' bits with the count: the replay's writes of a constant do not append,
        // unless the replay appends again (then the next round).
        zero(appended_.get(), Writer<T, S, V>::note_words(static_cast<std::size_t>(n_chunks_)));
        copy(d_index.get(), last_idx.data(), u);
        copy(d_value.get(), last_val.get(), u);
        kernels::replay_appends<T, S, V><<<256, 256>>>(make_writer(), d_index.get(), d_value.get(), u);
        synchronize();
    }
}

/// @details One round of replay_appends() deduplicated on the device: the entries bucketed by
///          chunk and the last append of each element kept (kernels::dedup_appends), the chunks
///          still compressed counted from Writer::appended, the arena grown for them, the kept
///          entries moved out of the append-buffer (the replay may fill it again), replayed.
///          Device memory beyond the append-buffer: 4 bytes an entry and 8 a chunk while
///          deduplicating, then 8 + sizeof(T) a kept entry for the replay, as the host round.
/// @return the buffers the round needed: the appended chunks still compressed.
template <typename T, unsigned int S, Variant V>
unsigned long long
Array<T, S, V>::replay_round_on_device(unsigned long long m, unsigned long long spans, const unsigned* before)
{
    const auto nc = static_cast<std::size_t>(n_chunks_);
    if (!replay_progress_.deduped) // twice, the dropped entries (-1) were bucketed as indices
    {
        const DeviceBuffer<unsigned> count(nc);
        const DeviceBuffer<unsigned> start(nc + 1);
        const DeviceBuffer<unsigned> bucket(static_cast<std::size_t>(m));
        zero(count.get(), nc);
        kernels::count_appends<S><<<256, 256>>>(append_index_, m, count.get());
        kernels::exclusive_scan<1024><<<1, 1024>>>(count.get(), start.get(), n_chunks_);
        zero(count.get(), nc); // the cursors of the buckets
        kernels::bucket_appends<S><<<256, 256>>>(append_index_, m, start.get(), count.get(), bucket.get());
        zero(scratch_, 1);
        const auto blocks = static_cast<unsigned>(n_chunks_ < 4096 ? n_chunks_ : 4096);
        kernels::dedup_appends<S><<<blocks, 256>>>(append_index_, start.get(), bucket.get(), n_chunks_, scratch_);
        synchronize();
        copy(&replay_progress_.kept, scratch_, 1);
        replay_progress_.deduped = true;
    }
    const unsigned long long kept = replay_progress_.kept;
    if (spans != 0 && !late_kept_)
    {
        keep_late(spans, m, before);
    }

    reclaim_lost();
    // Room for the chunks still compressed: an append whose wait was given up (MI300A) or
    // whose chunk was published later finds a buffer, and growing for it piled up arenas.
    zero(scratch_, 1);
    kernels::count_appended_compressed<<<256, 256>>>(desc_.get(), appended_.get(), n_chunks_, scratch_);
    unsigned long long needed = 0;
    copy(&needed, scratch_, 1);
    const unsigned long long free = arena_.buffers() - arena_.in_use();
    if (needed > free)
    {
        grow_arena(needed - free + needed / 8 + 1);
    }

    const auto                       u = static_cast<std::size_t>(kept);
    const DeviceBuffer<std::int64_t> d_index(u);
    const DeviceBuffer<T>            d_value(u);
    zero(scratch_, 1);
    kernels::compact_appends<T><<<256, 256>>>(append_index_, append_value_, m, d_index.get(), d_value.get(), scratch_);
    kernels::reset_append<<<256, 256>>>(append_index_, m); // before the replay appends again
    WriteCounters c{};
    copy(&c, counters_, 1);
    c.n_append = 0;
    copy(counters_, &c, 1);
    replay_progress_ = ReplayProgress{};
    // The chunks' bits with the count: the replay's writes of a constant do not append,
    // unless the replay appends again (then the next round).
    zero(appended_.get(), Writer<T, S, V>::note_words(static_cast<std::size_t>(n_chunks_)));
    kernels::replay_appends<T, S, V><<<256, 256>>>(make_writer(), d_index.get(), d_value.get(), kept);
    synchronize();
    return needed;
}

/// @details finish(f) writes the failed spans after the replay: right for the appends that came
///          before a span, wrong for the assign() calls of a later kernel to its elements. Those
///          are listed here, from the @p spans failed spans and the @p appends deduplicated
///          entries of the append-buffer, before the replay (which sets bits too), and
///          replay_late() writes them once the spans are written, by a later finish(f) if this
///          one has no f. @p before: per entry, the spans that failed before it. Only for a phase
///          that failed a span: 4 bytes a chunk, a span and an entry while listing.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::keep_late(unsigned long long spans, unsigned long long appends, const unsigned* before)
{
    const Writer<T, S, V>        w  = make_writer();
    const auto                   nc = static_cast<std::size_t>(n_chunks_);
    const DeviceBuffer<unsigned> head(nc);
    const DeviceBuffer<unsigned> next(static_cast<std::size_t>(spans));
    zero(head.get(), nc);
    kernels::link_spans<T, S, V><<<256, 256>>>(w, spans, head.get(), next.get());
    const auto blocks = static_cast<unsigned int>(spans < 4096 ? spans : 4096);
    const auto list   = [&](std::int64_t* index, T* value) // counted only if nullptr
    {
        zero(scratch_, 1);
        if (appends != 0)
        {
            kernels::late_appends<T, S, V>
                <<<256, 256>>>(w, appends, before, head.get(), next.get(), index, value, scratch_);
        }
        kernels::late_writes<T, S, V><<<blocks, 256>>>(w, spans, index, value, scratch_);
        synchronize();
    };
    list(nullptr, nullptr);
    unsigned long long n = 0;
    copy(&n, scratch_, 1);
    if (n != 0)
    {
        late_index_ = DeviceBuffer<std::int64_t>(static_cast<std::size_t>(n));
        late_value_ = DeviceBuffer<T>(static_cast<std::size_t>(n));
        list(late_index_.get(), late_value_.get());
    }
    n_late_    = n;
    late_kept_ = true;
}

/// @details After the spans, every buffer settled: assign() again, the chunks the spans left
///          compressed taking a buffer, through the append-buffer if the arena runs out.
/// @return the buffers that took beyond the arena.
template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::replay_late()
{
    kernels::replay_appends<T, S, V><<<256, 256>>>(make_writer(), late_index_.get(), late_value_.get(), n_late_);
    synchronize();
    n_late_                         = 0;
    const unsigned long long needed = replay_appends(0);
    settle();
    late_index_.reset();
    late_value_.reset();
    return needed;
}

/// @details One warp per chunk (the prototype: 85% to 102% of the stream read at S = 1024 on
///          the GH200 and the MI300A when every chunk folds back), at most 65536 blocks of 256
///          threads, grid-stride beyond.
template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::compress()
{
    synchronize();
    copy(seen_, counters_, 1);
    compress_begin();
    synchronize();
    FoldCounts counts{};
    copy(&counts, folds_, 1);
    return compress_end(counts);
}

template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::compress_range(std::int64_t lo, std::int64_t hi)
{
    if constexpr (V == Variant::pattern)
    {
        return compress();
    }
    else
    {
        lo = lo < 0 ? 0 : lo;
        hi = hi > n_ ? n_ : hi;
        synchronize();
        copy(seen_, counters_, 1);
        if (hi > lo)
        {
            compress_begin(lo / S, (hi + S - 1) / S);
        }
        else
        {
            compress_begin(0, 0); // the pending fresh buffers settled all the same
        }
        synchronize();
        FoldCounts counts{};
        copy(&counts, folds_, 1);
        return compress_end(counts);
    }
}

/// @details A fresh buffer left by a kernel without finish() would fold on its unwritten
///          elements: settled first, from the fresh list, as counter_slot().host counts them;
///          with appends, failed spans or parked buffers left too, by finish_end() (which
///          throws as finish() does: an overflowed append-buffer, spans that need finish(f)).
///          After a finish() there is none (its settle emptied the count), and the scan of every
///          descriptor that settle() is (GH200, 2^30 elements: 70 us an array, as much as the pass
///          itself) is not run for nothing (GH200 and MI300A, kokkos_shrink_bench's small
///          windows: compress() 213 -> 153 and 215 -> 151 ms for 200 passes).
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::compress_begin(std::int64_t c_begin, std::int64_t c_end)
{
    c_end                       = c_end < 0 || c_end > n_chunks_ ? n_chunks_ : c_end;
    c_begin                     = c_begin < 0 ? 0 : c_begin;
    const WriteCounters& left   = *seen_;
    const bool           parked = left.n_lost != 0 || left.cas_lost != cas_lost_seen_;
    if (left.n_append != 0 || left.n_failed != 0 || parked)
    {
        // The kernel without finish() left more than fresh buffers: the phase is finished here.
        // Settling alone cleared the `written` bits, and the finish() that came after the pass
        // replayed the appends over the elements written directly after them: the older value
        // read back.
        finish_end();
    }
    else if (left.fresh != 0)
    {
        settle_listed(left.fresh); // past the list's capacity: settle()'s scan
    }
    zero(folds_, 1);
    arena_.normalise();
    if (c_end > c_begin)
    {
        if constexpr (V == Variant::pattern)
        {
            compress_begin_pattern();
        }
        else
        {
            const std::int64_t warps_per_block = 256 / warp_size;
            const std::int64_t blocks          = (c_end - c_begin + warps_per_block - 1) / warps_per_block;
            kernels::compress_chunks<T, S, V><<<static_cast<unsigned int>(blocks < 65536 ? blocks : 65536), 256>>>(
                desc_.get(), n_, arena_.ref(), second_, fold_only(), folds_, born_.get(), c_begin, c_end);
        }
    }
    else if constexpr (V == Variant::pattern)
    {
        zero(rep_count_.get(), 1); // no pass: no repeat for compress_end() to admit, not the last pass's
    }
}

/// @details pattern: the pass kernel (motif.h) into scratch_, its set of hashes and its
///          repeats emptied first.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::compress_begin_pattern()
{
    const std::int64_t warps_per_block = 256 / warp_size;
    const std::int64_t blocks          = (n_chunks_ + warps_per_block - 1) / warps_per_block;
    zero(folds_, 1);
    zero(rep_count_.get(), 1);
    zero(seen_hash_.get(), static_cast<std::size_t>(seen_slots_));
    kernels::compress_pattern<T, S><<<static_cast<unsigned int>(blocks < 65536 ? blocks : 65536), 256>>>(
        desc_.get(), n_, arena_.ref(), MotifTable<T>{motifs_.get(), motif_hash_.get(), n_motifs_},
        MotifRepeats{seen_hash_.get(), seen_slots_ - 1, rep_chunk_.get(), rep_hash_.get(), rep_count_.get(),
                     motif_repeats},
        reinterpret_cast<unsigned long long*>(folds_)); // FoldCounts::folded, its first member
}

template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::compress_end(FoldCounts counts)
{
    unsigned long long folded = counts.folded;
    if constexpr (V == Variant::pattern)
    {
        // After the pass (its repeats), before the arenas go back: the motifs it found admitted,
        // then the pass again, which matches every chunk against them (and may find more).
        for (int round = 0; round < 8 && admit_motifs() > 0; ++round)
        {
            compress_begin_pattern();
            synchronize();
            FoldCounts more{};
            copy(&more, folds_, 1);
            folded += more.folded;
        }
    }
    // The reserve kept: what the phases between two passes took, not one phase's headroom only.
    // Phases that each materialise new chunks until the pass folds them all back (a band of a
    // connectivity renumbered per iteration into motif chunks, compress() every 10) gave the
    // emptied arenas back at each pass and grew them again at nearly every phase after it: a
    // count of the arena, an allocation, its memset and the lost list refitted, about 90 us of
    // host time per phase (GH200, kokkos_shrink_bench's array_conn, against a 34 us kernel). The
    // peak is unchanged: those buffers were held just before the pass.
    peak_cycle_   = cycle_demand_ > peak_cycle_ ? cycle_demand_ : peak_cycle_;
    cycle_demand_ = 0;
    if (folded > 0)
    {
        const auto               chunks = static_cast<unsigned long long>(n_chunks_);
        const unsigned long long recent = headroom() > peak_cycle_ ? headroom() : peak_cycle_;
        // full_arena(): a buffer per chunk stays, which the next writer() would map again.
        const unsigned long long keep = full_arena_ ? chunks : recent;
        // The emptied arenas back to the device. Its count of the buffers in use is kept as the
        // free count of the next writer() (ensure_headroom), which counted them again, a kernel
        // and a wait: rarely an arena is freed (kokkos_shrink_bench zero_any 2^27, arenas from
        // 1/64: 2242 passes, none freed one; the two counts 260 ms of the loop on the GH200).
        unsigned long long in_use = 0;
        (void)arena_.release_free(keep < chunks ? keep : chunks, &in_use);
        free_hint_  = arena_.buffers() - in_use;
        free_known_ = true;
    }
    note_transient(counts.transient);
    return folded;
}

/// @details More than a quarter of the array: a loop in 4 steps or more (parallel_for_in_steps)
///          stays at or below it, one kernel over the whole array is far above. 64 MiB: no warning for the
///          small arrays of the validations, which still count.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::note_transient(unsigned long long transient)
{
    if (transient == 0 || 4 * transient <= static_cast<unsigned long long>(n_chunks_))
    {
        return;
    }
    transient_total_ += transient;
    const double mib = static_cast<double>(transient) * static_cast<double>(units * sizeof(P)) / 1048576.0;
    if (warned_transient_ || mib < 64.0 || !internal::device_warnings_on())
    {
        return;
    }
    warned_transient_ = true;
    char text[512];
    std::snprintf(text, sizeof text,
                  "compress() folded back %llu chunks (%.0f MiB, %.0f %% of the array) that the phases since the "
                  "previous compress() had materialised: their arena held a buffer for each only to give it "
                  "back. A uniform write over a range takes no buffer by fill_range / parallel_for_chunks; a "
                  "loop through the proxy holds 1.25/K of it by parallel_for_in_steps(lo, hi, K, f) of the "
                  "kokkos:: or arcane::Array facade (docs/gpu_design.md 7.3). CHUNK_LOG=compress=error "
                  "silences this.",
                  transient, mib, 100.0 * static_cast<double>(transient) / static_cast<double>(n_chunks_));
    internal::device_warning(text);
}

/// @details pattern, after the pass: its repeats, one per hash that two chunks or more share
///          (motif.h); each hash not in the table yet is admitted, its chunk normalised into
///          the table. Returns the motifs admitted. Waits; copies one counter when there is none.
template <typename T, unsigned int S, Variant V>
unsigned long long Array<T, S, V>::admit_motifs()
{
    synchronize();
    unsigned long long count = 0;
    copy(&count, rep_count_.get(), 1);
    if (count == 0 || n_motifs_ == max_motifs)
    {
        return 0;
    }
    const auto                      m = static_cast<std::size_t>(count < motif_repeats ? count : motif_repeats);
    std::vector<std::int64_t>       chunks(m);
    std::vector<unsigned long long> hashes(m);
    copy(chunks.data(), rep_chunk_.get(), m);
    copy(hashes.data(), rep_hash_.get(), m);
    unsigned long long admitted = 0;
    for (std::size_t k = 0; k < m && n_motifs_ < max_motifs; ++k)
    {
        // Already in the table: two shapes of one hash (a collision), or one hash twice in the
        // set (its bit 0): not admitted again.
        if (std::find(motif_hash_host_.begin(), motif_hash_host_.end(), hashes[k]) != motif_hash_host_.end())
        {
            continue;
        }
        kernels::make_motif<T, S>
            <<<1, 256>>>(desc_.get(), chunks[k], motifs_.get() + static_cast<std::size_t>(n_motifs_) * S);
        motif_hash_host_.push_back(hashes[k]);
        ++n_motifs_;
        ++admitted;
    }
    if (admitted > 0)
    {
        copy(motif_hash_.get(), motif_hash_host_.data(), motif_hash_host_.size());
    }
    return admitted;
}

/// @details pattern, assign(): the table entry of a state's motif @p motif (S elements), added
///          normalised to @p table if no entry holds the same shape; @p sources, the state's
///          pointer of each entry, spares the comparison when chunks share their motif's
///          pointer (an export's motif chunks do). -1 past max_motifs.
template <typename T, unsigned int S, Variant V>
int Array<T, S, V>::state_motif(const T* motif, std::vector<T>& table, std::vector<const T*>& sources)
{
    for (std::size_t k = sources.size(); k-- > 0;)
    {
        if (sources[k] == motif)
        {
            return static_cast<int>(k);
        }
    }
    std::vector<T> norm(S);
    for (unsigned int e = 0; e < S; ++e)
    {
        norm[e] = shrink_array::internal::wrapping_sub(motif[e], motif[0]);
    }
    for (std::size_t k = 0; k < sources.size(); ++k)
    {
        if (std::equal(norm.begin(), norm.end(), table.begin() + static_cast<std::ptrdiff_t>(k * S)))
        {
            sources[k] = motif; // the latest pointer of this shape, found first next time
            return static_cast<int>(k);
        }
    }
    if (sources.size() == static_cast<std::size_t>(max_motifs))
    {
        return -1;
    }
    table.insert(table.end(), norm.begin(), norm.end());
    sources.push_back(motif);
    return static_cast<int>(sources.size() - 1);
}

/// @details pattern: a whole motif chunk stays a motif chunk, its motif in the table
///          (state_motif; the table is replaced, as every chunk is), its hash computed on the
///          device. The materialised chunks (and, in the other variants or past max_motifs,
///          the motif chunks) are filled on the host into a staging buffer (a motif
///          expanded), copied in batches, and each batch's chunks take a buffer from
///          the arena on the device; the tail of the last chunk holds T{}. A chunk compressed
///          to a value this variant does not fold to (folds_to: zero, another value than T{};
///          zero_or_value, neither T{} nor the second value) is materialised too, every
///          element that value.
template <typename T, unsigned int S, Variant V>
template <std::ranges::input_range R>
    requires(V == Variant::zero_any)
void Array<T, S, V>::set_compress_only(const R& values)
{
    if (std::ranges::empty(values))
    {
        only_host_.reset();
        only_n_   = 0;
        only_dev_ = DeviceBuffer<T>();
        return;
    }
    const shrink_array::internal::CompressOnlyFilter<T> f(std::ranges::begin(values), std::ranges::end(values));
    only_n_    = f.values().size();
    only_host_ = std::make_unique<T[]>(only_n_);
    std::copy(f.values().begin(), f.values().end(), only_host_.get());
    only_dev_ = DeviceBuffer<T>(only_n_, where_);
    copy(only_dev_.get(), only_host_.get(), only_n_);
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::assign(const ArrayState<T>& state)
{
    refuse_pending_spans("assign"); // spans_pending(): spans that name chunks, in a list this may reallocate
    const auto nc = static_cast<std::size_t>(n_chunks_);
    if (state.chunk_size != S || state.size != static_cast<std::size_t>(n_) || state.chunks.size() < nc)
    {
        throw std::runtime_error("shrink_array::device::Array::assign: a state of " + std::to_string(state.size) +
                                 " elements at chunk size " + std::to_string(state.chunk_size) + " for an array of " +
                                 std::to_string(n_) + " at " + std::to_string(S));
    }
    synchronize();
    settle();
    // What may fail for want of memory first -- the state read, the arena grown to its
    // materialised chunks, the staging buffers --, the array untouched until then: before, it
    // had released its buffers already, and a failure left descriptors without a buffer,
    // neither the old contents nor the state's.
    T second = second_;
    if constexpr (V == Variant::zero_or_value && !is_packed_bit_v<T>)
    {
        if (state.has_second_value)
        {
            second = state.second_value;
        }
    }
    std::vector<ChunkDesc<T, V>> h(nc);
    std::vector<std::int64_t>    mats;
    std::vector<T>               motif_table;   // pattern: the state's motifs, normalised
    std::vector<const T*>        motif_sources; // pattern: the state's pointer of each entry
    for (std::size_t c = 0; c < nc; ++c)
    {
        const ChunkState<T>& cs = state.chunks[c];
        // zero, zero_or_value, zero_any with a CompressOnly list: a chunk compressed to a
        // value they do not fold to is materialised, filled with it.
        const bool constant =
            (cs.kind == ChunkKind::first_value || cs.kind == ChunkKind::second_value) &&
            folds_to<V>(cs.value, second, FoldOnly<T>{only_host_.get(), static_cast<unsigned>(only_n_)});
        h[c].buf = nullptr;
        if constexpr (V != Variant::zero)
        {
            h[c].constant = constant ? cs.value : T{};
        }
        if constexpr (V == Variant::pattern)
        {
            h[c].motif = nullptr;
            // A whole motif chunk stays one: its motif normalised into the table (motif[0] = 0,
            // the offset moved by motif[0]). The partial last one, or past max_motifs motifs,
            // is materialised (the next pass may find its motif again).
            const bool whole = (c + 1) * S <= state.size;
            if (cs.kind == ChunkKind::motif && whole)
            {
                const int entry = state_motif(cs.data, motif_table, motif_sources);
                if (entry >= 0)
                {
                    h[c].motif    = motifs_.get() + static_cast<std::size_t>(entry) * S;
                    h[c].constant = shrink_array::internal::motif_element(cs.data[0], cs.value);
                    continue;
                }
            }
        }
        if (!constant)
        {
            mats.push_back(static_cast<std::int64_t>(c));
        }
    }
    if (arena_.buffers() < mats.size())
    {
        arena_.grow(mats.size() - arena_.buffers()); // every buffer is free once the array's are released
        fit_lost_list();
    }
    // No more than the chunks to transfer: an array with few or none of them (Array(state) of a
    // compressed array) took the whole 64 MiB on the device and on the host.
    const std::size_t                      batch   = std::clamp<std::size_t>(mats.size(), 1, batch_chunks());
    const auto                             staging = std::make_unique_for_overwrite<P[]>(batch * units);
    const DeviceBuffer<P>                  d_stage(batch * units);
    const DeviceBuffer<std::int64_t>       d_idx(batch);
    const DeviceBuffer<unsigned long long> d_fail(1);
    zero(d_fail.get(), 1);
    // From here the array is replaced.
    arena_.normalise();
    if (n_chunks_ > 0)
    {
        kernels::release_all<T, S, V><<<256, 256>>>(desc_.get(), n_chunks_, arena_.ref());
    }
    synchronize();
    second_ = second;
    if constexpr (V == Variant::pattern)
    {
        n_motifs_ = 0; // every chunk is replaced: the table with them
        motif_hash_host_.clear();
        // The repeats the last pass recorded name chunks of the array replaced: with the table
        // full they had stayed, and a compress() that runs no pass (an empty array) admitted
        // them into the emptied table -- make_motif on a chunk without a buffer, a device fault.
        zero(rep_count_.get(), 1);
    }
    copy(desc_.get(), h.data(), nc);
    if constexpr (V == Variant::pattern)
    {
        if (!motif_sources.empty())
        {
            n_motifs_ = static_cast<int>(motif_sources.size());
            copy(motifs_.get(), motif_table.data(), motif_table.size());
            kernels::hash_motifs<T, S>
                <<<static_cast<unsigned int>(n_motifs_), warp_size>>>(motifs_.get(), n_motifs_, motif_hash_.get());
            motif_hash_host_.resize(motif_sources.size());
            copy(motif_hash_host_.data(), motif_hash_.get(), motif_hash_host_.size());
        }
    }
    for (std::size_t first = 0; first < mats.size(); first += batch)
    {
        const std::size_t count = mats.size() - first < batch ? mats.size() - first : batch;
        for (std::size_t k = 0; k < count; ++k)
        {
            const auto           c     = static_cast<std::size_t>(mats[first + k]);
            const ChunkState<T>& cs    = state.chunks[c];
            const std::size_t    valid = state.size - c * S < S ? state.size - c * S : S;
            P* const             out   = staging.get() + k * units;
            if constexpr (is_packed_bit_v<T>)
            {
                // A host BitArray chunk: S / 64 words of 64 bits (chunk/internal/bit_words.h), the
                // same bytes as S / 32 words of 32 (packed.h); the bits past the size cleared. A
                // constant chunk always folds (false or true): never here.
                std::memcpy(out, cs.data, buffer_bytes);
                for (unsigned int u = 0; u < units; ++u)
                {
                    out[u] &= valid_bits<T>(u, static_cast<unsigned int>(valid));
                }
            }
            else
            {
                for (std::size_t e = 0; e < S; ++e)
                {
                    out[e] = e >= valid                           ? T{}
                             : cs.kind == ChunkKind::materialised ? cs.data[e]
                             : cs.kind == ChunkKind::motif ? shrink_array::internal::motif_element(cs.data[e], cs.value)
                                                           : cs.value; // a constant it does not fold to
                }
            }
        }
        copy(d_stage.get(), staging.get(), count * units);
        copy(d_idx.get(), mats.data() + first, count);
        kernels::upload_chunks<T, S, V><<<static_cast<unsigned int>(count < 65535 ? count : 65535), 256>>>(
            desc_.get(), arena_.ref(), d_idx.get(), d_stage.get(), count, d_fail.get());
        synchronize();
    }
    unsigned long long failed = 0;
    copy(&failed, d_fail.get(), 1);
    if (failed != 0)
    {
        throw std::runtime_error("shrink_array::device::Array::assign: the arena ran out");
    }
    free_known_ = false; // buffers released and taken outside a phase: counted at the next finish()
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] ArrayImage<T> Array<T, S, V>::image() const
{
    const auto nc = static_cast<std::size_t>(n_chunks_);
    synchronize();
    std::vector<ChunkDesc<T, V>> h(nc);
    copy(h.data(), desc_.get(), nc);
    ArrayImage<T> img;
    img.state.size       = static_cast<std::size_t>(n_);
    img.state.chunk_size = S;
    if constexpr (V == Variant::zero_or_value && !is_packed_bit_v<T>)
    {
        img.state.has_second_value = !same_value(second_, T{});
        img.state.second_value     = second_;
    }
    img.state.chunks.resize(nc);
    std::vector<std::int64_t> mats;
    std::vector<std::int64_t> motif_chunks; // pattern: exported as ChunkKind::motif
    for (std::size_t c = 0; c < nc; ++c)
    {
        if (is_fresh(h[c].buf))
        {
            throw std::runtime_error("shrink_array::device::Array::image: a write phase without finish()");
        }
        if constexpr (V == Variant::pattern)
        {
            if (h[c].buf == nullptr && h[c].motif != nullptr)
            {
                motif_chunks.push_back(static_cast<std::int64_t>(c));
                continue;
            }
        }
        if (h[c].buf == nullptr)
        {
            const T    value = constant_of(h[c]);
            const bool first = same_value(value, T{});
            img.state.chunks[c] =
                ChunkState<T>{first ? ChunkKind::first_value : ChunkKind::second_value, value, nullptr};
        }
        else
        {
            mats.push_back(static_cast<std::int64_t>(c));
        }
    }
    // pattern: the motif table after the materialised chunks' elements, for the motif chunks.
    // Bit: a chunk's elements are its S / 8 bytes, the host BitArray's 64-bit words (packed.h).
    constexpr std::size_t chunk_elems      = buffer_bytes / sizeof(T); // S, or S / 8 Bit-sized bytes
    const std::size_t     table            = motif_chunks.empty() ? 0 : static_cast<std::size_t>(n_motifs_) * S;
    img.elements                           = std::make_unique_for_overwrite<T[]>(mats.size() * chunk_elems + table);
    const std::size_t                batch = std::clamp<std::size_t>(mats.size(), 1, batch_chunks()); // as assign()
    const DeviceBuffer<P>            d_stage(batch * units);
    const DeviceBuffer<std::int64_t> d_idx(batch);
    for (std::size_t first = 0; first < mats.size(); first += batch)
    {
        const std::size_t count = mats.size() - first < batch ? mats.size() - first : batch;
        copy(d_idx.get(), mats.data() + first, count);
        kernels::gather_chunks<T, S, V><<<static_cast<unsigned int>(count < 65535 ? count : 65535), 256>>>(
            desc_.get(), d_idx.get(), d_stage.get(), count);
        synchronize();
        copy(reinterpret_cast<P*>(img.elements.get() + first * chunk_elems), d_stage.get(), count * units);
    }
    for (std::size_t k = 0; k < mats.size(); ++k)
    {
        img.state.chunks[static_cast<std::size_t>(mats[k])] =
            ChunkState<T>{ChunkKind::materialised, T{}, img.elements.get() + k * chunk_elems};
    }
    if constexpr (V == Variant::pattern)
    {
        if (table != 0)
        {
            T* const host_table = img.elements.get() + mats.size() * chunk_elems;
            copy(host_table, motifs_.get(), table);
            for (const std::int64_t c : motif_chunks)
            {
                const ChunkDesc<T, V>& d     = h[static_cast<std::size_t>(c)];
                const std::size_t      entry = static_cast<std::size_t>(d.motif - motifs_.get()) / S;
                img.state.chunks[static_cast<std::size_t>(c)] =
                    ChunkState<T>{ChunkKind::motif, d.constant, host_table + entry * S};
            }
        }
    }
    return img;
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] unsigned long long Array<T, S, V>::materialised() const
{
    zero(scratch_, 1);
    kernels::count_materialised<<<256, 256>>>(desc_.get(), n_chunks_, scratch_);
    synchronize();
    unsigned long long h = 0;
    copy(&h, scratch_, 1);
    return h;
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] WriteCounters Array<T, S, V>::write_counters() const
{
    WriteCounters c{};
    copy(&c, counters_, 1);
    return c;
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] unsigned long long Array<T, S, V>::cas_lost() const
{
    WriteCounters c{};
    copy(&c, counters_, 1);
    return c.cas_lost;
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] std::vector<T> Array<T, S, V>::to_host() const
{
    std::vector<T>        out(static_cast<std::size_t>(n_));
    const DeviceBuffer<T> d(out.size());
    if (n_ > 0)
    {
        kernels::expand<<<1024, 256>>>(view(), d.get());
    }
    synchronize();
    copy(out.data(), d.get(), out.size());
    return out;
}

/**
 * @brief The host's write access to a shared-memory array (Array::host_writer(), the hybrid
 *        mode): a handle, copied into each host thread.
 * @details assign(i, v): a buffered chunk gets a store. A compressed chunk: nothing if v is what
 *          element i reads; otherwise a buffer from the arena (lock-free, from the chunk's shard
 *          as on the device; the arena grown by one thread when exhausted), pre-filled with what
 *          the chunk reads, v stored, published by a CAS on the descriptor -- a thread that loses
 *          it sets its buffer aside (given back at end_host_write()) and stores into the winner's. Distinct threads
 * write distinct elements, as in a kernel.
 */
template <typename T, unsigned int S, Variant V>
class HostWriter
{
  public:
    /// @brief a(i) = @p v.
    void assign(std::int64_t i, T v) const;

    /// @brief a(i), what this phase wrote included.
    [[nodiscard]] T load(std::int64_t i) const noexcept
    {
        ChunkDesc<T, V>& d   = a_->desc_.get()[i / S];
        const auto       e   = static_cast<unsigned int>(i % S);
        P* const         buf = std::atomic_ref<P*>(d.buf).load(std::memory_order_acquire);
        return buf != nullptr ? elem_load<T>(buf, e) : unwritten_of(d, e);
    }

    /// @brief Elements.
    [[nodiscard]] std::int64_t size() const noexcept
    {
        return a_->size();
    }

  private:
    using P = unit_t<T>;
    friend class Array<T, S, V>;
    explicit HostWriter(Array<T, S, V>* a) noexcept : a_(a) {}

    /// @brief Element @p e of @p buf = @p v, other host threads writing the other elements of
    ///        its unit (Bit: an atomic or / and of its bit).
    static void store(P* buf, unsigned int e, T v) noexcept
    {
        if constexpr (is_packed_bit_v<T>)
        {
            std::atomic_ref<unsigned> word(buf[e >> 5]);
            const unsigned            bit = 1U << (e & 31U);
            if (static_cast<bool>(v))
            {
                (void)word.fetch_or(bit, std::memory_order_relaxed);
            }
            else
            {
                (void)word.fetch_and(~bit, std::memory_order_relaxed);
            }
        }
        else
        {
            buf[e] = v;
        }
    }

    Array<T, S, V>* a_;
};

template <typename T, unsigned int S, Variant V>
void HostWriter<T, S, V>::assign(std::int64_t i, T v) const
{
    const std::int64_t  c = i / S;
    const auto          e = static_cast<unsigned int>(i % S);
    ChunkDesc<T, V>&    d = a_->desc_.get()[c];
    std::atomic_ref<P*> ref(d.buf);
    P*                  buf = ref.load(std::memory_order_acquire);
    if (buf == nullptr)
    {
        if (same_value(unwritten_of(d, e), v))
        {
            return; // what the chunk reads already
        }
        P* const mine = a_->host_take(c);
        bool     flat = true; // the chunk reads one value: a fill
        if constexpr (V == Variant::pattern)
        {
            flat = d.motif == nullptr;
        }
        if (flat)
        {
            std::fill_n(mine, Array<T, S, V>::units, unit_of(constant_of(d)));
        }
        else
        {
            for (unsigned int k = 0; k < S; ++k)
            {
                mine[k] = unwritten_of(d, k);
            }
        }
        store(mine, e, v); // not published yet: no other thread writes it
        if (ref.compare_exchange_strong(buf, mine, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return;
        }
        a_->host_give_back(mine); // another thread published first: buf is its buffer
    }
    store(buf, e, v);
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] View<T, S, V> Array<T, S, V>::host_view() const
{
    if (where_ != Memory::shared)
    {
        throw std::logic_error("shrink_array::device::Array::host_view: an array in device memory "
                               "(Memory::shared for the host)");
    }
    synchronize();
    return view();
}

template <typename T, unsigned int S, Variant V>
[[nodiscard]] HostWriter<T, S, V> Array<T, S, V>::host_writer()
{
    if (where_ != Memory::shared)
    {
        throw std::logic_error("shrink_array::device::Array::host_writer: an array in device memory "
                               "(Memory::shared for the host)");
    }
    refuse_pending_spans("host_writer");
    restore_full_arena();
    synchronize();
    arena_.normalise_host();
    return HostWriter<T, S, V>(this);
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::end_host_write()
{
    arena_.normalise_host();
    for (P* const buf : host_lost_)
    {
        if constexpr (zero_filled_v<T, S, V>)
        {
            std::fill_n(buf, units, P{}); // filled before its publication was lost
        }
        arena_.give_back_host(buf);
    }
    host_lost_.clear();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    free_known_ = false;
}

/// @details The takes run at once (DeviceArena::take_host, lock-free) under the shared side of
///          host_grow_; an exhausted arena is grown by one thread alone, by an eighth (one buffer
///          at least), after it looked again: the host phase has no failed span to write again,
///          it takes what it needs.
template <typename T, unsigned int S, Variant V>
[[nodiscard]] typename Array<T, S, V>::P* Array<T, S, V>::host_take(std::int64_t c)
{
    {
        const std::shared_lock<std::shared_mutex> lock(host_grow_);
        if (P* const buf = arena_.take_host(c); buf != nullptr)
        {
            return buf;
        }
    }
    const std::unique_lock<std::shared_mutex> lock(host_grow_);
    if (P* const buf = arena_.take_host(c); buf != nullptr)
    {
        return buf; // another thread grew it
    }
    grow_arena(arena_.buffers() / 8 + 1, true);
    return arena_.take_host(c);
}

/// @details Kept until end_host_write(): a push onto a free-stack segment while other threads pop
///          it is what the device never does either.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::host_give_back(P* buf)
{
    const std::lock_guard<std::mutex> lock(host_lost_mutex_);
    host_lost_.push_back(buf);
}

/// @details The tables a chunk has an entry in: the descriptors (copied), the `written` and
///          `appended` bitmaps (all clear between phases), the failed-span list (two per
///          chunk), and in pattern the pass's set of hashes (cleared by every pass). The arena,
///          the lost and fresh lists follow the buffers, not the chunks.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::set_table_capacity(std::int64_t chunks)
{
    // Every new table allocated and filled before one replaces the old: a throw leaves the
    // array as it was.
    const auto                       cap    = static_cast<std::size_t>(chunks);
    const auto                       bits   = (cap + 31) / 32 + 1;
    const auto                       failed = 2 * static_cast<unsigned long long>(cap) + 1;
    DeviceBuffer<ChunkDesc<T, V>>    desc(cap, where_);
    DeviceBuffer<unsigned>           written(cap * Writer<T, S, V>::table_words);
    const auto                       notes = Writer<T, S, V>::note_words(cap);
    DeviceBuffer<unsigned>           appended(notes);
    DeviceBuffer<unsigned>           born(bits); // the bits of the old size dropped: a count, not a state
    DeviceBuffer<Span>               failed_spans(static_cast<std::size_t>(failed));
    DeviceBuffer<unsigned long long> seen;
    unsigned long long               slots = seen_slots_;
    if constexpr (V == Variant::pattern)
    {
        slots = 1024;
        while (slots < 2 * static_cast<unsigned long long>(cap) && slots < (1ULL << 21))
        {
            slots *= 2;
        }
        if (slots != seen_slots_)
        {
            seen = DeviceBuffer<unsigned long long>(static_cast<std::size_t>(slots));
        }
    }
    if (n_chunks_ > 0)
    {
        copy(desc.get(), desc_.get(), static_cast<std::size_t>(n_chunks_));
    }
    if (cap > 0)
    {
        zero(written.get(), cap * Writer<T, S, V>::table_words);
    }
    zero(appended.get(), notes);
    zero(born.get(), bits);
    desc_            = std::move(desc);
    written_         = std::move(written);
    appended_        = std::move(appended);
    born_            = std::move(born);
    failed_          = std::move(failed_spans);
    failed_capacity_ = failed;
    if (seen.get() != nullptr)
    {
        seen_hash_  = std::move(seen);
        seen_slots_ = slots;
    }
    cap_chunks_ = chunks;
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::reserve(std::int64_t n)
{
    refuse_pending_spans("reserve"); // spans_pending(): spans that name chunks, in a list this may reallocate
    if (n < 0)
    {
        throw std::length_error("shrink_array::device::Array::reserve: a negative size");
    }
    const std::int64_t chunks = (n + S - 1) / S;
    if (chunks > cap_chunks_)
    {
        synchronize();
        set_table_capacity(chunks);
    }
}

/// @details Shrinking: the chunks past the new size give their buffers back (release_all on
///          them; their descriptors are set again when the array grows over them). The
///          elements of the new last chunk past the size keep what they held: a growth writes
///          them again.
template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::resize(std::int64_t n, T value)
{
    refuse_pending_spans("resize"); // spans_pending(): spans that name chunks, in a list this may reallocate
    if (n < 0)
    {
        throw std::length_error("shrink_array::device::Array::resize: a negative size");
    }
    synchronize();
    const std::int64_t old_n  = n_;
    const std::int64_t old_nc = n_chunks_;
    const std::int64_t nc     = (n + S - 1) / S;
    if (nc < old_nc)
    {
        arena_.normalise();
        kernels::release_all<T, S, V><<<256, 256>>>(desc_.get() + nc, old_nc - nc, arena_.ref());
        synchronize();
        free_known_ = false;
    }
    // What may throw for want of memory first, the tables then the arena: the size and the
    // descriptors change only after them, so that a failed growth leaves the array as it was.
    if (nc > cap_chunks_)
    {
        const std::int64_t grown = cap_chunks_ + cap_chunks_ / 2;
        set_table_capacity(nc > grown ? nc : grown);
    }
    if (old_nc == 0 && nc > 0 && arena_.move_in_place(static_cast<unsigned long long>(nc)))
    {
        // An array built empty (Array(0) then resize(n), a re-chunk's destination) learns its
        // size here: its arena in a virtual range, as Array(n)'s. Before, it never was.
        fit_lost_list();
        free_known_ = false;
    }
    if (full_arena_ && arena_.buffers() < static_cast<unsigned long long>(nc))
    {
        // Doubled at least: a size grown a chunk at a time takes log2 arenas, not one each
        // (max_arenas).
        const unsigned long long more = static_cast<unsigned long long>(nc) - arena_.buffers();
        grow_arena(more > arena_.buffers() ? more : arena_.buffers());
    }
    if (nc > old_nc)
    {
        kernels::init_desc<<<256, 256>>>(desc_.get() + old_nc, nc - old_nc, T{});
    }
    n_        = n;
    n_chunks_ = nc;
    // [old_n, n): value. The new chunks read T{}: nothing to write when value is T{} and the
    // old size ended on a chunk boundary.
    if (n > old_n && (!same_value(value, T{}) || old_n % S != 0))
    {
        parallel_for_chunks(old_n, n, FillWith<T>{value});
    }
    synchronize();
}

template <typename T, unsigned int S, Variant V>
void Array<T, S, V>::shrink_to_fit()
{
    refuse_pending_spans("shrink_to_fit"); // spans_pending(): spans that name chunks, in a list this may reallocate
    (void)compress();
    // The buffers in use moved to the range's start first: an Array(n)'s first arena, a buffer
    // per chunk, goes back past them (release_free() alone gives back only past the last one).
    (void)arena_.compact_in_place(desc_.get(), n_chunks_);
    free_known_ = false;
    if (cap_chunks_ > n_chunks_)
    {
        set_table_capacity(n_chunks_);
    }
}

/// @brief The counters of the @p n arrays of @p slots (CounterSlot, FoldSlot) copied into
///        their pinned host copies, one gather_counters launch per gather_max arrays, then one
///        synchronize(): the waits of finish_all() and compress_all(), which arrays known at run
///        time share too (facade::finish_all, facade::compress_all over DynArrays).
template <typename Slot>
void wait_counters(const Slot* slots, int n)
{
    using C = std::remove_cv_t<std::remove_pointer_t<decltype(Slot::device)>>;
    for (int k = 0; k < n; k += kernels::gather_max)
    {
        kernels::CounterGather<C> g{};
        g.n = n - k < kernels::gather_max ? n - k : kernels::gather_max;
        for (int j = 0; j < g.n; ++j)
        {
            g.src[j] = slots[k + j].device;
            g.dst[j] = slots[k + j].host;
        }
        kernels::gather_counters<<<1, 32>>>(g);
    }
    synchronize();
}

/// @brief The errors of the arrays finish_all() finishes: one that throws no longer leaves
///        the next ones unfinished (their appends not replayed, their fresh buffers not
///        settled, their phase left open). Each step runs; then the one error is rethrown as
///        it was, or several are reported in one std::runtime_error, each with its array's
///        position in the call.
class FinishErrors
{
  public:
    /// @brief @p step() for the array at @p index; what it throws is kept, not propagated.
    template <typename F>
    void run(int index, F&& step);

    /// @brief Throws what run() kept, if anything.
    void rethrow() const;

  private:
    void keep(int index, const char* what);

    std::exception_ptr first_;
    std::string        what_;
    int                count_ = 0;
};

template <typename F>
void FinishErrors::run(int index, F&& step)
{
    try
    {
        static_cast<F&&>(step)();
    }
    catch (const std::exception& e)
    {
        keep(index, e.what());
    }
    catch (...)
    {
        keep(index, "an exception not derived from std::exception");
    }
}

inline void FinishErrors::rethrow() const
{
    if (count_ == 1)
    {
        std::rethrow_exception(first_);
    }
    if (count_ > 1)
    {
        throw std::runtime_error("shrink_array::device::finish_all: " + std::to_string(count_) +
                                 " arrays failed, every array finished: " + what_);
    }
}

inline void FinishErrors::keep(int index, const char* what)
{
    if (count_ == 0)
    {
        first_ = std::current_exception();
    }
    what_ += (count_ == 0 ? "" : "; ") + std::string("array ") + std::to_string(index) + ": " + what;
    ++count_;
}

/// @brief finish() of every array of @p a with one wait for all: their counters copied into
///        pinned host memory by one kernel (per gather_max arrays), one synchronize(), each
///        array finished from its copy. A phase that wrote several arrays (kokkos_shrink_bench's
///        five) waited once per array, a synchronisation and a blocking copy each: most of such
///        a phase's time when its kernels are small.
/// @throws What an array's finish() throws, after every array is finished (FinishErrors):
///         that exception when one array failed, a std::runtime_error naming each when more.
template <typename... A>
void finish_all(A&... a)
{
    FinishErrors      errors;
    const CounterSlot slots[] = {a.counter_slot()...};
    constexpr int     n       = static_cast<int>(sizeof...(A));
    wait_counters(slots, n);
    if constexpr (n <= kernels::settle_batch_max)
    {
        // The arrays whose phase only published fresh buffers: one settle kernel for all of
        // them, not one each (GH200, kokkos_shrink_bench's fifteen arrays: a launch of about
        // 2.5 us of host time and 3 us of device time per array and per phase, run one after
        // the other, against a window's kernel of 30 us).
        const unsigned long long counts[] = {a.batch_settle_count()...};
        kernels::SettleBatch     batch{};
        unsigned long long       total = 0;
        for (int j = 0; j < n; ++j)
        {
            batch.first[j] = total;
            total += counts[j];
        }
        batch.first[n] = total;
        if (total != 0)
        {
            const unsigned long long warps_per_block = 256 / warp_size;
            const unsigned long long blocks          = (total + warps_per_block - 1) / warps_per_block;
            kernels::settle_listed_all<<<static_cast<unsigned int>(blocks < 65536 ? blocks : 65536), 256>>>(
                batch, a.settle_writer()...);
        }
        int j = 0;
        (
            [&]
            {
                errors.run(j,
                           [&]
                           {
                               if (counts[j] != 0)
                               {
                                   a.batch_settle_done(counts[j]);
                               }
                               else
                               {
                                   a.finish_end();
                               }
                           });
                ++j;
            }(),
            ...);
    }
    else
    {
        int j = 0;
        (errors.run(j++, [&] { a.finish_end(); }), ...);
    }
    errors.rethrow();
}

/// @brief compress() of every array of @p a with two waits for all instead of two each: their
///        counters gathered by one kernel, one synchronize(), every pass launched, their counts
///        of folded chunks gathered by one kernel, one synchronize(), each array's end. Returns
///        the chunks folded back, every array's. kokkos_shrink_bench compresses five arrays
///        every tenth iteration.
template <typename... A>
unsigned long long compress_all(A&... a)
{
    constexpr int     n       = static_cast<int>(sizeof...(A));
    const CounterSlot slots[] = {a.counter_slot()...};
    wait_counters(slots, n);
    (a.compress_begin(), ...);
    const FoldSlot folds[] = {a.fold_slot()...};
    wait_counters(folds, n);
    return (a.compress_end(*a.fold_slot().host) + ...);
}

} // namespace shrink_array::device
