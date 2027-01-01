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
 * @file facade.h
 * @brief What the Kokkos and Arcane facades share (kokkos_adaptor.h, arcane_adaptor.h): the
 *        element of a write phase, the write access, the calls that wait for nothing, the
 *        slicing of a loop in steps, the DynArray machinery.
 *
 * @details Each facade derives its Array and DynArray from ArrayCore and DynArrayCore and adds
 *          the calls that order the library's kernels against the caller's: Kokkos::fence
 *          before them on the Kokkos side; on the Arcane side the queue passed to each call,
 *          its barrier before and a device synchronisation after. Nothing here launches a
 *          kernel or knows either framework.
 */

#include <array>       // std::array (DynArrayCore::sizes)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t, std::uint64_t
#include <memory>      // std::unique_ptr, std::make_unique
#include <optional>    // std::optional (DynArrayCore::make)
#include <span>        // std::span (compress_only_values)
#include <stdexcept>   // std::invalid_argument
#include <string>      // std::to_string
#include <type_traits> // std::is_trivially_copyable_v, std::integral_constant
#include <utility>     // std::as_const, std::move
#include <variant>     // std::variant, std::visit

#include "chunk/bit.h"                      // Bit, is_packed_bit_v (the BitArray facades)
#include "chunk/device/array.h"             // device::Array, Writer, View, Variant, ArrayState, ArrayImage
#include "chunk/device/chunk_desc.h"        // ChunkDesc (descriptor bytes)
#include "chunk/device/rechunk.h"           // ChunkSizeAdvisor, rechunked, restrict_best (DynArrayCore)
#include "chunk/internal/host_device.h"     // CHUNK_HD
#include "chunk/internal/instance_serial.h" // InstanceSerial

namespace shrink_array::device::facade
{

/// @brief One element in a write phase: `w(i) = v`, `w(i) += v` (and -=, *=, /=; |=, &=, ^= for
///        Bit), `T x = w(i)`.
template <typename T, unsigned int S, Variant V>
class Ref
{
  public:
    CHUNK_HD Ref(const Writer<T, S, V>& w, std::int64_t i) noexcept : w_(w), i_(i) {}
    Ref(const Ref&) noexcept = default;

    CHUNK_HD const Ref& operator=(T v) const noexcept
    {
        w_.assign(i_, v);
        return *this;
    }

    /// @brief `w(i) = w(j)`: the element @p other reads, not the reference. Without it the
    ///        copy assignment the class has (deleted: its reference member) was chosen over
    ///        operator=(T), and the statement did not compile.
    CHUNK_HD const Ref& operator=(const Ref& other) const noexcept
    {
        w_.assign(i_, other.w_.load(other.i_));
        return *this;
    }

    CHUNK_HD const Ref& operator+=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) + v);
        return *this;
    }

    CHUNK_HD const Ref& operator-=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) - v);
        return *this;
    }

    CHUNK_HD const Ref& operator*=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) * v);
        return *this;
    }

    CHUNK_HD const Ref& operator/=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) / v);
        return *this;
    }

    /// @brief Bit (DeviceBitArray): `w(i) |= b`, `&=`, `^=`, as the host BitArray's element.
    CHUNK_HD const Ref& operator|=(bool b) const noexcept
        requires(is_packed_bit_v<T>)
    {
        w_.assign(i_, Bit(static_cast<bool>(w_.load(i_)) || b));
        return *this;
    }

    CHUNK_HD const Ref& operator&=(bool b) const noexcept
        requires(is_packed_bit_v<T>)
    {
        w_.assign(i_, Bit(static_cast<bool>(w_.load(i_)) && b));
        return *this;
    }

    CHUNK_HD const Ref& operator^=(bool b) const noexcept
        requires(is_packed_bit_v<T>)
    {
        w_.assign(i_, Bit(static_cast<bool>(w_.load(i_)) != b));
        return *this;
    }

    /// @brief What this thread wrote, or the element as the phase found it (Writer::load).
    CHUNK_HD operator T() const noexcept
    {
        return w_.load(i_);
    }

  private:
    const Writer<T, S, V>& w_;
    std::int64_t           i_;
};

/// @brief The write access of a phase: trivially copyable, captured by value by a lambda
///        (KOKKOS_LAMBDA, RUNCOMMAND_LOOP's [=]).
template <typename T, unsigned int S, Variant V>
struct WriteAccess
{
    Writer<T, S, V> w;

    /// @brief Element @p i (0 <= i < size()).
    CHUNK_HD Ref<T, S, V> operator()(std::int64_t i) const noexcept
    {
        return Ref<T, S, V>(w, i);
    }
};

/// @brief The slices of a loop in steps over [@p lo, @p hi) of @p a (parallel_for_in_steps of
///        both facades): @p step(s_lo, s_hi) for each slice of whole chunks, in order. @p steps
///        < 1 is one step, more steps than chunks a chunk per step, and a slice holds at most
///        @p max_slice_chunks chunks (Arcane: RUNCOMMAND_LOOP1's Int32 index), more steps if
///        needed. Reserves a slice's buffers before the first step
///        (device::Array::expect_phase_demand).
template <typename T, unsigned int S, Variant V, typename Step>
void for_each_step(device::Array<T, S, V>& a,
                   std::int64_t            lo,
                   std::int64_t            hi,
                   std::int64_t            steps,
                   std::int64_t            max_slice_chunks,
                   Step&&                  step)
{
    lo = lo < 0 ? 0 : lo;
    hi = hi > a.size() ? a.size() : hi;
    if (hi <= lo)
    {
        return;
    }
    const std::int64_t c_lo     = lo / S;
    const std::int64_t chunks   = (hi + S - 1) / S - c_lo;
    const std::int64_t at_least = (chunks - 1) / max_slice_chunks + 1;
    steps                       = steps < at_least ? at_least : steps;
    steps                       = steps > chunks ? chunks : steps;
    const std::int64_t per      = (chunks + steps - 1) / steps; // chunks per step
    // Room for a whole slice before the first step: from a small arena, its writes would
    // otherwise go to the append-buffer (T1000: 2^26 doubles from 64 buffers, 16 steps,
    // 281 ms against 47; one step, 4.3 s).
    a.expect_phase_demand(static_cast<unsigned long long>(per));
    for (std::int64_t c = c_lo; c < c_lo + chunks; c += per)
    {
        const std::int64_t s_lo = c * std::int64_t{S} > lo ? c * std::int64_t{S} : lo;
        const std::int64_t s_hi = (c + per) * std::int64_t{S} < hi ? (c + per) * std::int64_t{S} : hi;
        step(s_lo, s_hi);
    }
}

/**
 * @brief The part of a facade Array that orders nothing: the device::Array it owns, its
 *        construction, its sizes and counters. kokkos::Array and arcane::Array derive from it.
 * @tparam T element type, trivially copyable
 * @tparam S chunk size, a power of two, 32 at least (1024 on GPU)
 * @tparam V the variant (chunk_desc.h)
 */
template <typename T, unsigned int S, Variant V>
class ArrayCore
{
    static_assert(std::is_trivially_copyable_v<T>, "facade Array: trivially copyable elements");

  public:
    using value_type                 = T; ///< The element type, as the host arrays'.
    static constexpr Variant variant = V; ///< The variant (chunk_desc.h).

    /// @brief Elements per chunk: S (the host arrays' chunk_size()).
    [[nodiscard]] static constexpr unsigned int chunk_size() noexcept
    {
        return S;
    }

    /// @brief @p n elements reading @p constant (T{} in the zero variant); an arena of
    ///        @p arena_buffers buffers to start, grown by the phases that need more; an
    ///        append-buffer of @p append_capacity entries for the writes of a phase that finds
    ///        the arena exhausted (0: device::Array's default, 1% of the arena's elements).
    explicit ArrayCore(std::int64_t       n,
                       unsigned long long arena_buffers,
                       T                  constant        = T{},
                       unsigned long long append_capacity = 0,
                       Memory             where           = Memory::device)
        : a_(std::make_unique<device::Array<T, S, V>>(n, arena_buffers, constant, append_capacity, where))
    {
    }

    /// @brief ArrayCore(n) in @p where memory (Memory::shared: the hybrid mode, host_view() and
    ///        host_writer() between phases).
    ArrayCore(std::int64_t n, Memory where) : a_(std::make_unique<device::Array<T, S, V>>(n, where)) {}

    /// @brief @p n elements at T{}, device::Array's default first arena (default_arena(): a
    ///        buffer per chunk, no write lost).
    explicit ArrayCore(std::int64_t n) : a_(std::make_unique<device::Array<T, S, V>>(n)) {}

    /// @brief zero_any: ArrayCore(n, where) whose chunks fold only to T{} and the values of
    ///        @p only (device::Array(n, CompressOnly{...}, where)).
    template <typename U>
        requires(V == Variant::zero_any)
    ArrayCore(std::int64_t n, const CompressOnly<U>& only, Memory where = Memory::device)
        : a_(std::make_unique<device::Array<T, S, V>>(n, only, where))
    {
    }

    /// @brief The array @p state describes: export_array() of a host array at chunk size S, or
    ///        image().state of a device one (device::Array(state)).
    /// @throws std::runtime_error if @p state is at another chunk size.
    explicit ArrayCore(const ArrayState<T>& state, Memory where = Memory::device)
        : a_(std::make_unique<device::Array<T, S, V>>(state, where))
    {
    }

    /// @brief The facade of @p a, which it takes over (DynArray::rechunk_to: an array built
    ///        by device::rechunk_copy).
    explicit ArrayCore(std::unique_ptr<device::Array<T, S, V>> a) noexcept : a_(std::move(a)) {}

    /// @brief zero_or_value: the value other than T{} the chunks may fold to from now on (T{}:
    ///        none), between phases (device::Array::set_second_value).
    void set_second_value(T second) noexcept
        requires(V == Variant::zero_or_value && !is_packed_bit_v<T>)
    {
        a_->set_second_value(second);
    }

    /// @brief zero_or_value: the second value, T{} while none is declared.
    [[nodiscard]] T second_value() const noexcept
        requires(V == Variant::zero_or_value)
    {
        return a_->second_value();
    }

    /// @brief zero_any: the values other than T{} the chunks may fold to from now on (empty:
    ///        any), between phases (device::Array::set_compress_only).
    template <typename R>
        requires(V == Variant::zero_any)
    void set_compress_only(const R& values)
    {
        a_->set_compress_only(values);
    }

    /// @brief zero_any: the CompressOnly list (empty: no restriction).
    [[nodiscard]] std::span<const T> compress_only_values() const noexcept
        requires(V == Variant::zero_any)
    {
        return a_->compress_only_values();
    }

    /// @brief pattern: motifs in the table (found by compress() or come with a state).
    [[nodiscard]] int motif_count() const noexcept
        requires(V == Variant::pattern)
    {
        return a_->motif_count();
    }

    /// @brief Elements.
    [[nodiscard]] std::int64_t size() const noexcept
    {
        return a_->size();
    }

    /// @brief No element.
    [[nodiscard]] bool empty() const noexcept
    {
        return a_->empty();
    }

    /// @brief Where the descriptors and buffers live.
    [[nodiscard]] Memory memory() const noexcept
    {
        return a_->memory();
    }

    /// @brief The end of a host write phase (device::Array::end_host_write()).
    void end_host_write()
    {
        a_->end_host_write();
    }

    /// @brief Elements the chunk tables hold without growing (device::Array::capacity()).
    [[nodiscard]] std::int64_t capacity() const noexcept
    {
        return a_->capacity();
    }

    /// @brief Chunks holding a buffer (waits for the device, between phases).
    [[nodiscard]] unsigned long long materialised() const
    {
        return a_->materialised();
    }

    /// @brief Chunks a compression folded back right after the phases that materialised them,
    ///        more than a quarter of the array at once (device::Array::transient_chunks): writes
    ///        through the proxy that fill_range, parallel_for_chunks or a loop in steps would
    ///        have done without the arena peak.
    [[nodiscard]] unsigned long long transient_chunks() const noexcept
    {
        return a_->transient_chunks();
    }

    /// @brief Chunks holding a buffer, as the host arrays' written_chunk_count() (waits).
    [[nodiscard]] unsigned long long written_chunk_count() const
    {
        return a_->written_chunk_count();
    }

    /// @brief Percentage of the chunks holding a buffer, the host arrays' stats() (waits).
    [[nodiscard]] double stats() const
    {
        return a_->stats();
    }

    /// @brief Bytes the array's chunks use now: the buffers of its materialised chunks, its
    ///        descriptors, its other tables (table_bytes()), and in pattern its motifs. Not
    ///        what the device holds for it: the arena's free buffers are left out (footprint()).
    [[nodiscard]] std::size_t bytes() const;

    /// @brief Bytes the device holds for the array: bytes() with the arena's free buffers.
    /// @details An Array(n) starts with a first arena of a buffer per chunk, the flat array's
    ///          memory, and compress() leaves it whole (Array::full_arena(): no phase loses a
    ///          write), so footprint() stays near the flat size whatever bytes() says. A
    ///          re-chunk or a shrink_to_fit() lowers it until the next write(). shrink_to_fit()
    ///          moves the buffers in use to the range's start and gives back the rest but an
    ///          eighth (in place; with no virtual range, only the arenas with no buffer in
    ///          use). Array(n, arena_buffers) with a small first arena grows from it.
    [[nodiscard]] std::size_t footprint() const;

    /// @brief Bytes of the tables besides the descriptors and buffers (Array::table_bytes()):
    ///        the `written` bitmap, the failed-span list, the arena's bookkeeping, ...
    [[nodiscard]] std::size_t table_bytes() const noexcept
    {
        return a_->table_bytes();
    }

    /// @brief Bytes of buffers the arena has reserved, in use or free.
    [[nodiscard]] std::size_t arena_bytes() const noexcept
    {
        return static_cast<std::size_t>(a_->arena().buffers()) * device::Array<T, S, V>::slot_bytes;
    }

    /// @brief The device::Array underneath (counters, conversion, the native API).
    [[nodiscard]] device::Array<T, S, V>& native() noexcept
    {
        return *a_;
    }

    /// @brief The device::Array underneath, read only.
    [[nodiscard]] const device::Array<T, S, V>& native() const noexcept
    {
        return *a_;
    }

  protected:
    std::unique_ptr<device::Array<T, S, V>> a_; ///< not movable itself: held by pointer
};

template <typename T, unsigned int S, Variant V>
std::size_t ArrayCore<T, S, V>::bytes() const
{
    std::size_t motifs = 0;
    if constexpr (V == Variant::pattern)
    {
        motifs = a_->motif_bytes(); // the motif table's entries in use
    }
    return static_cast<std::size_t>(materialised()) * device::Array<T, S, V>::slot_bytes +
           static_cast<std::size_t>(a_->n_chunks()) * sizeof(ChunkDesc<T, V>) + a_->table_bytes() + motifs;
}

template <typename T, unsigned int S, Variant V>
std::size_t ArrayCore<T, S, V>::footprint() const
{
    // The materialised chunks' buffers are the arena's; the larger count, should one ever not be.
    const std::size_t held = static_cast<std::size_t>(materialised()) * device::Array<T, S, V>::slot_bytes;
    const std::size_t free = arena_bytes() > held ? arena_bytes() - held : 0;
    return bytes() + free;
}

/**
 * @brief The part of a facade DynArray that orders nothing: the facade Array of the moment,
 *        held in a std::variant over @p Sizes, its construction, visit(), the counters, and the
 *        replacements a re-chunk or an assign at another size make once the facade has waited.
 *        kokkos::DynArray and arcane::DynArray derive from it.
 * @tparam A the facade's Array template (kokkos::Array, arcane::Array)
 */
template <template <typename, unsigned int, Variant> class A, typename T, Variant V, unsigned int... Sizes>
class DynArrayCore
{
    static_assert(sizeof...(Sizes) > 0, "DynArray: one chunk size at least");

  public:
    using value_type                 = T; ///< The element type, as the host arrays'.
    static constexpr Variant variant = V; ///< The variant (chunk_desc.h).

    /// The chunk sizes this array can take, as given.
    static constexpr std::array<unsigned int, sizeof...(Sizes)> sizes{Sizes...};

    /// @brief Whether @p s is one of the sizes.
    [[nodiscard]] static constexpr bool supports(unsigned int s) noexcept
    {
        return ((s == Sizes) || ...);
    }

    /// @brief The chunk size of a new array: 1024 if it is one of the sizes, else the first.
    [[nodiscard]] static constexpr unsigned int default_size() noexcept
    {
        return supports(1024) ? 1024 : sizes[0];
    }

    /// @brief @p n elements at T{}, chunks of @p chunk_size.
    /// @throws std::invalid_argument if @p chunk_size is not one of the sizes.
    explicit DynArrayCore(std::int64_t n, unsigned int chunk_size = default_size(), Memory where = Memory::device)
        : where_(where), a_(make(chunk_size, [n, where](auto c) { return A<T, decltype(c)::value, V>(n, where); }))
    {
    }

    /// @brief zero_any: DynArrayCore(n, chunk_size, where) whose chunks fold only to T{} and
    ///        the values of @p only, kept across re-chunks.
    /// @throws std::invalid_argument if @p chunk_size is not one of the sizes.
    template <typename U>
        requires(V == Variant::zero_any)
    DynArrayCore(std::int64_t           n,
                 const CompressOnly<U>& only,
                 unsigned int           chunk_size = default_size(),
                 Memory                 where      = Memory::device)
        : DynArrayCore(n, chunk_size, where)
    {
        set_compress_only(only.values);
    }

    /// @brief Array(n, arena_buffers, constant, append_capacity, where) at @p chunk_size: a
    ///        first arena of @p arena_buffers buffers instead of one per chunk. A re-chunk sizes
    ///        the new array's arena from the chunks then materialised, its append-buffer by
    ///        default.
    /// @throws std::invalid_argument if @p chunk_size is not one of the sizes.
    DynArrayCore(std::int64_t       n,
                 unsigned int       chunk_size,
                 unsigned long long arena_buffers,
                 T                  constant        = T{},
                 unsigned long long append_capacity = 0,
                 Memory             where           = Memory::device)
        : where_(where)
        , a_(make(chunk_size,
                  [&](auto c)
                  { return A<T, decltype(c)::value, V>(n, arena_buffers, constant, append_capacity, where); }))
    {
    }

    /// @brief The array @p state describes, at its chunk size.
    /// @throws std::invalid_argument if @p state's chunk size is not one of the sizes.
    explicit DynArrayCore(const ArrayState<T>& state, Memory where = Memory::device)
        : where_(where)
        , a_(make(static_cast<unsigned int>(state.chunk_size),
                  [&state, where](auto c) { return A<T, decltype(c)::value, V>(state, where); }))
    {
    }

    /// @brief Where the descriptors and buffers live (kept across re-chunks).
    [[nodiscard]] Memory memory() const noexcept
    {
        return where_;
    }

    /// @brief Calls @p f with the facade Array of the moment (`Array<T, S, V>&`). Returns what
    ///        f does.
    template <typename F>
    decltype(auto) visit(F&& f)
    {
        return std::visit([&f](auto& x) -> decltype(auto) { return f(x); }, a_);
    }

    /// @brief visit() for reading: f gets a `const Array<T, S, V>&`.
    template <typename F>
    decltype(auto) visit(F&& f) const
    {
        return std::visit([&f](const auto& x) -> decltype(auto) { return f(x); }, a_);
    }

    /// @brief A number unique to this array object in the process: an array built later at the
    ///        same address has another (RechunkDecider). A re-chunk, an assignment keep it.
    [[nodiscard]] std::uint64_t instance_serial() const noexcept
    {
        return instance_serial_.value();
    }

    /// @brief Elements per chunk now.
    [[nodiscard]] unsigned int chunk_size() const noexcept
    {
        return visit([](const auto& x) { return x.chunk_size(); });
    }

    /// @brief Elements.
    [[nodiscard]] std::int64_t size() const noexcept
    {
        return visit([](const auto& x) { return x.size(); });
    }

    /// @brief No element.
    [[nodiscard]] bool empty() const noexcept
    {
        return size() == 0;
    }

    /// @brief Array::capacity() at the current size.
    [[nodiscard]] std::int64_t capacity() const noexcept
    {
        return visit([](const auto& x) { return x.capacity(); });
    }

    /// @brief Chunks holding a buffer (waits).
    [[nodiscard]] unsigned long long materialised() const
    {
        return visit([](const auto& x) { return x.materialised(); });
    }

    /// @brief Array::transient_chunks() of the array of the moment (a rechunk starts again at 0).
    [[nodiscard]] unsigned long long transient_chunks() const
    {
        return visit([](const auto& x) { return x.transient_chunks(); });
    }

    /// @brief materialised(), as the host arrays' written_chunk_count().
    [[nodiscard]] unsigned long long written_chunk_count() const
    {
        return materialised();
    }

    /// @brief Percentage of the chunks holding a buffer (waits).
    [[nodiscard]] double stats() const
    {
        return visit([](const auto& x) { return x.stats(); });
    }

    /// @brief Array::bytes() at the current chunk size.
    [[nodiscard]] std::size_t bytes() const
    {
        return visit([](const auto& x) { return x.bytes(); });
    }

    /// @brief Array::footprint() at the current chunk size.
    [[nodiscard]] std::size_t footprint() const
    {
        return visit([](const auto& x) { return x.footprint(); });
    }

    /// @brief Array::table_bytes() at the current chunk size.
    [[nodiscard]] std::size_t table_bytes() const
    {
        return visit([](const auto& x) { return x.table_bytes(); });
    }

    /// @brief zero_or_value: the second value, kept across re-chunks.
    void set_second_value(T second) noexcept
        requires(V == Variant::zero_or_value && !is_packed_bit_v<T>)
    {
        visit([second](auto& x) { x.set_second_value(second); });
    }

    /// @brief zero_or_value: the second value.
    [[nodiscard]] T second_value() const noexcept
        requires(V == Variant::zero_or_value)
    {
        return visit([](const auto& x) { return x.second_value(); });
    }

    /// @brief zero_any: the CompressOnly list (device::Array::set_compress_only), kept across
    ///        re-chunks.
    template <typename R>
        requires(V == Variant::zero_any)
    void set_compress_only(const R& values)
    {
        visit([&values](auto& x) { x.set_compress_only(values); });
    }

    /// @brief zero_any: the CompressOnly list (empty: no restriction).
    [[nodiscard]] std::span<const T> compress_only_values() const noexcept
        requires(V == Variant::zero_any)
    {
        return visit([](const auto& x) { return x.compress_only_values(); });
    }

    /// @brief pattern: motifs in the table.
    [[nodiscard]] int motif_count() const noexcept
        requires(V == Variant::pattern)
    {
        return visit([](const auto& x) { return x.motif_count(); });
    }

    /// @brief The geometry of an EMPTY array: true if it is now @p s; false, nothing changed,
    ///        if the array has elements.
    /// @throws std::invalid_argument if @p s is not one of the sizes.
    bool set_chunk_size(unsigned int s);

  protected:
    using Holder = std::variant<A<T, Sizes, V>...>;

    /// @throws std::invalid_argument if @p s is not one of the sizes.
    static void check_size(unsigned int s)
    {
        if (!supports(s))
        {
            throw std::invalid_argument("shrink_array::device DynArray facade: chunk size " + std::to_string(s) +
                                        " is not one of the array's");
        }
    }

    /// @brief The alternative of chunk size @p s: @p f(std::integral_constant<unsigned int, s>).
    template <typename F>
    static Holder make(unsigned int s, F&& f)
    {
        check_size(s);
        std::optional<Holder> h;
        (void)((s == Sizes ? (h.emplace(f(std::integral_constant<unsigned int, Sizes>{})), true) : false) || ...);
        return std::move(*h);
    }

    /// @brief The array @p state describes replaces this one, at @p state's chunk size (the
    ///        facade has waited for the caller's kernels).
    void replace_with(const ArrayState<T>& state)
    {
        a_ = make(static_cast<unsigned int>(state.chunk_size),
                  [this, &state](auto c)
                  {
                      // Array(state, where) is Array(size, where) then assign(state): the
                      // settings go in between, as device::DynArray::assign() does.
                      auto dst = std::make_unique<device::Array<T, decltype(c)::value, V>>(
                          static_cast<std::int64_t>(state.size), where_);
                      carry_settings(*dst);
                      dst->assign(state);
                      return A<T, decltype(c)::value, V>(std::move(dst));
                  });
    }

    /// @brief A new array @p dst of another chunk size takes this one's settings: the second
    ///        value (zero_or_value) and the CompressOnly list (zero_any), as a re-chunk does
    ///        (rechunk_copy) and as device::DynArray::carry_settings(). Before any element
    ///        goes in: the list decides what folds.
    template <unsigned int S>
    void carry_settings(device::Array<T, S, V>& dst) const
    {
        if constexpr (V == Variant::zero_or_value && !is_packed_bit_v<T>)
        {
            dst.set_second_value(second_value());
        }
        if constexpr (V == Variant::zero_any)
        {
            dst.set_compress_only(compress_only_values());
        }
    }

    /// @brief device::rechunk_copy of the elements into a new array of chunk size @p s (one of
    ///        the sizes, not the current one), which replaces this one; @p buffers its first
    ///        arena, 0: from the chunks materialised now. The facade has waited for the
    ///        caller's kernels.
    void rechunk_now(unsigned int s, unsigned long long buffers);

    /// @brief device::ChunkSizeAdvisor::analyze() of the current array, best among the sizes
    ///        this array can take (the facade has waited for the caller's kernels).
    [[nodiscard]] ChunkSizeReport analyze_now(const ChunkSizeAdvisor::Options& opt) const
    {
        ChunkSizeReport rep = visit([&opt](const auto& x) { return ChunkSizeAdvisor::analyze(x.native(), opt); });
        restrict_best(rep, [](unsigned int s) { return supports(s); });
        return rep;
    }

    Memory where_;
    Holder a_;
    /// This object's number (instance_serial()): never exchanged, never copied.
    shrink_array::internal::InstanceSerial instance_serial_{};
};

template <template <typename, unsigned int, Variant> class A, typename T, Variant V, unsigned int... Sizes>
bool DynArrayCore<A, T, V, Sizes...>::set_chunk_size(unsigned int s)
{
    check_size(s);
    if (s == chunk_size())
    {
        return true;
    }
    if (!empty())
    {
        return false;
    }
    a_ = make(s,
              [this](auto c)
              {
                  auto dst = std::make_unique<device::Array<T, decltype(c)::value, V>>(0, where_);
                  carry_settings(*dst);
                  return A<T, decltype(c)::value, V>(std::move(dst));
              });
    return true;
}

template <template <typename, unsigned int, Variant> class A, typename T, Variant V, unsigned int... Sizes>
void DynArrayCore<A, T, V, Sizes...>::rechunk_now(unsigned int s, unsigned long long buffers)
{
    const unsigned long long held = buffers > 0 ? buffers : materialised() * chunk_size() / s + 1;
    Holder                   next =
        make(s,
             [this, held](auto c)
             {
                 auto p = std::visit([held](auto& src)
                                     { return rechunked<decltype(c)::value>(std::as_const(src.native()), held); }, a_);
                 return A<T, decltype(c)::value, V>(std::move(p));
             });
    a_ = std::move(next);
}

/// @brief A facade Array: one device::Array underneath, at a chunk size fixed at compile time.
template <typename A>
concept StaticArray = requires(A& a) { a.native(); };

/// @brief @p f(the device::Array under @p a): a facade Array's, or a DynArray's of the moment.
template <typename A, typename F>
decltype(auto) with_native(A& a, F&& f)
{
    if constexpr (StaticArray<A>)
    {
        return f(a.native());
    }
    else
    {
        return a.visit([&f](auto& x) -> decltype(auto) { return f(x.native()); });
    }
}

/// @brief finish() of every array of @p a, facade Arrays or DynArrays, after the caller's
///        wait for its kernels: device::finish_all when every chunk size is known at compile
///        time; else one wait for all the counters (device::wait_counters), then each array's
///        finish_end(), whose settle launches no longer go in one kernel (a DynArray's size is
///        known at run time only). kokkos_shrink_bench --split_kernels waited once per array
///        and per phase, a fence and a copy each: about 2 ms an iteration for its fifteen
///        (MI300A).
/// @throws As device::finish_all: after every array is finished.
template <typename... A>
void finish_all(A&... a)
{
    if constexpr ((StaticArray<A> && ...))
    {
        device::finish_all(a.native()...);
    }
    else
    {
        const CounterSlot slots[] = {with_native(a, [](auto& x) { return x.counter_slot(); })...};
        device::wait_counters(slots, static_cast<int>(sizeof...(A)));
        FinishErrors errors; // one that throws does not leave the next ones unfinished
        int          j = 0;
        (errors.run(j++, [&] { with_native(a, [](auto& x) { x.finish_end(); }); }), ...);
        errors.rethrow();
    }
}

/// @brief compress() of every array of @p a, facade Arrays or DynArrays, after the caller's
///        wait for its kernels: device::compress_all when every chunk size is known at compile
///        time; else the same steps over the arrays of the moment: one wait for all the
///        counters, every pass launched, one wait for all the counts of folded chunks, each
///        array's end. Returns the chunks folded back. kokkos_shrink_bench --split_kernels
///        compressed its fifteen DynArrays one by one, two waits each.
template <typename... A>
unsigned long long compress_all(A&... a)
{
    if constexpr ((StaticArray<A> && ...))
    {
        return device::compress_all(a.native()...);
    }
    else
    {
        constexpr int     n       = static_cast<int>(sizeof...(A));
        const CounterSlot slots[] = {with_native(a, [](auto& x) { return x.counter_slot(); })...};
        device::wait_counters(slots, n);
        (with_native(a, [](auto& x) { x.compress_begin(); }), ...);
        const FoldSlot folds[] = {with_native(a, [](auto& x) { return x.fold_slot(); })...};
        device::wait_counters(folds, n);
        return (with_native(a, [](auto& x) { return x.compress_end(*x.fold_slot().host); }) + ...);
    }
}

} // namespace shrink_array::device::facade
