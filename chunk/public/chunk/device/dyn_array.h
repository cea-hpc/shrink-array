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
 * @file dyn_array.h
 * @brief device::DynArray, a device array whose chunk size is chosen at run time
 *        (docs/gpu_design.md 9.3, stage 5): the host `_dyn` arrays' set_chunk_size() and
 *        rechunk_to() on the GPU.
 * @details The kernels keep S a compile-time constant (the index's shift and mask, the write
 *          path's blocks and shared memory): a DynArray holds one device::Array<T, S, V> for S
 *          among the sizes it is instantiated for (@p Sizes, 256 to 2048 under the per-variant
 *          names), and rechunk_to(s) copies it into a new one of size s (rechunk.h:
 *          rechunk_copy), which replaces it. A caller's kernel takes the array of the moment
 *          through visit(): `a.visit([&](auto& x) { my_kernel<<<g, b>>>(x.view(), ...); })`,
 *          a kernel instantiated for each size. The sizing, compress(), the conversion and
 *          the range operations are members or overloads here, which visit themselves.
 *
 *          analyze() is ChunkSizeAdvisor::analyze() (rechunk.h) with best among @p Sizes;
 *          adapt() re-chunks to it when the gain clears a deadband -- the host
 *          RechunkDecider's gain gate, without its hysteresis across ticks (one call, one
 *          decision: a caller that analyses at every step keeps its own history).
 *
 *          Every member that changes the chunk size invalidates the views and writers taken
 *          before, as a resize does.
 */

#include <array>       // std::array
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t, std::uint64_t
#include <memory>      // std::unique_ptr, std::make_unique
#include <span>        // std::span (compress_only_values)
#include <stdexcept>   // std::invalid_argument
#include <string>      // std::to_string
#include <type_traits> // std::integral_constant
#include <utility>     // std::as_const
#include <variant>     // std::variant, std::visit
#include <vector>      // std::vector (to_host)

#include "chunk/device/array.h"             // device::Array, Variant
#include "chunk/device/range_ops.h"         // fill_range, copy_range, transform_range(s), read_range
#include "chunk/device/rechunk.h"           // ChunkSizeAdvisor, ChunkSizeReport, rechunked, restrict_best, adapt_size
#include "chunk/internal/chunk_state.h"     // ArrayState, ArrayImage
#include "chunk/internal/instance_serial.h" // InstanceSerial
#include "chunk/internal/rechunk_hysteresis.h" // rechunk_defaults (adapt)

namespace shrink_array::device
{

/**
 * @brief A device array of @p T, variant @p V, whose chunk size is one of @p Sizes, chosen at
 *        run time.
 * @tparam Sizes the chunk sizes it can take (each a device::Array's: a power of two, 32 at
 *         least); a kernel visit() runs is instantiated for each
 */
template <typename T, Variant V, unsigned int... Sizes>
class DynArray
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

    /// @brief @p n elements at T{}, chunks of @p chunk_size (device::Array(n): an arena of a
    ///        buffer per chunk), in @p where memory (kept across re-chunks).
    /// @throws std::invalid_argument if @p chunk_size is not one of the sizes.
    explicit DynArray(std::int64_t n, unsigned int chunk_size = default_size(), Memory where = Memory::device)
        : where_(where)
        , a_(make(chunk_size,
                  [n, where](auto s) { return std::make_unique<Array<T, decltype(s)::value, V>>(n, where); }))
    {
    }

    /// @brief zero_any: DynArray(n, chunk_size, where) whose chunks fold only to T{} and the
    ///        values of @p only, kept across re-chunks.
    /// @throws std::invalid_argument if @p chunk_size is not one of the sizes.
    template <typename U>
        requires(V == Variant::zero_any)
    DynArray(std::int64_t           n,
             const CompressOnly<U>& only,
             unsigned int           chunk_size = default_size(),
             Memory                 where      = Memory::device)
        : DynArray(n, chunk_size, where)
    {
        set_compress_only(only.values);
    }

    /// @brief The array @p state describes, at its chunk size (export_array() of a host array,
    ///        image().state of a device one): the host `_dyn` arrays' geometry comes along.
    /// @throws std::invalid_argument if @p state's chunk size is not one of the sizes.
    explicit DynArray(const ArrayState<T>& state, Memory where = Memory::device)
        : where_(where)
        , a_(make(static_cast<unsigned int>(state.chunk_size),
                  [&state, where](auto s) { return std::make_unique<Array<T, decltype(s)::value, V>>(state, where); }))
    {
    }

    /// @brief Where the descriptors and buffers live (device::Array::memory()).
    [[nodiscard]] Memory memory() const noexcept
    {
        return where_;
    }

    /// @brief Calls @p f with the device::Array of the moment (`Array<T, S, V>&`, S its chunk
    ///        size): a caller's kernels, through x.view() and x.writer(). Returns what f does.
    template <typename F>
    decltype(auto) visit(F&& f)
    {
        return std::visit([&f](auto& p) -> decltype(auto) { return f(*p); }, a_);
    }

    /// @brief visit() for reading: f gets a `const Array<T, S, V>&`.
    template <typename F>
    decltype(auto) visit(F&& f) const
    {
        return std::visit([&f](const auto& p) -> decltype(auto) { return f(std::as_const(*p)); }, a_);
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

    /// @brief Chunks at the current size.
    [[nodiscard]] std::int64_t n_chunks() const noexcept
    {
        return visit([](const auto& x) { return x.n_chunks(); });
    }

    /// @brief device::Array::capacity() at the current size.
    [[nodiscard]] std::int64_t capacity() const noexcept
    {
        return visit([](const auto& x) { return x.capacity(); });
    }

    /// @brief device::Array::resize().
    void resize(std::int64_t n, T value = T{})
    {
        visit([&](auto& x) { x.resize(n, value); });
    }

    /// @brief device::Array::reserve().
    void reserve(std::int64_t n)
    {
        visit([&](auto& x) { x.reserve(n); });
    }

    /// @brief device::Array::clear().
    void clear()
    {
        visit([](auto& x) { x.clear(); });
    }

    /// @brief device::Array::shrink_to_fit().
    void shrink_to_fit()
    {
        visit([](auto& x) { x.shrink_to_fit(); });
    }

    /// @brief device::Array::compress(): the chunks folded back.
    unsigned long long compress()
    {
        return visit([](auto& x) { return x.compress(); });
    }

    /// @brief Chunks holding a buffer (waits).
    [[nodiscard]] unsigned long long materialised() const
    {
        return visit([](const auto& x) { return x.materialised(); });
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

    /// @brief Every element, on the host (waits).
    [[nodiscard]] std::vector<T> to_host() const
    {
        return visit([](const auto& x) { return x.to_host(); });
    }

    /// @brief device::Array::image(), at the current chunk size.
    [[nodiscard]] ArrayImage<T> image() const
    {
        return visit([](const auto& x) { return x.image(); });
    }

    /// @brief Makes this array the one @p state describes, at @p state's chunk size (a new
    ///        array if it is not the current one, with this one's second value and
    ///        CompressOnly list, as at the same size: @p state's second value, when it has
    ///        one, replaces this one's).
    /// @throws std::invalid_argument if that size is not one of the sizes; std::runtime_error
    ///         as device::Array::assign() (another size).
    void assign(const ArrayState<T>& state);

    /// @brief zero_or_value: the second value (device::Array::set_second_value), kept across
    ///        re-chunks.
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

    /**
     * @brief The geometry of an EMPTY array (the host's set_chunk_size()): true if it is now
     *        @p s; false, nothing changed, if the array has elements (rechunk_to() moves them).
     *        The second value and the CompressOnly list stay.
     * @throws std::invalid_argument if @p s is not one of the sizes.
     */
    bool set_chunk_size(unsigned int s);

    /**
     * @brief The same elements in chunks of @p s (the host's rechunk_to()): a new array,
     *        rechunk_copy() of this one into it, then this one released. Its arena starts at
     *        @p buffers (rechunk_buffers() of an analyze() of the array as it is), else at the
     *        buffers holding the materialised elements now, and grows as the copy needs; a
     *        DynArray(n)'s goes back to a buffer per chunk at the next write phase (rechunked()).
     *        Between phases. Waits. The memory peak is both arrays.
     * @throws std::invalid_argument if @p s is not one of the sizes.
     */
    void rechunk_to(unsigned int s, unsigned long long buffers = 0);

    /// @brief ChunkSizeAdvisor::analyze() of the current array, best among the sizes this
    ///        array can take.
    [[nodiscard]] ChunkSizeReport analyze(const ChunkSizeAdvisor::Options& opt = {}) const
    {
        ChunkSizeReport rep = visit([&opt](const auto& x) { return ChunkSizeAdvisor::analyze(x, opt); });
        restrict_best(rep, [](unsigned int s) { return supports(s); });
        return rep;
    }

    /**
     * @brief analyze(), then rechunk_to() the best size if it saves @p min_gain_frac of the
     *        current model memory and @p min_gain_bytes at least (the host RechunkPolicy's
     *        deadbands, 15% and 8 MiB by default). Returns the chunk size after.
     */
    unsigned int
    adapt(double min_gain_frac  = shrink_array::internal::rechunk_defaults::min_gain_frac,
          double min_gain_bytes = static_cast<double>(shrink_array::internal::rechunk_defaults::min_gain_bytes),
          const ChunkSizeAdvisor::Options& opt = {})
    {
        const ChunkSizeReport rep = analyze(opt);
        const unsigned int    s   = adapt_size(rep, min_gain_frac, min_gain_bytes);
        rechunk_to(s, rechunk_buffers(rep, s));
        return chunk_size();
    }

  private:
    using Holder = std::variant<std::unique_ptr<Array<T, Sizes, V>>...>;

    static void check_size(unsigned int s, const char* what)
    {
        if (!supports(s))
        {
            throw std::invalid_argument(std::string("shrink_array::device::DynArray::") + what + ": chunk size " +
                                        std::to_string(s) + " is not one of the array's");
        }
    }

    /// @brief The alternative of chunk size @p s: @p f(std::integral_constant<unsigned int, s>).
    template <typename F>
    static Holder make(unsigned int s, F&& f)
    {
        check_size(s, "DynArray");
        Holder h;
        (void)((s == Sizes ? (h = f(std::integral_constant<unsigned int, Sizes>{}), true) : false) || ...);
        return h;
    }

    /// @brief A new array @p dst of another chunk size takes this one's settings: the second
    ///        value (zero_or_value) and the CompressOnly list (zero_any), as a re-chunk does
    ///        (rechunk_copy). Before any element goes in: the list decides what folds.
    template <typename Dst>
    void carry_settings(Dst& dst) const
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

    Memory where_;
    Holder a_;
    /// This object's number (instance_serial()): never exchanged, never copied.
    shrink_array::internal::InstanceSerial instance_serial_{};
};

template <typename T, Variant V, unsigned int... Sizes>
void DynArray<T, V, Sizes...>::assign(const ArrayState<T>& state)
{
    if (state.chunk_size == chunk_size())
    {
        visit([&state](auto& x) { x.assign(state); });
    }
    else
    {
        a_ = make(static_cast<unsigned int>(state.chunk_size),
                  [this, &state](auto s)
                  {
                      // Array(state, where) is Array(size, where) then assign(state): the
                      // settings go in between, as the same-size assign() finds them.
                      auto dst = std::make_unique<Array<T, decltype(s)::value, V>>(
                          static_cast<std::int64_t>(state.size), where_);
                      carry_settings(*dst);
                      dst->assign(state);
                      return dst;
                  });
    }
}

template <typename T, Variant V, unsigned int... Sizes>
bool DynArray<T, V, Sizes...>::set_chunk_size(unsigned int s)
{
    check_size(s, "set_chunk_size");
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
                  auto dst = std::make_unique<Array<T, decltype(c)::value, V>>(0, where_);
                  carry_settings(*dst);
                  return dst;
              });
    return true;
}

template <typename T, Variant V, unsigned int... Sizes>
void DynArray<T, V, Sizes...>::rechunk_to(unsigned int s, unsigned long long buffers)
{
    check_size(s, "rechunk_to");
    if (s == chunk_size())
    {
        return;
    }
    const unsigned long long held = buffers > 0 ? buffers : materialised() * chunk_size() / s + 1;
    a_                            = make(s,
                                         [this, held](auto c)
                                         {
                  return std::as_const(*this).visit([held](const auto& src)
                                                    { return rechunked<decltype(c)::value>(src, held); });
                                         });
}

/// @brief device::fill_range on the array of the moment.
template <typename T, Variant V, unsigned int... Sizes>
void fill_range(DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const T& value)
{
    a.visit([&](auto& x) { fill_range(x, first, last, value); });
}

/// @brief device::copy_range from a pointer or a contiguous container.
template <typename T, Variant V, unsigned int... Sizes, typename Src>
void copy_range(DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const Src& src)
{
    a.visit([&](auto& x) { copy_range(x, first, last, src); });
}

/// @brief device::copy_range from another DynArray (another chunk size allowed).
template <typename T, Variant V, unsigned int... Sizes, typename U, Variant V2, unsigned int... Sizes2>
void copy_range(DynArray<T, V, Sizes...>&         a,
                std::int64_t                      first,
                std::int64_t                      last,
                const DynArray<U, V2, Sizes2...>& src,
                std::int64_t                      src_first)
{
    src.visit([&](const auto& s) { a.visit([&](auto& x) { copy_range(x, first, last, s.view(), src_first); }); });
}

/// @brief device::transform_range on the array of the moment.
template <typename T, Variant V, unsigned int... Sizes, typename Src, typename Op>
void transform_range(DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const Src& src, const Op& op)
{
    a.visit([&](auto& x) { transform_range(x, first, last, src, op); });
}

/// @brief device::transform_ranges on the array of the moment (sources: Views, pointers,
///        contiguous containers; a DynArray's view through its visit()).
template <typename T, Variant V, unsigned int... Sizes, typename Op, typename... Srcs>
void transform_ranges(DynArray<T, V, Sizes...>& a,
                      std::int64_t              first,
                      std::int64_t              last,
                      const Op&                 op,
                      const Srcs&... srcs)
{
    a.visit([&](auto& x) { transform_ranges(x, first, last, op, srcs...); });
}

/// @brief device::read_range from the array of the moment.
template <typename T, Variant V, unsigned int... Sizes, typename Out>
void read_range(const DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const Out& out)
{
    a.visit([&](const auto& x) { (void)read_range(x, first, last, out); });
}

} // namespace shrink_array::device

// The per-variant names, chunk sizes 256 to 2048.
namespace shrink_array::zero
{
/// @brief A zero array on the GPU whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using DeviceDynArray = device::DynArray<T, device::Variant::zero, 256, 512, 1024, 2048>;
} // namespace shrink_array::zero

namespace shrink_array::zero_any
{
/// @brief A zero_any array on the GPU whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using DeviceDynArray = device::DynArray<T, device::Variant::zero_any, 256, 512, 1024, 2048>;
} // namespace shrink_array::zero_any

namespace shrink_array::zero_or_value
{
/// @brief A zero_or_value array on the GPU whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using DeviceDynArray = device::DynArray<T, device::Variant::zero_or_value, 256, 512, 1024, 2048>;
} // namespace shrink_array::zero_or_value

namespace shrink_array::pattern
{
/// @brief A pattern array on the GPU whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using DeviceDynArray = device::DynArray<T, device::Variant::pattern, 256, 512, 1024, 2048>;
} // namespace shrink_array::pattern
