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
 * @file range_ops.h
 * @brief The range operations of the host arrays (chunk/range_ops.h) on a device::Array:
 *        fill_range, copy_range, transform_range, transform_ranges, read_range.
 * @details Each is a phase of its own, called from the host between kernels, and waits:
 *          - fill_range(a, first, last, v): a(i) = v on [first, last);
 *          - copy_range(a, first, last, src): a(i) = src[i - first], src a device-accessible
 *            pointer; copy_range(a, first, last, view, src_first): a(i) = view(src_first + i -
 *            first), view the View of another array (any variant, any chunk size: the copy
 *            between geometries);
 *          - transform_range(a, first, last, src, op): a(i) = op(src[i - first]);
 *          - transform_ranges(a, first, last, op, srcs...): a(i) = op(srcs(i)...), each source a
 *            View (indexed by i, the same array as @p a allowed) or a device-accessible
 *            pointer (src[i]);
 *          - read_range(a, first, last, out): out[i - first] = a(i), out device-accessible.
 *          A source or an output given as a pointer may also be a contiguous container of
 *          device-accessible elements, data() and size() (a Kokkos::View of rank 1, an Arcane
 *          Span), its size checked.
 *
 *          The writes go through Array::parallel_for_chunks (one block per chunk, the vote
 *          before materialising, docs/gpu_design.md 7.3): a chunk the range covers and that
 *          ends up uniform is folded to its constant with no buffer where the variant can hold
 *          that constant (any value in zero_any and pattern, T{} or the second value in
 *          zero_or_value); a compressed chunk written with its own constant stays compressed.
 *          A chunk holding a buffer keeps it until compress(), as on the host.
 *
 *          The host functions are parallel already: there is no _mt form, and no drain
 *          argument (a device phase has no deferred queue). Each operation is a function of
 *          the index, so the arena running out mid-kernel is recovered by Array::finish(f).
 *          Ops are device functors: `__device__` or `__host__ __device__` (KOKKOS_LAMBDA,
 *          ARCCORE_HOST_DEVICE).
 *
 *          The facades have their own forms, with their fences: kokkos_adaptor.h,
 *          arcane_adaptor.h.
 */

#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <stdexcept>   // std::invalid_argument, std::out_of_range
#include <type_traits> // std::is_pointer_v, std::remove_pointer_t, std::remove_cv_t
#include <utility>     // std::index_sequence, std::declval

#include "chunk/device/array.h"         // device::Array
#include "chunk/device/backend.h"       // synchronize
#include "chunk/device/view.h"          // device::View
#include "chunk/internal/host_device.h" // CHUNK_HD

namespace shrink_array::device
{

namespace range_detail
{

/// @brief f(i) = v.
template <typename T>
struct Fill
{
    T v;

    CHUNK_HD T operator()(std::int64_t /*i*/) const noexcept
    {
        return v;
    }
};

/// @brief f(i) = op(src[i - first]).
template <typename T, typename U, typename Op>
struct FromPointer
{
    const U*     src;
    std::int64_t first;
    Op           op;

    CHUNK_HD T operator()(std::int64_t i) const noexcept
    {
        return static_cast<T>(op(src[i - first]));
    }
};

/// @brief The identity, for copy_range.
struct Identity
{
    template <typename U>
    CHUNK_HD U operator()(const U& u) const noexcept
    {
        return u;
    }
};

/// @brief f(i) = view(i + shift).
template <typename T, typename U, unsigned int S2, Variant V2>
struct FromView
{
    View<U, S2, V2> src;
    std::int64_t    shift;

    CHUNK_HD T operator()(std::int64_t i) const noexcept
    {
        return static_cast<T>(src(i + shift));
    }
};

/// @brief Element @p i of a source of transform_ranges: a View or a pointer.
template <typename U, unsigned int S2, Variant V2>
CHUNK_HD U at(const View<U, S2, V2>& v, std::int64_t i) noexcept
{
    return v(i);
}

template <typename U>
CHUNK_HD U at(const U* p, std::int64_t i) noexcept
{
    return p[i];
}

/// @brief Source @p I of transform_ranges, kept by value in the kernel's functor.
template <std::size_t I, typename Src>
struct Leaf
{
    Src src;
};

template <typename Seq, typename... Srcs>
struct Sources;

/// @brief The sources of transform_ranges: trivially copyable, no std::tuple in device code.
template <std::size_t... I, typename... Srcs>
struct Sources<std::index_sequence<I...>, Srcs...> : Leaf<I, Srcs>...
{
};

/// @brief f(i) = op(at(srcs, i)...).
template <typename T, typename Op, typename... Srcs>
struct FromSources
{
    using Seq = std::index_sequence_for<Srcs...>;

    Op                  op;
    Sources<Seq, Srcs...> srcs;

    CHUNK_HD T operator()(std::int64_t i) const noexcept
    {
        return call(i, Seq{});
    }

  private:
    template <std::size_t... I>
    CHUNK_HD T call(std::int64_t i, std::index_sequence<I...> /*seq*/) const noexcept
    {
        return static_cast<T>(op(at(static_cast<const Leaf<I, Srcs>&>(srcs).src, i)...));
    }
};

/// @brief The functor of transform_ranges.
template <typename T, typename Op, typename... Srcs, std::size_t... I>
FromSources<T, Op, Srcs...> from_sources(const Op& op, std::index_sequence<I...> /*seq*/, const Srcs&... srcs)
{
    return {op, {Leaf<I, Srcs>{srcs}...}};
}

/// @brief out[i - first] = view(i), i in [first, last), grid-stride.
template <typename T, unsigned int S, Variant V>
__global__ void read_range(View<T, S, V> view, std::int64_t first, std::int64_t last, T* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = first + static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < last;
         i += stride)
    {
        out[i - first] = view(i);
    }
}

/// @brief A contiguous container of device-accessible elements: data() and size() (a
///        Kokkos::View of rank 1, an Arcane Span, a std::span over device memory...).
template <typename C>
concept contiguous = requires(const C& c) {
    { c.data() };
    { c.size() };
} && std::is_pointer_v<decltype(std::declval<const C&>().data())>;

/// @brief A source of transform_ranges as its kernel reads it: a View or a pointer as is, a
///        contiguous container by its data(), checked to hold [0, last).
template <typename U, unsigned int S2, Variant V2>
View<U, S2, V2> source(const View<U, S2, V2>& v, std::int64_t last)
{
    if (v.size() < last)
    {
        throw std::out_of_range("device::transform_ranges: a source array shorter than the range");
    }
    return v;
}

template <typename U>
const U* source(const U* p, std::int64_t /*last*/) noexcept
{
    return p;
}

template <contiguous C>
auto source(const C& c, std::int64_t last)
{
    if (static_cast<std::int64_t>(c.size()) < last)
    {
        throw std::out_of_range("device::transform_ranges: a source container shorter than the range");
    }
    using U = std::remove_pointer_t<decltype(c.data())>;
    return static_cast<const std::remove_cv_t<U>*>(c.data());
}

/// @brief @p c holds @p count elements at least.
template <contiguous C>
void check_size(const C& c, std::int64_t count, const char* what)
{
    if (static_cast<std::int64_t>(c.size()) < count)
    {
        throw std::out_of_range(what);
    }
}

/// @brief [first, last) inside [0, n).
inline void check_range(std::int64_t first, std::int64_t last, std::int64_t n, const char* what)
{
    if (first < 0 || first > last || last > n)
    {
        throw std::out_of_range(what);
    }
}

} // namespace range_detail

/// @brief a(i) = @p value for i in [@p first, @p last). Waits.
/// @throws std::out_of_range unless 0 <= first <= last <= a.size().
template <typename T, unsigned int S, Variant V>
void fill_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const T& value)
{
    range_detail::check_range(first, last, a.size(), "device::fill_range: [first, last) outside the array");
    a.parallel_for_chunks(first, last, range_detail::Fill<T>{value});
}

/// @brief a(i) = @p src[i - first] for i in [@p first, @p last); @p src device-accessible
///        (device or managed memory), last - first elements. Waits.
template <typename T, unsigned int S, Variant V, typename U>
void copy_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const U* src)
{
    range_detail::check_range(first, last, a.size(), "device::copy_range: [first, last) outside the array");
    a.parallel_for_chunks(first, last, range_detail::FromPointer<T, U, range_detail::Identity>{src, first, {}});
}

/// @brief copy_range() from a contiguous container of device-accessible elements (a
///        Kokkos::View, an Arcane Span...), its first last - first elements. Waits.
/// @throws std::out_of_range if it holds fewer.
template <typename T, unsigned int S, Variant V, range_detail::contiguous C>
void copy_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const C& src)
{
    range_detail::check_size(src, last - first, "device::copy_range: a source shorter than the range");
    copy_range(a, first, last, range_detail::source(src, 0));
}

/// @brief a(i) = @p src(src_first + i - first) for i in [@p first, @p last): from another
///        device array, of any variant and chunk size (the source is only read). Waits.
/// @throws std::invalid_argument if @p src is a's own view at another offset (the blocks would
///         read elements other blocks write); std::out_of_range if a range is outside its array.
template <typename T, unsigned int S, Variant V, typename U, unsigned int S2, Variant V2>
void copy_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const View<U, S2, V2>& src,
                std::int64_t src_first)
{
    range_detail::check_range(first, last, a.size(), "device::copy_range: [first, last) outside the array");
    range_detail::check_range(src_first, src_first + (last - first), src.size(),
                              "device::copy_range: the source range outside its array");
    if (static_cast<const void*>(src.desc) == static_cast<const void*>(a.view().desc))
    {
        if (src_first == first)
        {
            return; // a range onto itself
        }
        throw std::invalid_argument("device::copy_range: an array onto itself at another offset");
    }
    a.parallel_for_chunks(first, last, range_detail::FromView<T, U, S2, V2>{src, src_first - first});
}

/// @brief a(i) = @p op(@p src[i - first]) for i in [@p first, @p last); @p src
///        device-accessible, @p op a device functor. Waits. (The host's transform_range_mt.)
template <typename T, unsigned int S, Variant V, typename U, typename Op>
void transform_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const U* src, const Op& op)
{
    range_detail::check_range(first, last, a.size(), "device::transform_range: [first, last) outside the array");
    a.parallel_for_chunks(first, last, range_detail::FromPointer<T, U, Op>{src, first, op});
}

/// @brief transform_range() from a contiguous container of device-accessible elements. Waits.
/// @throws std::out_of_range if it holds fewer than last - first.
template <typename T, unsigned int S, Variant V, range_detail::contiguous C, typename Op>
void transform_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const C& src, const Op& op)
{
    range_detail::check_size(src, last - first, "device::transform_range: a source shorter than the range");
    transform_range(a, first, last, range_detail::source(src, 0), op);
}

namespace range_detail
{
/// @brief transform_ranges() once its sources are Views and pointers.
template <typename T, unsigned int S, Variant V, typename Op, typename... Srcs>
void transform_sources(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Op& op, const Srcs&... srcs)
{
    a.parallel_for_chunks(first, last, from_sources<T>(op, std::index_sequence_for<Srcs...>{}, srcs...));
}
} // namespace range_detail

/// @brief a(i) = @p op(srcs(i)...) for i in [@p first, @p last): each source a View (of any
///        array, @p a's own included: element i reads element i only), a device-accessible
///        pointer or a contiguous container (data(), size() >= last), read at the same index i.
///        Waits. (The host's transform_ranges_mt.)
/// @throws std::out_of_range if a source is shorter than [0, last).
template <typename T, unsigned int S, Variant V, typename Op, typename... Srcs>
void transform_ranges(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Op& op, const Srcs&... srcs)
{
    range_detail::check_range(first, last, a.size(), "device::transform_ranges: [first, last) outside the array");
    range_detail::transform_sources(a, first, last, op, range_detail::source(srcs, last)...);
}

/// @brief @p out[i - first] = a(i) for i in [@p first, @p last); @p out device-accessible.
///        Waits. Returns out + (last - first), as the host's read_range.
template <typename T, unsigned int S, Variant V>
T* read_range(const Array<T, S, V>& a, std::int64_t first, std::int64_t last, T* out)
{
    range_detail::check_range(first, last, a.size(), "device::read_range: [first, last) outside the array");
    if (last > first)
    {
        const std::int64_t blocks = (last - first + 255) / 256;
        range_detail::read_range<<<static_cast<unsigned int>(blocks < 4096 ? blocks : 4096), 256>>>(a.view(), first,
                                                                                                   last, out);
    }
    synchronize();
    return out + (last - first);
}

/// @brief read_range() into a contiguous container of device-accessible elements (a
///        Kokkos::View, an Arcane Span...), its first last - first elements. Waits.
/// @throws std::out_of_range if it holds fewer.
template <typename T, unsigned int S, Variant V, range_detail::contiguous C>
void read_range(const Array<T, S, V>& a, std::int64_t first, std::int64_t last, const C& out)
{
    range_detail::check_size(out, last - first, "device::read_range: an output shorter than the range");
    T* const p = out.data(); // a container of T, not of const T
    (void)read_range(a, first, last, p);
}

} // namespace shrink_array::device
