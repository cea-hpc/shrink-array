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
 * @file kokkos_adaptor.h
 * @brief The Kokkos facade of device::Array (docs/gpu_design.md, section 13 stage 3): what a
 *        Kokkos code holds, writes in its own parallel_for and reads in its own
 *        parallel_reduce, the phases marked by the facade's calls.
 *
 * @details Stage 3, experimental (see chunk_desc.h). A translation unit compiled for Kokkos's
 *          device backend (CUDA or HIP as a CMake language: Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE),
 *          Kokkos initialised. Usage:
 *          @code
 *          namespace sk = shrink_array::device::kokkos;
 *          sk::Array<double, 1024> a(n, arena_buffers);
 *          auto w = a.write();                         // a write phase
 *          Kokkos::parallel_for("f", n, KOKKOS_LAMBDA(std::int64_t i) { w(i) = f(i); w(i) += 1.0; });
 *          a.end_write();                              // fence, then device::Array::finish()
 *          auto r = a.read();                          // a read phase: any kernel, no barrier
 *          Kokkos::parallel_reduce("s", n, KOKKOS_LAMBDA(std::int64_t i, double& s) { s += r(i); }, sum);
 *          a.parallel_for_chunks(0, n, KOKKOS_LAMBDA(std::int64_t i) { return g(i); }); // aligned
 *          a.compress();
 *          sk::end_write(a, b, c);                     // a phase over several arrays: one wait
 *          @endcode
 *          The writes of a phase go through Writer::assign (any index, any thread); a write
 *          phase ends with end_write() before any read. parallel_for_chunks is the library's
 *          chunk-aligned loop (one block per chunk, the vote before materialising): it runs
 *          its own kernels, not a Kokkos TeamPolicy, whose CUDA teams sit on threadIdx.y where
 *          Writer::write expects threadIdx.x. The calls that run the library's kernels or
 *          read its counters fence Kokkos first (end_write, parallel_for_chunks, compress);
 *          write() and read() launch nothing and do not.
 */

#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <memory>      // std::unique_ptr
#include <type_traits> // std::is_trivially_copyable_v
#include <vector>      // std::vector (to_host)

#include <Kokkos_Core.hpp> // Kokkos::fence, KOKKOS_INLINE_FUNCTION

#include "chunk/device/array.h"      // device::Array, Writer, View, Variant, ArrayState, ArrayImage
#include "chunk/device/chunk_desc.h" // ChunkDesc (descriptor bytes)
#include "chunk/device/range_ops.h"  // device::fill_range, copy_range, transform_range(s), read_range

namespace shrink_array::device::kokkos
{

/// @brief One element in a write phase: `w(i) = v`, `w(i) += v` (and -=, *=, /=), `T x = w(i)`.
template <typename T, unsigned int S, Variant V>
class Ref
{
  public:
    KOKKOS_INLINE_FUNCTION Ref(const Writer<T, S, V>& w, std::int64_t i) noexcept : w_(w), i_(i) {}

    KOKKOS_INLINE_FUNCTION const Ref& operator=(T v) const noexcept
    {
        w_.assign(i_, v);
        return *this;
    }

    KOKKOS_INLINE_FUNCTION const Ref& operator+=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) + v);
        return *this;
    }

    KOKKOS_INLINE_FUNCTION const Ref& operator-=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) - v);
        return *this;
    }

    KOKKOS_INLINE_FUNCTION const Ref& operator*=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) * v);
        return *this;
    }

    KOKKOS_INLINE_FUNCTION const Ref& operator/=(T v) const noexcept
    {
        w_.assign(i_, w_.load(i_) / v);
        return *this;
    }

    /// @brief What this thread wrote, or the element as the phase found it (Writer::load).
    KOKKOS_INLINE_FUNCTION operator T() const noexcept
    {
        return w_.load(i_);
    }

  private:
    const Writer<T, S, V>& w_;
    std::int64_t           i_;
};

/// @brief The write access of a phase: trivially copyable, captured by value by a lambda.
template <typename T, unsigned int S, Variant V>
struct WriteAccess
{
    Writer<T, S, V> w;

    /// @brief Element @p i (0 <= i < size()).
    KOKKOS_INLINE_FUNCTION Ref<T, S, V> operator()(std::int64_t i) const noexcept
    {
        return Ref<T, S, V>(w, i);
    }
};

/**
 * @brief A device array for Kokkos codes: the device::Array it owns and the phases.
 * @tparam T element type, trivially copyable
 * @tparam S chunk size, a power of two, 32 at least (1024 on GPU)
 * @tparam V the variant (chunk_desc.h)
 */
template <typename T, unsigned int S, Variant V = Variant::zero_any>
class Array
{
    static_assert(std::is_trivially_copyable_v<T>, "kokkos::Array: trivially copyable elements");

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
    explicit Array(std::int64_t       n,
                   unsigned long long arena_buffers,
                   T                  constant        = T{},
                   unsigned long long append_capacity = 0)
        : a_(std::make_unique<device::Array<T, S, V>>(n, arena_buffers, constant, append_capacity))
    {
    }

    /// @brief @p n elements at T{}, device::Array's default first arena (default_arena(): a
    ///        buffer per chunk, no write lost).
    explicit Array(std::int64_t n) : a_(std::make_unique<device::Array<T, S, V>>(n))
    {
    }

    /// @brief The array @p state describes: export_array() of a host array at chunk size S, or
    ///        image().state of a device one (device::Array(state)).
    /// @throws std::runtime_error if @p state is at another chunk size.
    explicit Array(const ArrayState<T>& state) : a_(std::make_unique<device::Array<T, S, V>>(state))
    {
    }

    /// @brief Makes this array the one @p state describes, between phases: fences Kokkos, then
    ///        device::Array::assign(state).
    /// @throws std::runtime_error if @p state has another size or chunk size.
    void assign(const ArrayState<T>& state)
    {
        Kokkos::fence("shrink_array::kokkos::Array::assign");
        a_->assign(state);
    }

    /// @brief This array as an ArrayState owning the materialised chunks' elements, for
    ///        import_array() on a host array, between phases: fences Kokkos, then
    ///        device::Array::image().
    [[nodiscard]] ArrayImage<T> image() const
    {
        Kokkos::fence("shrink_array::kokkos::Array::image");
        return a_->image();
    }

    /// @brief Every element, on the host, between phases (fences Kokkos).
    [[nodiscard]] std::vector<T> to_host() const
    {
        Kokkos::fence("shrink_array::kokkos::Array::to_host");
        return a_->to_host();
    }

    /// @brief zero_or_value: the value other than T{} the chunks may fold to from now on (T{}:
    ///        none), between phases (device::Array::set_second_value).
    void set_second_value(T second) noexcept
        requires(V == Variant::zero_or_value)
    {
        a_->set_second_value(second);
    }

    /// @brief zero_or_value: the second value, T{} while none is declared.
    [[nodiscard]] T second_value() const noexcept
        requires(V == Variant::zero_or_value)
    {
        return a_->second_value();
    }

    /// @brief pattern: motifs in the table (found by compress() or come with a state).
    [[nodiscard]] int motif_count() const noexcept
        requires(V == Variant::pattern)
    {
        return a_->motif_count();
    }

    /// @brief The access of a write phase, for the caller's Kokkos kernels; end_write() after them.
    [[nodiscard]] WriteAccess<T, S, V> write() const
    {
        return WriteAccess<T, S, V>{a_->writer()}; // no fence: nothing runs on the device here
    }

    /// @brief The end of a write phase: fences Kokkos, replays the appends, settles the fresh
    ///        buffers (device::Array::finish()).
    void end_write()
    {
        Kokkos::fence("shrink_array::kokkos::Array::end_write");
        a_->finish();
    }

    /// @brief The access of a read phase (device::View): any kernel, until the next write phase.
    [[nodiscard]] View<T, S, V> read() const noexcept
    {
        return a_->view();
    }

    /// @brief a(i) = f(i) for i in [@p lo, @p hi) by the chunk-aligned loop, a phase of its own.
    ///        f: a KOKKOS_LAMBDA `T (std::int64_t)`, a function of i.
    template <typename F>
    void parallel_for_chunks(std::int64_t lo, std::int64_t hi, const F& f)
    {
        Kokkos::fence("shrink_array::kokkos::Array::parallel_for_chunks");
        a_->parallel_for_chunks(lo, hi, f);
    }

    /// @brief The compression pass, between phases; returns the chunks folded back.
    unsigned long long compress()
    {
        Kokkos::fence("shrink_array::kokkos::Array::compress");
        return a_->compress();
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

    /// @brief Elements the chunk tables hold without growing (device::Array::capacity()).
    [[nodiscard]] std::int64_t capacity() const noexcept
    {
        return a_->capacity();
    }

    /// @brief @p n elements, the new ones reading @p value (std::vector's resize), between
    ///        phases: fences Kokkos, then device::Array::resize. Invalidates the accesses taken
    ///        before (write(), read()).
    /// @throws std::length_error if @p n is negative.
    void resize(std::int64_t n, T value = T{})
    {
        Kokkos::fence("shrink_array::kokkos::Array::resize");
        a_->resize(n, value);
    }

    /// @brief capacity() of @p n elements at least, between phases (fences Kokkos).
    ///        Invalidates the accesses taken before.
    void reserve(std::int64_t n)
    {
        Kokkos::fence("shrink_array::kokkos::Array::reserve");
        a_->reserve(n);
    }

    /// @brief resize(0): every buffer back to the arena, capacity() kept.
    void clear()
    {
        resize(0);
    }

    /// @brief compress(), the free arenas back to the device, the chunk tables fitted to
    ///        size(), between phases (fences Kokkos). Invalidates the accesses taken before.
    void shrink_to_fit()
    {
        Kokkos::fence("shrink_array::kokkos::Array::shrink_to_fit");
        a_->shrink_to_fit();
    }

    /// @brief Chunks holding a buffer (waits).
    [[nodiscard]] unsigned long long materialised() const
    {
        return a_->materialised();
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

    /// @brief Bytes the array holds now: the buffers of its materialised chunks and its
    ///        descriptors, and in pattern its motifs (the arena's free buffers apart: see
    ///        arena_bytes()).
    [[nodiscard]] std::size_t bytes() const
    {
        std::size_t motifs = 0;
        if constexpr (V == Variant::pattern)
        {
            motifs = a_->motif_bytes(); // the motif table's entries in use
        }
        return static_cast<std::size_t>(materialised()) * S * sizeof(T) +
               static_cast<std::size_t>(a_->n_chunks()) * sizeof(ChunkDesc<T, V>) + motifs;
    }

    /// @brief Bytes of buffers the arena has reserved, in use or free.
    [[nodiscard]] std::size_t arena_bytes() noexcept
    {
        return static_cast<std::size_t>(a_->arena().buffers()) * S * sizeof(T);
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

  private:
    std::unique_ptr<device::Array<T, S, V>> a_; ///< not movable itself: held by pointer
};

/// @brief end_write() of every array of @p a: one Kokkos fence and one wait for all
///        (device::finish_all), for a write phase over several arrays.
template <typename... A>
void end_write(A&... a)
{
    Kokkos::fence("shrink_array::kokkos::end_write");
    device::finish_all(a.native()...);
}

/// @brief compress() of every array of @p a: one Kokkos fence and two waits for all
///        (device::compress_all). Returns the chunks folded back.
template <typename... A>
unsigned long long compress(A&... a)
{
    Kokkos::fence("shrink_array::kokkos::compress");
    return device::compress_all(a.native()...);
}

namespace range_detail
{
/// @brief A source of transform_ranges as device::transform_ranges takes it: a facade array by
///        its View, anything else (a Kokkos::View, a pointer, a device::View) as is.
template <typename T, unsigned int S, Variant V>
View<T, S, V> source(const Array<T, S, V>& a) noexcept
{
    return a.read();
}

template <typename Src>
const Src& source(const Src& s) noexcept
{
    return s;
}
} // namespace range_detail

/// @brief a(i) = @p value for i in [@p first, @p last), a phase of its own: fences Kokkos, then
///        device::fill_range (chunk/device/range_ops.h). The chunks the range covers whole fold
///        to @p value with no buffer where the variant can hold it.
template <typename T, unsigned int S, Variant V>
void fill_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const T& value)
{
    Kokkos::fence("shrink_array::kokkos::fill_range");
    device::fill_range(a.native(), first, last, value);
}

/// @brief a(i) = @p src[i - first] for i in [@p first, @p last): @p src a Kokkos::View of rank
///        1 in device-accessible memory, contiguous (its size checked), or a device pointer.
///        Fences Kokkos, then device::copy_range.
template <typename T, unsigned int S, Variant V, typename Src>
void copy_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Src& src)
{
    Kokkos::fence("shrink_array::kokkos::copy_range");
    device::copy_range(a.native(), first, last, src);
}

/// @brief a(i) = @p src(src_first + i - first) for i in [@p first, @p last): from another facade
///        array, of any variant and chunk size. Fences Kokkos, then device::copy_range.
/// @throws std::invalid_argument if @p src is @p a at another offset.
template <typename T, unsigned int S, Variant V, typename U, unsigned int S2, Variant V2>
void copy_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Array<U, S2, V2>& src,
                std::int64_t src_first)
{
    Kokkos::fence("shrink_array::kokkos::copy_range");
    device::copy_range(a.native(), first, last, src.read(), src_first);
}

/// @brief a(i) = @p op(@p src[i - first]) for i in [@p first, @p last): @p src as copy_range's,
///        @p op a KOKKOS_LAMBDA or a device functor. Fences Kokkos, then device::transform_range.
template <typename T, unsigned int S, Variant V, typename Src, typename Op>
void transform_range(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Src& src, const Op& op)
{
    Kokkos::fence("shrink_array::kokkos::transform_range");
    device::transform_range(a.native(), first, last, src, op);
}

/// @brief a(i) = @p op(srcs(i)...) for i in [@p first, @p last): each source a facade array
///        (@p a included), a Kokkos::View of rank 1 or a device pointer, read at index i. Fences
///        Kokkos, then device::transform_ranges.
template <typename T, unsigned int S, Variant V, typename Op, typename... Srcs>
void transform_ranges(Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Op& op, const Srcs&... srcs)
{
    Kokkos::fence("shrink_array::kokkos::transform_ranges");
    device::transform_ranges(a.native(), first, last, op, range_detail::source(srcs)...);
}

/// @brief out(i - first) = a(i) for i in [@p first, @p last): @p out a Kokkos::View of rank 1
///        in device-accessible memory, contiguous, or a device pointer. Fences Kokkos, then
///        device::read_range (waits).
template <typename T, unsigned int S, Variant V, typename Out>
void read_range(const Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Out& out)
{
    Kokkos::fence("shrink_array::kokkos::read_range");
    (void)device::read_range(a.native(), first, last, out);
}

} // namespace shrink_array::device::kokkos

// The facade per variant, as the device arrays' (chunk/device/zero_array.h, ...).
namespace shrink_array::zero
{
/// @brief The Kokkos facade of a zero device array (device::kokkos::Array).
template <typename T, unsigned int S = 1024>
using KokkosArray = device::kokkos::Array<T, S, device::Variant::zero>;
} // namespace shrink_array::zero

namespace shrink_array::zero_any
{
/// @brief The Kokkos facade of a zero_any device array (device::kokkos::Array).
template <typename T, unsigned int S = 1024>
using KokkosArray = device::kokkos::Array<T, S, device::Variant::zero_any>;
} // namespace shrink_array::zero_any

namespace shrink_array::zero_or_value
{
/// @brief The Kokkos facade of a zero_or_value device array (device::kokkos::Array).
template <typename T, unsigned int S = 1024>
using KokkosArray = device::kokkos::Array<T, S, device::Variant::zero_or_value>;
} // namespace shrink_array::zero_or_value

namespace shrink_array::pattern
{
/// @brief The Kokkos facade of a pattern device array (device::kokkos::Array): integers.
template <typename T, unsigned int S = 1024>
using KokkosArray = device::kokkos::Array<T, S, device::Variant::pattern>;
} // namespace shrink_array::pattern
