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
 * @file arcane_adaptor.h
 * @brief The Arcane facade of device::Array (docs/gpu_design.md section 13, after stage 3): what an
 *        Arcane code holds, writes in its own RUNCOMMAND_LOOP and reads in another, the phases
 *        marked by the facade's calls on the code's RunQueue.
 *
 * @details Experimental (see chunk_desc.h). A translation unit compiled for Arcane's
 *          accelerator (arcane_accelerator_add_source_files, CUDA or HIP), the queue an
 *          accelerator one (`-A,AcceleratorRuntime=cuda`): the views read and write device
 *          memory, a host loop policy (Sequential, Thread) is refused. Usage:
 *          @code
 *          namespace sa = shrink_array;
 *          sa::zero_any::ArcaneArray<double> a(n);
 *          auto queue = acc_mng->defaultQueue();          // a RunQueue or a RunQueue*
 *          {
 *              auto command = makeCommand(queue);
 *              auto w = a.write(queue);                   // a write phase
 *              command << RUNCOMMAND_LOOP1(iter, n) { auto [i] = iter(); w(i) = f(i); w(i) += 1.0; };
 *          }
 *          a.end_write(queue);                            // barrier, then device::Array::finish()
 *          a.compress(queue);
 *          {
 *              auto command = makeCommand(queue);
 *              auto r = a.read(queue);                    // a read phase: any command, no barrier
 *              auto out = viewOut(command, numarray);
 *              command << RUNCOMMAND_LOOP1(iter, n) { auto [i] = iter(); out(i) = r(i); };
 *          }
 *          @endcode
 *          RUNCOMMAND_LOOP1's lambda captures by value ([=]), so write() and read() return
 *          trivially copyable accesses, as Kokkos's facade does. The library's kernels run on
 *          the device's default stream, Arcane's on the queue's: every facade call that runs
 *          them waits for the queue first (RunQueue::barrier()) and for its own kernels after
 *          (a device synchronisation), so the next commands of the queue see a settled array
 *          whatever the queue's stream flags. A loop index is an Int32 in RUNCOMMAND_LOOP1:
 *          an array of up to 2^31 - 1 elements per command.
 */

#include <array>       // std::array (DynArray::sizes)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <memory>      // std::unique_ptr, std::make_unique
#include <optional>    // std::optional (DynArray::make)
#include <stdexcept>   // std::runtime_error, std::invalid_argument
#include <string>      // std::string (the error message)
#include <type_traits> // std::is_pointer_v, std::is_trivially_copyable_v, std::remove_cvref_t, std::integral_constant
#include <utility>     // std::as_const, std::move
#include <variant>     // std::variant, std::visit (DynArray)
#include <vector>      // std::vector (to_host)

#include "arcane/accelerator/RunCommandLoop.h" // RUNCOMMAND_LOOP1 (Array::parallel_for_in_steps)
#include "arcane/accelerator/RunQueue.h"       // RunQueue::barrier(), executionPolicy(), eExecutionPolicy, makeCommand

#include "chunk/bit.h"                  // Bit, is_packed_bit_v (the BitArray facade)
#include "chunk/device/array.h"         // device::Array, Writer, View, Variant, ArrayState, ArrayImage
#include "chunk/device/backend.h"       // device::synchronize
#include "chunk/device/chunk_desc.h"    // ChunkDesc (descriptor bytes)
#include "chunk/device/range_ops.h"     // device::fill_range, copy_range, transform_range(s), read_range
#include "chunk/device/rechunk.h"       // ChunkSizeAdvisor, rechunk_copy, restrict_best, adapt_size (DynArray)
#include "chunk/internal/host_device.h" // CHUNK_HD

namespace shrink_array::device::arcane
{

/// @brief One element in a write phase: `w(i) = v`, `w(i) += v` (and -=, *=, /=; |=, &=, ^= for
///        Bit), `T x = w(i)`.
template <typename T, unsigned int S, Variant V>
class Ref
{
  public:
    CHUNK_HD Ref(const Writer<T, S, V>& w, std::int64_t i) noexcept : w_(w), i_(i) {}

    CHUNK_HD const Ref& operator=(T v) const noexcept
    {
        w_.assign(i_, v);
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

/// @brief The write access of a phase: trivially copyable, captured by RUNCOMMAND_LOOP's [=].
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

namespace detail
{

/// @brief The RunQueue @p q designates: IAcceleratorMng::defaultQueue() gives a pointer in
///        some Arcane versions, queue() a RunQueue.
template <typename Q>
decltype(auto) queue_of(Q&& q) noexcept
{
    if constexpr (std::is_pointer_v<std::remove_cvref_t<Q>>)
    {
        return *q;
    }
    else
    {
        return static_cast<Q&&>(q);
    }
}

/// @brief Checks that @p q runs on the device.
/// @throws std::runtime_error if @p q's policy is a host one: the accesses would touch device
///         memory from the host.
template <typename Q>
void check_device(Q&& q, const char* what)
{
    const auto policy = queue_of(static_cast<Q&&>(q)).executionPolicy();
    if (policy != ::Arcane::Accelerator::eExecutionPolicy::CUDA &&
        policy != ::Arcane::Accelerator::eExecutionPolicy::HIP)
    {
        throw std::runtime_error(
            std::string("shrink_array::device::arcane::") + what +
            ": the RunQueue is not a CUDA or HIP one (run with -A,AcceleratorRuntime=cuda or hip)");
    }
}

/// @brief Waits for the commands of @p q, after check_device().
template <typename Q>
void barrier(Q&& q, const char* what)
{
    check_device(static_cast<Q&&>(q), what);
    queue_of(static_cast<Q&&>(q)).barrier();
}

} // namespace detail

namespace step_detail
{

/// @brief f(w, i) for i in [@p lo, @p hi) by one RUNCOMMAND_LOOP1 on @p queue: a step of
///        Array::parallel_for_in_steps. A free function: the macro's extended lambda is not
///        in a member function, and captures nothing but these arguments.
template <typename Q, typename W, typename F>
void loop(Q&& queue, std::int64_t lo, std::int64_t hi, W w, F f)
{
    using namespace Arcane::Accelerator;
    auto command = Arcane::Accelerator::makeCommand(detail::queue_of(static_cast<Q&&>(queue)));
    command << RUNCOMMAND_LOOP1(iter, static_cast<Arcane::Int32>(hi - lo))
    {
        auto [k] = iter();
        f(w, lo + static_cast<std::int64_t>(k));
    };
}

} // namespace step_detail

/**
 * @brief A device array for Arcane codes: the device::Array it owns and the phases.
 * @tparam T element type, trivially copyable
 * @tparam S chunk size, a power of two, 32 at least (1024 on GPU)
 * @tparam V the variant (chunk_desc.h)
 */
template <typename T, unsigned int S, Variant V = Variant::zero_any>
class Array
{
    static_assert(std::is_trivially_copyable_v<T>, "arcane::Array: trivially copyable elements");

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
    ///        append-buffer of @p append_capacity entries (0: device::Array's default).
    explicit Array(std::int64_t       n,
                   unsigned long long arena_buffers,
                   T                  constant        = T{},
                   unsigned long long append_capacity = 0,
                   Memory             where           = Memory::device)
        : a_(std::make_unique<device::Array<T, S, V>>(n, arena_buffers, constant, append_capacity, where))
    {
    }

    /// @brief Array(n) in @p where memory (Memory::shared: the hybrid mode, host_view() and
    ///        host_writer() between phases).
    Array(std::int64_t n, Memory where) : a_(std::make_unique<device::Array<T, S, V>>(n, where)) {}

    /// @brief @p n elements at T{}, device::Array's default first arena (default_arena(): a
    ///        buffer per chunk, no write lost).
    explicit Array(std::int64_t n) : a_(std::make_unique<device::Array<T, S, V>>(n)) {}

    /// @brief The array @p state describes: export_array() of a host array at chunk size S, or
    ///        image().state of a device one (device::Array(state)).
    /// @throws std::runtime_error if @p state is at another chunk size.
    explicit Array(const ArrayState<T>& state, Memory where = Memory::device)
        : a_(std::make_unique<device::Array<T, S, V>>(state, where))
    {
    }

    /// @brief The facade of @p a, which it takes over (DynArray::rechunk_to: an array built
    ///        by device::rechunk_copy).
    explicit Array(std::unique_ptr<device::Array<T, S, V>> a) noexcept : a_(std::move(a)) {}

    /// @brief The access of a write phase, for the caller's commands on @p queue (checked to be
    ///        a device one; launches nothing); end_write() after them.
    template <typename Q>
    [[nodiscard]] WriteAccess<T, S, V> write(Q&& queue) const
    {
        detail::check_device(static_cast<Q&&>(queue), "write");
        return WriteAccess<T, S, V>{a_->writer()};
    }

    /// @brief The end of a write phase: waits for @p queue, replays the appends, settles the
    ///        fresh buffers (device::Array::finish()), waits for them.
    template <typename Q>
    void end_write(Q&& queue)
    {
        detail::barrier(static_cast<Q&&>(queue), "end_write");
        a_->finish();
        device::synchronize();
    }

    /// @brief The access of a read phase (device::View) for commands on @p queue (checked to be
    ///        a device one): any command, until the next write phase.
    template <typename Q>
    [[nodiscard]] View<T, S, V> read(Q&& queue) const
    {
        detail::check_device(static_cast<Q&&>(queue), "read");
        return a_->view();
    }

    /// @brief a(i) = f(i) for i in [@p lo, @p hi) by the chunk-aligned loop, a phase of its own
    ///        (the library's kernels, not a RunCommand). f: a `__host__ __device__` callable
    ///        `T (std::int64_t)`, a function of i.
    template <typename Q, typename F>
    void parallel_for_chunks(Q&& queue, std::int64_t lo, std::int64_t hi, const F& f)
    {
        detail::barrier(static_cast<Q&&>(queue), "parallel_for_chunks");
        a_->parallel_for_chunks(lo, hi, f);
        device::synchronize();
    }

    /// @brief The compression pass, between phases; returns the chunks folded back.
    template <typename Q>
    unsigned long long compress(Q&& queue)
    {
        detail::barrier(static_cast<Q&&>(queue), "compress");
        const unsigned long long folded = a_->compress();
        device::synchronize();
        return folded;
    }

    /// @brief The compression pass over the chunks holding an element of [@p lo, @p hi) only
    ///        (device::Array::compress_range), between phases; returns the chunks folded back.
    template <typename Q>
    unsigned long long compress_range(Q&& queue, std::int64_t lo, std::int64_t hi)
    {
        detail::barrier(static_cast<Q&&>(queue), "compress_range");
        const unsigned long long folded = a_->compress_range(lo, hi);
        device::synchronize();
        return folded;
    }

    /// @brief f(w, i) for i in [@p lo, @p hi), w this array's WriteAccess, as @p steps write
    ///        phases over consecutive slices of whole chunks, each one a RUNCOMMAND_LOOP1 on
    ///        @p queue, then end_write() and compress_range() of its slice: the arena holds
    ///        about 1.25/steps of the range instead of all of it (as kokkos::Array's).
    /// @details f: a `[=] ARCCORE_HOST_DEVICE (const WriteAccess<T, S, V>& w, std::int64_t i)`
    ///          lambda. It may write any element; a read through w sees what earlier steps
    ///          wrote. A step costs a command, two waits and a pass over its slice: a few tens
    ///          of steps. @p steps < 1 is one step, more steps than chunks a chunk per step, and
    ///          a slice holds at most 2^31 - 1 elements (RUNCOMMAND_LOOP1's Int32 index): more
    ///          steps if needed.
    template <typename Q, typename F>
    void parallel_for_in_steps(Q&& queue, std::int64_t lo, std::int64_t hi, std::int64_t steps, const F& f)
    {
        lo = lo < 0 ? 0 : lo;
        hi = hi > size() ? size() : hi;
        if (hi <= lo)
        {
            return;
        }
        constexpr std::int64_t max_slice_chunks = 0x7fffffffLL / S; // whole chunks per Int32 loop
        const std::int64_t     c_lo             = lo / S;
        const std::int64_t     chunks           = (hi + S - 1) / S - c_lo;
        const std::int64_t     at_least         = (chunks + max_slice_chunks - 1) / max_slice_chunks;
        steps                                   = steps < at_least ? at_least : steps;
        steps                                   = steps > chunks ? chunks : steps;
        const std::int64_t per                  = (chunks + steps - 1) / steps; // chunks per step
        a_->expect_phase_demand(static_cast<unsigned long long>(per));
        for (std::int64_t c = c_lo; c < c_lo + chunks; c += per)
        {
            const std::int64_t s_lo = c * std::int64_t{S} > lo ? c * std::int64_t{S} : lo;
            const std::int64_t s_hi = (c + per) * std::int64_t{S} < hi ? (c + per) * std::int64_t{S} : hi;
            step_detail::loop(queue, s_lo, s_hi, write(queue), f);
            end_write(queue);
            (void)compress_range(queue, s_lo, s_hi);
        }
    }

    /// @brief Makes this array the one @p state describes, between phases (waits for @p queue).
    /// @throws std::runtime_error if @p state has another size or chunk size.
    template <typename Q>
    void assign(Q&& queue, const ArrayState<T>& state)
    {
        detail::barrier(static_cast<Q&&>(queue), "assign");
        a_->assign(state);
        device::synchronize();
    }

    /// @brief This array as an ArrayState owning the materialised chunks' elements, for
    ///        import_array() on a host array, between phases (waits for @p queue).
    template <typename Q>
    [[nodiscard]] ArrayImage<T> image(Q&& queue) const
    {
        detail::barrier(static_cast<Q&&>(queue), "image");
        return a_->image();
    }

    /// @brief Every element, on the host, between phases (waits for @p queue).
    template <typename Q>
    [[nodiscard]] std::vector<T> to_host(Q&& queue) const
    {
        detail::barrier(static_cast<Q&&>(queue), "to_host");
        return a_->to_host();
    }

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

    /// @brief The read access of a host phase (waits for @p queue, then
    ///        device::Array::host_view()): View::operator() on the host, no copy.
    /// @throws std::logic_error unless memory() is Memory::shared.
    template <typename Q>
    [[nodiscard]] View<T, S, V> host_view(Q&& queue) const
    {
        detail::barrier(static_cast<Q&&>(queue), "host_view");
        return a_->host_view();
    }

    /// @brief The write access of a host phase (waits for @p queue, then
    ///        device::Array::host_writer()); end_host_write() after it.
    /// @throws std::logic_error unless memory() is Memory::shared.
    template <typename Q>
    [[nodiscard]] HostWriter<T, S, V> host_writer(Q&& queue)
    {
        detail::barrier(static_cast<Q&&>(queue), "host_writer");
        return a_->host_writer();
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

    /// @brief @p n elements, the new ones reading @p value (std::vector's resize), between
    ///        phases: waits for @p queue, device::Array::resize, waits for it. Invalidates the
    ///        accesses taken before (write(), read()).
    /// @throws std::length_error if @p n is negative.
    template <typename Q>
    void resize(Q&& queue, std::int64_t n, T value = T{})
    {
        detail::barrier(static_cast<Q&&>(queue), "resize");
        a_->resize(n, value);
        device::synchronize();
    }

    /// @brief capacity() of @p n elements at least, between phases (waits for @p queue).
    ///        Invalidates the accesses taken before.
    template <typename Q>
    void reserve(Q&& queue, std::int64_t n)
    {
        detail::barrier(static_cast<Q&&>(queue), "reserve");
        a_->reserve(n);
    }

    /// @brief resize(queue, 0): every buffer back to the arena, capacity() kept.
    template <typename Q>
    void clear(Q&& queue)
    {
        resize(static_cast<Q&&>(queue), 0);
    }

    /// @brief compress(), the free arenas back to the device, the chunk tables fitted to
    ///        size(), between phases (waits for @p queue). Invalidates the accesses taken before.
    template <typename Q>
    void shrink_to_fit(Q&& queue)
    {
        detail::barrier(static_cast<Q&&>(queue), "shrink_to_fit");
        a_->shrink_to_fit();
        device::synchronize();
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

    /// @brief Chunks holding a buffer, as the host arrays' written_chunk_count().
    [[nodiscard]] unsigned long long written_chunk_count() const
    {
        return a_->written_chunk_count();
    }

    /// @brief Percentage of the chunks holding a buffer, the host arrays' stats().
    [[nodiscard]] double stats() const
    {
        return a_->stats();
    }

    /// @brief Bytes the array holds now: the buffers of its materialised chunks and its
    ///        descriptors, and in pattern its motifs (the arena's free buffers apart: see
    ///        arena_bytes()).
    [[nodiscard]] std::size_t bytes() const;

    /// @brief Bytes of buffers the arena has reserved, in use or free.
    [[nodiscard]] std::size_t arena_bytes() noexcept
    {
        return static_cast<std::size_t>(a_->arena().buffers()) * device::Array<T, S, V>::buffer_bytes;
    }

    /// @brief The device::Array underneath (counters, the native API).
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

template <typename T, unsigned int S, Variant V>
std::size_t Array<T, S, V>::bytes() const
{
    std::size_t motifs = 0;
    if constexpr (V == Variant::pattern)
    {
        motifs = a_->motif_bytes(); // the motif table's entries in use
    }
    return static_cast<std::size_t>(materialised()) * device::Array<T, S, V>::buffer_bytes +
           static_cast<std::size_t>(a_->n_chunks()) * sizeof(ChunkDesc<T, V>) + motifs;
}

/// @brief Waits for the commands of @p queue (a RunQueue or a RunQueue*, the one
///        IAcceleratorMng::defaultQueue() gives), before the host reads what they wrote.
template <typename Q>
void barrier(Q&& queue)
{
    detail::queue_of(static_cast<Q&&>(queue)).barrier();
}

/// @brief end_write() of every array of @p a after one wait for @p queue: one wait for all
///        (device::finish_all), for a write phase over several arrays.
template <typename Q, typename... A>
void end_write(Q&& queue, A&... a)
{
    detail::barrier(static_cast<Q&&>(queue), "end_write");
    device::finish_all(a.native()...);
    device::synchronize();
}

/// @brief compress() of every array of @p a after one wait for @p queue: two waits for all
///        (device::compress_all). Returns the chunks folded back.
template <typename Q, typename... A>
unsigned long long compress(Q&& queue, A&... a)
{
    detail::barrier(static_cast<Q&&>(queue), "compress");
    const unsigned long long folded = device::compress_all(a.native()...);
    device::synchronize();
    return folded;
}

namespace range_detail
{
/// @brief A source of transform_ranges as device::transform_ranges takes it: a facade array by
///        its View, anything else (an Arcane Span, a pointer, a device::View) as is.
template <typename T, unsigned int S, Variant V>
View<T, S, V> source(const Array<T, S, V>& a) noexcept
{
    return a.native().view();
}

template <typename Src>
const Src& source(const Src& s) noexcept
{
    return s;
}
} // namespace range_detail

/// @brief a(i) = @p value for i in [@p first, @p last), a phase of its own: waits for @p queue,
///        device::fill_range (chunk/device/range_ops.h), waits for it. The chunks the range covers
///        whole fold to @p value with no buffer where the variant can hold it.
template <typename Q, typename T, unsigned int S, Variant V>
void fill_range(Q&& queue, Array<T, S, V>& a, std::int64_t first, std::int64_t last, const T& value)
{
    detail::barrier(static_cast<Q&&>(queue), "fill_range");
    device::fill_range(a.native(), first, last, value);
    device::synchronize();
}

/// @brief a(i) = @p src[i - first] for i in [@p first, @p last): @p src a contiguous container
///        of device-accessible elements, data() and size() (an Arcane Span or SmallSpan, its size
///        checked), or a device pointer. Waits for @p queue, then device::copy_range.
template <typename Q, typename T, unsigned int S, Variant V, typename Src>
void copy_range(Q&& queue, Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Src& src)
{
    detail::barrier(static_cast<Q&&>(queue), "copy_range");
    device::copy_range(a.native(), first, last, src);
    device::synchronize();
}

/// @brief a(i) = @p src(src_first + i - first) for i in [@p first, @p last): from another facade
///        array, of any variant and chunk size. Waits for @p queue, then device::copy_range.
/// @throws std::invalid_argument if @p src is @p a at another offset.
template <typename Q, typename T, unsigned int S, Variant V, typename U, unsigned int S2, Variant V2>
void copy_range(Q&&                     queue,
                Array<T, S, V>&         a,
                std::int64_t            first,
                std::int64_t            last,
                const Array<U, S2, V2>& src,
                std::int64_t            src_first)
{
    detail::barrier(static_cast<Q&&>(queue), "copy_range");
    device::copy_range(a.native(), first, last, src.native().view(), src_first);
    device::synchronize();
}

/// @brief a(i) = @p op(@p src[i - first]) for i in [@p first, @p last): @p src as copy_range's,
///        @p op an ARCCORE_HOST_DEVICE lambda or a device functor. Waits for @p queue, then
///        device::transform_range.
template <typename Q, typename T, unsigned int S, Variant V, typename Src, typename Op>
void transform_range(Q&& queue, Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Src& src, const Op& op)
{
    detail::barrier(static_cast<Q&&>(queue), "transform_range");
    device::transform_range(a.native(), first, last, src, op);
    device::synchronize();
}

/// @brief a(i) = @p op(srcs(i)...) for i in [@p first, @p last): each source a facade array
///        (@p a included), a contiguous container or a device pointer, read at index i. Waits for
///        @p queue, then device::transform_ranges.
template <typename Q, typename T, unsigned int S, Variant V, typename Op, typename... Srcs>
void transform_ranges(Q&&             queue,
                      Array<T, S, V>& a,
                      std::int64_t    first,
                      std::int64_t    last,
                      const Op&       op,
                      const Srcs&... srcs)
{
    detail::barrier(static_cast<Q&&>(queue), "transform_ranges");
    device::transform_ranges(a.native(), first, last, op, range_detail::source(srcs)...);
    device::synchronize();
}

/// @brief out[i - first] = a(i) for i in [@p first, @p last): @p out a contiguous container of
///        device-accessible elements or a device pointer. Waits for @p queue, then
///        device::read_range (waits).
template <typename Q, typename T, unsigned int S, Variant V, typename Out>
void read_range(Q&& queue, const Array<T, S, V>& a, std::int64_t first, std::int64_t last, const Out& out)
{
    detail::barrier(static_cast<Q&&>(queue), "read_range");
    (void)device::read_range(a.native(), first, last, out);
}

/**
 * @brief The Arcane facade of a device array whose chunk size is one of @p Sizes, chosen at
 *        run time (device::DynArray, chunk/device/dyn_array.h): it holds the facade Array of
 *        the moment. A caller's kernels take it through visit(), the facade's own accesses
 *        then (write(queue), read(queue), end_write(queue)). The kernel's lambda must not be written
 *        inside another lambda (nvcc refuses an extended lambda there): visit() a named
 *        functor whose templated operator() takes the Array, e.g.
 *        `struct Step { template <typename A> void operator()(A& x) const { ... } };`.
 *        rechunk_to(), assign() at another chunk size and set_chunk_size() invalidate the
 *        accesses taken before.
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

    /// @brief @p n elements at T{}, chunks of @p chunk_size.
    /// @throws std::invalid_argument if @p chunk_size is not one of the sizes.
    explicit DynArray(std::int64_t n, unsigned int chunk_size = default_size(), Memory where = Memory::device)
        : where_(where), a_(make(chunk_size, [n, where](auto c) { return Array<T, decltype(c)::value, V>(n, where); }))
    {
    }

    /// @brief The array @p state describes, at its chunk size.
    /// @throws std::invalid_argument if @p state's chunk size is not one of the sizes.
    explicit DynArray(const ArrayState<T>& state, Memory where = Memory::device)
        : where_(where)
        , a_(make(static_cast<unsigned int>(state.chunk_size),
                  [&state, where](auto c) { return Array<T, decltype(c)::value, V>(state, where); }))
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

    /// @brief Array::resize().
    template <typename Q>
    void resize(Q&& queue, std::int64_t n, T value = T{})
    {
        visit([&](auto& x) { x.resize(static_cast<Q&&>(queue), n, value); });
    }

    /// @brief Array::reserve().
    template <typename Q>
    void reserve(Q&& queue, std::int64_t n)
    {
        visit([&](auto& x) { x.reserve(static_cast<Q&&>(queue), n); });
    }

    /// @brief Array::clear().
    template <typename Q>
    void clear(Q&& queue)
    {
        visit([&](auto& x) { x.clear(static_cast<Q&&>(queue)); });
    }

    /// @brief Array::shrink_to_fit().
    template <typename Q>
    void shrink_to_fit(Q&& queue)
    {
        visit([&](auto& x) { x.shrink_to_fit(static_cast<Q&&>(queue)); });
    }

    /// @brief Array::end_write(): the end of a write phase of the caller's kernels.
    template <typename Q>
    void end_write(Q&& queue)
    {
        visit([&](auto& x) { x.end_write(static_cast<Q&&>(queue)); });
    }

    /// @brief Array::parallel_for_chunks().
    template <typename Q, typename F>
    void parallel_for_chunks(Q&& queue, std::int64_t lo, std::int64_t hi, const F& f)
    {
        visit([&](auto& x) { x.parallel_for_chunks(static_cast<Q&&>(queue), lo, hi, f); });
    }

    /// @brief Array::compress(): the chunks folded back.
    template <typename Q>
    unsigned long long compress(Q&& queue)
    {
        return visit([&](auto& x) { return x.compress(static_cast<Q&&>(queue)); });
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

    /// @brief Every element, on the host.
    template <typename Q>
    [[nodiscard]] std::vector<T> to_host(Q&& queue) const
    {
        return visit([&](const auto& x) { return x.to_host(static_cast<Q&&>(queue)); });
    }

    /// @brief Array::image() at the current chunk size.
    template <typename Q>
    [[nodiscard]] ArrayImage<T> image(Q&& queue) const
    {
        return visit([&](const auto& x) { return x.image(static_cast<Q&&>(queue)); });
    }

    /// @brief Makes this array the one @p state describes, at @p state's chunk size.
    /// @throws std::invalid_argument if that size is not one of the sizes.
    template <typename Q>
    void assign(Q&& queue, const ArrayState<T>& state);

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

    /// @brief The same elements in chunks of @p s: waits for @p queue, then device::rechunk_copy into a
    ///        new array, which replaces this one (device::DynArray::rechunk_to; @p buffers: its
    ///        first arena, rechunk_buffers()). Waits.
    /// @throws std::invalid_argument if @p s is not one of the sizes.
    template <typename Q>
    void rechunk_to(Q&& queue, unsigned int s, unsigned long long buffers = 0);

    /// @brief device::ChunkSizeAdvisor::analyze() of the current array (waits for @p queue first), best
    ///        among the sizes this array can take.
    template <typename Q>
    [[nodiscard]] ChunkSizeReport analyze(Q&& queue, const ChunkSizeAdvisor::Options& opt = {}) const
    {
        detail::barrier(static_cast<Q&&>(queue), "analyze");
        ChunkSizeReport rep = visit([&opt](const auto& x) { return ChunkSizeAdvisor::analyze(x.native(), opt); });
        restrict_best(rep, [](unsigned int s) { return supports(s); });
        return rep;
    }

    /// @brief analyze(), then rechunk_to() the best size if the gain clears both deadbands
    ///        (device::DynArray::adapt). Returns the chunk size after.
    template <typename Q>
    unsigned int adapt(Q&&                              queue,
                       double                           min_gain_frac  = 0.15,
                       double                           min_gain_bytes = 8.0 * (1 << 20),
                       const ChunkSizeAdvisor::Options& opt            = {})
    {
        const ChunkSizeReport rep = analyze(static_cast<Q&&>(queue), opt);
        const unsigned int    s   = adapt_size(rep, min_gain_frac, min_gain_bytes);
        rechunk_to(static_cast<Q&&>(queue), s, rechunk_buffers(rep, s));
        return chunk_size();
    }

  private:
    using Holder = std::variant<Array<T, Sizes, V>...>;

    static void check_size(unsigned int s)
    {
        if (!supports(s))
        {
            throw std::invalid_argument("shrink_array::device::arcane::DynArray: chunk size " + std::to_string(s) +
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

    Memory where_;
    Holder a_;
};

template <typename T, Variant V, unsigned int... Sizes>
template <typename Q>
void DynArray<T, V, Sizes...>::assign(Q&& queue, const ArrayState<T>& state)
{
    if (state.chunk_size == chunk_size())
    {
        visit([&](auto& x) { x.assign(static_cast<Q&&>(queue), state); });
        return;
    }
    detail::barrier(static_cast<Q&&>(queue), "assign");
    a_ = make(static_cast<unsigned int>(state.chunk_size),
              [this, &state](auto c) { return Array<T, decltype(c)::value, V>(state, where_); });
}

template <typename T, Variant V, unsigned int... Sizes>
bool DynArray<T, V, Sizes...>::set_chunk_size(unsigned int s)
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
    a_ = make(s, [this](auto c) { return Array<T, decltype(c)::value, V>(0, where_); });
    return true;
}

template <typename T, Variant V, unsigned int... Sizes>
template <typename Q>
void DynArray<T, V, Sizes...>::rechunk_to(Q&& queue, unsigned int s, unsigned long long buffers)
{
    check_size(s);
    if (s == chunk_size())
    {
        return;
    }
    detail::barrier(static_cast<Q&&>(queue), "rechunk_to");
    const unsigned long long held = buffers > 0 ? buffers : materialised() * chunk_size() / s + 1;
    Holder                   next = make(s,
                                         [this, held](auto c)
                                         {
                           auto p = std::make_unique<device::Array<T, decltype(c)::value, V>>(0, held, T{}, 0, where_);
                           std::visit([&p](auto& src) { rechunk_copy(std::as_const(src.native()), *p); }, a_);
                           return Array<T, decltype(c)::value, V>(std::move(p));
                                         });
    a_                            = std::move(next);
}

/// @brief fill_range() on the Array of the moment of a DynArray.
template <typename Q, typename T, Variant V, unsigned int... Sizes>
void fill_range(Q&& queue, DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const T& value)
{
    a.visit([&](auto& x) { fill_range(static_cast<Q&&>(queue), x, first, last, value); });
}

/// @brief copy_range() from a pointer or a contiguous container into a DynArray.
template <typename Q, typename T, Variant V, unsigned int... Sizes, typename Src>
void copy_range(Q&& queue, DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const Src& src)
{
    a.visit([&](auto& x) { copy_range(static_cast<Q&&>(queue), x, first, last, src); });
}

/// @brief copy_range() between DynArrays (another chunk size allowed).
template <typename Q, typename T, Variant V, unsigned int... Sizes, typename U, Variant V2, unsigned int... Sizes2>
void copy_range(Q&&                               queue,
                DynArray<T, V, Sizes...>&         a,
                std::int64_t                      first,
                std::int64_t                      last,
                const DynArray<U, V2, Sizes2...>& src,
                std::int64_t                      src_first)
{
    src.visit([&](const auto& s)
              { a.visit([&](auto& x) { copy_range(static_cast<Q&&>(queue), x, first, last, s, src_first); }); });
}

/// @brief transform_range() on the Array of the moment of a DynArray.
template <typename Q, typename T, Variant V, unsigned int... Sizes, typename Src, typename Op>
void transform_range(Q&&                       queue,
                     DynArray<T, V, Sizes...>& a,
                     std::int64_t              first,
                     std::int64_t              last,
                     const Src&                src,
                     const Op&                 op)
{
    a.visit([&](auto& x) { transform_range(static_cast<Q&&>(queue), x, first, last, src, op); });
}

/// @brief read_range() from the Array of the moment of a DynArray.
template <typename Q, typename T, Variant V, unsigned int... Sizes, typename Out>
void read_range(Q&& queue, const DynArray<T, V, Sizes...>& a, std::int64_t first, std::int64_t last, const Out& out)
{
    a.visit([&](const auto& x) { read_range(static_cast<Q&&>(queue), x, first, last, out); });
}

} // namespace shrink_array::device::arcane

// The facade per variant, as the device arrays' (chunk/device/zero_array.h, ...).
namespace shrink_array::zero
{
/// @brief The Arcane facade of a zero device array (device::arcane::Array).
template <typename T, unsigned int S = 1024>
using ArcaneArray = device::arcane::Array<T, S, device::Variant::zero>;
} // namespace shrink_array::zero

namespace shrink_array::zero_any
{
/// @brief The Arcane facade of a zero_any device array (device::arcane::Array).
template <typename T, unsigned int S = 1024>
using ArcaneArray = device::arcane::Array<T, S, device::Variant::zero_any>;
} // namespace shrink_array::zero_any

namespace shrink_array::zero_or_value
{
/// @brief The Arcane facade of a zero_or_value device array (device::arcane::Array).
template <typename T, unsigned int S = 1024>
using ArcaneArray = device::arcane::Array<T, S, device::Variant::zero_or_value>;
} // namespace shrink_array::zero_or_value

namespace shrink_array::pattern
{
/// @brief The Arcane facade of a pattern device array (device::arcane::Array): integers.
template <typename T, unsigned int S = 1024>
using ArcaneArray = device::arcane::Array<T, S, device::Variant::pattern>;
} // namespace shrink_array::pattern

namespace shrink_array::zero
{
/// @brief The Arcane facade of a zero device array whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using ArcaneDynArray = device::arcane::DynArray<T, device::Variant::zero, 256, 512, 1024, 2048>;
} // namespace shrink_array::zero

namespace shrink_array::zero_any
{
/// @brief The Arcane facade of a zero_any device array whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using ArcaneDynArray = device::arcane::DynArray<T, device::Variant::zero_any, 256, 512, 1024, 2048>;
} // namespace shrink_array::zero_any

namespace shrink_array::zero_or_value
{
/// @brief The Arcane facade of a zero_or_value device array whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using ArcaneDynArray = device::arcane::DynArray<T, device::Variant::zero_or_value, 256, 512, 1024, 2048>;
} // namespace shrink_array::zero_or_value

namespace shrink_array::pattern
{
/// @brief The Arcane facade of a pattern device array whose chunk size (256 to 2048) is chosen at run time.
template <typename T>
using ArcaneDynArray = device::arcane::DynArray<T, device::Variant::pattern, 256, 512, 1024, 2048>;
} // namespace shrink_array::pattern

namespace shrink_array
{
/// @brief The Arcane facade of a DeviceBitArray (chunk/device/bit_array.h): bools packed 32 to a
///        word, `w(i) = true`, `w(i) ^= true`, `bool b = r(i)`.
template <unsigned int S = 1024>
using ArcaneBitArray = device::arcane::Array<Bit, S, device::Variant::zero_or_value>;

/// @brief The Arcane facade of a DeviceBitArray whose chunk size (256 to 2048) is chosen at run time.
using ArcaneBitDynArray = device::arcane::DynArray<Bit, device::Variant::zero_or_value, 256, 512, 1024, 2048>;
} // namespace shrink_array
