/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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
 * @file baseline_vector.h
 * @brief The std::vector the examples and shrink_bench compare the chunked
 *        arrays with, zeroed in parallel.
 *
 * `std::vector<T> v(n)` value-initialises its n elements: one thread writes
 * every byte. That costs the creation time, and it places every page on that
 * thread's NUMA node, so the parallel phases afterwards read remote memory on
 * a multi-node machine -- a cost the chunked arrays, which allocate nothing at
 * creation, do not pay. BaselineVector allocates without writing
 * (DefaultInitAllocator), then zeroes the elements in a parallel loop with
 * the static schedule of the bench's loops: each page is first touched by the
 * thread that works on it. std::complex is zeroed the same way: its default
 * constructor writes (0, 0) -- one thread over the whole array, 48 GB for the
 * 3e9 elements of a --multiply 3 run -- so the allocator leaves it unwritten
 * too (an implicit-lifetime type: trivial copy constructor and destructor).
 *
 * The elements read T{} after construction and after a growing resize(n),
 * exactly as with std::vector: only who writes the zeros changes.
 */

#pragma once

// With CHUNK_MODULES=ON (SHRINK_ARRAY_IMPORT) the program includes this
// header after its `import std;` and `import shrink_array;`, which declare
// the rest (pmp::parallel_for among them).
#ifndef SHRINK_ARRAY_IMPORT
    #include <complex> // std::complex (zeroed in parallel too)
    #include <cstddef> // std::size_t, std::ptrdiff_t
    #include <memory>  // std::allocator, std::allocator_traits
    #include <new>     // placement new
    #include <type_traits> // std::is_trivially_default_constructible_v, std::is_same_v, std::is_nothrow_default_constructible_v
    #include <utility> // std::forward
    #include <vector>  // std::vector: BaselineVector's base

    #include "chunk/internal/pmp_chunk.h" // pmp::parallel_for (zero_from)
#endif

namespace shrink_array
{

namespace baseline_detail
{
template <class T>
inline constexpr bool is_complex_v = false;
template <class T>
inline constexpr bool is_complex_v<std::complex<T>> = true;

/// @brief The element types BaselineVector allocates unwritten and zeroes in
///        parallel: the trivially default-constructible ones (not bool, whose
///        std::vector packs bits) and std::complex.
template <class T>
inline constexpr bool zeroed_in_parallel_v =
    (std::is_trivially_default_constructible_v<T> && !std::is_same_v<T, bool>) || is_complex_v<T>;
} // namespace baseline_detail

/**
 * @brief std::allocator, except that a construct() without arguments
 *        default-initialises: a trivial element is left unwritten.
 *
 * Every other construct() (a value, a copy, emplace arguments) goes to the
 * underlying allocator unchanged.
 * @warning A container using it holds indeterminate values until written:
 *          reading one is undefined behaviour. BaselineVector writes them.
 */
template <class T, class A = std::allocator<T>>
class DefaultInitAllocator : public A
{
    using Traits = std::allocator_traits<A>;

  public:
    template <class U>
    struct rebind
    {
        using other = DefaultInitAllocator<U, typename Traits::template rebind_alloc<U>>;
    };

    using A::A;

    /// @brief Default-initialise *ptr: no write for a trivial U.
    template <class U>
    void construct(U* ptr) noexcept(std::is_nothrow_default_constructible_v<U>)
    {
        if constexpr (baseline_detail::is_complex_v<U>)
        {
            (void)ptr; // left unwritten: BaselineVector::zero_from() writes it
        }
        else
        {
            ::new (static_cast<void*>(ptr)) U;
        }
    }

    /// @brief Construct *ptr from @p args, as the underlying allocator does.
    template <class U, class... Args>
    void construct(U* ptr, Args&&... args)
    {
        Traits::construct(static_cast<A&>(*this), ptr, std::forward<Args>(args)...);
    }
};

/**
 * @brief std::vector whose sized construction and growing resize zero the
 *        new elements in parallel, each page first touched by the thread of
 *        the static schedule that works on it.
 *
 * Only for a trivially default-constructible T and std::complex; any other T
 * is initialised by its constructor, sequentially, as std::vector does (so the
 * library's chunk list is not one: see ArrayChunkCore::ChunkListType). bool keeps
 * std::vector<bool>, packed bits that it zeroes itself and that two threads
 * cannot write side by side.
 */
template <class T>
class BaselineVector : public std::vector<T, DefaultInitAllocator<T>>
{
    using Base = std::vector<T, DefaultInitAllocator<T>>;

  public:
    using Base::Base;
    using Base::resize;
    using typename Base::size_type;

    BaselineVector() = default;

    /// @brief @p count elements reading T{}, zeroed in parallel.
    explicit BaselineVector(size_type count) : Base(count)
    {
        zero_from(0);
    }

    /// @brief Resize to @p count; new elements read T{}, zeroed in parallel.
    void resize(size_type count)
    {
        const size_type old = this->size();
        Base::resize(count);
        if (count > old)
        {
            zero_from(old);
        }
    }

  private:
    /// Below this many elements a parallel region costs more than it saves.
    static constexpr std::size_t parallel_min = std::size_t{1} << 16;

    /// @brief Write T{} into [first, size()).
    void zero_from(size_type first)
    {
        if constexpr (baseline_detail::zeroed_in_parallel_v<T>)
        {
            T* const             ptr       = this->data();
            const std::ptrdiff_t first_idx = static_cast<std::ptrdiff_t>(first);
            const std::ptrdiff_t last      = static_cast<std::ptrdiff_t>(this->size());
            // `omp parallel for schedule(static) if (...)` with OpenMP.
            pmp::parallel_for(first_idx, last,
                              pmp::Options{.use_team = static_cast<std::size_t>(last - first_idx) >= parallel_min},
                              [ptr](std::ptrdiff_t i) { ptr[i] = T{}; });
        }
    }
};

} // namespace shrink_array
