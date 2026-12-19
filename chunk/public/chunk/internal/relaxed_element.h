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

#pragma once
/**
 * @file relaxed_element.h
 * @brief Relaxed atomic access to the chunk elements other threads read while
 *        this one writes.
 *
 * @details Writers of DIFFERENT elements of one chunk run concurrently by
 *          design, with nothing between them. Two readers look at elements
 *          they do not own:
 *            - zero_any::Proxy::may_become_uniform(), the marking filter: element 0 or
 *              1, and n-1 or n-2;
 *            - fill_range_mt's may_be_uniform_relaxed(): 0, n/2 and n-1 (n: the chunk's
 *              elements below size(), S but on an array's partial last chunk).
 *          Both only take a hint from the value, but plain accesses there are
 *          still a data race (undefined behaviour). Both sides therefore go
 *          through std::atomic_ref, relaxed: no ordering is wanted, only the
 *          absence of a race. On x86-64 and AArch64 a relaxed load or store of a
 *          lock-free scalar is the plain instruction.
 *
 *          Eligible: types atomic_ref handles without a lock and at their own
 *          alignment -- the scalars of at most max_relaxed_element_bytes
 *          (a 16-byte load may write) -- and, part by part, the aggregates made
 *          of them: std::complex (its two parts, the standard's F[2] view),
 *          std::array, and a type declared with CHUNK_VALUE_IDENTITY (its
 *          members). A part-wise load may be torn (one part from before a
 *          concurrent store, one from after): both readers above take a hint
 *          only, a wrong "yes" costs the pass one scan, a wrong "no" one missed
 *          hint, as two concurrent final writes already do. Anything that needs
 *          the whole value at once (the motif offset slots) keeps
 *          relaxed_element_access_v. The other aggregates (no identity, or a
 *          hand-written one) are not eligible: their readers skip the read
 *          instead (see may_become_uniform()).
 */

#include <atomic>      // std::atomic_ref, std::memory_order_relaxed
#include <cstddef>     // std::size_t
#include <tuple>       // std::tuple_size_v, std::tuple_element_t, std::get
#include <type_traits> // std::is_same_v, std::is_trivially_copyable_v
#include <utility>     // std::declval, std::index_sequence

#include "chunk/internal/chunk_traits.h" // is_zero_any_family_v
#include "chunk/internal/same_value.h"   // ValueIdentity, is_std_complex, is_std_array

namespace shrink_array::internal
{

/// @brief The widest element read through an atomic_ref: 8 bytes, 16 where the load is known to be
///        a plain one. "Lock-free" does not say so: for 16 bytes (long double) Clang may emit a
///        compare-and-swap (cmpxchg16b on x86-64, stxp or casp on AArch64), which needs a writable
///        page even to read, and a uniform chunk reads the read-only first-value buffer: SIGSEGV.
///        Clang 23 with AVX loads with vmovdqa; without AVX, and Clang 18 even with it, cmpxchg16b.
///        Clang 19 to 22 and AArch64 are not checked: 8. GCC does not call 16 bytes lock-free.
#if defined(__clang__) && __clang_major__ >= 23 && defined(__x86_64__) && defined(__AVX__)
inline constexpr std::size_t max_relaxed_element_bytes = 16;
#else
inline constexpr std::size_t max_relaxed_element_bytes = 8;
#endif

/// @brief Whether T is trivially copyable, of at most max_relaxed_element_bytes, and std::atomic_ref<T>
///        is always lock-free with a required alignment equal to alignof(T).
template <typename T>
consteval bool relaxed_element_access()
{
    // Guarded: atomic_ref<T> is ill-formed for a T that is not trivially copyable.
    if constexpr (!std::is_trivially_copyable_v<T>)
    {
        return false;
    }
    else
    {
        return sizeof(T) <= max_relaxed_element_bytes && std::atomic_ref<T>::is_always_lock_free &&
               std::atomic_ref<T>::required_alignment == alignof(T);
    }
}

/// @brief T can be read and written through a lock-free relaxed atomic_ref.
template <typename T>
inline constexpr bool relaxed_element_access_v = relaxed_element_access<T>();

/// @brief T has its members listed by CHUNK_VALUE_IDENTITY (ValueIdentity<T>::mut_parts()).
template <typename T>
concept has_identity_parts = requires(T& v) { ValueIdentity<T>::mut_parts(v); };

template <typename T>
consteval bool relaxed_parts_access();

/// @brief Every member of an identity-listed aggregate is part-wise accessible.
template <typename T, std::size_t... I>
consteval bool relaxed_identity_parts(std::index_sequence<I...> /*seq*/)
{
    using Parts = decltype(ValueIdentity<T>::mut_parts(std::declval<T&>()));
    return (relaxed_parts_access<std::remove_reference_t<std::tuple_element_t<I, Parts>>>() && ...);
}

/// @brief Whether T can be read and written part by part through lock-free relaxed
///        atomic_refs: a scalar (whole), std::complex of one, std::array of such
///        elements, or a CHUNK_VALUE_IDENTITY aggregate of such members.
template <typename T>
consteval bool relaxed_parts_access()
{
    if constexpr (relaxed_element_access<T>())
    {
        return true;
    }
    else if constexpr (!std::is_trivially_copyable_v<T>)
    {
        return false;
    }
    else if constexpr (is_std_complex<T>::value)
    {
        return relaxed_element_access<typename T::value_type>();
    }
    else if constexpr (is_std_array<T>::value)
    {
        return std::tuple_size_v<T> > 0 && relaxed_parts_access<typename T::value_type>();
    }
    else if constexpr (has_identity_parts<T>)
    {
        using Parts = decltype(ValueIdentity<T>::mut_parts(std::declval<T&>()));
        return relaxed_identity_parts<T>(std::make_index_sequence<std::tuple_size_v<Parts>>{});
    }
    else
    {
        return false;
    }
}

/// @brief T can be read and written part by part through lock-free relaxed atomic_refs.
template <typename T>
inline constexpr bool relaxed_parts_access_v = relaxed_parts_access<T>();

/// @brief The element stores of this chunk type must be relaxed atomics: some
///        reader looks at elements it does not own (the zero_any family, see above).
///        Part by part for the aggregates (store_parts_relaxed()).
template <typename ChunkT, typename T>
inline constexpr bool relaxed_element_stores_v = is_zero_any_family_v<ChunkT> && relaxed_parts_access_v<T>;

/// @brief Load @p *ptr through a relaxed std::atomic_ref.
/// @param ptr Element to read.
template <typename T>
[[nodiscard]] T load_element_relaxed(const T* ptr) noexcept
{
    static_assert(relaxed_element_access_v<T>);
    // atomic_ref<const T> is C++26; a load never writes through the reference.
    return std::atomic_ref<T>(*const_cast<T*>(ptr)).load(std::memory_order_relaxed); // NOSONAR(cpp:S859)
}

/// @brief Load @p *ptr through an acquire std::atomic_ref: the offset slot of a
///        pattern::Array motif chunk (docs/formal_models.md, F5).
/// @param ptr Element to read.
template <typename T>
[[nodiscard]] T load_element_acquire(const T* ptr) noexcept
{
    static_assert(relaxed_element_access_v<T>);
    // atomic_ref<const T> is C++26; a load never writes through the reference.
    return std::atomic_ref<T>(*const_cast<T*>(ptr)).load(std::memory_order_acquire); // NOSONAR(cpp:S859)
}

/// @brief Store @p value to @p *ptr through a relaxed std::atomic_ref.
/// @param ptr Element to write.
/// @param value Value to store.
template <typename T>
void store_element_relaxed(T* ptr, T value) noexcept
{
    static_assert(relaxed_element_access_v<T>);
    std::atomic_ref<T>(*ptr).store(value, std::memory_order_relaxed);
}

/// @brief Load @p *ptr part by part through relaxed std::atomic_refs (whole for a
///        scalar). May be torn across a concurrent store: for the hint readers only.
/// @param ptr Element to read.
template <typename T>
[[nodiscard]] T load_parts_relaxed(const T* ptr) noexcept
{
    static_assert(relaxed_parts_access_v<T>);
    if constexpr (relaxed_element_access_v<T>)
    {
        return load_element_relaxed(ptr);
    }
    else if constexpr (is_std_complex<T>::value)
    {
        // [complex.numbers.general]: a complex<F> is accessible as F[2], real then imaginary.
        const auto* part = reinterpret_cast<const typename T::value_type*>(ptr); // NOSONAR(cpp:S3630)
        return T(load_element_relaxed(part), load_element_relaxed(part + 1));
    }
    else if constexpr (is_std_array<T>::value)
    {
        T out;
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            out[i] = load_parts_relaxed(&(*ptr)[i]);
        }
        return out;
    }
    else
    {
        T          out;
        auto       dst = ValueIdentity<T>::mut_parts(out);
        const auto src = ValueIdentity<T>::mut_parts(*const_cast<T*>(ptr)); // NOSONAR(cpp:S859) read only
        [&]<std::size_t... I>(std::index_sequence<I...> /*seq*/)
        {
            ((std::get<I>(dst) = load_parts_relaxed(&std::get<I>(src))), ...);
        }(std::make_index_sequence<std::tuple_size_v<decltype(dst)>>{});
        return out;
    }
}

/// @brief Store @p value to @p *ptr part by part through relaxed std::atomic_refs
///        (whole for a scalar).
/// @param ptr Element to write.
/// @param value Value to store.
template <typename T>
void store_parts_relaxed(T* ptr, const T& value) noexcept
{
    static_assert(relaxed_parts_access_v<T>);
    if constexpr (relaxed_element_access_v<T>)
    {
        store_element_relaxed(ptr, value);
    }
    else if constexpr (is_std_complex<T>::value)
    {
        auto* const part =
            reinterpret_cast<typename T::value_type*>(ptr); // NOSONAR(cpp:S3630) see load_parts_relaxed()
        store_element_relaxed(part, value.real());
        store_element_relaxed(part + 1, value.imag());
    }
    else if constexpr (is_std_array<T>::value)
    {
        for (std::size_t i = 0; i < value.size(); ++i)
        {
            store_parts_relaxed(&(*ptr)[i], value[i]);
        }
    }
    else
    {
        auto       dst = ValueIdentity<T>::mut_parts(*ptr);
        const auto src = ValueIdentity<T>::mut_parts(const_cast<T&>(value)); // NOSONAR(cpp:S859) read only
        [&]<std::size_t... I>(std::index_sequence<I...> /*seq*/)
        {
            (store_parts_relaxed(&std::get<I>(dst), std::get<I>(src)), ...);
        }(std::make_index_sequence<std::tuple_size_v<decltype(dst)>>{});
    }
}

/**
 * @brief Run an in-place write body (++, --, the bitwise and compound
 *        operators) on element @p index of the buffer @p ptr.
 * @details The body takes the element by reference. Where the element stores
 *          must be relaxed atomics it works on a copy, stored back relaxed; the
 *          read of the copy stays plain -- the element is this writer's own,
 *          the other threads only read it.
 */
template <typename ChunkT, typename T, typename Body>
void modify_element(T* ptr, int index, Body&& body)
{
    if constexpr (relaxed_element_stores_v<ChunkT, T>)
    {
        T elem = ptr[index];
        body(elem);
        store_parts_relaxed(ptr + index, elem);
    }
    else
    {
        body(ptr[index]);
    }
}

} // namespace shrink_array::internal
