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

// clang-format Language: Cpp

#pragma once

/**
 * @file same_value.h
 * @brief The equality every compression and skipped-write decision uses:
 *        "reading back the one gives the other", not operator==.
 *
 * @details operator== on floating point says -0.0 == +0.0 and NaN != NaN. Compared
 *          that way, a run of -0.0 compresses to +0.0 and a write of -0.0 onto
 *          +0.0 is skipped: the sign is lost, and 1/x, std::signbit,
 *          std::copysign, std::atan2 and std::complex branch cuts change result.
 *          An element must read back what was written, so every "already there /
 *          run is the constant" decision goes through same_value():
 *           - float, double: equal object representations (std::bit_cast to the
 *             same-size unsigned integer). -0.0 and +0.0 differ; NaNs with the
 *             same payload are the same value. Same cost as the floating-point
 *             compare, vectorised as an integer one.
 *           - long double (and other floating-point types): == and the same sign
 *             bit; NaNs match on sign and value bytes (internal::nan_order(),
 *             padding ignored). The x87 format has padding, so no bit_cast.
 *           - std::complex<F>, std::array<E, N>: part by part.
 *           - a class without base whose operator== is the defaulted member one
 *             (declared, or implied by a defaulted operator<=>): member by member,
 *             each with same_value(), a built-in array element by element (C++26
 *             reflection). A -0.0 member is not a +0.0 one; the padding is not read.
 *           - anything else: operator== (a hand-written ==, a class with a base);
 *             specialise ValueIdentity<T> (below) when its == merges values that
 *             must read back apart.
 *
 *          ValueLess<T> (value_less.h), built on identity_less() /
 *          internal::identity_order(), is the strict weak order that agrees with
 *          it, for containers keyed by value.
 */

#include <array>       // std::array
#include <cmath>       // std::signbit, std::isnan
#include <complex>     // std::complex
#include <concepts>    // std::convertible_to (internal::has_identity_less), std::totally_ordered
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint32_t, std::uint64_t
#include <cstring>     // std::memcpy, std::memcmp
#include <limits>      // std::numeric_limits (NaN payload bytes)
#include <tuple>       // std::tie (CHUNK_VALUE_IDENTITY), std::tuple_size_v
#include <type_traits> // std::is_floating_point_v, std::conditional_t, std::is_class_v, std::is_array_v
#include <vector>      // std::vector (consteval only: the member lists)

#include <meta> // std::meta (reflection): the members of an aggregate

#include "chunk/internal/host_device.h" // CHUNK_HD: the core layer, host and device

#if __has_include(<bit>)
    #include <bit> // std::bit_cast
#endif

namespace shrink_array
{

namespace internal
{
/// @brief The unsigned integer with the object representation of @p v (float, double).
template <typename F>
[[nodiscard]] CHUNK_HD inline auto float_bits(F v) noexcept
{
    using U = std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
    static_assert(sizeof(U) == sizeof(F));
    // std::bit_cast is a host function to nvcc (constexpr, without --expt-relaxed-constexpr):
    // device compilers use the memcpy, which they turn into a register move.
#if defined(__cpp_lib_bit_cast) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    return std::bit_cast<U>(v);
#else
    U u;
    std::memcpy(&u, &v, sizeof(U));
    return u;
#endif
}

/// @brief Bytes of a non-bitwise floating point type that carry its value (x87 long double: 10 of 16,
///        the rest is padding; binary128: all 16); 0 when unknown (compared by sign only).
template <typename F>
inline constexpr std::size_t value_bytes_v = std::numeric_limits<F>::digits == 64    ? 10
                                             : std::numeric_limits<F>::digits == 113 ? 16
                                                                                     : 0;

/// @brief Three-way order of two NaNs of a non-bitwise floating point type: by their value bytes
///        in memory order, or by the sign alone when these are unknown (value_bytes_v). Zero
///        exactly when same_value() holds, so that NaN is an equivalence class of its own.
template <typename F>
[[nodiscard]] CHUNK_HD inline int nan_order(const F& a, const F& b) noexcept
{
    if constexpr (value_bytes_v<F> != 0)
    {
        return std::memcmp(&a, &b, value_bytes_v<F>);
    }
    else
    {
        return static_cast<int>(std::signbit(b)) - static_cast<int>(std::signbit(a));
    }
}

/// @brief Floating-point types compared through their bits: no padding, 4 or 8 bytes.
template <typename F>
inline constexpr bool bitwise_float_v = std::is_floating_point_v<F> && (sizeof(F) == 4 || sizeof(F) == 8);

template <typename T>
struct is_std_array : std::false_type
{
};
template <typename E, std::size_t N>
struct is_std_array<std::array<E, N>> : std::true_type
{
};

template <typename T>
struct is_std_complex : std::false_type
{
};
template <typename F>
struct is_std_complex<std::complex<F>> : std::true_type
{
};

/// @brief Number of parts of a std::complex (2) or a std::array (N), compared one by one.
template <typename T>
[[nodiscard]] CHUNK_HD constexpr std::size_t part_count() noexcept
{
    if constexpr (is_std_complex<T>::value)
    {
        return 2;
    }
    else
    {
        return std::tuple_size_v<T>;
    }
}

/**
 * @brief Part @p i of a std::complex (0 real, 1 imaginary) or of a std::array.
 * @details real(), imag() and std::array::operator[] are constexpr host functions to nvcc
 *          (without --expt-relaxed-constexpr): device code reads the parts through an
 *          array view. The standard guarantees it for std::complex
 *          ([complex.numbers.general]); a std::array's first element sits at its address.
 */
template <typename T>
[[nodiscard]] CHUNK_HD inline const typename T::value_type& part(const T& a, std::size_t i) noexcept
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return reinterpret_cast<const typename T::value_type*>(&a)[i];
#else
    if constexpr (is_std_complex<T>::value)
    {
        return reinterpret_cast<const typename T::value_type(&)[2]>(a)[i];
    }
    else
    {
        return a[i];
    }
#endif
}
} // namespace internal

namespace internal
{
/// The non-static data members of @p type, declaration order.
consteval std::vector<std::meta::info> identity_members(std::meta::info type)
{
    return std::meta::nonstatic_data_members_of(type, std::meta::access_context::unchecked());
}

/// True when the class @p type compares member by member: no base, and a
/// defaulted member operator== -- declared, or implied by a defaulted
/// operator<=> (both are looked for: the implied one need not be listed).
consteval bool has_defaulted_equality(std::meta::info type)
{
    if (!std::meta::bases_of(type, std::meta::access_context::unchecked()).empty())
    {
        return false;
    }
    for (std::meta::info m : std::meta::members_of(type, std::meta::access_context::unchecked()))
    {
        if (std::meta::is_operator_function(m) && std::meta::is_defaulted(m) &&
            (std::meta::operator_of(m) == std::meta::operators::op_equals_equals ||
             std::meta::operator_of(m) == std::meta::operators::op_spaceship))
        {
            return true;
        }
    }
    return false;
}

/// @brief Whether same_value() compares T member by member (see the file
///        comment). The reflection is asked of class types only.
template <typename T, bool = std::is_class_v<T>>
struct is_memberwise_identity : std::false_type
{
};
template <typename T>
struct is_memberwise_identity<T, true> : std::bool_constant<has_defaulted_equality(^^T)>
{
};
// std::complex and std::array have their own rule (part by part).
template <typename F>
struct is_memberwise_identity<std::complex<F>, true> : std::false_type
{
};
template <typename E, std::size_t N>
struct is_memberwise_identity<std::array<E, N>, true> : std::false_type
{
};

/// @brief same_value() on one member: element by element for a built-in array.
template <typename F>
[[nodiscard]] inline bool same_member(const F& a, const F& b) noexcept;

/// @brief The order of one member that agrees with same_member(): identity_less()
///        where same_value() differs from ==, operator< otherwise, lexicographic
///        for a built-in array.
template <typename F>
[[nodiscard]] inline bool member_less(const F& a, const F& b) noexcept;
} // namespace internal

/**
 * @brief Customisation point of same_value() for an element type.
 *
 * The primary template covers arithmetic types, bool, enums, std::complex,
 * std::array and the aggregates whose operator== is the defaulted one, compared
 * member by member (see the file comment). For a type whose hand-written
 * operator== merges values, specialise it:
 * @code
 * template <> struct shrink_array::ValueIdentity<Point3> {
 *     static bool same(const Point3& a, const Point3& b) noexcept {
 *         return same_value(a.x, b.x) && same_value(a.y, b.y) && same_value(a.z, b.z);
 *     }
 * };
 * @endcode
 * For device code (CUDA, HIP) same() is CHUNK_HD too. A specialisation must be
 * an equivalence relation that implies operator== (a value it calls "the same"
 * is read back in place of the other).
 *
 * zero_or_value keys its second values by an order (ValueLess, value_less.h)
 * whose equivalence must be same(): a specialisation used there also defines
 * `static bool less(const T&, const T&) noexcept`, a strict weak order in which
 * neither value orders before the other exactly when same() holds. operator<
 * takes {-0.0} and {+0.0} for one key: the chunks of an array whose second value
 * is the other zero would never match it, and stay materialised. Without less()
 * such an array does not compile. CHUNK_VALUE_IDENTITY writes both.
 */
template <typename T>
struct ValueIdentity
{
    /// Marks the library's own definition: a specialisation does not carry it
    /// (internal::specialised_identity, ValueLess).
    using LibraryDefault = void;

    /// @brief Whether @p a and @p b are the same stored value (see same_value()).
    [[nodiscard]] CHUNK_HD static bool same(const T& a, const T& b) noexcept;
};

/**
 * @brief Whether @p a and @p b are the same stored value: reading back one gives
 *        the other. The comparison of every compression and skipped-write decision.
 */
template <typename T>
[[nodiscard]] CHUNK_HD inline bool same_value(const T& a, const T& b) noexcept
{
    return ValueIdentity<T>::same(a, b);
}

/**
 * @brief same_value() across two types: packed bool (Bit) against bool, a value
 *        against a constant of another type. Where same_value() differs from ==
 *        for the type of @p a (floating point, std::complex, std::array), @p b
 *        is converted to it; else compared with ==.
 */
template <typename T, typename U>
    requires(!std::is_same_v<T, U>)
[[nodiscard]] CHUNK_HD inline bool same_value(const T& a, const U& b) noexcept
{
    if constexpr (std::is_floating_point_v<T> || internal::is_std_complex<T>::value || internal::is_std_array<T>::value)
    {
        return same_value(a, static_cast<T>(b));
    }
    else
    {
        return a == b;
    }
}

template <typename T>
CHUNK_HD inline bool ValueIdentity<T>::same(const T& a, const T& b) noexcept
{
    if constexpr (internal::bitwise_float_v<T>)
    {
        return internal::float_bits(a) == internal::float_bits(b); // NOSONAR(cpp:S836): part() reads complex as T[2]
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        if (const bool a_nan = std::isnan(a), b_nan = std::isnan(b);
            a_nan || b_nan) // a NaN: the same as another NaN of the same sign and payload (a == b never holds)
        {
            return a_nan && b_nan && internal::nan_order(a, b) == 0;
        }
        return a == b && std::signbit(a) == std::signbit(b);
    }
    else if constexpr (internal::is_std_complex<T>::value || internal::is_std_array<T>::value)
    {
        for (std::size_t i = 0; i < internal::part_count<T>(); ++i)
        {
            if (!same_value(internal::part(a, i), internal::part(b, i)))
            {
                return false;
            }
        }
        return true;
    }
    else if constexpr (internal::is_memberwise_identity<T>::value)
    {
        // Every member, no early exit: a handful of compares, kept branch-free.
        bool all_same = true;
        template for (constexpr std::meta::info f : std::define_static_array(internal::identity_members(^^T)))
        {
            all_same = all_same && internal::same_member(a.[:f:], b.[:f:]);
        }
        return all_same;
    }
    else
    {
        return a == b;
    }
}

namespace internal
{
/// @brief same_value() on every pair of members: two std::tie tuples of the
///        same aggregate type (CHUNK_VALUE_IDENTITY).
template <typename Tuple>
[[nodiscard]] inline bool same_parts(const Tuple& a, const Tuple& b) noexcept
{
    const auto [... pa] = a;
    const auto [... pb] = b;
    return (same_value(pa, pb) && ...);
}
} // namespace internal

namespace internal
{
/// @brief The 64 bits a hash of a value mixes, over the whole value; values same_value() calls the
///        same give the same bits.
///        float, double: the object representation. long double: its value bytes (value_bytes_v,
///        padding left out), or the double it converts to where they are unknown. std::complex,
///        std::array: the parts, folded. A ValueIdentity with `static std::uint64_t hash(const T&)`
///        (CHUNK_VALUE_IDENTITY writes it): that one. A type without padding nor floating-point
///        member (integers, enums, aggregates of them): every byte. A member-wise aggregate
///        (is_memberwise_identity, C++26 reflection): its members, folded. Anything else: the
///        first 8 bytes, padding cleared where the compiler can (hash_clears_padding).
template <typename T>
inline std::uint64_t value_hash_bits(const T& value) noexcept;

/// @brief One step of the fold value_hash_bits() applies to the parts of a value.
[[nodiscard]] inline std::uint64_t hash_fold(std::uint64_t acc, std::uint64_t bits) noexcept
{
    acc = (acc ^ bits) * 0x9e3779b97f4a7c15ULL;
    return acc ^ (acc >> 29U);
}

/// @brief value_hash_bits() of every member of a std::tie tuple, folded (CHUNK_VALUE_IDENTITY).
template <typename Tuple>
[[nodiscard]] inline std::uint64_t hash_parts(const Tuple& parts) noexcept
{
    const auto [... part] = parts;
    std::uint64_t acc     = 0;
    ((acc = hash_fold(acc, value_hash_bits(part))), ...);
    return acc;
}

/// @brief The first @p Bytes bytes of @p value, folded a word at a time.
template <std::size_t Bytes, typename T>
[[nodiscard]] inline std::uint64_t hash_bytes(const T& value) noexcept
{
    static_assert(Bytes <= sizeof(T));
    std::uint64_t acc = 0;
    for (std::size_t off = 0; off < Bytes; off += sizeof(std::uint64_t))
    {
        std::uint64_t word = 0;
        std::memcpy(&word, reinterpret_cast<const std::byte*>(&value) + off,
                    Bytes - off < sizeof(word) ? Bytes - off : sizeof(word));
        acc = hash_fold(acc, word);
    }
    return acc;
}

// GCC 11 and Clang 23 have it; without it, equal values whose padding differs hash apart and the
// second takes its own identifier (CHUNK_VALUE_IDENTITY avoids it with any compiler).
#if defined(__has_builtin)
    #if __has_builtin(__builtin_clear_padding)
        #define CHUNK_HAS_CLEAR_PADDING 1
    #endif
#endif
#ifndef CHUNK_HAS_CLEAR_PADDING
    #define CHUNK_HAS_CLEAR_PADDING 0
#endif

/// @brief Whether value_hash_bits() leaves the padding of an aggregate without hash() out.
inline constexpr bool hash_clears_padding = CHUNK_HAS_CLEAR_PADDING != 0;

template <typename T>
inline std::uint64_t value_hash_bits(const T& value) noexcept
{
    if constexpr (requires { ValueIdentity<T>::hash(value); })
    {
        return static_cast<std::uint64_t>(ValueIdentity<T>::hash(value));
    }
    else if constexpr (bitwise_float_v<T>)
    {
        return static_cast<std::uint64_t>(float_bits(value));
    }
    else if constexpr (std::is_floating_point_v<T> && value_bytes_v<T> != 0)
    {
        return hash_bytes<value_bytes_v<T>>(value);
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        return static_cast<std::uint64_t>(float_bits(static_cast<double>(value)));
    }
    else if constexpr (is_std_complex<T>::value || is_std_array<T>::value)
    {
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < part_count<T>(); ++i)
        {
            acc = hash_fold(acc, value_hash_bits(part(value, i)));
        }
        return acc;
    }
    else if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T> || std::has_unique_object_representations_v<T>)
    {
        return hash_bytes<sizeof(T)>(value); // no padding: every byte is part of the value
    }
    else if constexpr (is_memberwise_identity<T>::value)
    {
        // A member-wise aggregate (C++26 reflection), as same_value() compares it: every member,
        // folded -- the padding is not read, and a -0.0 member hashes as same_value() tells it.
        std::uint64_t acc = 0;
        template for (constexpr std::meta::info f : std::define_static_array(identity_members(^^T)))
        {
            using F = std::remove_cvref_t<decltype(value.[:f:])>;
            if constexpr (std::is_array_v<F>)
            {
                for (const auto& e : value.[:f:])
                {
                    acc = hash_fold(acc, value_hash_bits(e));
                }
            }
            else
            {
                acc = hash_fold(acc, value_hash_bits(value.[:f:]));
            }
        }
        return acc;
    }
    else
    {
        std::uint64_t bits = 0;
#if CHUNK_HAS_CLEAR_PADDING
        T copy = value;
        __builtin_clear_padding(&copy); // operator== does not see the padding: nor must the hash
        std::memcpy(&bits, &copy, sizeof(T) < sizeof(bits) ? sizeof(T) : sizeof(bits));
#else
        std::memcpy(&bits, &value, sizeof(T) < sizeof(bits) ? sizeof(T) : sizeof(bits));
#endif
        return bits;
    }
}
} // namespace internal

/**
 * @brief The ValueIdentity specialisation of an aggregate, in one line: same()
 *        compares the members with same_value() (a -0.0 member is not a +0.0
 *        one); less() orders them in turn, with equivalence same_value()
 *        (internal::identity_order), for zero_or_value's second values; hash()
 *        folds every member for zero_any's second-value index (without it, a type
 *        with padding or a floating-point member is hashed on its first 8 bytes,
 *        which degrades the index past 64 constants sharing them).
 * @details At namespace scope, outside any namespace, after the type is
 *          complete and before the first array of it:
 * @code
 * struct Point3 { double x, y, z; bool operator==(const Point3&) const = default; };
 * CHUNK_VALUE_IDENTITY(Point3, x, y, z);
 * @endcode
 *          The names are those of a structured binding: EVERY non-static data
 *          member, in declaration order (a wrong count does not compile), all
 *          public. Member types same_value() knows: arithmetic, enum,
 *          std::complex, std::array, or an aggregate with its own identity -- not
 *          a built-in array. Host code: a type used in device code (CUDA, HIP)
 *          keeps a hand-written specialisation whose same() is CHUNK_HD.
 */
// The parameters cannot be parenthesized: a type name and a binding list.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define CHUNK_VALUE_IDENTITY(Type, ...)                                                            \
    template <>                                                                                    \
    struct shrink_array::ValueIdentity<Type>                                                       \
    {                                                                                              \
        [[nodiscard]] static bool same(const Type& a, const Type& b) noexcept                      \
        {                                                                                          \
            const auto parts = [](const Type& v) noexcept                                          \
            {                                                                                      \
                const auto& [__VA_ARGS__] = v;                                                     \
                return std::tie(__VA_ARGS__);                                                      \
            };                                                                                     \
            const auto pa = parts(a);                                                              \
            const auto pb = parts(b);                                                              \
            return ::shrink_array::internal::same_parts(pa, pb);                                   \
        }                                                                                          \
        [[nodiscard]] static std::uint64_t hash(const Type& v) noexcept                            \
        {                                                                                          \
            const auto parts = [](const Type& w) noexcept                                          \
            {                                                                                      \
                const auto& [__VA_ARGS__] = w;                                                     \
                return std::tie(__VA_ARGS__);                                                      \
            };                                                                                     \
            const auto pv = parts(v);                                                              \
            return ::shrink_array::internal::hash_parts(pv);                                       \
        }                                                                                          \
        /* The members, writable: the part-wise relaxed access of zero_any (relaxed_element.h). */ \
        [[nodiscard]] static auto mut_parts(Type& v) noexcept                                      \
        {                                                                                          \
            auto& [__VA_ARGS__] = v;                                                               \
            return std::tie(__VA_ARGS__);                                                          \
        }                                                                                          \
        [[nodiscard]] static bool less(const Type& a, const Type& b) noexcept                      \
        {                                                                                          \
            const auto parts = [](const Type& v) noexcept                                          \
            {                                                                                      \
                const auto& [__VA_ARGS__] = v;                                                     \
                return std::tie(__VA_ARGS__);                                                      \
            };                                                                                     \
            const auto pa = parts(a);                                                              \
            const auto pb = parts(b);                                                              \
            return ::shrink_array::internal::less_parts(pa, pb);                                   \
        }                                                                                          \
    }
// NOLINTEND(bugprone-macro-parentheses)

/**
 * @brief A strict weak order whose equivalence is same_value(), for the types
 *        same_value() treats specially (floating point, std::complex,
 *        std::array of those, the member-wise aggregates).
 *
 * float/double: order of the bit patterns (total, NaNs included, not numeric:
 * containers only need a valid order). long double: numeric order, -0.0 before
 * +0.0. complex, array and member-wise aggregate: lexicographic.
 */
template <typename T>
[[nodiscard]] CHUNK_HD inline bool identity_less(const T& a, const T& b) noexcept
{
    if constexpr (internal::bitwise_float_v<T>)
    {
        return internal::float_bits(a) < internal::float_bits(b);
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        // NaNs last, ordered among themselves: with a < b alone a NaN is equivalent to every key,
        // which is no strict weak order.
        if (const bool a_nan = std::isnan(a), b_nan = std::isnan(b); a_nan || b_nan)
        {
            return b_nan && (!a_nan || internal::nan_order(a, b) < 0);
        }
        return a < b || (a == b && std::signbit(a) && !std::signbit(b));
    }
    else if constexpr (internal::is_memberwise_identity<T>::value)
    {
        // Lexicographic over the members, in declaration order: the first
        // member that differs decides.
        int order = 0;
        template for (constexpr std::meta::info f : std::define_static_array(internal::identity_members(^^T)))
        {
            if (order == 0)
            {
                if (internal::member_less(a.[:f:], b.[:f:]))
                {
                    order = -1;
                }
                else if (internal::member_less(b.[:f:], a.[:f:]))
                {
                    order = 1;
                }
            }
        }
        return order < 0;
    }
    else
    {
        static_assert(internal::is_std_complex<T>::value || internal::is_std_array<T>::value,
                      "identity_less: floating point, std::complex, std::array or a member-wise aggregate");
        // Lexicographic: (real, imaginary) for std::complex, element by element for std::array.
        for (std::size_t i = 0; i < internal::part_count<T>(); ++i)
        {
            if (identity_less(internal::part(a, i), internal::part(b, i)))
            {
                return true;
            }
            if (identity_less(internal::part(b, i), internal::part(a, i)))
            {
                return false;
            }
        }
        return false;
    }
}

namespace internal
{
/// @brief A member-wise aggregate (is_memberwise_identity) every member of which
///        member_less() can order. Defined below has_identity_order, which
///        its members are tested with.
template <typename T, bool = is_memberwise_identity<T>::value>
struct has_memberwise_order;

/// @brief Whether same_value() differs from == for T, so that ValueLess must order by identity_less().
template <typename T>
struct has_identity_order : std::bool_constant<std::is_floating_point_v<T> || has_memberwise_order<T>::value>
{
};
template <typename F>
struct has_identity_order<std::complex<F>> : std::true_type
{
};
template <typename E, std::size_t N>
struct has_identity_order<std::array<E, N>> : has_identity_order<E>
{
};

/// @brief Whether ValueIdentity<T> is a specialisation (it lacks the primary's marker).
template <typename T>
concept specialised_identity = !requires { typename ValueIdentity<T>::LibraryDefault; };

/// @brief Whether ValueIdentity<T> defines less(), the order of its same().
template <typename T>
concept has_identity_less = requires(const T& a, const T& b) {
    { ValueIdentity<T>::less(a, b) } -> std::convertible_to<bool>;
};

/// True when every member of the member-wise aggregate T has an order that
/// agrees with same_member(): a ValueIdentity less(), identity_less(), or its
/// own operator<.
template <typename T>
consteval bool members_orderable()
{
    bool ok = true;
    template for (constexpr std::meta::info f : std::define_static_array(identity_members(^^T)))
    {
        using M = typename[:std::meta::type_of(f):];
        using F = std::remove_all_extents_t<M>;
        ok      = ok && (has_identity_less<F> || has_identity_order<F>::value || std::totally_ordered<F>);
    }
    return ok;
}

/// @brief Declared here for member_less() (defined below).
template <typename T>
[[nodiscard]] inline bool identity_order(const T& a, const T& b) noexcept;

template <typename T, bool Memberwise>
struct has_memberwise_order : std::false_type
{
};
// Not for a type with a hand-written ValueIdentity: its order is its less(),
// or none (identity_order() refuses it), never one that may disagree with its same().
template <typename T>
struct has_memberwise_order<T, true> : std::bool_constant<!specialised_identity<T> && members_orderable<T>()>
{
};

template <typename F>
inline bool same_member(const F& a, const F& b) noexcept
{
    if constexpr (std::is_array_v<F>)
    {
        for (std::size_t i = 0; i < std::extent_v<F>; ++i)
        {
            if (!same_member(a[i], b[i]))
            {
                return false;
            }
        }
        return true;
    }
    else
    {
        return same_value(a, b);
    }
}

template <typename F>
inline bool member_less(const F& a, const F& b) noexcept
{
    if constexpr (std::is_array_v<F>)
    {
        for (std::size_t i = 0; i < std::extent_v<F>; ++i)
        {
            if (member_less(a[i], b[i]))
            {
                return true;
            }
            if (member_less(b[i], a[i]))
            {
                return false;
            }
        }
        return false;
    }
    else
    {
        return identity_order(a, b);
    }
}

/// @brief The order of two values their operator== does not find equal to themselves (a
///        floating-point member is NaN): their bytes, padding left out where the compiler can.
template <typename T>
[[nodiscard]] inline bool bytes_less(const T& a, const T& b) noexcept
{
#if CHUNK_HAS_CLEAR_PADDING
    T lhs = a;
    T rhs = b;
    __builtin_clear_padding(&lhs);
    __builtin_clear_padding(&rhs);
    return std::memcmp(&lhs, &rhs, sizeof(T)) < 0;
#else
    return std::memcmp(&a, &b, sizeof(T)) < 0;
#endif
}

/// @brief A strict weak order on T whose equivalence is same_value(): the
///        specialisation's less(), identity_less() for the types same_value()
///        treats specially, a std::array of the others element by element,
///        operator< otherwise (where same_value() is ==).
/// @details A class with a NaN member is not equal to itself, and operator< makes it
///          equivalent to every other value: such values come last, ordered by their bytes.
template <typename T>
[[nodiscard]] inline bool identity_order(const T& a, const T& b) noexcept
{
    if constexpr (has_identity_less<T>)
    {
        return ValueIdentity<T>::less(a, b);
    }
    else if constexpr (has_identity_order<T>::value)
    {
        return identity_less(a, b);
    }
    else if constexpr (is_std_array<T>::value)
    {
        // Not the array's operator<: it merges elements their ValueIdentity keeps apart.
        for (std::size_t i = 0; i < part_count<T>(); ++i)
        {
            if (identity_order(part(a, i), part(b, i)))
            {
                return true;
            }
            if (identity_order(part(b, i), part(a, i)))
            {
                return false;
            }
        }
        return false;
    }
    else
    {
        static_assert(!specialised_identity<T>,
                      "CHUNK_VALUE_IDENTITY: the ValueIdentity specialisation of a member, or of a std::array's "
                      "element, has no less() (write it with CHUNK_VALUE_IDENTITY too)");
        if constexpr (std::is_class_v<T>)
        {
            if (const bool a_nan = !same_value(a, a), b_nan = !same_value(b, b); a_nan || b_nan)
            {
                return b_nan && (!a_nan || bytes_less(a, b));
            }
        }
        return a < b;
    }
}

/// @brief identity_order() lexicographic over two std::tie tuples of the same
///        aggregate type (CHUNK_VALUE_IDENTITY's less()): the first part where one
///        comes first decides.
template <typename Tuple>
[[nodiscard]] inline bool less_parts(const Tuple& a, const Tuple& b) noexcept
{
    const auto [... pa] = a;
    const auto [... pb] = b;
    bool less           = false; // equivalent
    // Stops at the first part that decides, less or greater.
    (void)(((less = identity_order(pa, pb)) || identity_order(pb, pa)) || ...);
    return less;
}

/// @brief T{} * x, T{} / x and T{} % x are T{} for every x they are defined for:
///        the integers. See op_keeps_value().
template <typename T>
inline constexpr bool zero_absorbs_v = std::is_integral_v<T>;
} // namespace internal

/**
 * @brief Whether `op(v, operand)` is @p v again (same_value()): then a compound
 *        operation on an element holding a chunk's constant may be skipped.
 * @details "0 * x is 0" holds for the integers (0 * x, 0 / x, 0 % x; x == 0 is
 *          undefined, as on a std::vector), without computing it
 *          (internal::zero_absorbs_v). Not for floating point: 0 / 0, 0 * inf and
 *          0 * NaN are NaN, 0 * -1 is -0.0. Nor for a class, whose T{} may be
 *          anything (a gain of 1) and whose operators are its own. Both are
 *          computed, then compared.
 * @param op      the compound operation (std::multiplies, std::divides, ...).
 * @param v       the element's value (the chunk's constant).
 * @param operand the right-hand side.
 */
template <typename T, typename Op, typename U>
[[nodiscard]] bool op_keeps_value(Op op, const T& v, const U& operand) noexcept
{
    if constexpr (internal::zero_absorbs_v<T>)
    {
        return true;
    }
    else
    {
        return same_value(static_cast<T>(op(v, static_cast<T>(operand))), v);
    }
}

} // namespace shrink_array
