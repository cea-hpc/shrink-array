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
 * @file chunk_desc.h
 * @brief The device format of a chunk (docs/gpu_design.md, 4.1): a pointer to its buffer,
 *        or nullptr and the constant every element of the chunk reads.
 *
 * @details Stage 1 of the GPU backend, experimental: chunk/public/chunk/device/ is not part
 *          of the interface scripts/public_api.txt freezes. Everything here is CHUNK_HD,
 *          so the host builds and reads the same descriptors as the device.
 *
 *          A descriptor is trivially copyable and has no atomic in its type: the write
 *          kernels (stage 1, next) reach `buf` through atomic_ref-style operations on its
 *          address, and the read kernels load it plainly -- one role per kernel
 *          (docs/gpu_design.md, section 3), so nothing writes `buf` while a kernel reads.
 */

#include <array>       // std::array
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uintptr_t
#include <type_traits> // std::is_arithmetic_v, std::is_integral_v

#include "chunk/device/packed.h"        // unit_t: a buffer of Bit is words of bits
#include "chunk/internal/host_device.h" // CHUNK_HD
#include "chunk/internal/same_value.h" // shrink_array::internal::is_std_complex, same_value, shrink_array::internal::bitwise_float_v
#include "chunk/internal/wrapping.h" // shrink_array::internal::wrapping_add (motif_value)

namespace shrink_array::device
{

/**
 * @brief The variant of a device array (docs/gpu_design.md, section 8): what a compressed
 *        chunk may read.
 */
enum class Variant : unsigned char
{
    zero,          ///< T{} only (8.1): the descriptor is its pointer, the pass folds only to T{}.
    zero_any,      ///< Any value (8.3): the descriptor carries it.
    zero_or_value, ///< T{} or the array's second value (8.2): the descriptor carries the value,
                   ///< the pass and the whole-chunk write fold only to those two.
    pattern,       ///< zero_any, and a chunk may also be a shared motif plus an offset (8.4):
                   ///< integer elements, the descriptor carries the motif's address.
};

/**
 * @brief One chunk on the device.
 * @tparam T element type, trivially copyable
 * @tparam V the variant: zero_any and zero_or_value carry the constant, zero has none (it is T{})
 */
template <typename T, Variant V = Variant::zero_any>
struct ChunkDesc
{
    /// nullptr: the chunk is compressed and reads `constant`; busy_mark<T>(): a write kernel
    /// is materialising it; tag_fresh(b): buffer b, published by a chunk-aligned write of
    /// part of the chunk and not settled yet (block_write.h). Neither is seen by a read
    /// kernel. Otherwise a buffer of S elements (packed.h: S / 32 words for Bit).
    unit_t<T>* buf;
    /// The value of every element while `buf` is nullptr (the pre-fill of a materialisation).
    T constant;
};

/// @brief The zero variant's descriptor: the pointer alone, a compressed chunk reads T{}
///        (the size of the host zero variant's chunk, half a zero_any one for a double).
template <typename T>
struct ChunkDesc<T, Variant::zero>
{
    unit_t<T>* buf; ///< as ChunkDesc::buf
};

/**
 * @brief The pattern variant's descriptor (docs/gpu_design.md 8.4): zero_any's, and the motif.
 * @details `buf == nullptr` still means "no buffer" on every path (the claims, the pass, the
 *          counts): a compressed chunk reads `constant` if `motif` is nullptr, and
 *          `motif[e] + constant` (wrapping, motif_value()) otherwise -- a motif chunk, whose
 *          `constant` is its offset. `motif` points into the array's motif table (normalised:
 *          motif[0] = 0), it is set by the pass and cleared when a chunk folds to a constant;
 *          a write materialises a motif chunk pre-filled with its elements (unwritten_of()).
 *          8 bytes more per chunk than zero_any, against S elements.
 */
template <typename T>
struct ChunkDesc<T, Variant::pattern>
{
    T*       buf;      ///< as ChunkDesc::buf
    T        constant; ///< the constant, or a motif chunk's offset
    const T* motif;    ///< the motif of a motif chunk, nullptr otherwise
};

/// Whether T{} is zero bytes and a host constructor to nvcc: std::complex, a std::array of an
/// arithmetic type (zero_value()).
template <typename T>
inline constexpr bool zero_bytes_v = shrink_array::internal::is_std_complex<T>::value;
template <typename E, std::size_t N>
inline constexpr bool zero_bytes_v<std::array<E, N>> = std::is_arithmetic_v<E>;

/**
 * @brief T{}, in host and device code.
 * @details The constructors of std::complex and std::array are constexpr host functions to
 *          nvcc (without --expt-relaxed-constexpr): device code builds those from zero bytes,
 *          which is their value-initialisation when their parts are arithmetic.
 */
template <typename T>
[[nodiscard]] CHUNK_HD inline T zero_value() noexcept
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (zero_bytes_v<T>)
    {
        struct Bytes
        {
            unsigned char b[sizeof(T)];
        };
        return __builtin_bit_cast(T, Bytes{});
    }
    else
    {
        return T{};
    }
#else
    return T{};
#endif
}

/**
 * @brief Whether a chunk of variant @p V may fold to @p value, by the pass (compress.h) or a
 *        write of the whole chunk (Writer::fold_whole): any value in zero_any, T{} in zero,
 *        T{} or @p second (the array's second value, T{} while none is declared) in
 *        zero_or_value.
 */
template <Variant V, typename T>
[[nodiscard]] CHUNK_HD inline bool folds_to(const T& value, const T& second) noexcept
{
    if constexpr (V == Variant::zero_any || V == Variant::pattern)
    {
        (void)value;
        (void)second;
        return true;
    }
    else if constexpr (V == Variant::zero)
    {
        (void)second;
        return same_value(value, zero_value<T>());
    }
    else
    {
        return same_value(value, zero_value<T>()) || same_value(value, second);
    }
}

/**
 * @brief zero_any's CompressOnly list (chunk/internal/compress_only.h) as the folds read it:
 *        the values other than T{} a chunk may fold to. @p list nullptr: any value (no
 *        list, plain zero_any). In device memory for the kernels, in host memory for
 *        Array::assign(state). Scanned: a fold tests it once per uniform chunk, not per element.
 */
template <typename T>
struct FoldOnly
{
    const T* list = nullptr; ///< the values, duplicates dropped (nullptr: no restriction)
    unsigned n    = 0;       ///< their count

    /// @brief Whether a chunk uniform at @p value may fold to it: T{}, or a value of the list.
    [[nodiscard]] CHUNK_HD bool allows(const T& value) const noexcept
    {
        if (list == nullptr || same_value(value, zero_value<T>()))
        {
            return true;
        }
        for (unsigned k = 0; k < n; ++k)
        {
            if (same_value(list[k], value))
            {
                return true;
            }
        }
        return false;
    }
};

/**
 * @brief folds_to<V>(value, second), and in zero_any the array's CompressOnly list @p only:
 *        a value outside it does not fold, the chunk stays materialised (as on the host).
 */
template <Variant V, typename T>
[[nodiscard]] CHUNK_HD inline bool folds_to(const T& value, const T& second, const FoldOnly<T>& only) noexcept
{
    if constexpr (V == Variant::zero_any)
    {
        (void)second;
        return only.allows(value);
    }
    else
    {
        (void)only;
        return folds_to<V>(value, second);
    }
}

/// @brief What every element of chunk @p d reads while it holds no buffer.
template <typename T, Variant V>
[[nodiscard]] CHUNK_HD inline T constant_of(const ChunkDesc<T, V>& d) noexcept
{
    if constexpr (V == Variant::zero)
    {
        (void)d;
        return zero_value<T>();
    }
    else
    {
        return d.constant;
    }
}

/// @brief A motif chunk's element: @p motif + @p offset, wrapping on the unsigned type of the
///        same width (the host's shrink_array::internal::motif_element): the exact bits, negative offsets too.
template <typename T>
[[nodiscard]] CHUNK_HD inline T motif_value(T motif, T offset) noexcept
{
    return shrink_array::internal::wrapping_add(motif, offset);
}

/// @brief Element @p e of chunk @p d while it holds no buffer: its constant, or its motif's
///        element plus its offset (pattern) -- what a materialisation pre-fills.
template <typename T, Variant V>
[[nodiscard]] CHUNK_HD inline T unwritten_of(const ChunkDesc<T, V>& d, unsigned int e) noexcept
{
    if constexpr (V == Variant::pattern)
    {
        return d.motif != nullptr ? motif_value(d.motif[e], d.constant) : d.constant;
    }
    else
    {
        (void)e;
        return constant_of(d);
    }
}

/**
 * @brief The value of ChunkDesc::buf while a write kernel holds the claim of the chunk:
 *        a misaligned address, never a buffer (docs/gpu_design.md, 6.2).
 */
template <typename T>
[[nodiscard]] CHUNK_HD inline T* busy_mark() noexcept
{
    return reinterpret_cast<T*>(std::uintptr_t{1});
}

/// The bit of ChunkDesc::buf that marks a fresh buffer: its elements are valid only where the
/// chunk's `written` bitmap says so, the others take the constant when it is settled (unless
/// zeroed_tag: then every element of the buffer is valid). Bit 1:
/// a buffer is aligned on its elements (4 bytes at least) and busy_mark() is bit 0.
inline constexpr std::uintptr_t fresh_tag = 2;

/// @brief Whether @p p is a fresh buffer (tag_fresh()).
template <typename T>
[[nodiscard]] CHUNK_HD inline bool is_fresh(const T* p) noexcept
{
    return (reinterpret_cast<std::uintptr_t>(p) & fresh_tag) != 0;
}

/// @brief Buffer @p p marked fresh.
template <typename T>
[[nodiscard]] CHUNK_HD inline T* tag_fresh(T* p) noexcept
{
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) | fresh_tag);
}

/// The bit of ChunkDesc::buf, with fresh_tag, that marks a fresh buffer of zero bytes over a
/// chunk whose constant is zero bytes (zero_filled_v): an element never written reads the
/// constant from the buffer itself, so writers set no `written` bit (unless the chunk appended)
/// and the settle fills nothing. Bit 2: such a buffer is 8 bytes aligned (zero_filled_v).
inline constexpr std::uintptr_t zeroed_tag = 4;

/// @brief Whether @p p is a fresh buffer of zero bytes (tag_zeroed()).
template <typename T>
[[nodiscard]] CHUNK_HD inline bool is_zeroed(const T* p) noexcept
{
    return (reinterpret_cast<std::uintptr_t>(p) & zeroed_tag) != 0;
}

/// @brief Buffer @p p marked fresh, of zero bytes.
template <typename T>
[[nodiscard]] CHUNK_HD inline T* tag_zeroed(T* p) noexcept
{
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) | fresh_tag | zeroed_tag);
}

/// @brief The buffer behind a fresh mark (identity on an unmarked one).
template <typename T>
[[nodiscard]] CHUNK_HD inline T* untag(T* p) noexcept
{
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) & ~(fresh_tag | zeroed_tag));
}

/**
 * @brief Whether the free buffers of an array's arena are kept of zero bytes: a buffer
 *        published by Writer::assign over a chunk whose constant is zero bytes then needs no
 *        `written` bit (docs/gpu_design.md 13).
 * @details Element types whose same_value() compares the bits (integers, float, double): a
 *          chunk folded to zero is zero bytes. Not pattern (its motif chunks), not the packed
 *          Bit (a word per 32 elements, its own settle), and buffers 8 bytes aligned (zeroed_tag).
 */
template <typename T, unsigned int S, Variant V>
inline constexpr bool zero_filled_v =
    V != Variant::pattern && !is_packed_bit_v<T> &&
    (std::is_integral_v<T> || shrink_array::internal::bitwise_float_v<T>) && (S * sizeof(T)) % 8 == 0;

/// @brief Elements [@p from, @p to) of buffer @p buf back to zero bytes, by one thread: a buffer
///        given back to an arena of zero_filled_v off the compression pass (rare paths).
template <typename T>
CHUNK_HD inline void clear_elements(T* buf, unsigned int from, unsigned int to) noexcept
{
    for (unsigned int k = from; k < to; ++k)
    {
        buf[k] = T{};
    }
}

} // namespace shrink_array::device
