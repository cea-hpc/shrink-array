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
 * @file packed.h
 * @brief What a device buffer is made of: S elements of T, or for Bit (chunk/bit.h, the
 *        BitArray element) S / 32 words of 32 bits, element e at bit e % 32 of word e / 32.
 *
 * @details A buffer is an array of units (unit_t<T>): T itself for every element type but
 *          Bit, an `unsigned` of 32 elements for Bit. Every access to an element of a buffer
 *          goes through these functions; for T they are the plain load and store they were.
 *
 *          32-bit words and not the host's 64-bit ones (chunk/internal/bit_words.h): the
 *          device atomics on 32 bits exist everywhere, and a warp's ballot of 32 lanes (half a
 *          wavefront on HIP) is one word. On a little-endian machine -- every device target --
 *          a host chunk's 64-bit words are the same bytes, so a chunk moves between host and
 *          device as bytes (Array::assign, image()).
 *
 *          Writing an element of Bit is a read-modify-write of its word, which the elements
 *          of other threads share:
 *          - elem_store(): one element, an atomic or / and on its word (Writer::assign);
 *          - warp_store(): every lane of a full warp, consecutive elements, the lane of each
 *            word's first element composing it from two ballots: a plain store when the warp
 *            writes the whole word, else an and and an or on the word's bits it writes
 *            (Writer::write, a block per chunk).
 */

#include <bit>         // std::endian
#include <cstddef>     // std::size_t
#include <type_traits> // std::is_same_v

#include "chunk/bit.h"                  // Bit, is_packed_bit_v
#include "chunk/device/atomics.h"       // fetch_and, fetch_or
#include "chunk/device/warp.h"          // ballot, full_warp, lane_id, warp_size
#include "chunk/internal/host_device.h" // CHUNK_HD

namespace shrink_array::device
{

static_assert(std::endian::native == std::endian::little,
              "device Bit buffers: the host's 64-bit words read as 32-bit words (little endian)");

/// @brief The unit of a buffer of T: T, and for Bit a word of 32 elements.
template <typename T>
struct Storage
{
    using Unit                         = T;
    static constexpr unsigned per_unit = 1; ///< elements per unit
};

/// @brief Bit: 32 elements per 32-bit word.
template <>
struct Storage<Bit>
{
    using Unit                         = unsigned;
    static constexpr unsigned per_unit = 32;
};

/// The unit of a buffer of T.
template <typename T>
using unit_t = typename Storage<T>::Unit;

/// Units of a buffer of S elements of T.
template <typename T, unsigned int S>
inline constexpr unsigned int units_v = S / Storage<T>::per_unit;

/// Bytes of a buffer of S elements of T (S / 8 for Bit).
template <typename T, unsigned int S>
inline constexpr std::size_t buffer_bytes_v = static_cast<std::size_t>(units_v<T, S>) * sizeof(unit_t<T>);

/// @brief Units of T behind a buffer's elements that hold its `written` bits (block_write.h:
///        a bit per element, set while the buffer is fresh): S / 8 bytes at least, as many
///        more as keep the next buffer of the arena 32-byte aligned (a sector). None for Bit,
///        whose bits stay in the Array's table: behind the buffer they would double it.
template <typename T, unsigned int S>
inline constexpr unsigned int mark_units_v = []
{
    if constexpr (is_packed_bit_v<T>)
    {
        return 0U;
    }
    else
    {
        constexpr std::size_t size = sizeof(unit_t<T>);
        unsigned int          m    = static_cast<unsigned int>((S / 8 + size - 1) / size);
        while (((static_cast<std::size_t>(units_v<T, S>) + m) * size) % 32 != 0)
        {
            ++m;
        }
        return m;
    }
}();

/// Units of an arena slot: a buffer and its `written` bits (mark_units_v).
template <typename T, unsigned int S>
inline constexpr unsigned int slot_units_v = units_v<T, S> + mark_units_v<T, S>;

/// @brief Element @p e of buffer @p buf.
template <typename T>
[[nodiscard]] CHUNK_HD inline T elem_load(const unit_t<T>* buf, unsigned int e) noexcept
{
    if constexpr (is_packed_bit_v<T>)
    {
        return Bit(((buf[e >> 5] >> (e & 31U)) & 1U) != 0);
    }
    else
    {
        return buf[e];
    }
}

/// @brief The unit whose every element is @p v (the pre-fill of a buffer).
template <typename T>
[[nodiscard]] CHUNK_HD inline unit_t<T> unit_of(T v) noexcept
{
    if constexpr (is_packed_bit_v<T>)
    {
        return static_cast<bool>(v) ? ~0U : 0U;
    }
    else
    {
        return v;
    }
}

/// @brief The mask of the elements of unit @p u below @p valid (the elements of a chunk below
///        the array's size): every bit but in the last unit. T: always true.
template <typename T>
[[nodiscard]] CHUNK_HD inline unit_t<T> valid_bits(unsigned int u, unsigned int valid) noexcept
    requires(is_packed_bit_v<T>)
{
    const unsigned int first = u * 32U;
    return valid >= first + 32U ? ~0U : valid <= first ? 0U : (1U << (valid - first)) - 1U;
}

/// @brief Element @p e of buffer @p buf = @p v, from one thread; other threads may write the
///        other elements of its unit meanwhile (Bit: an atomic or / and of its bit).
template <typename T>
__device__ inline void elem_store(unit_t<T>* buf, unsigned int e, T v) noexcept
{
    if constexpr (is_packed_bit_v<T>)
    {
        const unsigned bit = 1U << (e & 31U);
        if (static_cast<bool>(v))
        {
            (void)fetch_or(&buf[e >> 5], bit);
        }
        else
        {
            (void)fetch_and(&buf[e >> 5], ~bit);
        }
    }
    else
    {
        buf[e] = v;
    }
}

/**
 * @brief Element @p e of buffer @p buf = @p v where @p in_range, called by every lane of a full
 *        warp, lane l of each run of 32 lanes on element e0 + l with e0 a multiple of 32 (a
 *        block of a multiple of the warp size over consecutive elements: Writer::write).
 * @details Bit: the lane of the run's first element composes the word from two ballots and
 *          stores it whole when every lane of the run writes, else clears and sets only the
 *          run's bits (two atomics: other threads may write the word's other bits).
 */
template <typename T>
__device__ inline void warp_store(unit_t<T>* buf, unsigned int e, T v, bool in_range) noexcept
{
    if constexpr (is_packed_bit_v<T>)
    {
        const int      lane = lane_id();
        const LaneMask set  = ballot(full_warp, in_range && static_cast<bool>(v));
        const LaneMask mine = ballot(full_warp, in_range);
        if ((lane & 31) == 0)
        {
            const auto      ones  = static_cast<unsigned>(set >> lane);
            const auto      range = static_cast<unsigned>(mine >> lane);
            unsigned* const word  = &buf[e >> 5];
            if (range == ~0U)
            {
                *word = ones;
            }
            else if (range != 0)
            {
                if ((range & ~ones) != 0)
                {
                    (void)fetch_and(word, ~(range & ~ones));
                }
                if (ones != 0)
                {
                    (void)fetch_or(word, ones);
                }
            }
        }
    }
    else
    {
        if (in_range)
        {
            buf[e] = v;
        }
    }
}

} // namespace shrink_array::device
