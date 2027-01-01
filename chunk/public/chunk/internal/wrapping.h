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
 * @file wrapping.h
 * @brief The pattern variant's motif arithmetic -- @p a + @p b and @p a - @p b on an integer,
 *        wrapping on the unsigned type of the same width -- as free functions of the core
 *        layer (host_device.h): the CPU's pattern::Chunk and ArrayState export, and the
 *        GPU's motif chunks, use one definition of the exact bits.
 * @details A motif chunk stores element e as motif[e] + offset; the pass that finds motifs
 *          normalises a chunk against its element 0, chunk[e] - chunk[0]. Both must wrap
 *          (a negative offset, an overflow) without undefined behaviour, and give the same
 *          bits on the host and on the device: the arithmetic is done on
 *          std::make_unsigned_t<T>, converted back to T (well defined since C++20).
 */

#include <type_traits> // std::make_unsigned_t

#include "chunk/internal/host_device.h" // CHUNK_HD

namespace shrink_array::internal
{

/// @brief @p a + @p b, wrapping on the unsigned type of the same width (an integer @p T).
template <typename T>
[[nodiscard]] CHUNK_HD constexpr T wrapping_add(T a, T b) noexcept
{
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(a) + static_cast<U>(b)));
}

/// @brief @p a - @p b, wrapping on the unsigned type of the same width (an integer @p T).
template <typename T>
[[nodiscard]] CHUNK_HD constexpr T wrapping_sub(T a, T b) noexcept
{
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(static_cast<U>(a) - static_cast<U>(b)));
}

} // namespace shrink_array::internal
