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
 * @file wide_arithmetic.h
 * @brief The two 128-bit operations of the library's index computations:
 *        `unsigned __int128` where the compiler has it, MSVC's intrinsics else.
 *
 * Standard library only: chunk's std-alloc build installs it (chunk/CMakeLists.txt).
 */

#include <cstdint> // std::uint64_t
#if defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h> // __umulh, _udiv128
#endif

namespace fast_alloc
{

/// @brief The high 64 bits of the 128-bit product @p a * @p b.
[[nodiscard]] inline std::uint64_t mul_high(std::uint64_t a, std::uint64_t b) noexcept
{
#if defined(_MSC_VER) && !defined(__clang__)
    return ::__umulh(a, b);
#else
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

/// @brief (@p high * 2^64) / @p divisor.
/// @pre @p high < @p divisor: the quotient fits in 64 bits.
[[nodiscard]] inline std::uint64_t div_high(std::uint64_t high, std::uint64_t divisor) noexcept
{
#if defined(_MSC_VER) && !defined(__clang__)
    std::uint64_t remainder = 0;
    return ::_udiv128(high, 0, divisor, &remainder);
#else
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(high) << 64) / divisor);
#endif
}

} // namespace fast_alloc
