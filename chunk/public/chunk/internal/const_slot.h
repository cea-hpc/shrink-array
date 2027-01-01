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
 * @file const_slot.h
 * @brief What a compressed chunk of the zero_any family points back at.
 */

#include <cstdint> // std::uint8_t

namespace shrink_array
{

/**
 * @brief What a compressed chunk of the zero_any family points back at: its
 *        first constant, its second constant, or (pattern::Array) a shared
 *        motif plus its offset. The one byte per chunk of
 *        zero_any::Proxy<T>::const_slots, read when the chunk's values are
 *        pointed back at it.
 * @details Meaningful only while the chunk is constant. `first` is also the
 *          value a fresh row is filled with.
 */
enum class ConstSlot : std::uint8_t
{
    first  = 0, ///< the first constant (first_value)
    second = 1, ///< the chunk's second constant (second_value)
    motif  = 2, ///< a shared motif plus the chunk's offset (pattern::Array: has_motif_state_v)
};

/// @brief The slot of constant @p const_index: 0 the first, any other the second.
[[nodiscard]] constexpr ConstSlot const_slot_of(int const_index) noexcept
{
    return const_index == 0 ? ConstSlot::first : ConstSlot::second;
}

} // namespace shrink_array
