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
 * @file device_pattern_convert_validation.h
 * @brief What the two halves of device_pattern_convert_validation share: the C++ half
 *        (device_pattern_convert_validation.cpp, a host pattern::Array<int>) calls the device
 *        half (device_pattern_convert_device.cu, device::Array of the pattern variant) through
 *        this header, which names neither (see device_convert_validation.h).
 */

#include <vector> // std::vector

#include "chunk/internal/chunk_state.h" // ArrayState, ArrayImage

namespace device_pattern_convert
{

/// @brief What the device half did with a host state.
struct DevicePatternTrip
{
    std::vector<int>              after_assign;              ///< every element after Array(state)
    unsigned long long            materialised_after_assign; ///< chunks with a buffer then
    int                           motifs_after_assign;       ///< entries of the motif table then
    unsigned long long            folded;                    ///< compress() after it
    unsigned long long            materialised_final;        ///< chunks with a buffer after it
    int                           motifs_final;              ///< entries of the motif table after it
    shrink_array::ArrayImage<int> image;                     ///< image() then
};

/// @brief Array(state) on the device (pattern variant, @p state's chunk size), compress(), image().
/// @throws std::runtime_error for a chunk size the device half was not built for.
DevicePatternTrip device_pattern_trip(const shrink_array::ArrayState<int>& state);

} // namespace device_pattern_convert
