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

/**
 * @file device_pattern_convert_device.cu
 * @brief The device half of device_pattern_convert_validation (see
 *        device_pattern_convert_validation.h): device::Array(state) of the pattern variant,
 *        compress(), image().
 */

#include <stdexcept> // std::runtime_error
#include <string>    // std::to_string

#include "chunk/device/pattern_array.h" // pattern::DeviceArray

#include "device_pattern_convert_validation.h" // DevicePatternTrip, device_pattern_trip

namespace device_pattern_convert
{

namespace
{

template <unsigned int S>
DevicePatternTrip trip(const shrink_array::ArrayState<int>& state)
{
    DevicePatternTrip                          r{};
    shrink_array::pattern::DeviceArray<int, S> a(state);
    r.after_assign              = a.to_host();
    r.materialised_after_assign = a.materialised();
    r.motifs_after_assign       = a.motif_count();
    r.folded                    = a.compress();
    r.materialised_final        = a.materialised();
    r.motifs_final              = a.motif_count();
    r.image                     = a.image();
    return r;
}

} // namespace

DevicePatternTrip device_pattern_trip(const shrink_array::ArrayState<int>& state)
{
    switch (state.chunk_size)
    {
        case 256:
            return trip<256>(state);
        case 1024:
            return trip<1024>(state);
        default:
            throw std::runtime_error("device_pattern_trip: chunk size " + std::to_string(state.chunk_size) +
                                     " not built");
    }
}

} // namespace device_pattern_convert
