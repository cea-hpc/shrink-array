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
 * @file device_bit_convert_device.cu
 * @brief The device half of device_bit_convert_validation (see device_bit_convert_validation.h):
 *        DeviceBitArray::assign() and image() around a write phase and a compress().
 */

#include <cstdint>   // std::int64_t
#include <stdexcept> // std::runtime_error
#include <string>    // std::to_string
#include <vector>    // std::vector

#include "chunk/device/bit_array.h" // DeviceBitArray

#include "device_bit_convert_validation.h" // DeviceRoundTrip, device_round_trip

namespace sd = shrink_array::device;
using shrink_array::Bit;

namespace device_bit_convert
{

namespace
{

struct EveryThird
{
    __device__ Bit operator()(std::int64_t i) const noexcept
    {
        return Bit(i % 3 == 0);
    }
};

template <unsigned int S>
std::vector<unsigned char> elements(const shrink_array::DeviceBitArray<S>& a)
{
    const std::vector<Bit>     bits = a.to_host();
    std::vector<unsigned char> out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
    {
        out[i] = static_cast<bool>(bits[i]) ? 1 : 0;
    }
    return out;
}

template <unsigned int S>
DeviceRoundTrip round_trip(const shrink_array::ArrayState<Bit>& state,
                           std::int64_t                         lo1,
                           std::int64_t                         hi1,
                           std::int64_t                         lo2,
                           std::int64_t                         hi2)
{
    DeviceRoundTrip                  r{};
    shrink_array::DeviceBitArray<S> a(static_cast<std::int64_t>(state.size), 4);
    a.assign(state);
    r.after_assign              = elements(a);
    r.materialised_after_assign = a.materialised();
    a.parallel_for_chunks(lo1, hi1, sd::FillWith<Bit>{Bit(true)});
    a.parallel_for_chunks(lo2, hi2, EveryThird{});
    r.folded             = a.compress();
    r.materialised_final = a.materialised();
    r.image              = a.image();
    a.assign(state);
    r.after_reassign   = elements(a);
    r.arena_consistent = a.arena().in_use() == a.materialised();
    return r;
}

} // namespace

DeviceRoundTrip device_round_trip(const shrink_array::ArrayState<Bit>& state,
                                  std::int64_t                         lo1,
                                  std::int64_t                         hi1,
                                  std::int64_t                         lo2,
                                  std::int64_t                         hi2)
{
    switch (state.chunk_size)
    {
        case 64:
            return round_trip<64>(state, lo1, hi1, lo2, hi2);
        case 128:
            return round_trip<128>(state, lo1, hi1, lo2, hi2);
        case 256:
            return round_trip<256>(state, lo1, hi1, lo2, hi2);
        case 512:
            return round_trip<512>(state, lo1, hi1, lo2, hi2);
        case 1024:
            return round_trip<1024>(state, lo1, hi1, lo2, hi2);
        case 2048:
            return round_trip<2048>(state, lo1, hi1, lo2, hi2);
        default:
            throw std::runtime_error("device_round_trip: chunk size " + std::to_string(state.chunk_size) +
                                     " not built");
    }
}

} // namespace device_bit_convert
