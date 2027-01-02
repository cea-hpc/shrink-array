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
 * @file bit_array.h
 * @brief DeviceBitArray, the GPU counterpart of BitArray (chunk/bit_array.h): a chunked,
 *        compressed array of bools stored one bit each, 8 per byte.
 *
 * @details As on the host, the zero_or_value machinery over the element type Bit:
 *          device::Array<Bit, S, Variant::zero_or_value>, whose second value is always true,
 *          so that a chunk folds to all false or all true. A materialised chunk holds S / 8
 *          bytes (S / 32 words of 32 bits, chunk/device/packed.h) instead of S, the price
 *          being a read-modify-write of a word per write:
 *          - Writer::write and parallel_for_chunks (a block per chunk): a warp composes each
 *            word of 32 elements from two ballots, a plain store when it writes the whole word;
 *          - Writer::assign (any thread, any element): an atomic or / and of the element's bit,
 *            so that two threads writing two elements of one word lose neither;
 *          - the hybrid mode's HostWriter: the same atomics on the host.
 *          A read is a load of the word and a shift. The host and the device exchange a chunk as
 *          its bytes (Array::assign(state), image(), with export_array / import_array of a host
 *          BitArray at chunk size S, chunk/chunk_exchange.h). S is a multiple of 64 (a whole
 *          number of the host's 64-bit words).
 *          @code
 *            shrink_array::DeviceBitArray<> a(n);
 *            a.parallel_for_chunks(0, n, IsBoundary{...}); // Bit operator()(std::int64_t) const
 *            my_kernel<<<g, b>>>(a.view());                // bool b = view(i);
 *          @endcode
 */

#include "chunk/bit.h"          // Bit
#include "chunk/device/array.h" // device::Array, device::View, device::Writer, device::Variant

namespace shrink_array
{

/// @brief A BitArray on the GPU: bools packed 32 to a word, in chunks of S.
template <unsigned int S = 1024>
using DeviceBitArray = device::Array<Bit, S, device::Variant::zero_or_value>;

/// @brief What a read kernel gets of a DeviceBitArray (DeviceBitArray::view()).
template <unsigned int S = 1024>
using DeviceBitView = device::View<Bit, S, device::Variant::zero_or_value>;

/// @brief What a write kernel gets of a DeviceBitArray (DeviceBitArray::writer()).
template <unsigned int S = 1024>
using DeviceBitWriter = device::Writer<Bit, S, device::Variant::zero_or_value>;

} // namespace shrink_array
