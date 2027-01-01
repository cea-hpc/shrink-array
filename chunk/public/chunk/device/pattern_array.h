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
 * @file pattern_array.h
 * @brief pattern::DeviceArray, the GPU counterpart of pattern::Array (chunk/pattern_array.h): a
 *        device::Array (chunk/device/array.h) whose chunks also compress to a shared motif
 *        plus an offset (docs/gpu_design.md 8.4).
 * @details Names only, over the one device implementation: pattern::DeviceArray<T, S> is
 *          device::Array<T, S, device::Variant::pattern>, pattern::DeviceView the view of its
 *          read kernels, pattern::DeviceWriter the access of its write kernels. T is an integer
 *          type; S defaults to 1024, the GPU geometry (docs/gpu_design.md section 13). The
 *          motifs are found by compress() (a shape two chunks share, motif.h) or come with a
 *          state (Array(state), assign(state): a host pattern::Array's export keeps its motif
 *          chunks). The host array's sizing is there (resize, reserve, clear, shrink_to_fit);
 *          what the host array has and the device one does not: push_back, iterators, element
 *          access from the host (to_host(), image()), dynamic geometry.
 *          The Kokkos and Arcane facades of the same variant are pattern::KokkosArray
 *          (chunk/device/kokkos_adaptor.h) and pattern::ArcaneArray (chunk/device/arcane_adaptor.h).
 */

#include "chunk/device/array.h" // device::Array, device::View, device::Writer, device::Variant

namespace shrink_array::pattern
{

/// @brief A pattern array on the GPU: integers of T in chunks of S.
template <typename T, unsigned int S = 1024>
using DeviceArray = device::Array<T, S, device::Variant::pattern>;

/// @brief What a read kernel gets of a pattern::DeviceArray (DeviceArray::view()).
template <typename T, unsigned int S = 1024>
using DeviceView = device::View<T, S, device::Variant::pattern>;

/// @brief What a write kernel gets of a pattern::DeviceArray (DeviceArray::writer()).
template <typename T, unsigned int S = 1024>
using DeviceWriter = device::Writer<T, S, device::Variant::pattern>;

} // namespace shrink_array::pattern
