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

namespace shrink_array
{
/**
 * @brief zero_or_value's per-array second-value record (its `ArrayInfo`): the
 *        second constant, its index in the shared value table
 *        (ChunkSpec::second_value_buffers), the array's table number.
 * @details A named aggregate rather than a tuple so the two ints cannot be
 *          confused; brace-initialised in member order, structured bindings work.
 * @tparam T element type
 */
template <typename T>
struct SecondValueInfo
{
    T   second_value{};   ///< the array's second constant
    int second_index = 0; ///< its index in the shared value table (chunk_config::no_second_value_index: none)
    int array_id     = 0; ///< the array's table number
};
} // namespace shrink_array
