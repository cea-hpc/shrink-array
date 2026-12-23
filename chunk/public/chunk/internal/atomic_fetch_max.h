/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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

#include <atomic> // std::atomic, std::memory_order_relaxed

namespace shrink_array
{

/// @brief Raise @p slot to @p value if @p value is larger (relaxed): a running maximum shared by several threads.
/// @details A compare-and-swap loop: a failed attempt reloads the current value, and the loop ends as soon as
///          it is no smaller than @p value.
template <typename T>
void atomic_fetch_max_relaxed(std::atomic<T>& slot, T value) noexcept
{
    T cur = slot.load(std::memory_order_relaxed);
    while (value > cur && !slot.compare_exchange_weak(cur, value, std::memory_order_relaxed))
    {
        // a failed compare_exchange_weak reloaded cur: retry
    }
}

} // namespace shrink_array
