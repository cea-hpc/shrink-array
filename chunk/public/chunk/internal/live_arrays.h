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

// The count of arrays alive, for the teardown verbs (release_chunk_pools,
// destroy_block_chunk, chunk_std.cpp): while arrays live (a global or static one
// dies after main returns), they keep the pools those arrays will park buffers in.

#include <atomic>  // std::atomic
#include <cstdint> // std::int64_t

namespace shrink_array::internal
{

/// @brief Arrays alive in the process: every array object, empty or moved-from
///        ones included, from its construction to the end of its destructor.
inline std::atomic<std::int64_t> g_live_arrays{0};

/// @brief The arrays alive now (live_array_count() == 0: no array left).
[[nodiscard]] inline std::int64_t live_array_count() noexcept
{
    return g_live_arrays.load(std::memory_order_acquire);
}

/**
 * @brief Member of every array: counts it in g_live_arrays.
 * @details A member, so every constructor counts. Destroyed after the
 *          destructor body released the storage: zero means every buffer is
 *          back in the pools.
 */
class LiveArrayToken
{
  public:
    LiveArrayToken() noexcept
    {
        g_live_arrays.fetch_add(1, std::memory_order_relaxed);
    }
    // Not the default copy: a copy is one more live array, counted.
    LiveArrayToken(const LiveArrayToken& /*other*/) noexcept : LiveArrayToken() {} // NOSONAR(cpp:S3490)
    LiveArrayToken(LiveArrayToken&& /*other*/) noexcept : LiveArrayToken() {}
    LiveArrayToken& operator=(const LiveArrayToken& /*other*/) noexcept = default;
    LiveArrayToken& operator=(LiveArrayToken&& /*other*/) noexcept      = default;
    ~LiveArrayToken()
    {
        g_live_arrays.fetch_sub(1, std::memory_order_release);
    }
};

} // namespace shrink_array::internal
