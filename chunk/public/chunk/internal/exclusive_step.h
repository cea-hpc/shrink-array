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

// Check builds: the steps that no write of another thread may overlap.
//
// Some calls are sequential points: legal inside a region only while the rest of
// the team leaves the arrays alone. They walk or change, without a lock, what
// every rank's writes use:
//   - the teardown of an array several ranks have used (every rank's candidate
//     list, a std::vector its rank appends to);
//   - Runtime::force_compression() (a pass with no writer handshake: a write on
//     a chunk being folded is lost);
//   - zero_or_value's set_second_value() with a value new to the process (a
//     std::map per rank, which the writes look up).
// Overlapped by a write they corrupt memory or lose it, with no message.
//
// In a check build each of them holds an ExclusiveStep while it runs inside a
// region, and every write tests it: a write by a thread that holds none stops
// the program. Only an overlap that happens is seen: no message does not prove
// the program right. Several threads may hold a step at once (each forcing its
// own list). Nothing in the other builds.

#include <atomic> // std::atomic

#include "chunk/config.h"                   // build_config::any_check
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED
#include "chunk/internal/pmp_chunk.h"       // CHUNK_PMP_IN_PARALLEL_REGION, CHUNK_PMP_THREAD_RANK

namespace shrink_array::internal
{

/// @brief Marks, for a scope, a step on the arrays of chunk type @p ChunkT that no other
///        thread's write may overlap (check builds, inside a region).
/// @tparam ChunkT The chunk type: the state these steps touch is per element type and variant.
template <typename ChunkT>
class ExclusiveStep
{
  public:
    /// @param what the step, for the message (a string literal); nullptr: nothing to mark.
    explicit ExclusiveStep([[maybe_unused]] const char* what) noexcept
    {
        if constexpr (build_config::any_check)
        {
            if (what != nullptr && CHUNK_PMP_IN_PARALLEL_REGION)
            {
                enter(what);
            }
        }
    }
    ExclusiveStep(const ExclusiveStep&)            = delete;
    ExclusiveStep& operator=(const ExclusiveStep&) = delete;
    ExclusiveStep(ExclusiveStep&&)                 = delete;
    ExclusiveStep& operator=(ExclusiveStep&&)      = delete;
    ~ExclusiveStep()
    {
        if (entered_)
        {
            --own_depth;
            holders.fetch_sub(1, std::memory_order_release);
        }
    }

    /// @brief Called by every write of a check build: stops the program when another thread is
    ///        inside a step and this one is not.
    static void check_write() noexcept
    {
        if constexpr (build_config::any_check)
        {
            if (active() && own_depth == 0) [[unlikely]]
            {
                report();
            }
        }
    }

    /// @brief Is a thread inside a step? Always false outside check builds.
    [[nodiscard]] static bool active() noexcept
    {
        return holders.load(std::memory_order_acquire) != 0;
    }

  private:
    void        enter(const char* what) noexcept;
    static void report() noexcept;
    bool        entered_ = false; ///< this scope is counted in holders

    static inline constinit std::atomic<int>         holders{0};    ///< the scopes entered, all threads
    static inline constinit std::atomic<const char*> last_step{""}; ///< the last step entered
    static inline constinit std::atomic<int>         last_rank{0};  ///< and its thread's rank
    static inline constinit thread_local int         own_depth = 0; ///< the scopes this thread is in
};

template <typename ChunkT>
void ExclusiveStep<ChunkT>::enter(const char* what) noexcept
{
    last_step.store(what, std::memory_order_relaxed);
    last_rank.store(CHUNK_PMP_THREAD_RANK, std::memory_order_relaxed);
    ++own_depth;
    entered_ = true;
    holders.fetch_add(1, std::memory_order_release);
}

template <typename ChunkT>
void ExclusiveStep<ChunkT>::report() noexcept
{
    CHUNK_INVARIANT_FAILED("rank {} writes an array while rank {} is in {}: a sequential point, inside a region too "
                           "(omp single, the team waiting at its barrier). No thread may write an array of this "
                           "element type meanwhile",
                           CHUNK_PMP_THREAD_RANK, last_rank.load(std::memory_order_relaxed),
                           last_step.load(std::memory_order_relaxed));
}

} // namespace shrink_array::internal
