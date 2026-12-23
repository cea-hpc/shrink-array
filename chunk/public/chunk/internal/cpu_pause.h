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

#include <thread> // std::this_thread::yield (the ARM and fallback CHUNK_CPU_PAUSE)

#include "chunk/internal/def_force_inline.h" // CHUNK_FORCE_INLINE

// CHUNK_CPU_PAUSE(): the spin-wait hint of the library's wait loops, most of which yield to
// the OS only after 1000 of them. The std::this_thread::yield() fallback is a sched_yield() SYSCALL
// per spin, a measurable cost: gcc / clang on x86 must test __x86_64__ / __i386__ (not only
// MSVC's _M_IX86 / _M_X64) to get the pause instruction.
#ifdef __ARM_ARCH
    #if defined(__GNUC__) || defined(__clang__)
        #define CHUNK_CPU_PAUSE() asm volatile("yield" ::: "memory")
    #else
        #define CHUNK_CPU_PAUSE() std::this_thread::yield()
    #endif
#elif defined(__x86_64__) || defined(__i386__) // x86/x64, gcc and clang
    #define CHUNK_CPU_PAUSE() __builtin_ia32_pause()
#elif defined(_M_IX86) || defined(_M_X64) // x86/x64, MSVC
    #include <intrin.h>                   // _mm_pause
    #define CHUNK_CPU_PAUSE() _mm_pause()
#else
    #define CHUNK_CPU_PAUSE() std::this_thread::yield()
#endif

namespace shrink_array
{

/// @brief Spins before the first yield to the OS in a wait loop: CHUNK_CPU_PAUSE() this many times, then one yield.
inline constexpr int spins_before_yield = 1000;

/**
 * @brief The pacing of a wait loop: a CPU pause, and every spins_before_yield-th call a yield to the OS instead.
 * @details A pause alone spins out a whole time slice when the thread waited for is preempted (more
 *          threads than cores); a yield on every spin is a sched_yield() system call each time.
 *          The loops with a budget count the yields pause_or_yield() reports.
 */
class SpinWait
{
  public:
    /// @brief One step of the wait.
    /// @return true if this step yielded to the OS (the counter starts again), false if it paused.
    bool pause_or_yield()
    {
        if (++spins_ > spins_before_yield)
        {
            std::this_thread::yield();
            spins_ = 0;
            return true;
        }
        CHUNK_CPU_PAUSE();
        return false;
    }

  private:
    int spins_ = 0;
};

/**
 * @brief Wait while @p busy() holds: pause, yielding to the OS every spins_before_yield steps.
 * @param busy       Callable returning something convertible to bool; re-evaluated before every step.
 *                   Its memory orders are its own: this only paces the loop.
 * @param max_yields Budget of yields: once more than this many have happened and @p busy() still holds, give up.
 *                   Negative (the default): no budget, wait as long as it takes.
 * @param yields_out If not null, receives the number of yields made (also on a give-up).
 * @return false if the budget ran out while @p busy() still held, true once @p busy() returned false.
 */
template <typename Pred>
CHUNK_FORCE_INLINE bool
spin_wait_while(Pred&& busy, int max_yields = -1, int* yields_out = nullptr) noexcept(noexcept(busy()))
{
    SpinWait wait;
    int      yields = 0;
    bool     done   = true;
    while (busy())
    {
        if (!wait.pause_or_yield())
        {
            continue; // a pause, not a yield
        }
        ++yields;
        if (max_yields >= 0 && yields > max_yields)
        {
            done = false;
            break;
        }
    }
    if (yields_out != nullptr)
    {
        *yields_out = yields;
    }
    return done;
}

} // namespace shrink_array
