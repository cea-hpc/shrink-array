/*
 * Copyright 2026 CEA (www.cea.fr)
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
 * @file os_process_windows.h
 * @brief os_process.h's functions on Windows. Included by it, never directly.
 *
 * @warning ThreadExitHook does not keep the order of os_process.h: Windows runs
 *          the callback BEFORE the destructors of the thread_local objects, and at
 *          the process's end for the main thread. Enough for the serial backend,
 *          the only one CMakeLists.txt accepts on Windows.
 */

#include <cstdint>     // std::int64_t
#include <cstdio>      // stdout, _fileno
#include <type_traits> // std::is_trivially_destructible_v (StaticMutex)
#include <io.h>        // _isatty

#include "fast_allocators/internal/os_windows.h" // SRWLOCK, FlsAlloc, FlushProcessWriteBuffers

namespace fast_alloc::os
{

/// @brief The process id.
[[nodiscard]] inline std::int64_t process_id() noexcept
{
    return static_cast<std::int64_t>(::GetCurrentProcessId());
}

/// @brief The calling thread's id. The main thread's is NOT process_id() here.
[[nodiscard]] inline std::int64_t thread_id() noexcept
{
    return static_cast<std::int64_t>(::GetCurrentThreadId());
}

/// @brief Is the standard output a terminal?
[[nodiscard]] inline bool stdout_is_terminal() noexcept
{
    return ::_isatty(::_fileno(stdout)) != 0;
}

/// @brief Let another thread run.
inline void yield_thread() noexcept
{
    (void)::SwitchToThread();
}

/// @brief Register the process for process_barrier(): nothing to do here.
[[nodiscard]] inline bool register_process_barrier() noexcept
{
    return true;
}

/// @brief A full memory barrier on every running thread of the process,
///        returned from once all have executed it.
[[nodiscard]] inline bool process_barrier() noexcept
{
    ::FlushProcessWriteBuffers();
    return true;
}

/// @brief A mutex initialised at compile time and never destroyed (os_process.h).
class StaticMutex
{
  public:
    /// @brief Take the lock; the calling thread must not hold it.
    void lock() noexcept
    {
        ::AcquireSRWLockExclusive(&mutex_);
    }

    /// @brief Give it back.
    void unlock() noexcept
    {
        ::ReleaseSRWLockExclusive(&mutex_);
    }

  private:
    SRWLOCK mutex_ = SRWLOCK_INIT;
};
static_assert(std::is_trivially_destructible_v<StaticMutex>, "threads lock it after the static destructors");

/// @brief A function run when a thread that armed the hook exits (see the warning of the file comment).
class ThreadExitHook
{
  public:
    /// @brief The function, given what arm() was: extern "C", as the system calls it.
    using Function = void (*)(void*);

    /// @brief Without an index left in the process, the hook never runs.
    explicit ThreadExitHook(Function function) noexcept : index_(::FlsAlloc(function)) {}

    /// @brief Run the function with @p value (not null) when the calling thread exits.
    void arm(void* value) const noexcept
    {
        if (index_ != FLS_OUT_OF_INDEXES)
        {
            (void)::FlsSetValue(index_, value);
        }
    }

  private:
    DWORD index_;
};

} // namespace fast_alloc::os
