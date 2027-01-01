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
 * @file os_process_windows.h
 * @brief os_process.h's functions on Windows. Included by it, never directly.
 *
 * ThreadExitHook is a TLS callback of the executable, not FlsAlloc()'s: Windows runs
 * the latter BEFORE the destructors of the thread_local objects. The C++ runtime
 * destroys those from its own TLS callback, in the section .CRT$XLD; the linker
 * sorts the sections by name and the system calls them in order, so one in .CRT$XLY
 * comes after.
 */

#include <array>       // std::array (the exit hooks)
#include <atomic>      // std::atomic (the exit hooks)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <cstdio>      // stdout, _fileno
#include <type_traits> // std::is_trivially_destructible_v (StaticMutex)
#include <io.h>        // _isatty

#include "fast_allocators/internal/os_windows.h" // SRWLOCK, the TLS callback, FlushProcessWriteBuffers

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

namespace detail
{
/// @brief The hooks one executable may create; the library has two.
inline constexpr std::size_t max_exit_hooks = 8;

/// @brief The rounds over a thread's hooks, one arming another: POSIX's PTHREAD_DESTRUCTOR_ITERATIONS.
inline constexpr int exit_hook_rounds = 4;

/// @brief The function of each hook, in the order of their creation.
inline constinit std::array<std::atomic<void (*)(void*)>, max_exit_hooks> exit_hook_functions{};

/// @brief Hooks created so far (more than #max_exit_hooks: the last ones never run).
inline constinit std::atomic<std::size_t> n_exit_hooks{0};

/// @brief What the calling thread armed each hook with; null: not armed.
inline thread_local constinit std::array<void*, max_exit_hooks> exit_hook_values{};

/// @brief Run the hooks of the exiting thread.
inline void run_exit_hooks() noexcept
{
    for (int round = 0; round < exit_hook_rounds; ++round)
    {
        bool any = false;
        for (std::size_t i = 0; i < max_exit_hooks; ++i)
        {
            void* const value = exit_hook_values[i];
            if (value != nullptr)
            {
                exit_hook_values[i] = nullptr;
                any                 = true;
                exit_hook_functions[i].load(std::memory_order_acquire)(value);
            }
        }
        if (!any)
        {
            return;
        }
    }
}

/// @brief The TLS callback: at a thread's exit only. Not at the process's, as a pthread key.
inline void NTAPI on_tls_event(void* /*module*/, DWORD reason, void* /*reserved*/) noexcept
{
    if (reason == DLL_THREAD_DETACH)
    {
        run_exit_hooks();
    }
}
} // namespace detail

/// @brief A function run when a thread that armed the hook exits, AFTER the
///        destructors of all its thread_local objects (os_process.h).
class ThreadExitHook
{
  public:
    /// @brief The function, given what arm() was.
    using Function = void (*)(void*);

    /// @brief Past detail::max_exit_hooks, the hook never runs.
    explicit ThreadExitHook(Function function) noexcept
        : index_(detail::n_exit_hooks.fetch_add(1, std::memory_order_relaxed))
    {
        if (index_ < detail::max_exit_hooks)
        {
            detail::exit_hook_functions[index_].store(function, std::memory_order_release);
        }
    }

    /// @brief Run the function with @p value (not null) when the calling thread
    ///        exits. Armed again from another hook, it runs again.
    void arm(void* value) const noexcept
    {
        if (index_ < detail::max_exit_hooks)
        {
            detail::exit_hook_values[index_] = value;
        }
    }

  private:
    std::size_t index_;
};

} // namespace fast_alloc::os

// The callback's place in the executable's table; /INCLUDE keeps it, and the table,
// although nothing in the program refers to them.
// long: the pragma's own keyword.
#pragma section(".CRT$XLY", long, read)
extern "C" __declspec(allocate(".CRT$XLY"))
__declspec(selectany) extern const PIMAGE_TLS_CALLBACK fast_alloc_tls_callback = &fast_alloc::os::detail::on_tls_event;
#pragma comment(linker, "/INCLUDE:_tls_used")
#pragma comment(linker, "/INCLUDE:fast_alloc_tls_callback")
