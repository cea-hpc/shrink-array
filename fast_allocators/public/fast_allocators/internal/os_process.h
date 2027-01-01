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
 * @file os_process.h
 * @brief The process and thread calls of the library: identifiers, the
 *        terminal test, the yield, the process-wide barrier (membarrier),
 *        the mutex that is never destroyed and the hook at a thread's exit. With os_memory.h, what another system
 *        has to provide.
 *
 * Not here: what only the diagnostics ask for (os_diagnostics.h).
 *
 * Standard library and POSIX only: chunk's std-alloc build installs it
 * (chunk/CMakeLists.txt).
 */

#ifdef _WIN32
    #include "fast_allocators/internal/os_process_windows.h" // the same, on Windows
#else

    #include <cerrno>      // errno, ENOSYS (process_barrier without membarrier)
    #include <cstdint>     // std::int64_t
    #include <type_traits> // std::is_trivially_destructible_v (StaticMutex)
    #include <pthread.h>   // pthread_mutex_t, pthread_key_create, pthread_setspecific
    #include <sched.h>     // sched_yield
    #include <unistd.h>    // getpid, isatty, syscall
    #ifdef __linux__
        #include <sys/syscall.h> // SYS_gettid, SYS_membarrier
    #endif

namespace fast_alloc::os
{

/// @brief The process id.
[[nodiscard]] inline std::int64_t process_id() noexcept
{
    return ::getpid();
}

/// @brief The calling thread's kernel id: a system call each time. The main
///        thread's is process_id().
[[nodiscard]] inline std::int64_t thread_id() noexcept
{
    // syscall, not ::gettid(): the glibc wrapper is 2.30+ and RHEL 8 ships 2.28
    return ::syscall(SYS_gettid);
}

/// @brief Is the standard output a terminal?
[[nodiscard]] inline bool stdout_is_terminal() noexcept
{
    return ::isatty(STDOUT_FILENO) != 0;
}

/// @brief Let another thread run.
inline void yield_thread() noexcept
{
    (void)::sched_yield();
}

namespace detail
{
// membarrier(2) commands, spelled out: the values are ABI (Linux 4.14), older
// uapi headers stop before them, and <linux/membarrier.h> declares them as
// enumerators, which a fallback macro could not detect.
inline constexpr int membarrier_cmd_private_expedited          = 1 << 3; // MEMBARRIER_CMD_PRIVATE_EXPEDITED
inline constexpr int membarrier_cmd_register_private_expedited = 1 << 4; // MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED
} // namespace detail

/// @brief Register the process for process_barrier(): once, before the first.
/// @return false if the system has no such barrier (kernel < 4.14, seccomp, not
///         Linux): process_barrier() must not be relied on then.
[[nodiscard]] inline bool register_process_barrier() noexcept
{
    #if defined(__linux__) && defined(SYS_membarrier)
    return ::syscall(SYS_membarrier, detail::membarrier_cmd_register_private_expedited, 0, 0) == 0;
    #else
    return false;
    #endif
}

/// @brief A full memory barrier on every running thread of the process,
///        returned from once all have executed it.
/// @return false, with errno set, if it was not issued. Registered, it does not
///         fail (membarrier(2)), unless a seccomp filter came later.
[[nodiscard]] inline bool process_barrier() noexcept
{
    #if defined(__linux__) && defined(SYS_membarrier)
    return ::syscall(SYS_membarrier, detail::membarrier_cmd_private_expedited, 0, 0) == 0;
    #else
    errno = ENOSYS;
    return false;
    #endif
}

/**
 * @brief A mutex initialised at compile time and never destroyed, for a global
 *        that threads may still lock after the static destructors.
 * @details Not std::mutex: its destructor is not trivial everywhere (libc++ calls
 *          pthread_mutex_destroy). For std::lock_guard.
 */
class StaticMutex
{
  public:
    /// @brief Take the lock; the calling thread must not hold it.
    void lock() noexcept
    {
        (void)::pthread_mutex_lock(&mutex_); // cannot fail: a default mutex, never locked twice by a thread
    }

    /// @brief Give it back.
    void unlock() noexcept
    {
        (void)::pthread_mutex_unlock(&mutex_);
    }

  private:
    pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
};
static_assert(std::is_trivially_destructible_v<StaticMutex>, "threads lock it after the static destructors");

/**
 * @brief A function run when a thread that armed the hook exits, AFTER the
 *        destructors of all its thread_local objects.
 * @details That order is why it is a pthread key and not a thread_local with a
 *          destructor: those destructors may still use what the function gives
 *          back (a rank, a cache). Trivially destructible, the key is never
 *          deleted: threads may exit during the process's teardown.
 */
class ThreadExitHook
{
  public:
    /// @brief The function, given what arm() was: extern "C", as the system calls it.
    using Function = void (*)(void*);

    /// @brief Without a key left in the process, the hook never runs.
    explicit ThreadExitHook(Function function) noexcept : valid_(::pthread_key_create(&key_, function) == 0) {}

    /// @brief Run the function with @p value (not null) when the calling thread
    ///        exits. Armed again from another key's destructor, it runs again.
    /// @details A failure (no key, no memory for its slot) only means that the
    ///          function does not run for this thread.
    void arm(void* value) const noexcept
    {
        if (valid_)
        {
            (void)::pthread_setspecific(key_, value);
        }
    }

  private:
    pthread_key_t key_{};
    bool          valid_;
};

} // namespace fast_alloc::os

#endif
