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
 * @file os_diagnostics.h
 * @brief What the diagnostics of the library ask the system: the backtrace,
 *        the debugger test and stop (fatal.h), the exact resident size (chunk's
 *        exact_rss.h). With os_memory.h and os_process.h, what another system
 *        has to provide; here a stub will do, nothing depends on the answers.
 *
 * Standard library, POSIX and glibc only: chunk's std-alloc build installs it
 * (chunk/CMakeLists.txt).
 */

#include <array>        // std::array (the backtrace frames, the smaps_rollup line)
#include <charconv>     // std::from_chars (the "Rss:" value)
#include <csignal>      // std::raise, SIGTRAP (debug_break)
#include <cstddef>      // std::size_t
#include <cstdint>      // std::int64_t
#include <cstdio>       // std::fprintf, std::FILE, std::fopen, std::fgets, std::fscanf
#include <cstdlib>      // std::free
#include <limits>       // std::numeric_limits (the statm bound)
#include <string_view>  // std::string_view
#include <system_error> // std::errc
#ifndef _WIN32
    #include <cxxabi.h>   // abi::__cxa_demangle
    #include <execinfo.h> // backtrace, backtrace_symbols
    #include <fcntl.h>    // open, O_RDONLY, O_CLOEXEC (read_small_file)
    #include <unistd.h>   // pause, read, write, close
#endif

#include "fast_allocators/internal/append_text.h" // append_text, append_int (debugger_attached)
#include "fast_allocators/internal/os_memory.h"   // page_size (exact_resident_kib)
#ifdef _WIN32
    #include "fast_allocators/internal/os_windows.h" // CaptureStackBackTrace, IsDebuggerPresent, Sleep

    #include <io.h>    // _write
    #include <psapi.h> // GetProcessMemoryInfo
#endif

namespace fast_alloc::os
{

/// @brief Print the calling thread's backtrace (up to 100 frames) on stderr,
///        demangling names when possible.
#ifdef _WIN32
inline void print_backtrace() noexcept
{
    // Addresses only: the names need dbghelp.dll and the .pdb files.
    std::array<void*, 100> frames{};
    const auto count = ::CaptureStackBackTrace(0, static_cast<DWORD>(frames.size()), frames.data(), nullptr);
    for (std::size_t i = 0; i < count; ++i)
    {
        std::fprintf(stderr, "%p\n", frames[i]);
    }
}
#else
inline void print_backtrace() noexcept
{
    constexpr int                 max_frames = 100;
    std::array<void*, max_frames> buffer{};
    const int                     nptrs   = ::backtrace(buffer.data(), max_frames);
    char** const                  symbols = ::backtrace_symbols(buffer.data(), nptrs);
    if (symbols == nullptr)
    {
        return; // backtrace_symbols could not allocate
    }

    for (int i = 0; i < nptrs; ++i)
    {
        const char* mangled_name = nullptr;
        char*       offset_begin = nullptr;
        char*       offset_end   = nullptr;

        for (char* p = symbols[i]; *p != '\0'; ++p)
        {
            if (*p == '(')
            {
                mangled_name = p + 1;
            }
            else if (*p == '+')
            {
                offset_begin = p;
            }
            else if (*p == ')')
            {
                offset_end = p;
                break;
            }
        }

        if (mangled_name != nullptr && offset_begin != nullptr && offset_end != nullptr && mangled_name < offset_begin)
        {
            *offset_begin = '\0';
            *offset_end   = '\0';

            int   status    = -1;
            char* real_name = abi::__cxa_demangle(mangled_name, nullptr, nullptr, &status);

            if (status == 0 && real_name != nullptr)
            {
                std::fprintf(stderr, "%s : %s+%s\n", symbols[i], real_name, offset_begin + 1);
                std::free(real_name);
            }
            else
            {
                std::fprintf(stderr, "%s : %s+%s\n", symbols[i], mangled_name, offset_begin + 1);
            }
        }
        else
        {
            std::fprintf(stderr, "%s\n", symbols[i]);
        }
    }

    std::free(static_cast<void*>(symbols));
}
#endif

namespace detail
{
/**
 * @brief The pid after "TracerPid:" in @p status, the text of a
 *        `/proc/<pid>/status`: the process tracing this one, 0 when none (or
 *        when the line is missing, or cut off by the buffer it was read into).
 *
 * The line is looked for after a newline: it is never the first one (Name
 * is), and a process may be called "TracerPid:".
 */
[[nodiscard]] constexpr std::int64_t tracer_pid(std::string_view status) noexcept
{
    constexpr std::string_view key = "\nTracerPid:";
    std::size_t                pos = status.find(key);
    if (pos == std::string_view::npos)
    {
        return 0;
    }
    pos += key.size();
    while (pos < status.size() && (status[pos] == '\t' || status[pos] == ' '))
    {
        ++pos;
    }
    std::int64_t pid = 0;
    for (; pos < status.size() && status[pos] >= '0' && status[pos] <= '9'; ++pos)
    {
        pid = pid * 10 + (status[pos] - '0');
    }
    return pid;
}

/**
 * @brief True when @p comm, the text of a `/proc/<pid>/comm` (newline
 *        included), names a debugger: gdb, cuda-gdb, gdbserver, lldb,
 *        lldb-server (the process lldb traces through on Linux).
 *
 * Only these: strace, ltrace, perf, rr and the like trace a process too, and
 * a SIGTRAP there, which none of them stops on, would kill it with SIGTRAP
 * where it should abort. TotalView (tvdsvr, tvdsvrmain, totalview) and
 * Linaro DDT / Forge are not detected either: they use SIGTRAP for their own
 * breakpoints, and how they take a foreign one is not known; they stop on
 * SIGABRT already, the failing frames live a few frames up from abort.
 * CHUNK_BREAK_ON_FAILURE=1 forces the stop under them if wanted. The kernel
 * cuts comm to 15 characters: every name of the list is shorter, so the
 * comparison is exact, and a longer name (a wrapper) never matches.
 */
[[nodiscard]] constexpr bool is_debugger_name(std::string_view comm) noexcept
{
    while (!comm.empty() && (comm.back() == '\n' || comm.back() == '\0'))
    {
        comm.remove_suffix(1);
    }
    return comm == "gdb" || comm == "cuda-gdb" || comm == "gdbserver" || comm == "lldb" || comm == "lldb-server";
}

#ifndef _WIN32
/// @brief Read up to @p cap bytes of file @p path into @p buf, with the
///        system calls alone (no allocation, no stdio); the bytes read, 0
///        when it cannot be opened.
inline std::size_t read_small_file(const char* path, char* buf, std::size_t cap) noexcept
{
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
    {
        return 0;
    }
    std::size_t used = 0;
    while (used < cap)
    {
        const auto got = ::read(fd, buf + used, cap - used);
        if (got <= 0)
        {
            break; // end of file, or an error (EINTR included): what was read is used
        }
        used += static_cast<std::size_t>(got);
    }
    ::close(fd);
    return used;
}
#endif
} // namespace detail

/**
 * @brief True when a debugger traces the process: Linux's TracerPid in
 *        /proc/self/status, then that process's name (is_debugger_name()).
 *        Read with the system calls into the stack, as the rest of the
 *        report: the failure may be an allocator's. False elsewhere than on
 *        Linux, and when either file cannot be read.
 */
[[nodiscard]] inline bool debugger_attached() noexcept
{
#if defined(__linux__)
    char               status[4096]; // ~1.5 KiB; TracerPid is on its eighth line
    const std::int64_t tracer = detail::tracer_pid(
        std::string_view{status, detail::read_small_file("/proc/self/status", status, sizeof(status))});
    if (tracer <= 0)
    {
        return false;
    }
    // "/proc/<pid>/comm" without std::format: append_text.h says why.
    char              path[48]; // "/proc/" + 20 digits + "/comm" + NUL fits
    const char* const end    = path + sizeof(path) - 1;
    char*             cursor = append_text(path, end, "/proc/");
    cursor                   = append_int(cursor, end, tracer);
    cursor                   = append_text(cursor, end, "/comm");
    *cursor                  = '\0';
    char comm[64];
    return detail::is_debugger_name(std::string_view{comm, detail::read_small_file(path, comm, sizeof(comm))});
#elif defined(_WIN32)
    return ::IsDebuggerPresent() != 0;
#else
    return false;
#endif
}

/// @brief Stop in the debugger; without one, the process dies of SIGTRAP
///        unless it handles it.
inline void debug_break() noexcept
{
#ifdef _WIN32
    ::DebugBreak();
#else
    std::raise(SIGTRAP);
#endif
}

/// @brief Write @p text on the standard error, without stdio nor allocation.
///        What cannot be written is lost.
inline void write_stderr(std::string_view text) noexcept
{
#ifdef _WIN32
    const auto written = ::_write(2, text.data(), static_cast<unsigned int>(text.size()));
#else
    const auto written = ::write(STDERR_FILENO, text.data(), text.size());
#endif
    if (written < 0)
    {
        // Nothing to do: the caller goes on without the line.
    }
}

/// @brief The calling thread stops there, until the process ends.
[[noreturn]] inline void park_forever() noexcept
{
    while (true)
    {
#ifdef _WIN32
        ::Sleep(INFINITE);
#else
        ::pause();
#endif
    }
}

/// @brief Resident size in KiB from /proc/self/statm; -1 if it cannot be read. Windows: the
///        exact one, which costs no more there.
/// @details A few microseconds whatever the size, but the kernel's counters behind it can
///          trail reality by gigabytes with many threads (chunk's exact_rss.h).
[[nodiscard]] inline std::int64_t resident_kib_estimate() noexcept;

/// @brief Exact resident size in KiB (smaps_rollup "Rss:"); statm as a
///        fallback when smaps_rollup is missing; -1 if neither is readable.
///        The cost grows with the resident size (chunk's exact_rss.h).
#ifdef _WIN32
[[nodiscard]] inline std::int64_t exact_resident_kib() noexcept
{
    PROCESS_MEMORY_COUNTERS counters{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &counters, sizeof(counters)) == 0)
    {
        return -1;
    }
    return static_cast<std::int64_t>(counters.WorkingSetSize / 1024);
}

[[nodiscard]] inline std::int64_t resident_kib_estimate() noexcept
{
    return exact_resident_kib();
}
#else
[[nodiscard]] inline std::int64_t resident_kib_estimate() noexcept
{
    if (std::FILE* file = std::fopen("/proc/self/statm", "r"))
    {
        // long: what fscanf's "%ld" stores.
        long      size   = 0;
        long      res    = 0;
        const int fields = std::fscanf(file, "%ld %ld", &size, &res);
        (void)std::fclose(file);
        const std::int64_t kib_by_pg = static_cast<std::int64_t>(page_size() / 1024);
        // A count read from the file: bounded before the product, so that a
        // nonsensical one gives -1, not an overflow.
        if (fields == 2 && kib_by_pg > 0 && res >= 0 && res <= std::numeric_limits<std::int64_t>::max() / kib_by_pg)
        {
            return res * kib_by_pg;
        }
    }
    return -1;
}

[[nodiscard]] inline std::int64_t exact_resident_kib() noexcept
{
    if (std::FILE* file = std::fopen("/proc/self/smaps_rollup", "r"))
    {
        std::array<char, 256> line{};
        std::int64_t          kib = -1;
        while (std::fgets(line.data(), static_cast<int>(line.size()), file) != nullptr)
        {
            // "Rss:   <n> kB": the key, blanks, then the number.
            constexpr std::string_view key = "Rss:";
            std::string_view           sv(line.data());
            if (!sv.starts_with(key))
            {
                continue;
            }
            sv.remove_prefix(key.size());
            const std::size_t first = sv.find_first_not_of(" \t");
            sv.remove_prefix(first == std::string_view::npos ? sv.size() : first);
            std::int64_t value = 0;
            if (const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), value); ec == std::errc{})
            {
                kib = value;
                break;
            }
        }
        (void)std::fclose(file); // read-only: nothing to flush, nothing to report
        if (kib >= 0)
        {
            return kib;
        }
    }
    return resident_kib_estimate();
}
#endif

} // namespace fast_alloc::os
