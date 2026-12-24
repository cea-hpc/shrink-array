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

/**
 * @file fatal.h
 * @brief The fatal level of the log: report -- location, message, backtrace
 *        -- and abort, whatever CHUNK_LOG says.
 *
 * One report for both libraries: chunk's CHUNK_INVARIANT_FAILED
 * (chunk/internal/invariant_check.h) and fast_allocators' FAST_ALLOC_FATAL
 * end here.
 *
 * - On stderr, one block (location and message in one write), then the
 *   backtrace; then the record to the program's sink (set_sink()) or to
 *   CHUNK_LOG_FILE (log_core.h's emit_fatal), last, so a sink that
 *   misbehaves cannot hide what stderr already has.
 * - One thread reports: the others, failing at the same time (a race seen by
 *   several threads), wait for it to abort the process.
 * - A failure while reporting one (in the backtrace, in the sink) stops at
 *   once.
 * - The message is formatted on the stack (log_core.h's format_message): an
 *   allocator that fails, or a process out of memory, still says what
 *   happened. The backtrace itself allocates (backtrace_symbols, the
 *   demangling): it is printed after the message for that reason.
 * - Under a debugger (gdb, lldb, gdbserver: break_on_failure()), the
 *   reporting thread, the report written, raises SIGTRAP: the debugger stops
 *   there, on the failing thread's live frames, rather than leaving only the
 *   post-mortem; continuing aborts as without one. CHUNK_BREAK_ON_FAILURE
 *   (docs/environment_variables.md) forces it on (1) or off (0).
 */

#include <array>           // std::array (the backtrace frames)
#include <atomic>          // std::atomic_flag (one thread reports)
#include <csignal>         // std::raise, SIGTRAP (break_on_failure)
#include <cstddef>         // std::size_t
#include <cstdint>         // std::int64_t
#include <cstdio>          // std::fprintf, std::fputs, std::fwrite, std::fflush
#include <cstdlib>         // std::abort, std::free
#include <cstring>         // std::memcpy
#include <format>          // std::format_to_n, std::format_string
#include <source_location> // std::source_location
#include <string_view>     // std::string_view
#include <utility>         // std::forward
#include <fcntl.h>         // open, O_RDONLY, O_CLOEXEC (read_small_file)
#include <unistd.h>        // pause, read, write, close

// CHUNK_HAVE_STACKTRACE: set by chunk/CMakeLists.txt when the standard library
// has std::stacktrace (and linked with the archive that holds it).
#ifdef CHUNK_HAVE_STACKTRACE
    #include <print>      // std::println (the stacktrace)
    #include <stacktrace> // std::stacktrace
#else
    #include <cxxabi.h>   // abi::__cxa_demangle
    #include <execinfo.h> // backtrace, backtrace_symbols
#endif

#include "fast_allocators/internal/append_text.h" // append_text, append_int (debugger_attached)
#include "fast_allocators/internal/log_core.h"    // format_message, emit_fatal, FmtArgT

namespace fast_alloc::logging
{
namespace detail
{
/// @brief Set by the first thread that reports a fatal failure: the others
///        wait for it to abort the process, so the reports of a race seen by
///        several threads at once do not interleave.
inline std::atomic_flag fatal_reporting{};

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
    const std::int64_t tracer =
        tracer_pid(std::string_view{status, read_small_file("/proc/self/status", status, sizeof(status))});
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
    return is_debugger_name(std::string_view{comm, read_small_file(path, comm, sizeof(comm))});
#else
    return false;
#endif
}

/**
 * @brief Stop the reporting thread under a debugger: say so on stderr, then
 *        raise SIGTRAP, after which the debugger shows the failure's frames
 *        live; continued, fatal_report() aborts as without one.
 *
 * CHUNK_BREAK_ON_FAILURE decides: 0, never; 1, always -- without a debugger,
 * SIGTRAP then kills the process, unless the program handles it; anything
 * else, or unset, when debugger_attached().
 */
inline void break_on_failure() noexcept
{
    const char* env = std::getenv("CHUNK_BREAK_ON_FAILURE"); // NOLINT(concurrency-mt-unsafe): the reporting thread only
    const bool  forced = env != nullptr && env[0] == '1' && env[1] == '\0';
    if (env != nullptr && env[0] == '0' && env[1] == '\0')
    {
        return;
    }
    if (!forced && !debugger_attached())
    {
        return;
    }
    if (const std::string_view line =
            forced ? "[shrink_array] CHUNK_BREAK_ON_FAILURE=1: stopping on SIGTRAP; continue to abort\n"
                   : "[shrink_array] debugger attached: stopping on SIGTRAP; continue to abort\n";
        ::write(STDERR_FILENO, line.data(), line.size()) < 0)
    {
        // Nothing to do: the stop does not depend on the line.
    }
    std::raise(SIGTRAP);
}

#ifdef CHUNK_GCOV_DUMP
extern "C" void __gcov_dump(void); // NOLINT(bugprone-reserved-identifier): libgcov's entry point
#endif

/// @brief Coverage builds (CHUNK_GCOV_DUMP, defined by the nightly's gcov
///        job): write the coverage counters before abort(), which skips the
///        exit handler that writes them. Without it, every path a death test
///        takes -- this report, the invariant checks, the bad-pointer checks --
///        read as never run, the child that took it having died. Nothing
///        elsewhere.
inline void gcov_dump_before_abort() noexcept
{
#ifdef CHUNK_GCOV_DUMP
    __gcov_dump();
#endif
}
} // namespace detail

// The functions below print the backtrace one way or the other depending on
// CHUNK_HAVE_STACKTRACE, which the chunk targets define and fast_allocators'
// own sources do not: an inline namespace per way gives them distinct names,
// so a program holding both kinds of translation units has two definitions,
// not one definition twice (ODR). The flag above stays shared.
#ifdef CHUNK_HAVE_STACKTRACE
inline namespace with_stacktrace
{
#else
inline namespace with_execinfo
{
#endif
/**
 * @brief Print the calling thread's backtrace (up to 100 frames) on stderr.
 * @details With std::stacktrace (CHUNK_HAVE_STACKTRACE): demangled names, and
 *          file:line when the binary has debug info. No frame is skipped: this
 *          function is inline, and when it is inlined the first frame is its
 *          caller's. Otherwise <execinfo.h>: module+offset, names demangled
 *          when the symbol is exported (-rdynamic).
 */
inline void print_backtrace() noexcept
{
    constexpr int max_frames = 100;
#ifdef CHUNK_HAVE_STACKTRACE
    try
    {
        std::println(stderr, "{}", std::stacktrace::current(0, max_frames));
    }
    catch (...) // std::stacktrace allocates, std::println formats: a failing report prints nothing more
    {
    }
#else
    std::array<void*, max_frames> buffer{};
    const int                     nptrs   = ::backtrace(buffer.data(), max_frames);
    char**                        symbols = ::backtrace_symbols(buffer.data(), nptrs);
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
#endif
}

/**
 * @brief Report the failure @p msg at @p loc -- on stderr, one block headed
 *        by @p prefix, then the backtrace; then to the log's sink -- and
 *        abort. See the file comment.
 */
[[noreturn]] inline void
fatal_report(std::string_view prefix, const std::source_location& loc, std::string_view msg) noexcept
{
    // A failure while reporting one (in the backtrace, in the sink): stop there.
    thread_local bool reporting = false;
    if (reporting)
    {
        std::fputs("[CRITICAL_FAILURE] fatal failure while reporting one: ", stderr);
        std::fwrite(msg.data(), 1, msg.size(), stderr);
        std::fputs("\n", stderr);
        std::fflush(stderr);
        detail::gcov_dump_before_abort();
        std::abort();
    }
    reporting = true;

    // Another thread is reporting: it aborts the process.
    if (detail::fatal_reporting.test_and_set(std::memory_order_acq_rel))
    {
        while (true)
        {
            ::pause();
        }
    }

    // 1. Location and message, in one write. A template's function name can
    //    run to kilobytes: the block is cut (with "...") past 8 KiB.
    char        block[8192];
    std::size_t len = 0;
    try
    {
        const auto res =
            std::format_to_n(block, sizeof(block) - 1, "{0}In file '{1}' at line {2}\nInside function: {3}\n{0}{4}",
                             prefix, loc.file_name(), loc.line(), loc.function_name(), msg);
        len = static_cast<std::size_t>(res.size);
        if (len > sizeof(block) - 1)
        {
            len = sizeof(block) - 1;
            std::memcpy(block + len - 3, "...", 3);
        }
    }
    catch (...)
    {
        len = 0;
    }
    block[len++] = '\n';
    std::fwrite(block, 1, len, stderr);

    // 2. The execution backtrace, for the post-mortem.
    std::fputs("\n--- Execution Backtrace ---\n", stderr);
    print_backtrace();
    std::fputs("---------------------------\n", stderr);
    std::fflush(stderr);

    // 3. The program's sink, or CHUNK_LOG_FILE.
    detail::emit_fatal(Record{Level::fatal, Channel::general, msg, loc});

    // 4. Under a debugger, the report complete: stop here, the failing frames live.
    detail::break_on_failure();

    detail::gcov_dump_before_abort();
    std::abort();
}

/**
 * @brief Format the message -- on the stack, arguments spelled as the log
 *        spells them (fmt_arg) -- and fatal_report() it.
 */
template <typename... Args>
[[noreturn]] void fatal(std::string_view                             prefix,
                        const std::source_location&                  loc,
                        std::format_string<detail::FmtArgT<Args>...> fmt,
                        Args&&... args) noexcept
{
    char              msg[line_max];
    const std::size_t len = detail::format_message(msg, fmt, std::forward<Args>(args)...);
    fatal_report(prefix, loc, std::string_view{msg, len});
}
} // namespace with_stacktrace / with_execinfo
} // namespace fast_alloc::logging

/// @brief fast_allocators' fatal failure (an allocation the process cannot
///        go on without, a broken slab): message, backtrace, abort -- whatever
///        CHUNK_LOG says. A std::format string checked at compile time.
#define FAST_ALLOC_FATAL(fmt, ...) \
    ::fast_alloc::logging::fatal("[CRITICAL_FAILURE] ", std::source_location::current(), fmt, ##__VA_ARGS__)
