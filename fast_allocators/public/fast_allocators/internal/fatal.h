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

#include <atomic>          // std::atomic_flag (one thread reports)
#include <cstddef>         // std::size_t
#include <cstdio>          // std::fputs, std::fwrite, std::fflush
#include <cstdlib>         // std::abort, std::getenv
#include <cstring>         // std::memcpy
#include <source_location> // std::source_location
#include <string_view>     // std::string_view
#include <utility>         // std::forward

#include "fast_allocators/internal/format_lib.h"     // fmtlib::format_to_n, fmtlib::format_string
#include "fast_allocators/internal/log_core.h"       // format_message, emit_fatal, FmtArgT
#include "fast_allocators/internal/os_diagnostics.h" // os::print_backtrace, os::debugger_attached, os::debug_break

namespace fast_alloc::logging
{
namespace detail
{
/// @brief Set by the first thread that reports a fatal failure: the others
///        wait for it to abort the process, so the reports of a race seen by
///        several threads at once do not interleave.
inline std::atomic_flag fatal_reporting{};

/**
 * @brief Stop the reporting thread under a debugger: say so on stderr, then
 *        raise SIGTRAP, after which the debugger shows the failure's frames
 *        live; continued, fatal_report() aborts as without one.
 *
 * CHUNK_BREAK_ON_FAILURE decides: 0, never; 1, always -- without a debugger,
 * SIGTRAP then kills the process, unless the program handles it; anything
 * else, or unset, when os::debugger_attached().
 */
inline void break_on_failure() noexcept
{
    const char* env = std::getenv("CHUNK_BREAK_ON_FAILURE"); // NOLINT(concurrency-mt-unsafe): the reporting thread only
    const bool  forced = env != nullptr && env[0] == '1' && env[1] == '\0';
    if (env != nullptr && env[0] == '0' && env[1] == '\0')
    {
        return;
    }
    if (!forced && !os::debugger_attached())
    {
        return;
    }
    os::write_stderr(forced ? "[shrink_array] CHUNK_BREAK_ON_FAILURE=1: stopping on SIGTRAP; continue to abort\n"
                            : "[shrink_array] debugger attached: stopping on SIGTRAP; continue to abort\n");
    os::debug_break();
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

// The functions below call os::print_backtrace(), which is one function or the
// other depending on CHUNK_HAVE_STACKTRACE (os_diagnostics.h): an inline
// namespace per way, as there, so that a program holding both kinds of
// translation units has two definitions, not one definition twice (ODR). The
// flag above stays shared.
#ifdef CHUNK_HAVE_STACKTRACE
inline namespace with_stacktrace
{
#else
inline namespace with_execinfo
{
#endif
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
        os::park_forever();
    }

    // 1. Location and message, in one write. A template's function name can
    //    run to kilobytes: the block is cut (with "...") past 8 KiB.
    char        block[8192];
    std::size_t len = 0;
    try
    {
        const auto res =
            fmtlib::format_to_n(block, sizeof(block) - 1, "{0}In file '{1}' at line {2}\nInside function: {3}\n{0}{4}",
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
    os::print_backtrace();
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
[[noreturn]] void fatal(std::string_view                                prefix,
                        const std::source_location&                     loc,
                        fmtlib::format_string<detail::FmtArgT<Args>...> fmt,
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
