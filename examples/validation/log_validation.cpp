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

// ============================================================================
// The library's log (fast_allocators/internal/log_core.h), alone: no array,
// no variant.
// ============================================================================
//
//   1. the environment: CHUNK_LOG and CHUNK_LOG_FILE, set before the first
//      message, are read at it -- the levels apply, a variable that is no log
//      setting (FAST_ALLOC_TRACE, CHUNK_LEDGER_REPORT) raises nothing, the file
//      receives the lines, an item not understood is reported there, and a
//      path too long is refused;
//   2. parse_spec: bare levels, channel=level, left to right, spaces, empty
//      items, the items not understood;
//   3. filtering through configure(): what gets through per channel and
//      level, and the arguments of a message filtered out are not evaluated;
//   4. a sink: the records it receives (level, channel, text, line), a sink
//      that logs itself, back to the default sink;
//   5. CHUNK_LOG_FIRST_N and CHUNK_LOG_POW2 count right;
//   6. a message longer than line_max is cut, with "...";
//   7. no allocation on the path of a message (operator new is counted;
//      under TSan, through the sanitizer's malloc hook); a std::complex and a
//      type with no formatter spelled there too, "(re+imi)" and its bytes in
//      hex -- outside the fatal children, where the coverage counts them;
//   8. 8 threads writing to the default sink at once: every line in the file
//      whole, none lost;
//   9. the fatal level, each case in a child (this executable re-run with
//      --fatal K): CHUNK_INVARIANT_FAILED writes its block and the backtrace
//      on stderr, the record reaches CHUNK_LOG_FILE or the program's sink,
//      element values of any type are spelled (a struct member by member,
//      a union as its bytes); 8 threads failing at once
//      give one report; a failure inside the sink still stops;
//      CHUNK_CHECK_FAILED stops a check build and logs an error elsewhere;
//      and fast_allocators' FAST_ALLOC_FATAL gives the same report;
//      CHUNK_BREAK_ON_FAILURE=1 stops the child on SIGTRAP, after the report;
//  10. a value with no formatter (C++26 reflection): a struct -- a base, a
//      named and an anonymous bit-field, a std::complex, a pointer, a nested
//      struct, an array of structs, a private member -- printed member by
//      member, by format_message (the log's stack buffer) and by
//      value_repr() alike; a union, and a struct holding an anonymous union,
//      still as their bytes; a type with its own std::formatter through it;
//      a struct too long for the line cut with "..."; and no allocation.
//  11. the debugger detection of the fatal level (os_diagnostics.h's tracer_pid,
//      is_debugger_name) on fixed texts of /proc/<pid>/status and comm.
//
// With --debugger <gdb> [<strace>] (the test log_break_on_failure), instead:
// the fatal child of check 9 run under gdb stops on SIGTRAP in the fatal
// path, the report written, and continued, aborts; with
// CHUNK_BREAK_ON_FAILURE=0 it only aborts; under strace (which traces the
// process too, but is no debugger) it aborts, with no SIGTRAP. Exit status 77
// (skipped) when gdb cannot be run, and elsewhere than on Linux.
//
// Exit status 0 when every check passes, 1 otherwise.

#include <algorithm>    // std::min (check 9)
#include <array>        // std::array
#include <atomic>       // std::atomic
#include <complex>      // std::complex (checks 7 and 9)
#include <cstdint>      // std::uint32_t, std::int32_t (checks 7, 9, 10)
#include <cstdio>       // std::remove, std::sscanf, std::fflush, std::perror
#include <csignal>      // SIGTRAP, SIGABRT (check 9, --debugger)
#include <print>        // std::println (the children's stdout)
#include <cstdlib>      // std::malloc, std::free, std::abort, std::atexit
#include <cstring>      // std::memcpy
#include <filesystem>   // std::filesystem::temp_directory_path, remove_all (private_temp_dir)
#include <format>       // std::format (the expected address, check 7)
#include <fstream>      // std::ifstream
#include <new>          // std::bad_alloc
#include <string>       // std::string, std::getline
#include <string_view>  // std::string_view
#include <system_error> // std::error_code (private_temp_dir's cleanup)
#include <thread>       // std::thread
#include <utility>      // std::move (run_child)
#include <vector>       // std::vector
#include <stdlib.h>     // setenv, unsetenv, mkdtemp (POSIX: <cstdlib> need not declare them)
#include <unistd.h>     // getpid (the expected expansion of CHUNK_LOG_FILE's %p)

#include "chunk/log.h"                      // shrink_array::logging, CHUNK_LOG
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED, CHUNK_CHECK_FAILED
#include "chunk/print.h"                    // shrink_array::println

#include "validation_process.h" // validation::run_process: the fatal children, without a shell

using shrink_array::println;

namespace logging = shrink_array::logging;
using logging::Channel;
using logging::Level;

// --- Allocation counter (check 7) -------------------------------------------
// TSan's runtime brings its own operator new / operator delete (clang links
// libclang_rt.tsan_cxx.a --whole-archive): replacing them there is a duplicate
// symbol at link time. Under TSan the counter is the sanitizer's malloc hook,
// called for every user allocation, operator new included; elsewhere, the
// replaceable global operator new below. The choice is the file-scope
// definition of operator new itself, hence the preprocessor.
#if defined(__SANITIZE_THREAD__)
    #define LOG_VALIDATION_TSAN 1
#elifdef __has_feature
    #if __has_feature(thread_sanitizer)
        #define LOG_VALIDATION_TSAN 1
    #endif
#endif

namespace
{
std::atomic<long> g_news{0};
thread_local bool g_counting = false;

void count_allocation() noexcept
{
    if (g_counting)
    {
        g_news.fetch_add(1, std::memory_order_relaxed);
    }
}
} // namespace

#ifdef LOG_VALIDATION_TSAN
// Declared here rather than through <sanitizer/allocator_interface.h>, which
// not every toolchain installs (the symbol is in the runtime of both clang and
// GCC).
extern "C" int __sanitizer_install_malloc_and_free_hooks(void (*malloc_hook)(const volatile void*, std::size_t),
                                                         void (*free_hook)(const volatile void*));

namespace
{
void on_malloc(const volatile void* /*p*/, std::size_t /*n*/)
{
    count_allocation();
}

void on_free(const volatile void* /*p*/) {}

// Installed before main; a failure leaves the counter at 0, which check 7's
// first check ("the counter counts") reports.
[[maybe_unused]] const int g_hooks_installed = __sanitizer_install_malloc_and_free_hooks(on_malloc, on_free);
} // namespace
#else
void* operator new(std::size_t size)
{
    count_allocation();
    if (void* ptr = std::malloc(size == 0 ? 1 : size))
    {
        return ptr;
    }
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept
{
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t /*n*/) noexcept
{
    std::free(ptr);
}
#endif

namespace
{

int g_fails = 0;

void check(bool ok, std::string_view what)
{
    if (!ok)
    {
        ++g_fails;
        println("FAIL {}", what);
    }
}

// --- A capturing sink ---------------------------------------------------------
struct Captured
{
    Level       level;
    Channel     channel;
    std::string message;
    unsigned    line;
};

std::vector<Captured> g_captured;

void capture(const logging::Record& record, void* /*user*/) noexcept
{
    // A Sink is noexcept: an allocation failure stops the test with a message
    // rather than escaping into std::terminate.
    try
    {
        g_captured.emplace_back(record.level, record.channel, std::string{record.message}, record.location.line());
    }
    catch (...)
    {
        std::fputs("log_validation: capture: out of memory\n", stderr);
        std::abort();
    }
}

// Preallocated: what check 7's sink writes into, so the sink allocates nothing.
std::array<char, logging::line_max> g_last{};
std::size_t                         g_last_len = 0;

void capture_no_alloc(const logging::Record& record, void* /*user*/) noexcept
{
    g_last_len = record.message.size();
    std::memcpy(g_last.data(), record.message.data(), record.message.size());
}

void logging_sink(const logging::Record& record, void* /*user*/) noexcept
{
    capture(record, nullptr);
    CHUNK_LOG(warn, general, "from inside the sink"); // must reach the default sink, not deadlock
}

std::vector<std::string> read_lines(const std::string& path)
{
    std::vector<std::string> lines;
    std::ifstream            in(path);
    std::string              line;
    while (std::getline(in, line))
    {
        lines.push_back(line);
    }
    return lines;
}

std::string g_log_path; // CHUNK_LOG_FILE, expanded

// --- 1 ----------------------------------------------------------------------
void check_environment()
{
    using enum Channel;
    using enum Level;
    check(logging::enabled(rechunk, debug), "env: CHUNK_LOG rechunk=debug applies");
    check(!logging::enabled(rechunk, trace), "env: rechunk stops at debug");
    check(logging::enabled(pool, warn), "env: the bare level warn applies to pool");
    check(!logging::enabled(pool, info), "env: pool stops at warn");
    check(!logging::enabled(alloc, info), "env: alloc stays at warn (FAST_ALLOC_TRACE=1 is not read)");
    check(!logging::enabled(ledger, info), "env: ledger stays at warn (CHUNK_LEDGER_REPORT=1 is not read)");

    CHUNK_LOG(warn, general, "first line through the default sink");
    const auto lines             = read_lines(g_log_path);
    bool       bad_item_reported = false;
    bool       first_line        = false;
    bool       not_a_setting     = false;
    for (const auto& line : lines)
    {
        not_a_setting |= line.contains("FAST_ALLOC_TRACE") || line.contains("CHUNK_LEDGER_REPORT");
        bad_item_reported |= line.starts_with("[shrink_array][env][W][") && line.contains("\"verbose\"");
        first_line |=
            line.starts_with("[shrink_array][general][W][") && line.ends_with("] first line through the default sink");
    }
    check(bad_item_reported, "env: CHUNK_LOG item \"verbose\" reported in CHUNK_LOG_FILE");
    check(first_line, "env: a message reaches CHUNK_LOG_FILE with its prefix");
    check(!not_a_setting, "env: the variables that are no log setting are not mentioned in CHUNK_LOG_FILE");
}

// --- 2 ----------------------------------------------------------------------
/// @brief @p text as the parser gets CHUNK_LOG: a value known at run time only.
/// @details GCC 16 in C++26 mode folds parse_spec(literal, default_max) -- both
///          arguments constants -- at compile time and gets it wrong
///          ("warn,rechunk=trace" rejects its second item); a run-time spec, a
///          copy of the base, a constexpr evaluation and C++23 mode all read it
///          right. The library parses getenv("CHUNK_LOG"), a run-time value.
[[gnu::noinline]] std::string_view run_time(const char* text) noexcept
{
    return text;
}

void check_parse()
{
    using logging::detail::default_max;
    const auto parse_spec = [](const char* text, const auto& base)
    { return logging::detail::parse_spec(run_time(text), base); };
    constexpr auto ix = [](Channel chan) { return static_cast<std::size_t>(chan); };

    auto spec = parse_spec("", default_max);
    check(spec.n_bad == 0 && spec.max == default_max, "parse: empty spec keeps the base");
    check(default_max[ix(Channel::rechunk)] == Level::info && default_max[ix(Channel::memory)] == Level::warn &&
              default_max[ix(Channel::general)] == Level::warn,
          "default: rechunk at info (the applied re-chunks), every other channel at warn");

    spec = parse_spec("debug", default_max);
    check(spec.max[ix(Channel::env)] == Level::debug && spec.max[ix(Channel::advisor)] == Level::debug,
          "parse: a bare level sets every channel");

    spec = parse_spec("warn,rechunk=trace", default_max);
    check(spec.max[ix(Channel::rechunk)] == Level::trace && spec.max[ix(Channel::pool)] == Level::warn,
          "parse: channel=level after the bare level");

    spec = parse_spec("rechunk=trace,error", default_max);
    check(spec.max[ix(Channel::rechunk)] == Level::error, "parse: left to right, a later bare level wins");

    spec = parse_spec(" info , pool = debug ,, ", default_max);
    check(spec.n_bad == 0 && spec.max[ix(Channel::pool)] == Level::debug && spec.max[ix(Channel::drain)] == Level::info,
          "parse: spaces and empty items");

    spec = parse_spec("off", default_max);
    check(spec.max[ix(Channel::general)] == Level::fatal, "parse: off lets nothing but fatal");

    spec = parse_spec("loud,nochan=debug,pool=loud,fatal,pool=info,a,b,c", default_max);
    check(spec.n_bad == 7 && spec.bad[0] == "loud" && spec.bad[1] == "nochan=debug" && spec.bad[2] == "pool=loud" &&
              spec.bad[3] == "fatal",
          "parse: the items not understood, in order (fatal is not a level CHUNK_LOG sets)");
    check(spec.max[ix(Channel::pool)] == Level::info, "parse: a bad item changes nothing, the good ones apply");
}

// --- 3 ----------------------------------------------------------------------
void check_filter()
{
    using enum Channel;
    using enum Level;
    logging::configure("warn,drain=info");
    check(logging::enabled(drain, info), "filter: drain=info lets info");
    check(!logging::enabled(drain, debug), "filter: drain=info stops debug");
    check(logging::enabled(general, error), "filter: warn lets error");
    check(!logging::enabled(general, info), "filter: warn stops info");

    int        evaluated = 0;
    const auto touch     = [&] { return ++evaluated; };
    CHUNK_LOG(debug, general, "filtered out {}", touch());
    check(evaluated == 0, "filter: the arguments of a message filtered out are not evaluated");
    logging::configure("off");
    CHUNK_LOG(error, general, "filtered out {}", touch());
    check(evaluated == 0, "filter: off stops error");
    logging::configure("warn");
}

// --- 4 ----------------------------------------------------------------------
void check_sink()
{
    g_captured.clear();
    logging::set_sink(capture);
    logging::configure("warn,ompt=debug");
    const unsigned line = __LINE__ + 1;
    CHUNK_LOG(debug, ompt, "value {} and {}", 42, std::string_view{"text"});
    CHUNK_LOG(debug, pool, "filtered out");
    CHUNK_LOG(error, pool, "kept");
    check(g_captured.size() == 2, "sink: two records of three");
    if (g_captured.size() == 2)
    {
        check(g_captured[0].level == Level::debug && g_captured[0].channel == Channel::ompt,
              "sink: level and channel of the record");
        check(g_captured[0].message == "value 42 and text", "sink: the message, formatted, no prefix");
        check(g_captured[0].line == line, "sink: the source location is the caller's");
        check(g_captured[1].level == Level::error && g_captured[1].message == "kept", "sink: second record");
    }

    g_captured.clear();
    logging::set_sink(logging_sink);
    CHUNK_LOG(warn, general, "to a sink that logs");
    check(g_captured.size() == 1, "sink: a sink that logs gets its record once (its own goes to the default)");

    logging::set_sink(nullptr);
    logging::configure("warn");
}

// --- 5 ----------------------------------------------------------------------
void check_rate_limits()
{
    g_captured.clear();
    logging::set_sink(capture);
    for (int i = 0; i < 10; ++i)
    {
        CHUNK_LOG_FIRST_N(3, warn, general, "first-n {}", i);
    }
    check(g_captured.size() == 4, "FIRST_N(3) over 10: 3 messages and the suppression line");
    if (g_captured.size() == 4)
    {
        check(g_captured[2].message == "first-n 2", "FIRST_N: the third message is the third call's");
        check(g_captured[3].message.starts_with("(further messages from ") &&
                  g_captured[3].message.ends_with(" suppressed)"),
              "FIRST_N: the suppression line");
    }

    g_captured.clear();
    for (int i = 1; i <= 100; ++i)
    {
        CHUNK_LOG_POW2(warn, general, "pow2 {}", i);
    }
    check(g_captured.size() == 7, "POW2 over 100: calls 1, 2, 4, 8, 16, 32, 64");
    if (g_captured.size() == 7)
    {
        check(g_captured[6].message == "pow2 64", "POW2: the 7th message is the 64th call's");
    }
    logging::set_sink(nullptr);
}

// --- 6 ----------------------------------------------------------------------
void check_truncation()
{
    g_captured.clear();
    logging::set_sink(capture);
    const std::string big(3 * logging::line_max, 'x');
    CHUNK_LOG(warn, general, "{}", big);
    check(g_captured.size() == 1 && g_captured[0].message.size() == logging::line_max &&
              g_captured[0].message.ends_with("xx..."),
          "truncation: line_max bytes, ending in ...");
    logging::set_sink(nullptr);
}

// --- 7 ----------------------------------------------------------------------
std::vector<int>* g_kept = nullptr; // stored: the counter's own check below cannot be elided

void check_no_allocation()
{
    g_news.store(0);
    g_counting = true;
    g_kept     = new std::vector<int>(100);
    g_counting = false;
    check(g_news.load() == 2, "no allocation: the counter counts (a vector and its buffer)");
    delete g_kept;

    logging::set_sink(capture_no_alloc);
    const double value = 2.5;
    g_news.store(0);
    g_counting = true;
    CHUNK_LOG(warn, general, "no allocation: {} {:.3f} {} {} {}", 123456789L, value, std::string_view{"view"}, &value,
              value);
    CHUNK_LOG(debug, general, "filtered out {}", 1);
    CHUNK_LOG_POW2(warn, general, "pow2 no allocation {}", 1);
    g_counting = false;
    check(g_news.load() == 0, "no allocation on the path of a message");
    check(std::string_view(g_last.data(), g_last_len) == "pow2 no allocation 1", "no allocation: the messages arrived");
    logging::set_sink(nullptr);

    // A pointer to an object is spelled as its address, with no cast at the
    // call; a char pointer stays a string.
    std::array<char, logging::line_max> buf{};
    const int                           number = 3;
    const char* const                   str    = "text";
    const std::size_t                   len    = logging::detail::format_message(buf.data(), "{} {}", &number, str);
    check(std::string_view(buf.data(), len) == std::format("{} text", static_cast<const void*>(&number)),
          "a pointer is spelled as its address, a char pointer as a string");

    // std::complex as "(re+imi)", a type with no formatter as its bytes in
    // memory order (a union: its bytes on every branch), on this path too and
    // still without allocation.
    union Word
    {
        std::uint32_t u;
        float         f;
    };
    const Word word{0x01020304U};
    g_news.store(0);
    g_counting           = true;
    const std::size_t n2 = logging::detail::format_message(
        buf.data(), "complex {} {} bytes {}", std::complex<double>(1.0, -2.0), std::complex<float>(0.5F, 3.0F), word);
    g_counting = false;
    check(std::string_view(buf.data(), n2) == "complex (1-2i) (0.5+3i) bytes 0x04030201",
          "std::complex and a type with no formatter spelled on the message path");
    check(g_news.load() == 0, "no allocation for a std::complex or a type with no formatter");
}

// --- 8 ----------------------------------------------------------------------
void check_threads()
{
    constexpr int n_threads = 8;
    constexpr int n_lines   = 2000;
    logging::configure("warn,general=info");
    {
        std::vector<std::thread> team;
        for (int t = 0; t < n_threads; ++t)
        {
            team.emplace_back(
                [t]
                {
                    for (int i = 0; i < n_lines; ++i)
                    {
                        CHUNK_LOG(info, general, "thread {} line {} {}", t, i, std::string_view{"padding-padding"});
                    }
                });
        }
        for (auto& th : team)
        {
            th.join();
        }
    }
    std::array<int, n_threads> seen{};
    int                        broken = 0;
    for (const auto& line : read_lines(g_log_path))
    {
        if (!line.starts_with("[shrink_array][general][I]["))
        {
            continue;
        }
        int thread  = -1;
        int line_no = -1;
        if (const auto pos = line.find("] thread ");
            pos == std::string::npos ||
            std::sscanf(line.c_str() + pos, "] thread %d line %d", &thread, &line_no) != 2 || thread < 0 ||
            thread >= n_threads || !line.ends_with(" padding-padding"))
        {
            ++broken;
            continue;
        }
        ++seen[static_cast<std::size_t>(thread)];
    }
    check(broken == 0, "threads: every line whole");
    bool all = true;
    for (const int lines_seen : seen)
    {
        all &= (lines_seen == n_lines);
    }
    check(all, "threads: every line of every thread in the file");
    logging::configure("warn");
}

// --- 9 ----------------------------------------------------------------------
struct NoFormatter // an element type with no std::formatter: printed member by member
{
    std::uint32_t a;
    std::uint32_t b;
};

union Word // a union: which member is active is not recorded, printed as its bytes
{
    std::uint32_t u;
    float         f;
};

void fatal_sink(const logging::Record& record, void* /*user*/) noexcept
{
    std::println("SINK {}: {}", logging::name(record.level), record.message);
    std::fflush(stdout);
}

void failing_sink(const logging::Record& record, void* /*user*/) noexcept
{
    CHUNK_INVARIANT_FAILED("failure inside the sink, on \"{}\"", record.message);
}

/// @brief The child of check 9: case @p which, which aborts (or, case 4 in a
///        build that is not a check build, returns).
int run_fatal(int which)
{
    switch (which)
    {
        case 0: // block, backtrace, complex, members and bytes spelled, record in CHUNK_LOG_FILE
            CHUNK_INVARIANT_FAILED("value {} complex {} members {} bytes {}", 7, std::complex<double>(1.0, -2.0),
                                   NoFormatter{1, 2}, Word{0x01020304U});
        case 1: // 8 threads at once: one report
        {
            std::atomic<int>         ready{0};
            std::vector<std::thread> team;
            for (int t = 0; t < 8; ++t)
            {
                team.emplace_back(
                    [&ready, t]
                    {
                        ready.fetch_add(1);
                        while (ready.load() < 8)
                        {
                            // spin until the 8 threads are in
                        }
                        CHUNK_INVARIANT_FAILED("thread {} failed", t);
                    });
            }
            for (auto& th : team)
            {
                th.join();
            }
            return 0;
        }
        case 2: // the record reaches the program's sink
            logging::set_sink(fatal_sink);
            CHUNK_INVARIANT_FAILED("to the sink {}", 42);
        case 3: // a failure inside the sink still stops, without waiting on the sink's lock
            logging::set_sink(failing_sink);
            CHUNK_LOG(warn, general, "trigger");
            return 0;
        case 4: // CHUNK_CHECK_FAILED: stops a check build, logs elsewhere
            CHUNK_CHECK_FAILED(drain, "check failed {}", 5);
            std::println("carried on");
            return 0;
        case 5: // fast_allocators' fatal level: the same report, headed [CRITICAL_FAILURE]
            FAST_ALLOC_FATAL("allocator failure {}", 6);
        default:
            return 2;
    }
}

/// @brief This process's own temporary directory, for the log files and the
///        children's output: made once by mkdtemp() under $TMPDIR (else /tmp),
///        readable by this user only, removed with its content at exit -- not
///        a fixed /tmp/<name>.<pid> that another user of the node could take
///        first. (The grouped harnesses have validation::temp_path(); this
///        program is built on its own.)
const std::string& private_temp_dir()
{
    static const std::string dir = []
    {
        std::string templ = (std::filesystem::temp_directory_path() / "shrink_log_validation.XXXXXX").string();
        if (::mkdtemp(templ.data()) == nullptr)
        {
            std::perror("log_validation: mkdtemp");
            std::abort();
        }
        return templ;
    }();
    static const bool cleanup_registered = []
    {
        std::atexit(
            []
            {
                std::error_code ec; // best effort: a leftover directory is not a failure
                std::filesystem::remove_all(private_temp_dir(), ec);
            });
        return true;
    }();
    (void)cleanup_registered;
    return dir;
}

struct FatalRun
{
    int         status = -1; ///< the shell's: 134 for an abort
    std::string out;         ///< stdout and stderr
    std::string log;         ///< CHUNK_LOG_FILE
};

/// @brief Run the child of case @p which, under @p wrapper (a debugger's
///        argument vector, or nothing) and with the variables @p env in
///        addition: no shell (validation_process.h), no core file, killed
///        after 120 s. CHUNK_BREAK_ON_FAILURE is auto unless @p env sets it:
///        one the user exported does not change the outcome.
FatalRun
run_child(const char* self, int which, const std::vector<std::string>& env = {}, std::vector<std::string> wrapper = {})
{
    const std::string        base = std::format("{}/fatal.{}", private_temp_dir(), which);
    std::vector<std::string> argv = std::move(wrapper);
    argv.insert(argv.end(), {self, "--fatal", std::to_string(which)});
    validation::ProcessOptions opt;
    opt.env = {"CHUNK_LOG=warn", "CHUNK_BREAK_ON_FAILURE=auto", "CHUNK_LOG_FILE=" + base + ".log"};
    opt.env.insert(opt.env.end(), env.begin(), env.end()); // later entries win
    opt.output                            = base + ".out";
    opt.timeout_s                         = 120;
    opt.no_core                           = true;
    const validation::ProcessResult child = validation::run_process(std::move(argv), opt);
    FatalRun                        run;
    run.status = child.shell_status(); // 134 for an abort, as the shell reported it
    run.out    = child.output;
    if (child.timed_out)
    {
        run.out += "[run_child: killed after 120 s]\n";
    }
    for (const auto& line : read_lines(base + ".log"))
    {
        run.log += line + "\n";
    }
    std::remove((base + ".log").c_str());
    return run;
}

std::size_t count(const std::string& text, std::string_view what)
{
    std::size_t occurrences = 0;
    for (std::size_t pos = text.find(what); pos != std::string::npos; pos = text.find(what, pos + what.size()))
    {
        ++occurrences;
    }
    return occurrences;
}

void check_fatal(const char* self)
{
    constexpr int abort_status = 134; // 128 + SIGABRT, as the shell reports it

    auto run = run_child(self, 0);
    check(run.status == abort_status, "fatal: CHUNK_INVARIANT_FAILED aborts");
    check(count(run.out, "In file '") == 1 && run.out.contains("Inside function: "), "fatal: location block on stderr");
#if FAST_ALLOC_LOG_HAS_REFLECTION
    constexpr std::string_view spelled = "value 7 complex (1-2i) members {a: 1, b: 2} bytes 0x04030201";
#else
    constexpr std::string_view spelled = "value 7 complex (1-2i) members 0x0100000002000000 bytes 0x04030201";
#endif
    check(run.out.contains(spelled), "fatal: int, std::complex, a struct and a union with no formatter spelled");
    check(run.out.contains("--- Execution Backtrace ---"), "fatal: backtrace on stderr");
    check(run.log.contains("[shrink_array][general][F][") && run.log.contains("] value 7 complex"),
          "fatal: the record reaches CHUNK_LOG_FILE");
    if (g_fails != 0)
    {
        println("---- child 0 output ----\n{}---- log ----\n{}------------------------", run.out, run.log);
    }

    run = run_child(self, 1);
    check(run.status == abort_status && count(run.out, "In file '") == 1 &&
              count(run.out, "--- Execution Backtrace ---") == 1,
          "fatal: 8 threads failing at once give one report");

    run = run_child(self, 2);
    check(run.status == abort_status && run.out.contains("SINK fatal: to the sink 42") &&
              run.out.contains("--- Execution Backtrace ---"),
          "fatal: the record reaches the program's sink, after the block");

    // The first record the sink sees is the report of the item "verbose", written while the
    // configuration is read: the failure must not wait on that read.
    run = run_child(self, 3, {"CHUNK_LOG=warn, verbose"});
    check(run.status == abort_status && run.out.contains("failure inside the sink, on \"") &&
              run.out.contains("verbose") && !run.out.contains("on \"trigger\""),
          "fatal: a failure inside the sink stops, even during the configuration (no deadlock: timeout 120 s)");

    run = run_child(self, 5);
    check(run.status == abort_status && run.out.contains("[CRITICAL_FAILURE] allocator failure 6") &&
              run.out.contains("--- Execution Backtrace ---") && run.log.contains("[shrink_array][general][F]["),
          "FAST_ALLOC_FATAL: the same fatal report (block, backtrace, CHUNK_LOG_FILE)");

    // Forced on, without a debugger: the report, the line that says why, then
    // SIGTRAP, which nothing handles, kills the child (128 + SIGTRAP).
    run = run_child(self, 0, {"CHUNK_BREAK_ON_FAILURE=1"});
    check(run.status == 128 + SIGTRAP && run.out.contains("--- Execution Backtrace ---") &&
              run.out.contains("CHUNK_BREAK_ON_FAILURE=1: stopping on SIGTRAP") &&
              run.out.find("--- Execution Backtrace ---") < run.out.find("stopping on SIGTRAP"),
          "fatal: CHUNK_BREAK_ON_FAILURE=1 stops on SIGTRAP, after the report");
    check(!run_child(self, 5).out.contains("stopping on SIGTRAP"), "fatal: no stop without a debugger (auto)");

    run = run_child(self, 4);
    if constexpr (shrink_array::build_config::any_check)
    {
        check(run.status == abort_status && run.out.contains("[drain] check failed 5") &&
                  !run.out.contains("carried on"),
              "CHUNK_CHECK_FAILED stops a check build");
    }
    else
    {
        check(run.status == 0 && run.log.contains("[shrink_array][drain][E][") &&
                  run.log.contains("] check failed 5") && run.out.contains("carried on"),
              "CHUNK_CHECK_FAILED logs an error and carries on outside a check build");
    }
}

// --- 10 ---------------------------------------------------------------------
struct Tagged // a base: its members come first, inline
{
    int id;
};

struct Point
{
    double x;
    double y;
};

class Cell : public Tagged
{
  public:
    unsigned flag : 3;
    unsigned : 5; // no name: skipped
    std::complex<double> z;
    const int*           where;
    Point                at;
    Point                corners[2];

    explicit Cell(const int* where_) : Tagged{4}, flag{5}, z{1.0, -2.0}, where{where_}, at{0.5, -3.0}, corners{}
    {
        corners[1] = Point{1.0, 2.0};
    }

  private:
    int secret = 9;
};

struct WithUnion // an anonymous union among the members: the whole struct as its bytes
{
    std::int32_t kind;
    union
    {
        std::int32_t i;
        float        f;
    };
};

struct Empty
{
};

struct Celsius // a std::formatter of its own: used, not the members
{
    double deg;
};

struct Wide // longer than a line: cut
{
    std::array<Point, 100> pts{};
};

} // namespace

template <>
struct std::formatter<Celsius, char>
{
    constexpr auto parse(std::format_parse_context& ctx)
    {
        return ctx.begin();
    }

    auto format(const Celsius& temp, std::format_context& ctx) const
    {
        return std::format_to(ctx.out(), "{} C", temp.deg);
    }
};

namespace
{
std::string_view format_line(std::array<char, logging::line_max>& buf, const auto& value)
{
    return {buf.data(), logging::detail::format_message(buf.data(), "{}", value)};
}

void check_members()
{
    std::array<char, logging::line_max> buf{};

    // The union and the struct holding one: their bytes, with or without reflection.
    check(format_line(buf, Word{0x01020304U}) == "0x04030201", "members: a union as its bytes");
    WithUnion with_union{};
    with_union.kind = 1;
    with_union.i    = 2;
    check(format_line(buf, with_union) == "0x0100000002000000",
          "members: a struct with an anonymous union as its bytes");
    check(format_line(buf, Celsius{21.5}) == "21.5 C", "members: a type's own std::formatter comes first");

#if FAST_ALLOC_LOG_HAS_REFLECTION
    const int              target = 0;
    const Cell             cell(&target);
    const std::string      expected = std::format("{{id: 4, flag: 5, z: (1-2i), where: {}, at: {{x: 0.5, y: -3}}, "
                                                  "corners: [{{x: 0, y: 0}}, {{x: 1, y: 2}}], secret: 9}}",
                                                  static_cast<const void*>(&target));
    const std::string_view line     = format_line(buf, cell);
    check(line == expected, "members: a struct member by member on the log's path");
    check(shrink_array::value_repr(cell) == expected, "members: value_repr spells it the same");
    check(format_line(buf, Empty{}) == "{}", "members: an empty struct");

    const Wide             wide{};
    const std::string_view cut = format_line(buf, wide);
    check(cut.size() == logging::line_max && cut.starts_with("{pts: [{x: 0, y: 0}, ") && cut.ends_with("..."),
          "members: a struct longer than the line is cut, line_max bytes ending in ...");

    g_news.store(0);
    g_counting           = true;
    const std::size_t n1 = logging::detail::format_message(buf.data(), "cell {} wide {}", cell, wide);
    const std::size_t n2 = logging::detail::format_message(buf.data(), "{} {}", cell, with_union);
    g_counting           = false;
    check(g_news.load() == 0 && n1 == logging::line_max && n2 > 0,
          "members: no allocation on the log's path for a struct printed member by member");
#endif
}

// --- 11. The debugger detection ---------------------------------------------

void check_debugger_detection()
{
    namespace fd = fast_alloc::os::detail;
    static_assert(fd::tracer_pid("Name:\tgdb\nState:\tS (sleeping)\nTracerPid:\t4242\nUid:\t1\n") == 4242);
    constexpr std::string_view untraced = "Name:\tlog_validation\nUmask:\t0022\nPPid:\t12\nTracerPid:\t0\nUid:\t1\n";
    check(fd::tracer_pid(untraced) == 0, "detection: TracerPid 0, no tracer");
    check(fd::tracer_pid("Name:\tx\nPPid:\t1\nTracerPid:  77") == 77, "detection: spaces, last line with no newline");
    check(fd::tracer_pid("Name:\tx\nPPid:\t1\n") == 0, "detection: no TracerPid line (other kernel, cut buffer)");
    check(fd::tracer_pid("TracerPid:\t9\nTracerPid:\t0\n") == 0,
          "detection: a process named \"TracerPid:\" is not its own tracer");
    check(fd::tracer_pid("") == 0, "detection: an empty read");
    check(fd::is_debugger_name("gdb\n") && fd::is_debugger_name("cuda-gdb\n") && fd::is_debugger_name("gdbserver\n") &&
              fd::is_debugger_name("lldb\n") && fd::is_debugger_name("lldb-server\n") && fd::is_debugger_name("gdb"),
          "detection: gdb, cuda-gdb, gdbserver, lldb, lldb-server are debuggers");
    check(
        !fd::is_debugger_name("strace\n") && !fd::is_debugger_name("ltrace\n") && !fd::is_debugger_name("perf\n") &&
            !fd::is_debugger_name("rr\n") && !fd::is_debugger_name("tvdsvr\n") &&
            !fd::is_debugger_name("tvdsvrmain\n") && !fd::is_debugger_name("totalview\n") &&
            !fd::is_debugger_name("forge-backend\n") && !fd::is_debugger_name("gdb-wrapper\n") &&
            !fd::is_debugger_name(""),
        "detection: strace, ltrace, perf, rr, TotalView, DDT, a name merely starting with gdb, an empty read are not");
#if defined(__linux__)
    // This process's own file, read as the fatal path reads it: TracerPid is
    // in it, and with no tracer (ctest's case), no debugger is seen.
    char              status[4096];
    const std::size_t len = fd::read_small_file("/proc/self/status", status, sizeof(status));
    check(len > 0 && std::string_view(status, len).contains("\nTracerPid:"),
          "detection: /proc/self/status read, with its TracerPid line");
    check(fd::tracer_pid(std::string_view(status, len)) != 0 || !fast_alloc::os::debugger_attached(),
          "detection: untraced, no debugger");
#endif
}

// --- With --debugger: the fatal child under gdb and strace --------------------

/// @brief True when @p a is found in @p text before @p b (both found).
bool before(const std::string& text, std::string_view a, std::string_view b)
{
    const auto pa = text.find(a);
    const auto pb = text.find(b);
    return pa != std::string::npos && pb != std::string::npos && pa < pb;
}

/// @brief @p gdb starts and exits cleanly (`gdb -nx -batch -ex quit`).
bool gdb_runs(std::string_view gdb)
{
    validation::ProcessOptions opt;
    opt.output = private_temp_dir() + "/gdb_probe.out"; // read back and removed by run_process
    return validation::run_process({std::string(gdb), "-nx", "-batch", "-ex", "quit"}, opt).ok();
}

int check_debuggers(const char* self, std::string_view gdb, std::string_view strace)
{
    // The detection is Linux's (TracerPid): elsewhere, no stop to look for.
    constexpr bool linux_proc =
#if defined(__linux__)
        true;
#else
        false;
#endif
    if (!linux_proc || gdb.empty() || // NOSONAR(cpp:S6004): linux_proc is set by #if
        !gdb_runs(gdb))
    {
        println("SKIP: not Linux, or no gdb to run");
        return 77;
    }
    // run, then the frames at the stop, then continue: the abort.
    const std::vector<std::string> wrapper{std::string(gdb), "-nx", "-batch", "-ex",   "run", "-ex", "bt", "-ex",
                                           "continue",       "-ex", "kill",   "--args"};

    auto run = run_child(self, 0, {}, wrapper);
    check(before(run.out, "--- Execution Backtrace ---", "debugger attached: stopping on SIGTRAP") &&
              before(run.out, "debugger attached: stopping on SIGTRAP", "received signal SIGTRAP"),
          "gdb: the report written, the line, then the stop on SIGTRAP");
    const auto trap  = run.out.find("received signal SIGTRAP");
    const auto abort = run.out.find("received signal SIGABRT");
    const auto frame = std::min({run.out.find("break_on_failure", trap), run.out.find("fatal_report", trap),
                                 run.out.find("invariant_failed", trap)});
    check(trap != std::string::npos && frame < abort, "gdb: a frame of the fatal path in the backtrace at the stop");
    check(trap != std::string::npos && abort != std::string::npos && trap < abort, "gdb: continued, it aborts");
    if (g_fails != 0)
    {
        println("---- gdb output ----\n{}--------------------", run.out);
    }

    run = run_child(self, 0, {"CHUNK_BREAK_ON_FAILURE=0"}, wrapper);
    check(!run.out.contains("SIGTRAP") && run.out.contains("received signal SIGABRT") &&
              run.out.contains("--- Execution Backtrace ---"),
          "gdb, CHUNK_BREAK_ON_FAILURE=0: no stop, the abort");

    if (!strace.empty())
    {
        // strace -f exits as its tracee did: 134 for the abort, 133 for a SIGTRAP.
        run = run_child(self, 0, {}, {std::string(strace), "-f", "-o", "/dev/null"});
        check(run.status == 128 + SIGABRT && !run.out.contains("stopping on SIGTRAP"),
              "strace: traced but no debugger, the abort and no SIGTRAP");
    }
    else
    {
        println("no strace: its check is skipped");
    }
    println("{}", g_fails == 0 ? "PASS" : "FAILED");
    return g_fails == 0 ? 0 : 1;
}

/// Check 1, a CHUNK_LOG_FILE too long for the path buffer: refused with a
/// warning, not opened under a cut name. Last: it reads the environment again.
void check_long_path()
{
    // Its first 4071 characters name a file that can be created: "/./././...".
    std::string path = private_temp_dir();
    while (path.size() < 4060)
    {
        path += "/.";
    }
    path += "/cut_";
    path.append(200, 'x');
    setenv("CHUNK_LOG_FILE", path.c_str(), 1);
    g_captured.clear();
    logging::set_sink(capture);
    logging::detail::read_environment();
    logging::set_sink(nullptr);
    bool refused = false;
    for (const auto& record : g_captured)
    {
        refused |= record.channel == Channel::env && record.message.contains("CHUNK_LOG_FILE") &&
                   record.message.contains("too long");
    }
    check(refused, "env: a CHUNK_LOG_FILE too long is reported");
    bool cut = false;
    for (const auto& entry : std::filesystem::directory_iterator(private_temp_dir()))
    {
        cut |= entry.path().filename().string().starts_with("cut_");
    }
    check(!cut, "env: no file is opened under the cut name");
}

} // namespace

int main(int argc, char** argv)
{
    if (argc > 2 && std::string_view(argv[1]) == "--fatal")
    {
        return run_fatal(std::atoi(argv[2]));
    }
    if (argc > 1 && std::string_view(argv[1]) == "--debugger")
    {
        return check_debuggers(argv[0], argc > 2 ? argv[2] : "", argc > 3 ? argv[3] : "");
    }

    // Before the first message: the configuration is read at it.
    g_log_path = std::format("{}/shrink_log_validation.{}.log", private_temp_dir(), ::getpid());
    std::remove(g_log_path.c_str());
    setenv("CHUNK_LOG", "warn, rechunk=debug, verbose", 1);
    setenv("FAST_ALLOC_TRACE", "1", 1);    // not a log setting: must raise nothing
    setenv("CHUNK_LEDGER_REPORT", "1", 1); // the same
    setenv("CHUNK_LOG_FILE", (private_temp_dir() + "/shrink_log_validation.%p.log").c_str(), 1); // %p: g_log_path

    check_environment();
    check_parse();
    check_filter();
    check_sink();
    check_rate_limits();
    check_truncation();
    check_no_allocation();
    check_threads();
    check_fatal(argv[0]);
    check_members();
    check_debugger_detection();
    check_long_path();

    std::remove(g_log_path.c_str());
    println("{}", g_fails == 0 ? "PASS" : "FAILED");
    return g_fails == 0 ? 0 : 1;
}
