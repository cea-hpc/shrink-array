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
// A child process for the validation harnesses, without a shell.
// ============================================================================
//
// Several harnesses check a failure that ends the process (an invariant that
// aborts, a refused team): they run themselves again as a child and read its
// exit status and output. run_process() takes the argument vector as is and
// starts it with posix_spawn() (Windows: CreateProcess()). Not std::system(): a shell would read a quote,
// a `$` or a space of a temporary directory or an executable path as syntax.
//
// Header-only: log_validation and slab_meta_validation, built on their own (not
// with validation_driver.cpp), call it directly, the grouped harnesses through
// validation::run_self() (validation_harness.h).
// ============================================================================

#pragma once

#include <cerrno>      // EINTR
#include <chrono>      // std::chrono::steady_clock, milliseconds (the timeout)
#include <csignal>     // SIGKILL, kill
#include <cstdio>      // std::fopen, std::fread, std::fclose, std::remove
#include <cstring>     // std::strerror
#include <string>      // std::string
#include <string_view> // std::string_view
#include <thread>      // std::this_thread::sleep_for (the timeout's poll)
#include <vector>      // std::vector (argv, envp)
#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h> // CreateProcess, the job object
#else
    #include <fcntl.h>        // O_WRONLY, O_CREAT, O_TRUNC
    #include <spawn.h>        // posix_spawn, posix_spawnp, file actions, attributes
    #include <sys/resource.h> // getrlimit, setrlimit, RLIMIT_CORE
    #include <sys/wait.h>     // waitpid, WIFEXITED, WEXITSTATUS, WIFSIGNALED, WTERMSIG, WNOHANG
    #include <unistd.h>       // environ, pid_t

extern char** environ; // POSIX: the process environment (unistd.h declares it under _GNU_SOURCE only)
#endif

namespace validation
{

/// @brief How run_process() starts the child.
struct ProcessOptions
{
    /// `NAME=value` entries, added to this process's environment; an entry
    /// replaces a variable of the same name, and a later entry an earlier one.
    std::vector<std::string> env;
    /// File that receives the child's stdout and stderr (created 0600,
    /// truncated); read into ProcessResult::output and removed afterwards.
    /// Empty: the child writes to this process's streams.
    std::string output;
    /// Seconds before the child's process group is killed (SIGKILL); 0: no
    /// limit. With a limit the child leads a process group of its own, so that
    /// a wrapper's tracee (gdb, strace) goes with it.
    int timeout_s = 0;
    /// The child may not write a core file (RLIMIT_CORE 0).
    bool no_core = false;
};

/// @brief How the child ended.
struct ProcessResult
{
    bool        started   = false; ///< posix_spawn succeeded
    bool        exited    = false; ///< ended by exit(): code is meaningful
    bool        timed_out = false; ///< killed by run_process() at timeout_s
    int         code      = -1;    ///< exit status, when exited
    int         signal    = 0;     ///< the signal that ended it, when not exited
    std::string output;            ///< stdout + stderr (ProcessOptions::output), or why it did not start

    /// @brief Exited with status 0.
    [[nodiscard]] bool ok() const noexcept
    {
        return started && exited && code == 0;
    }
    /// @brief Ran, and did not end with status 0: an error status or a signal.
    [[nodiscard]] bool stopped() const noexcept
    {
        return started && !ok();
    }
    /// @brief The status as a shell reports it: the exit status, or 128 + the
    ///        signal (134 for an abort); -1 when the child did not start.
    [[nodiscard]] int shell_status() const noexcept
    {
        return !started ? -1 : (exited ? code : 128 + signal);
    }
};

namespace process_detail
{

/// @brief `NAME` of a `NAME=value` entry.
inline std::string_view env_name(std::string_view entry) noexcept
{
    return entry.substr(0, entry.find('='));
}

/// @brief This process's environment, then @p extra: an entry of @p extra
///        replaces any earlier one of the same name.
inline std::vector<std::string> merged_environment(const std::vector<std::string>& extra)
{
    std::vector<std::string> env;
    const auto               put = [&env](std::string_view entry)
    {
        const std::string_view name = env_name(entry);
        std::erase_if(env, [name](const std::string& e) { return env_name(e) == name; });
        env.emplace_back(entry);
    };
#ifdef _WIN32
    char** const environ_now = _environ;
#else
    char** const environ_now = environ;
#endif
    for (char** e = environ_now; e != nullptr && *e != nullptr; ++e)
    {
        put(*e);
    }
    for (const std::string& entry : extra)
    {
        put(entry);
    }
    return env;
}

/// @brief The NULL-terminated char* view of @p strings (which must outlive it).
inline std::vector<char*> c_array(std::vector<std::string>& strings)
{
    std::vector<char*> out;
    out.reserve(strings.size() + 1);
    for (std::string& s : strings)
    {
        out.push_back(s.data());
    }
    out.push_back(nullptr);
    return out;
}

/// @brief The content of @p path (empty when it cannot be read).
inline std::string read_file(const std::string& path)
{
    std::string out;
    if (FILE* file = std::fopen(path.c_str(), "r"))
    {
        char buf[4096];
        for (std::size_t n = 0; (n = std::fread(buf, 1, sizeof buf, file)) > 0;)
        {
            out.append(buf, n);
        }
        std::fclose(file);
    }
    return out;
}

#ifndef _WIN32
/// @brief waitpid() through EINTR.
inline pid_t wait_for(pid_t pid, int* status, int flags) noexcept
{
    pid_t r = -1;
    do
    {
        r = ::waitpid(pid, status, flags);
    } while (r == -1 && errno == EINTR);
    return r;
}
#else
/// @brief @p arg quoted as the C runtime of the child takes it apart again
///        (backslashes count only before a quote).
inline std::string quoted(const std::string& arg)
{
    std::string out     = "\"";
    std::size_t slashes = 0;
    for (const char c : arg)
    {
        if (c == '\\')
        {
            ++slashes;
            continue;
        }
        out.append(c == '"' ? (2 * slashes) + 1 : slashes, '\\');
        slashes = 0;
        out.push_back(c);
    }
    out.append(2 * slashes, '\\');
    out.push_back('"');
    return out;
}

/// @brief The signal a POSIX system would report for the exit code @p code of a
///        crash; 0 for an ordinary exit. abort() exits with 3, or as a fail-fast
///        exception when the error reports are on.
inline int signal_of(DWORD code) noexcept
{
    constexpr DWORD aborted          = 3;
    constexpr DWORD fail_fast        = 0xC0000409;
    constexpr DWORD access_violation = 0xC0000005;
    constexpr DWORD first_error      = 0xC0000000;
    if (code == aborted || code == fail_fast)
    {
        return SIGABRT;
    }
    if (code == access_violation)
    {
        return SIGSEGV;
    }
    return code >= first_error ? SIGILL : 0;
}
#endif

} // namespace process_detail

#ifdef _WIN32
/// @brief Run @p argv (argv[0] is the program: looked up in PATH when it holds
///        no separator) and wait for it. No shell.
inline ProcessResult run_process(std::vector<std::string> argv, const ProcessOptions& opt = {})
{
    ProcessResult res;
    if (argv.empty())
    {
        res.output = "run_process: empty argv";
        return res;
    }
    std::string command;
    for (const std::string& arg : argv)
    {
        command += (command.empty() ? "" : " ") + process_detail::quoted(arg);
    }
    std::string environment; // NUL-separated, ended by an empty entry
    for (const std::string& entry : process_detail::merged_environment(opt.env))
    {
        environment.append(entry).push_back('\0');
    }
    environment.push_back('\0');

    STARTUPINFOA start{};
    start.cb    = sizeof(start);
    HANDLE file = INVALID_HANDLE_VALUE;
    if (!opt.output.empty())
    {
        SECURITY_ATTRIBUTES inherited{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        file             = ::CreateFileA(opt.output.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherited, CREATE_ALWAYS,
                                         FILE_ATTRIBUTE_NORMAL, nullptr);
        start.dwFlags    = STARTF_USESTDHANDLES;
        start.hStdInput  = ::GetStdHandle(STD_INPUT_HANDLE);
        start.hStdOutput = file;
        start.hStdError  = file;
    }
    // The job: the child's own children go with it at the timeout.
    HANDLE const        job = ::CreateJobObjectA(nullptr, nullptr);
    PROCESS_INFORMATION process{};
    const BOOL          created = ::CreateProcessA(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED,
                                                   environment.data(), nullptr, &start, &process);
    const DWORD         error   = ::GetLastError();
    if (file != INVALID_HANDLE_VALUE)
    {
        ::CloseHandle(file);
    }
    if (created == 0)
    {
        ::CloseHandle(job);
        res.output = "run_process: cannot start " + argv[0] + ": error " + std::to_string(error) + "\n";
        if (!opt.output.empty())
        {
            std::remove(opt.output.c_str());
        }
        return res;
    }
    res.started = true;
    ::AssignProcessToJobObject(job, process.hProcess);
    ::ResumeThread(process.hThread);

    const DWORD limit_ms = opt.timeout_s > 0 ? static_cast<DWORD>(opt.timeout_s) * 1000 : INFINITE;
    if (::WaitForSingleObject(process.hProcess, limit_ms) == WAIT_TIMEOUT)
    {
        ::TerminateJobObject(job, 1);
        ::WaitForSingleObject(process.hProcess, INFINITE);
        res.timed_out = true;
    }
    DWORD code = 0;
    ::GetExitCodeProcess(process.hProcess, &code);
    ::CloseHandle(process.hThread);
    ::CloseHandle(process.hProcess);
    ::CloseHandle(job);
    res.signal = process_detail::signal_of(code);
    res.exited = !res.timed_out && res.signal == 0;
    if (res.exited)
    {
        res.code = static_cast<int>(code);
    }
    if (!opt.output.empty())
    {
        res.output = process_detail::read_file(opt.output);
        std::remove(opt.output.c_str());
    }
    return res;
}
#else
/// @brief Run @p argv (argv[0] is the program: looked up in PATH when it holds
///        no '/') and wait for it. No shell: every element reaches the child
///        as one argument, verbatim.
/// @note RLIMIT_CORE is lowered in this process for the duration of the
///       spawn when ProcessOptions::no_core is set (posix_spawn has no
///       attribute for it): a core of this process in that window would be
///       lost, nothing else.
inline ProcessResult run_process(std::vector<std::string> argv, const ProcessOptions& opt = {})
{
    ProcessResult res;
    if (argv.empty())
    {
        res.output = "run_process: empty argv";
        return res;
    }
    std::vector<std::string> env      = process_detail::merged_environment(opt.env);
    std::vector<char*>       argv_c   = process_detail::c_array(argv);
    std::vector<char*>       envp_c   = process_detail::c_array(env);
    const bool               use_path = argv[0].find('/') == std::string::npos;

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (!opt.output.empty())
    {
        posix_spawn_file_actions_addopen(&actions, 1, opt.output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        posix_spawn_file_actions_adddup2(&actions, 1, 2);
    }
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    if (opt.timeout_s > 0)
    {
        posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
        posix_spawnattr_setpgroup(&attr, 0); // the child leads a group: kill(-pid) reaches its tracee too
    }

    rlimit     saved_core{};
    const bool lower_core = opt.no_core && ::getrlimit(RLIMIT_CORE, &saved_core) == 0;
    if (lower_core)
    {
        rlimit none   = saved_core;
        none.rlim_cur = 0;
        ::setrlimit(RLIMIT_CORE, &none);
    }
    pid_t     pid = -1;
    const int err = use_path ? ::posix_spawnp(&pid, argv_c[0], &actions, &attr, argv_c.data(), envp_c.data())
                             : ::posix_spawn(&pid, argv_c[0], &actions, &attr, argv_c.data(), envp_c.data());
    if (lower_core)
    {
        ::setrlimit(RLIMIT_CORE, &saved_core);
    }
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&actions);
    if (err != 0)
    {
        res.output = "run_process: cannot start " + argv[0] + ": " + std::strerror(err) + "\n";
        if (!opt.output.empty())
        {
            std::remove(opt.output.c_str());
        }
        return res;
    }
    res.started = true;

    int status = 0;
    if (opt.timeout_s > 0)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(opt.timeout_s);
        while (process_detail::wait_for(pid, &status, WNOHANG) == 0)
        {
            if (std::chrono::steady_clock::now() >= deadline)
            {
                ::kill(-pid, SIGKILL);
                process_detail::wait_for(pid, &status, 0);
                res.timed_out = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    else
    {
        process_detail::wait_for(pid, &status, 0);
    }
    if (WIFEXITED(status))
    {
        res.exited = true;
        res.code   = WEXITSTATUS(status);
    }
    else if (WIFSIGNALED(status))
    {
        res.signal = WTERMSIG(status);
    }
    if (!opt.output.empty())
    {
        res.output = process_detail::read_file(opt.output);
        std::remove(opt.output.c_str());
    }
    return res;
}
#endif

} // namespace validation
