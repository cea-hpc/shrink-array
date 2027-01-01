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
// The main() of a grouped validation executable (see validation_harness.h).
// ============================================================================
//
// The harnesses of the executable are listed by VALIDATION_HARNESS_LIST, a
// header CMake writes per target, one VALIDATION_HARNESS(name) line each. The
// first argument names the one to run; the rest is its own command line.
// With a single harness (CHUNK_VALIDATION_UNITY=OFF: one executable per
// harness) the name may be left out.
// ============================================================================

#include <cstdio>       // std::fprintf, std::perror, stderr
#include <cstdlib>      // std::getenv, std::atexit, std::abort, std::strtoul, mkdtemp (POSIX)
#include <cstring>      // std::strcmp
#include <filesystem>   // std::filesystem::temp_directory_path, remove_all (temp_path)
#include <iterator>     // std::size
#include <format>       // std::format (the child logs' names)
#include <string>       // std::string, std::to_string (run_self, temp_path)
#include <system_error> // std::error_code (temp_path's cleanup)
#include <utility>      // std::move (run_self)
#include <vector>       // std::vector (run_self's argv)

#ifdef __linux__
    #include <sys/prctl.h> // prctl(PR_SET_DUMPABLE)
#endif

#include "chunk/internal/test_hooks.h" // the `stress` tests' hook rates (stress_hooks_from_env)
#include "validation_harness.h"        // validation::run_self, temp_path (defined here)


#define VALIDATION_HARNESS(name)    \
    namespace validation::name      \
    {                               \
    int run(int argc, char** argv); \
    }
#include VALIDATION_HARNESS_LIST // one VALIDATION_HARNESS(name) per harness: declares its run()
#undef VALIDATION_HARNESS

namespace
{

struct Harness
{
    const char* name;
    int (*run)(int, char**);
};

const Harness harness_table[] = {
#define VALIDATION_HARNESS(name) {#name, &validation::name::run},
#include VALIDATION_HARNESS_LIST // one VALIDATION_HARNESS(name) per harness: its table entry
#undef VALIDATION_HARNESS
};
constexpr int n_harnesses = static_cast<int>(std::size(harness_table));

const char* g_running = nullptr; // the harness name given on the command line, if any

/// @brief The `stress` tests (examples/validation/CMakeLists.txt): the test hooks'
///        rates from the environment, so that any harness runs its writes through
///        the deferred path (CHUNK_TEST_FORCE_DEFER_EVERY) and its compression
///        starts through the give-up (CHUNK_TEST_START_GIVEUP_EVERY) at a rate a
///        test machine's thread count never reaches. A harness that sets a hook
///        itself overrides the rate. Prints at exit how often each one fired.
void stress_hooks_from_env()
{
    namespace hooks = shrink_array::test_hooks;
    if constexpr (hooks::compiled || hooks::force_defer_compiled)
    {
        // Unset: the build's own rate stays (CHUNK_FORCE_DEFER_EVERY). 0: off, in such a build too.
        const auto set_rate = [](unsigned& hook, const char* name)
        {
            const char* value = std::getenv(name); // NOLINT(concurrency-mt-unsafe): main(), before any thread
            if (value == nullptr)
            {
                return false;
            }
            hook = static_cast<unsigned>(std::strtoul(value, nullptr, 10));
            return hook != 0;
        };
        if (const bool defer = set_rate(hooks::force_defer_every, "CHUNK_TEST_FORCE_DEFER_EVERY"),
            giveup           = set_rate(hooks::start_giveup_every, "CHUNK_TEST_START_GIVEUP_EVERY");
            !defer && !giveup)
        {
            return;
        }
        std::atexit(
            []
            {
                std::fprintf(stderr, "[stress] forced deferrals %llu, forced start() give-ups %llu\n",
                             static_cast<unsigned long long>(hooks::forced_deferrals.load()),
                             static_cast<unsigned long long>(hooks::forced_start_giveups.load()));
            });
    }
}

} // namespace

validation::ProcessResult
validation::run_self(const char* argv0, const std::vector<std::string>& args, ProcessOptions opt)
{
    std::vector<std::string> argv{argv0};
    if (g_running != nullptr)
    {
        argv.emplace_back(g_running);
    }
    argv.insert(argv.end(), args.begin(), args.end());
    // CHUNK_VALIDATION_CHILD=1: main() makes the child non-dumpable (see there).
    opt.env.emplace_back("CHUNK_VALIDATION_CHILD=1");
    if (opt.output.empty())
    {
        static int n_children = 0; // the harnesses run their children one at a time, from the main thread
        opt.output            = temp_path(std::format("child.{}.log", ++n_children));
    }
    return run_process(std::move(argv), opt);
}

namespace
{
std::string g_temp_dir; // temp_path()'s directory, removed at exit
} // namespace

std::string validation::temp_path(const std::string& name)
{
    if (g_temp_dir.empty())
    {
#ifdef _WIN32
        // No mkdtemp(): the process id makes the name ours, create_directory() says so.
        const std::filesystem::path base = std::filesystem::temp_directory_path();
        std::string                 dir;
        for (int i = 0; dir.empty(); ++i)
        {
            const auto candidate = base / std::format("shrink_validation.{}.{}", ::GetCurrentProcessId(), i);
            if (std::filesystem::create_directory(candidate))
            {
                dir = candidate.generic_string();
            }
        }
#else
        std::string dir = (std::filesystem::temp_directory_path() / "shrink_validation.XXXXXX").string();
        if (::mkdtemp(dir.data()) == nullptr)
        {
            std::perror("validation: mkdtemp");
            std::abort();
        }
#endif
        g_temp_dir = dir;
        std::atexit(
            []
            {
                std::error_code ec; // best effort: a leftover directory is not a failure
                std::filesystem::remove_all(g_temp_dir, ec);
            });
    }
    return g_temp_dir + "/" + name;
}

int main(int argc, char** argv)
{
#ifdef __linux__
    // Most children run through run_self() abort on purpose, dozens in a row for
    // stale_proxy_validation. Dumpable, each abort is a core dump: under WSL, some
    // 300 MB apiece in Windows' %TEMP%\wsl-crashes, for an executable whose arenas
    // reserve that much address space. A non-dumpable process writes no core.
    if (std::getenv("CHUNK_VALIDATION_CHILD") != nullptr)
    {
        prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
    }
#endif
#ifdef _WIN32
    // The same children: no dialog box and no error report for an abort or a crash.
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    ::SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    stress_hooks_from_env();
    if (argc > 1)
    {
        for (const Harness& harness : harness_table)
        {
            if (std::strcmp(argv[1], harness.name) == 0)
            {
                g_running = harness.name;
                argv[1]   = argv[0]; // the harness sees argv[0] = the executable, then its own arguments
                return harness.run(argc - 1, argv + 1);
            }
        }
    }
    if (n_harnesses == 1)
    {
        return harness_table[0].run(argc, argv);
    }

    std::fprintf(stderr, "usage: %s <harness> [args...]\nharnesses:\n", argv[0]);
    for (const Harness& harness : harness_table)
    {
        std::fprintf(stderr, "  %s\n", harness.name);
    }
    return 2;
}
