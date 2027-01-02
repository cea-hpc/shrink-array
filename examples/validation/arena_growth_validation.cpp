/*
 * Copyright 2027 CEA (www.cea.fr)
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
// A slab arena (fast_allocators/slab_arena.h) where the system refuses memory. No array,
// no variant, no library: the header alone.
// ============================================================================
//
// The arena maps reservations of 256 MiB and cuts its slabs in them. Each case is a child
// process that caps its address space (RLIMIT_AS) below one reservation:
//   - fit    the slabs that fit under the cap are served: the refused reservation is asked
//            for again, smaller. They are distinct, aligned and writable;
//   - full   past the cap, allocate() ends in the arena's fatal report, not in a null
//            pointer nor a std::bad_alloc.
// 77 under AddressSanitizer and ThreadSanitizer, which map memory of their own as they go.
//
// Exit 0 = every check holds, 1 otherwise.

#include <csignal> // SIGABRT
#include <cstddef> // std::size_t
#include <cstdint> // std::uintptr_t
#include <cstdio>  // std::printf, std::fopen, std::fscanf
#include <cstring> // std::memset
#include <format>  // std::format (the output file's name)
#include <string>  // std::string
#include <vector>  // std::vector

#include <sys/resource.h> // setrlimit, RLIMIT_AS
#include <unistd.h>       // getpid, _exit

#include "fast_allocators/internal/os_memory.h" // os::page_size
#include "fast_allocators/slab_arena.h"         // SlabArena
#include "validation_process.h"                 // run_process

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    #define ARENA_GROWTH_SANITIZED 1
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        #define ARENA_GROWTH_SANITIZED 1
    #endif
#endif
#ifndef ARENA_GROWTH_SANITIZED
    #define ARENA_GROWTH_SANITIZED 0
#endif

namespace
{

constexpr std::size_t mib         = std::size_t{1} << 20U;
constexpr std::size_t reservation = 256 * mib;
constexpr std::size_t room        = 64 * mib; ///< what the cap leaves to map
constexpr std::size_t slab        = 2 * mib;
/// Half the room: the bump arena strands the tail of each region.
constexpr int slabs_that_fit = static_cast<int>(room / slab / 2);

/// Allow the process @p more bytes of address space than it has now.
bool cap_address_space(std::size_t more)
{
    unsigned long pages = 0;
    std::FILE*    statm = std::fopen("/proc/self/statm", "r");
    if (statm == nullptr)
    {
        return false;
    }
    const int fields = std::fscanf(statm, "%lu", &pages);
    std::fclose(statm);
    rlimit limit{};
    if (fields != 1 || ::getrlimit(RLIMIT_AS, &limit) != 0)
    {
        return false;
    }
    limit.rlim_cur = pages * fast_alloc::os::page_size() + more;
    return ::setrlimit(RLIMIT_AS, &limit) == 0;
}

/// Child: the slabs that fit, or (@p fill) more than the cap allows.
[[noreturn]] void run_child(bool fill)
{
    fast_alloc::SlabArena arena("capped", reservation);
    std::vector<void*>    got;
    got.reserve(slabs_that_fit);
    if (!cap_address_space(room))
    {
        std::printf("the address space could not be capped\n");
        std::fflush(stdout);
        ::_exit(3);
    }
    if (fill)
    {
        for (std::size_t bytes = 0; bytes <= 2 * room; bytes += slab)
        {
            (void)arena.allocate(slab, slab);
        }
        ::_exit(0); // more than the cap was served: not expected
    }
    for (int i = 0; i < slabs_that_fit; ++i)
    {
        got.push_back(arena.allocate(slab, slab));
        std::memset(got.back(), i + 1, slab);
    }
    int wrong = 0;
    for (int i = 0; i < slabs_that_fit; ++i)
    {
        const auto* const bytes = static_cast<const unsigned char*>(got[static_cast<std::size_t>(i)]);
        // A slab handed out twice holds the later one's byte.
        wrong += bytes[0] == i + 1 && bytes[slab - 1] == i + 1 ? 0 : 1;
        wrong += fast_alloc::address_bits(bytes) % slab == 0 ? 0 : 1;
    }
    ::_exit(wrong == 0 ? 0 : 1);
}

bool expect(bool ok, const char* what, const std::string& output)
{
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
    {
        std::printf("--- the child's output:\n%s---\n", output.c_str());
    }
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc > 1)
    {
        run_child(std::string(argv[1]) == "--full");
    }
    if (ARENA_GROWTH_SANITIZED != 0)
    {
        std::printf("arena_growth_validation: a sanitizer does not survive the cap: skipped\n");
        return 77;
    }
    validation::ProcessOptions opt;
    opt.output    = std::format("arena_growth_validation.{}.out", ::getpid());
    opt.timeout_s = 60;
    opt.no_core   = true;

    const auto fit   = validation::run_process({argv[0], "--fit"}, opt);
    const auto full  = validation::run_process({argv[0], "--full"}, opt);
    const bool named = full.output.find("arena capped: mmap of") != std::string::npos;

    bool ok = expect(fit.ok(), "the slabs that fit under the cap are served", fit.output);
    ok      = expect(full.stopped() && full.signal == SIGABRT && named, "past the cap, the arena's fatal report",
                     full.output) &&
              ok;
    return ok ? 0 : 1;
}
