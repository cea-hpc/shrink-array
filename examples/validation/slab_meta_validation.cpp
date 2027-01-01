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
// The slab metadata heap (fast_allocators/internal/slab_meta_heap.h) under
// thread churn. No array, no variant, no library: the header alone, driven
// from std::threads.
// ============================================================================
//
// What is checked:
//   - a thread that exits leaves its chunk and its free lists to the next
//     thread: a program that keeps starting threads, each allocating or
//     freeing here, maps no more chunks than it has threads alive at once;
//   - threads alive together never share a cache: what they are given is
//     distinct, zeroed, and keeps what its owner wrote;
//   - an object freed by a thread that then exits is served again, zeroed;
//   - a thread whose first call is a free (an object of another thread) hands
//     its cache over too;
//   - one thread frees what the others allocate, round after round: the others
//     take it back (the depot), the chunks mapped stop growing;
//   - eight threads per core, born and dying together: no stall on the list
//     of the caches left;
//   - out of memory (a child process with its address space capped):
//     allocate() ends in the library's fatal report, which names the heap,
//     not in a std::bad_alloc through noexcept callers; deallocate() on a
//     thread without a cache gives the object up and goes on.
// AddressSanitizer builds serve every object from the global operator new
// (slab_meta::use_global): nothing to check there, exit 77
// (skipped).
//
// Exit 0 = every check holds, 1 otherwise.

#include <algorithm> // std::max
#include <barrier>   // std::barrier
#include <cstddef>   // std::size_t, std::byte
#include <cstdio>    // std::printf
#include <cstring>   // std::memset
#include <format>    // std::format (the output file's name)
#include <string>    // std::string
#include <thread>    // std::thread
#include <vector>    // std::vector

#ifndef _WIN32
    #include <sys/resource.h> // setrlimit, RLIMIT_AS
    #include <unistd.h>       // _exit
#endif

#include "fast_allocators/internal/slab_meta_heap.h" // allocate, deallocate, chunks_mapped
#include "validation_process.h"                      // run_process

namespace meta = fast_alloc::slab_meta;

// ThreadSanitizer maps its own memory as it goes: it does not survive the cap.
#if defined(__SANITIZE_THREAD__)
    #define SLAB_META_VALIDATION_TSAN 1
#elif defined(__has_feature)
    #if __has_feature(thread_sanitizer)
        #define SLAB_META_VALIDATION_TSAN 1
    #endif
#endif
#ifndef SLAB_META_VALIDATION_TSAN
    #define SLAB_META_VALIDATION_TSAN 0
#endif

namespace
{
int g_failures = 0;

void expect(bool ok, const char* what)
{
    if (!ok)
    {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

/// True when the @p bytes at @p ptr all hold @p value.
bool all_bytes(const void* ptr, std::size_t bytes, unsigned char value)
{
    const auto* const data = static_cast<const unsigned char*>(ptr);
    for (std::size_t i = 0; i < bytes; ++i)
    {
        if (data[i] != value)
        {
            return false;
        }
    }
    return true;
}

/// Threads one after the other, each allocating and freeing: one chunk for all.
void check_sequential_churn()
{
    constexpr int     rounds = 2000;
    const std::size_t before = meta::chunks_mapped();
    bool              zeroed = true;
    for (int k = 0; k < rounds; ++k)
    {
        std::thread(
            [&]
            {
                void* const header = meta::allocate(192);
                void* const links  = meta::allocate(4096);
                zeroed             = zeroed && all_bytes(header, 192, 0) && all_bytes(links, 4096, 0);
                std::memset(header, 0xAB, 192);
                std::memset(links, 0xCD, 4096);
                meta::deallocate(links, 4096);
                meta::deallocate(header, 192);
            })
            .join();
    }
    expect(zeroed, "sequential churn: every object zeroed, also one a dead thread had freed");
    expect(meta::chunks_mapped() - before <= 1, "sequential churn: 2000 threads map at most one chunk");
}

/// Threads that only allocate (the slabs stay alive): the chunk is used up by
/// all of them in turn, not one chunk each.
void check_allocate_only_churn()
{
    constexpr int         rounds = 2000;
    constexpr std::size_t bytes  = 256;
    const std::size_t     before = meta::chunks_mapped();
    std::vector<void*>    kept(rounds, nullptr);
    for (int k = 0; k < rounds; ++k)
    {
        std::thread(
            [&, k]
            {
                kept[static_cast<std::size_t>(k)] = meta::allocate(bytes);
                std::memset(kept[static_cast<std::size_t>(k)], k & 0xFF, bytes);
            })
            .join();
    }
    bool intact = true;
    for (int k = 0; k < rounds; ++k)
    {
        intact = intact && all_bytes(kept[static_cast<std::size_t>(k)], bytes, static_cast<unsigned char>(k & 0xFF));
    }
    expect(intact, "allocate-only churn: 2000 live objects distinct and intact");
    // 2000 x 256 bytes = 512 KiB: one chunk (4 MiB), or two if the current one was nearly full.
    expect(meta::chunks_mapped() - before <= 2, "allocate-only churn: 2000 threads map at most two chunks");
    for (void* const object : kept)
    {
        meta::deallocate(object, bytes); // on this thread's lists
    }
}

/// One thread frees what long-lived workers allocate: an allocator set destroyed by the
/// thread that re-chunks. Keeping every object, it would leave the workers to map chunks.
void check_freed_by_another_thread()
{
    constexpr int            width  = 4;
    constexpr int            rounds = 400;
    constexpr std::size_t    count  = 64;
    constexpr std::size_t    bytes  = 4096; // 1 MiB a round in all: 400 MiB if nothing came back
    std::vector<void*>       got(width * count, nullptr);
    std::vector<char>        fine(width, 1);
    std::barrier             step(width + 1);
    std::vector<std::thread> ts;
    const std::size_t        before = meta::chunks_mapped();
    for (int k = 0; k < width; ++k)
    {
        ts.emplace_back(
            [&, k]
            {
                const auto rank = static_cast<std::size_t>(k);
                for (int r = 0; r < rounds; ++r)
                {
                    for (std::size_t i = 0; i < count; ++i)
                    {
                        void* const object = meta::allocate(bytes);
                        if (!all_bytes(object, bytes, 0))
                        {
                            fine[rank] = 0;
                        }
                        std::memset(object, k + 1, bytes);
                        got[(rank * count) + i] = object;
                    }
                    step.arrive_and_wait(); // allocated
                    step.arrive_and_wait(); // freed
                }
            });
    }
    bool intact = true;
    for (int r = 0; r < rounds; ++r)
    {
        step.arrive_and_wait();
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            intact = intact && all_bytes(got[i], bytes, static_cast<unsigned char>((i / count) + 1));
            meta::deallocate(got[i], bytes);
        }
        step.arrive_and_wait();
    }
    for (auto& t : ts)
    {
        t.join();
    }
    const std::size_t mapped = meta::chunks_mapped() - before;
    std::printf("freed by another thread: %zu chunk(s) mapped in %d rounds\n", mapped, rounds);
    expect(intact, "freed by another thread: live objects distinct and intact");
    expect(std::all_of(fine.begin(), fine.end(), [](char ok) { return ok != 0; }),
           "freed by another thread: every object zeroed");
    expect(mapped <= width + 1, "freed by another thread: the chunks mapped do not grow with the rounds");
}

/// Waves of threads alive together: as many caches as threads at once, the
/// same ones from wave to wave; no object is given to two threads.
void check_concurrent_waves()
{
    constexpr int     width       = 8;
    constexpr int     waves       = 50;
    const std::size_t start       = meta::chunks_mapped();
    std::size_t       after_first = start;
    bool              ok          = true;
    for (int w = 0; w < waves; ++w)
    {
        std::barrier             all_hold(width);
        std::vector<void*>       got(width, nullptr);
        std::vector<char>        fine(width, 0);
        std::vector<std::thread> ts;
        for (int k = 0; k < width; ++k)
        {
            ts.emplace_back(
                [&, k]
                {
                    void* const object               = meta::allocate(1024);
                    got[static_cast<std::size_t>(k)] = object;
                    const bool zero                  = all_bytes(object, 1024, 0);
                    std::memset(object, k + 1, 1024);
                    all_hold.arrive_and_wait(); // every thread of the wave holds its object here
                    fine[static_cast<std::size_t>(k)] =
                        static_cast<char>(zero && all_bytes(object, 1024, static_cast<unsigned char>(k + 1)));
                    meta::deallocate(object, 1024);
                });
        }
        for (auto& thread : ts)
        {
            thread.join();
        }
        for (int k = 0; k < width; ++k)
        {
            ok = ok && fine[static_cast<std::size_t>(k)] != 0;
            for (int j = 0; j < k; ++j)
            {
                ok = ok && got[static_cast<std::size_t>(k)] != got[static_cast<std::size_t>(j)];
            }
        }
        if (w == 0)
        {
            after_first = meta::chunks_mapped();
        }
    }
    expect(ok, "concurrent waves: objects distinct, zeroed, untouched by the other threads");
    expect(after_first - start <= static_cast<std::size_t>(width), "concurrent waves: at most one chunk per thread");
    expect(meta::chunks_mapped() == after_first, "concurrent waves: waves 2..50 map nothing");
}

/// Many more threads than cores, born and dying together, round after round:
/// every one takes a cache at its first call and leaves it at its exit, so the
/// list of the caches left is contended at both ends. It must not stall (as a
/// spin lock there can), and the chunks stay bounded by the threads alive at once.
void check_oversubscribed_churn()
{
    const int         width  = 8 * static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    constexpr int     rounds = 20;
    const std::size_t start  = meta::chunks_mapped();
    for (int r = 0; r < rounds; ++r)
    {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<std::size_t>(width));
        for (int k = 0; k < width; ++k)
        {
            ts.emplace_back([] { meta::deallocate(meta::allocate(64), 64); });
        }
        for (auto& thread : ts)
        {
            thread.join();
        }
    }
    expect(meta::chunks_mapped() - start <= static_cast<std::size_t>(width),
           "oversubscribed churn: at most one chunk per thread alive at once");
}

/// A thread whose only call is a free of another thread's object.
void check_free_only_threads()
{
    constexpr int      rounds = 500;
    std::vector<void*> objects(rounds, nullptr);
    for (void*& object : objects)
    {
        object = meta::allocate(128);
    }
    const std::size_t before = meta::chunks_mapped();
    for (int k = 0; k < rounds; ++k)
    {
        std::thread([&, k] { meta::deallocate(objects[static_cast<std::size_t>(k)], 128); }).join();
    }
    expect(meta::chunks_mapped() - before <= 1, "free-only churn: 500 threads map at most one chunk");
}

/// Commits what the calling thread's stack may need after cap_address_space(): on Windows it
/// grows by committing pages, which the limit refuses too.
void commit_stack()
{
#ifdef _WIN32
    volatile std::byte stack[128 * 1024];
    for (std::size_t i = sizeof(stack); i > 0; i -= 1024)
    {
        stack[i - 1] = std::byte{0};
    }
#endif
}

/// Nothing more can be mapped from here on, in this process.
void cap_address_space()
{
#ifdef _WIN32
    // A job of its own, whose memory limit is already spent.
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limit.ProcessMemoryLimit               = fast_alloc::os::page_size();
    HANDLE const job                       = ::CreateJobObjectA(nullptr, nullptr);
    if (::SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit)) == 0 ||
        ::AssignProcessToJobObject(job, ::GetCurrentProcess()) == 0)
#else
    const rlimit none{.rlim_cur = 0, .rlim_max = 0};
    if (::setrlimit(RLIMIT_AS, &none) != 0)
#endif
    {
        std::printf("limiting the memory failed\n");
        std::fflush(stdout);
        ::_exit(3);
    }
}

/// Child: allocates past its chunk with no memory left, behind a noexcept function
/// as the library's callers are. Does not return.
[[noreturn]] void run_allocate_child()
{
    const auto fill = []() noexcept
    {
        for (std::size_t got = 0; got <= 2 * meta::chunk_bytes; got += meta::max_bytes)
        {
            (void)meta::allocate(meta::max_bytes);
        }
    };
    (void)meta::allocate(meta::unit); // the first chunk
    commit_stack();
    cap_address_space();
    fill();
    ::_exit(0); // two chunks' worth served with no memory to map: not expected
}

/// Child: a thread whose first call is a free, with no memory left for its cache.
[[noreturn]] void run_deallocate_child()
{
    void* const  object = meta::allocate(meta::unit);
    std::barrier step(2);
    std::thread  freeing(
        [&]
        {
            commit_stack();
            step.arrive_and_wait(); // the stack is committed
            step.arrive_and_wait(); // the memory is capped
            meta::deallocate(object, meta::unit);
        });
    commit_stack();
    step.arrive_and_wait();
    cap_address_space();
    step.arrive_and_wait();
    freeing.join();
    ::_exit(meta::chunks_mapped() == 1 ? 0 : 1);
}

/// Out of memory, each side in a child of its own.
void check_out_of_memory(const char* self)
{
    if (SLAB_META_VALIDATION_TSAN != 0)
    {
        std::printf("out of memory: skipped under ThreadSanitizer\n");
        return;
    }
    validation::ProcessOptions opt;
    opt.output    = std::format("slab_meta_validation.{}.out", fast_alloc::os::process_id());
    opt.timeout_s = 60;
    opt.no_core   = true;

    const auto allocating = validation::run_process({self, "--oom-allocate"}, opt);
    const bool named      = allocating.output.find("slab metadata: mmap of") != std::string::npos;
    expect(allocating.stopped() && allocating.signal == SIGABRT, "out of memory: allocate() aborts");
    expect(named, "out of memory: the fatal report names the slab metadata heap");
    if (!named)
    {
        std::printf("--- the child's output:\n%s---\n", allocating.output.c_str());
    }

    const auto freeing = validation::run_process({self, "--oom-deallocate"}, opt);
    expect(freeing.ok(), "out of memory: deallocate() gives the object up and goes on");
    if (!freeing.ok())
    {
        std::printf("--- the child's output:\n%s---\n", freeing.output.c_str());
    }
}
} // namespace

int main(int argc, char** argv)
{
#ifdef _WIN32
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT); // the children abort: no dialog box
#endif
    if (argc > 1 && std::string(argv[1]) == "--oom-allocate")
    {
        run_allocate_child();
    }
    if (argc > 1 && std::string(argv[1]) == "--oom-deallocate")
    {
        run_deallocate_child();
    }
    if (meta::use_global)
    {
        std::printf("slab_meta_validation: AddressSanitizer build, objects come from operator new: skipped\n");
        return 77;
    }
    check_sequential_churn();
    check_allocate_only_churn();
    check_freed_by_another_thread();
    check_concurrent_waves();
    check_free_only_threads();
    check_oversubscribed_churn();
    check_out_of_memory(argv[0]);
    std::printf("slab_meta_validation: %s (%zu chunk(s) mapped)\n", g_failures == 0 ? "OK" : "FAILED",
                meta::chunks_mapped());
    return g_failures == 0 ? 0 : 1;
}
