/*
 * Copyright 2026 CEA (www.cea.fr)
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
// The static worksharing loops of pmp::Team (fast_allocators/internal/
// pmp_loops.h), alone: no array, no variant -- the backend of the build
// (OpenMP, std or serial).
// ============================================================================
//
// For each loop -- for_static, for_static_simd, for_static_chunks(c),
// for_static_chunks_simd(c) --, teams of 1, 2, 3 and 8 threads, bounds that
// start at 0 or not (negative included), empty, shorter than the team, not a
// multiple of the team or of the block, int and long long indices:
//
//   1. every iteration runs exactly once;
//   2. on the rank OpenMP gives it: schedule(static), one contiguous block
//      per rank, the first (n % size) ranks one iteration more (libgomp's and
//      libomp's split); schedule(static, c), block k of c iterations from
//      `first` on rank k % size (the specification's);
//   3. two nowait loops of the same bounds and schedule in a row give a rank
//      the same iterations -- what a region that reads in its second loop
//      what it wrote in its first, with no barrier between, relies on (the
//      bench's phases);
//   4. the wait form and the nowait form share alike.
//
// And, for the settings another thread changes meanwhile:
//
//   5. for_runtime: the threads of a team share the loop by one schedule, even
//      when it changes between two of them entering it;
//   6. parallel_sum, team_sum and team_any count right while another thread
//      changes the default team size;
//   7. the std backend's team size is capped (its job word has 16 bits for it).
//
// Exit status 0 when every check passes.

#include <atomic>  // std::atomic
#include <cstdio>  // std::printf
#include <thread>  // std::thread (the thread that changes the settings)
#include <vector>  // std::vector
#include <utility> // std::pair, std::forward

#include "fast_allocators/internal/pmp_loops.h"   // fast_alloc::pmp::team, Team, options, WaitMode
#include "fast_allocators/internal/pmp_runtime.h" // fast_alloc::pmp::BackendKind

namespace pmp = fast_alloc::pmp;

namespace
{

int g_fails  = 0;
int g_checks = 0;

void check(bool ok, const char* what, const char* loop, int nt, long long first, long long count, int chunk)
{
    ++g_checks;
    if (!ok)
    {
        ++g_fails;
        std::printf("FAIL %s: %s, team %d, [%lld, %lld), chunk %d\n", what, loop, nt, first, first + count, chunk);
    }
}

/// @brief The rank schedule(static) gives iteration @p index (offset from first) of @p count.
int static_owner(long long index, long long count, int size)
{
    const long long quot = count / size;
    const long long rem  = count % size;
    // ranks [0, rem) have quot + 1 iterations, [rem, size) have quot.
    if (index < rem * (quot + 1))
    {
        return static_cast<int>(index / (quot + 1));
    }
    return static_cast<int>(rem + ((index - (rem * (quot + 1))) / quot));
}

/// @brief The rank schedule(static, @p chunk) gives iteration @p index (offset from first).
int chunks_owner(long long index, int chunk, int size)
{
    return static_cast<int>((index / chunk) % size);
}

enum class LoopKind
{
    static_blocks,
    static_blocks_simd,
    static_chunks,
    static_chunks_simd,
};

const char* name_of(LoopKind kind)
{
    switch (kind)
    {
        using enum LoopKind;
        case static_blocks:
            return "for_static";
        case static_blocks_simd:
            return "for_static_simd";
        case static_chunks:
            return "for_static_chunks";
        case static_chunks_simd:
            return "for_static_chunks_simd";
    }
    return "?";
}

bool is_chunked(LoopKind kind)
{
    return kind == LoopKind::static_chunks || kind == LoopKind::static_chunks_simd;
}

/// @brief One loop of kind @p kind on @p team, the body writing what @p body writes.
template <typename Index, typename Body>
void run_loop(pmp::Team& team, LoopKind kind, Index first, Index last, int chunk, pmp::WaitMode wait_mode, Body&& body)
{
    switch (kind)
    {
        using enum LoopKind;
        case static_blocks:
            team.for_static(first, last, std::forward<Body>(body), wait_mode);
            return;
        case static_blocks_simd:
            team.for_static_simd(first, last, std::forward<Body>(body), wait_mode);
            return;
        case static_chunks:
            team.for_static_chunks(first, last, chunk, std::forward<Body>(body), wait_mode);
            return;
        case static_chunks_simd:
            team.for_static_chunks_simd(first, last, chunk, std::forward<Body>(body), wait_mode);
            return;
    }
}

/**
 * @brief Checks 1 to 4 for one loop kind, team size, bounds and block size.
 * @details The bodies only store, each iteration into its own elements (no
 *          atomic, no call, no counter shared across iterations): a simd loop
 *          stays a loop the vectoriser may take, with no dependence for
 *          `simd` to break. An iteration run twice shows in hits[], one run
 *          on the wrong rank in owner[].
 */
template <typename Index>
void check_one(LoopKind kind, int nt, Index first, Index count, int chunk)
{
    const auto  last = static_cast<Index>(first + count);
    const auto  un   = static_cast<std::size_t>(count);
    std::vector owner_wait(un, -1);
    std::vector owner_a(un, -1);
    std::vector owner_b(un, -1);
    std::vector hits_wait(un, 0);
    std::vector hits_a(un, 0);
    int         size = 0;

    pmp::team(pmp::Options{.num_threads = nt},
              [&](pmp::Team& team)
              {
                  const int rank = team.rank();
                  int*      ow   = owner_wait.data();
                  int*      oa   = owner_a.data();
                  int*      ob   = owner_b.data();
                  int*      hw   = hits_wait.data();
                  int*      ha   = hits_a.data();
                  team.single([&] { size = team.size(); }); // a barrier: size set for all

                  // 4: the wait form.
                  run_loop(team, kind, first, last, chunk, pmp::WaitMode::wait,
                           [&](Index i)
                           {
                               ow[i - first] = rank;
                               ++hw[i - first];
                           });
                  // 3: two nowait loops in a row, no barrier between.
                  run_loop(team, kind, first, last, chunk, pmp::nowait,
                           [&](Index i)
                           {
                               oa[i - first] = rank;
                               ++ha[i - first];
                           });
                  run_loop(team, kind, first, last, chunk, pmp::nowait,
                           [&](Index i)
                           {
                               // Written by this rank in the loop above, if the
                               // shares agree: no barrier needed to read it.
                               ob[i - first] = oa[i - first] == rank ? rank : -2;
                           });
                  team.barrier();
              });

    const char* loop = name_of(kind);
    const auto  lf   = static_cast<long long>(first);
    const auto  ln   = static_cast<long long>(count);
    check(size >= 1 && size <= nt, "team size in [1, asked]", loop, nt, lf, ln, chunk);
    if (size < 1)
    {
        return;
    }

    bool once_wait    = true;
    bool once_a       = true;
    bool on_rank_wait = true;
    bool on_rank_a    = true;
    bool same_share   = true;
    for (long long j = 0; j < ln; ++j)
    {
        const auto uj = static_cast<std::size_t>(j);
        const int  expected =
            is_chunked(kind) ? chunks_owner(j, chunk > 0 ? chunk : 1, size) : static_owner(j, ln, size);
        once_wait    = once_wait && hits_wait[uj] == 1;
        once_a       = once_a && hits_a[uj] == 1;
        on_rank_wait = on_rank_wait && owner_wait[uj] == expected;
        on_rank_a    = on_rank_a && owner_a[uj] == expected;
        same_share   = same_share && owner_b[uj] == expected;
    }
    check(once_wait, "1: every iteration once (wait)", loop, nt, lf, ln, chunk);
    check(once_a, "1: every iteration once (nowait)", loop, nt, lf, ln, chunk);
    check(on_rank_wait, "2: the rank OpenMP gives each iteration (wait)", loop, nt, lf, ln, chunk);
    check(on_rank_a, "2: the rank OpenMP gives each iteration (nowait)", loop, nt, lf, ln, chunk);
    check(same_share, "3: two nowait loops in a row, the same share", loop, nt, lf, ln, chunk);
}

template <typename Index>
void check_all()
{
    // (first, n): empty, one, shorter than a team, offset, negative start,
    // multiples and not of the team and of the blocks.
    const std::vector<std::pair<long long, long long>> ranges = {
        {0, 0}, {0, 1}, {0, 5}, {7, 5}, {0, 100}, {13, 1001}, {-50, 333}, {0, 4096}, {1000, 8 * 64},
    };
    const LoopKind kinds[] = {LoopKind::static_blocks, LoopKind::static_blocks_simd, LoopKind::static_chunks,
                              LoopKind::static_chunks_simd};
    for (const int nt : {1, 2, 3, 8})
    {
        for (const auto& [first, count] : ranges)
        {
            for (const LoopKind kind : kinds)
            {
                if (is_chunked(kind))
                {
                    for (const int chunk : {0, 1, 3, 64})
                    {
                        check_one<Index>(kind, nt, static_cast<Index>(first), static_cast<Index>(count), chunk);
                    }
                }
                else
                {
                    check_one<Index>(kind, nt, static_cast<Index>(first), static_cast<Index>(count), 0);
                }
            }
        }
    }
}

/// @brief Check 5: the schedule changes after rank 0 has shared its part.
void check_runtime_schedule()
{
    constexpr int    count = 64;
    const auto       saved = pmp::get_runtime_schedule();
    std::vector<int> hits(count, 0);
    pmp::set_runtime_schedule({.kind = 1, .chunk = 0}); // static
    pmp::team(pmp::Options{.num_threads = 2},
              [&](pmp::Team& team)
              {
                  const auto loop = [&]
                  {
                      team.for_runtime(
                          0, count, [&](int i) { std::atomic_ref(hits[static_cast<std::size_t>(i)]).fetch_add(1); },
                          pmp::nowait);
                  };
                  if (team.rank() == 0)
                  {
                      loop();
                      pmp::set_runtime_schedule({.kind = 2, .chunk = 1}); // dynamic
                  }
                  team.barrier();
                  if (team.rank() != 0)
                  {
                      loop();
                  }
              });
    pmp::set_runtime_schedule(saved);
    bool once = true;
    for (const int hit : hits)
    {
        once = once && hit == 1;
    }
    check(once, "5: every iteration once, the schedule changed meanwhile", "for_runtime", 2, 0, count, 0);
}

/// @brief Check 6: the reductions, the default team size moving meanwhile.
void check_team_size_changes()
{
    constexpr int     count = 100;
    const int         saved = pmp::max_threads();
    std::atomic<bool> stop{false};
    std::thread       changer(
        [&]
        {
            while (!stop.load(std::memory_order_relaxed))
            {
                pmp::set_num_threads(1);
                pmp::set_num_threads(8);
            }
        });
    bool sums  = true;
    bool teams = true;
    bool any   = true;
    for (int round = 0; round < 3000; ++round)
    {
        const auto sum =
            pmp::parallel_sum<long, 1>(0, count, pmp::Options{}, [](int /*i*/, long (&acc)[1]) { ++acc[0]; });
        sums = sums && sum[0] == count;
        std::atomic<long> ran{0};
        const auto        members = pmp::team_sum<long, 1>(pmp::Options{},
                                                           [&](pmp::Team& /*team*/, long (&acc)[1])
                                                           {
                                                        ++acc[0];
                                                        ++ran;
                                                           });
        teams                     = teams && members[0] == ran.load();
        any = any &&
              pmp::team_any(pmp::Options{}, [](pmp::Team& team, bool& flag) { flag = team.rank() == team.size() - 1; });
    }
    stop.store(true);
    changer.join();
    pmp::set_num_threads(saved);
    check(sums, "6: parallel_sum, the team size changed meanwhile", "parallel_sum", 8, 0, count, 0);
    check(teams, "6: team_sum, the team size changed meanwhile", "team_sum", 8, 0, count, 0);
    check(any, "6: team_any, the team size changed meanwhile", "team_any", 8, 0, count, 0);
}

/// @brief Check 7: a size past the job word's 16 bits.
void check_team_size_cap()
{
    if constexpr (pmp::backend == pmp::BackendKind::std_threads)
    {
        const int saved = pmp::max_threads();
        check(pmp::detail::team_size(pmp::Options{.num_threads = 65536}) == 65535, "7: num_threads capped", "team",
              65536, 0, 0, 0);
        pmp::set_num_threads(70000);
        check(pmp::max_threads() == 65535, "7: set_num_threads capped", "team", 70000, 0, 0, 0);
        pmp::set_num_threads(saved);
    }
}

} // namespace

int main()
{
    const char* backend = pmp::backend == pmp::BackendKind::openmp        ? "openmp"
                          : pmp::backend == pmp::BackendKind::std_threads ? "std"
                                                                          : "serial";
    std::printf("team_loops_validation: backend %s\n", backend);
    check_all<int>();
    check_all<long long>();
    check_runtime_schedule();
    check_team_size_changes();
    check_team_size_cap();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    std::printf("%s\n", g_fails == 0 ? "PASS" : "FAILED");
    return g_fails == 0 ? 0 : 1;
}
