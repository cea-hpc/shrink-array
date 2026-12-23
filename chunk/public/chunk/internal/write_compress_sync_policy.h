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

#include <vector>  // std::vector
#include <atomic>  // std::atomic, std::atomic_thread_fence, std::memory_order
#include <cerrno>  // errno (heavy_barrier's failed membarrier)
#include <cstdint> // uint32_t (the ring_log payloads), uint64_t (heavy_barrier's tickets)
#include <cstdlib> // std::getenv (CHUNK_DEKKER)
#include <cstring> // std::strcmp (CHUNK_DEKKER)
#include <chrono>  // std::chrono::steady_clock (the per-phase cost of the rare side)

#include "chunk/config.h"                   // chunk_config::asymmetric_dekker, chunk_config::ring_log_debug
#include "chunk/internal/pmp_chunk.h"       // CHUNK_PMP_THREAD_CAPACITY
#include "chunk/internal/ring_log_debug.h"  // ring_log, get_tid
#include "chunk/internal/immortal.h"        // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/isolated.h"        // IsolatedAtomic: the Dekker flags and counters
#include "chunk/internal/invariant_check.h" // CHUNK_INVARIANT_FAILED (heavy_barrier's failed membarrier)
#include "chunk/internal/cpu_pause.h"       // CHUNK_CPU_PAUSE (heavy_barrier's wait for a combined call)
#include "chunk/internal/env_parse.h"       // warn_invalid_env (CHUNK_DEKKER)

#ifdef __linux__
    #include <sys/syscall.h> // SYS_membarrier
    #include <unistd.h>      // syscall
#endif

namespace shrink_array
{

// membarrier(2) commands, spelled out: the values are ABI (Linux 4.14), older
// uapi headers stop before them, and <linux/membarrier.h> declares them as
// enumerators, which a fallback macro could not detect.
inline constexpr int membarrier_cmd_private_expedited          = 1 << 3; // MEMBARRIER_CMD_PRIVATE_EXPEDITED
inline constexpr int membarrier_cmd_register_private_expedited = 1 << 4; // MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED

/**
 * @brief The heavy side of the asymmetric handshake: process-wide, not per
 *        proxy type, because membarrier() registration is per process.
 *
 * @details membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) makes every CPU running
 *          a thread of this process execute a full memory barrier (an IPI, or a
 *          context switch) and returns once all have. Cost: some tens of
 *          microseconds at 64 threads, on the rare side only; see
 *          chunk_config::asymmetric_dekker. Runtime::chunk_stats() counts the
 *          calls (gate start / flush / driver).
 *
 *          register_membarrier() registers the command once per process, from the
 *          policy's ensure_initialized(), before any parallel write. A failed
 *          registration (kernel < 4.14, seccomp, not Linux) leaves
 *          membarrier_ready false and every announce keeps its symmetric shape:
 *          never weaker than the symmetric protocol.
 */

namespace dekker
{
/// @brief True once membarrier() is registered: the asymmetric shape is allowed.
///        Written once per process, before the parallel regions, by
///        register_membarrier(). Alone on its line (IsolatedAtomic), never next to a
///        counter.
inline IsolatedAtomic<bool> membarrier_ready{false};

/// @brief The shape of the CURRENT phase: true = asymmetric. Read by every
///        announce; written only where no thread writes (registration, between
///        two phases), so a phase never sees it change. Alone on its line
///        (IsolatedAtomic): no counter written during a phase may share it.
inline IsolatedAtomic<bool> asymmetric_mode{false};

/// @brief Which shape the run may use (CHUNK_DEKKER): `auto` (the default)
///        chooses per phase, `asymmetric` / `symmetric` pin one.
enum class ProtocolChoice : std::uint8_t
{
    automatic,
    asymmetric,
    symmetric
};

/// @brief The run's CHUNK_DEKKER setting, read once: `auto`, `asymmetric` or
///        `symmetric`; unset, empty or `0` is `auto`
///        (docs/environment_variables.md), any other value too, with a warning.
[[nodiscard]] inline ProtocolChoice protocol_choice() noexcept
{
    static const ProtocolChoice choice = []
    {
        using enum ProtocolChoice;
        const char* env = std::getenv("CHUNK_DEKKER");
        if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "auto") == 0)
        {
            return automatic;
        }
        if (std::strcmp(env, "asymmetric") == 0)
        {
            return asymmetric;
        }
        if (std::strcmp(env, "symmetric") == 0)
        {
            return symmetric;
        }
        warn_invalid_env("CHUNK_DEKKER", env, ParseError::unknown_word);
        return automatic;
    }();
    return choice;
}

/// @brief This phase's cost of the rare side: heavy_barrier() calls, and the
///        summed duration of their membarrier() calls (one issuer at a time).
///        choose_next_phase_protocol() takes them with exchange(0), so a count
///        added meanwhile lands in the next phase. Each alone on its line.
inline IsolatedAtomic<std::uint64_t> phase_heavy_requests{0};
inline IsolatedAtomic<std::uint64_t> phase_membarrier_ns{0};
/// @brief Phases run symmetric by choose_next_phase_protocol(), for
///        Runtime::chunk_stats().
inline std::atomic<std::uint64_t> symmetric_phases{0};
/// @brief Phases ended with the choice made.
inline std::atomic<std::uint64_t> chosen_phases{0};
/// @brief Start of the current phase (the registration, then each phase end).
///        Written single-threaded.
inline std::chrono::steady_clock::time_point phase_start{};

/// @brief Bodies of register_membarrier() run: 1 once the first array of the
///        process is built, however many policies and threads reach it
///        (membarrier_init_validation).
inline std::atomic<unsigned> registrations{0};

/// @brief Register MEMBARRIER_CMD_PRIVATE_EXPEDITED for this process.
/// @return true if it is registered; heavy_barrier() uses it in an asymmetric phase.
/// @details Once per PROCESS, not per caller: every policy (one per element type)
///          calls it, possibly from two threads at once. The body is a
///          function-local static's initialiser, so the other callers wait and
///          see its stores; a second body would write phase_start under the first
///          and could rewrite asymmetric_mode under a phase already started. A
///          failed registration is not retried. The body runs in every threaded
///          build (only the syscall depends on chunk_config::asymmetric_dekker),
///          so membarrier_init_validation checks `registrations` == 1 everywhere.
inline bool register_membarrier() noexcept
{
    static const bool registered = []() noexcept
    {
        registrations.fetch_add(1, std::memory_order_relaxed);
        long rc = -1;
#if defined(__linux__) && defined(SYS_membarrier)
        if constexpr (chunk_config::asymmetric_dekker)
        {
            rc = ::syscall(SYS_membarrier, membarrier_cmd_register_private_expedited, 0, 0);
        }
#endif
        phase_start = std::chrono::steady_clock::now();
        membarrier_ready.store(rc == 0, std::memory_order_release);
        asymmetric_mode.store(rc == 0 && protocol_choice() != ProtocolChoice::symmetric, std::memory_order_release);
        return rc == 0;
    }();
    return registered;
}

/// @brief Combining of concurrent heavy barriers: tickets of the membarrier()
///        calls, in issue order (one issuer at a time). Each of the three
///        counters is alone on its line.
inline IsolatedAtomic<std::uint64_t> membarrier_started{0};
/// @brief The ticket of the last membarrier() that has returned.
inline IsolatedAtomic<std::uint64_t> membarrier_done{0};
/// @brief Held by the one thread issuing a membarrier().
inline IsolatedAtomic<bool> membarrier_issuing{false};

/// @brief One membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED); stops the program
///        if it fails.
inline void issue_membarrier() noexcept
{
#if defined(__linux__) && defined(SYS_membarrier)
    const auto t0 = std::chrono::steady_clock::now();
    // The writers announce with a compiler barrier only: this call is the whole
    // of their ordering. Registered, it does not fail (membarrier(2)); if it
    // does anyway (a seccomp filter installed later), a pass could free the
    // buffer a writer is in. Stop, in every build.
    if (::syscall(SYS_membarrier, membarrier_cmd_private_expedited, 0, 0) != 0) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) failed after its registration "
                               "(errno {}): the asymmetric write/compress handshake cannot hold",
                               errno);
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0);
    phase_membarrier_ns.fetch_add(static_cast<std::uint64_t>(ns.count()), std::memory_order_relaxed);
#endif
}

/**
 * @brief The rare side's barrier: a seq_cst fence, and -- asymmetric protocol,
 *        membarrier registered -- a barrier on every other thread of the process.
 * @details The fence stays in both shapes: the symmetric proof needs it, and
 *          membarrier(2) requires the caller's announce to be ordered before the
 *          syscall.
 *
 *          COMBINED: the caller needs a membarrier() that STARTS after its
 *          announce, not one of its own. It takes the ticket count after its
 *          fence; a membarrier with a ticket above it was issued after that load
 *          (seq_cst RMW, then the syscall), so it orders every running thread
 *          after the caller's announce, and its return -- published by
 *          membarrier_done, acquired here -- orders their earlier stores before
 *          the caller's next loads (the argument of expedited RCU's sequence
 *          counters). One thread issues at a time; the others wait for a ticket
 *          that covers them, or issue it. Without combining, at 256 threads on
 *          GH200 the kernel serialised the concurrent calls of the bulk-init
 *          passes: ~35 000 calls at 17 ms each, 1 000 s of system time, 2 s more
 *          in init.
 */
inline void heavy_barrier() noexcept
{
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if constexpr (chunk_config::asymmetric_dekker)
    {
#if defined(__linux__) && defined(SYS_membarrier)
        // Counted in both shapes: a symmetric phase still informs
        // choose_next_phase_protocol().
        phase_heavy_requests.fetch_add(1, std::memory_order_relaxed);
        if (asymmetric_mode.load(std::memory_order_relaxed)) [[likely]]
        {
            const std::uint64_t need = membarrier_started.load(std::memory_order_seq_cst) + 1;
            while (membarrier_done.load(std::memory_order_acquire) < need)
            {
                if (!membarrier_issuing.exchange(true, std::memory_order_acquire))
                {
                    // Re-check under the flag: the issuer before us may have covered us.
                    if (membarrier_done.load(std::memory_order_acquire) < need)
                    {
                        // Ticket >= need: the counter only grows, and only the
                        // flag holder bumps it.
                        const std::uint64_t ticket = membarrier_started.fetch_add(1, std::memory_order_seq_cst) + 1;
                        issue_membarrier();
                        membarrier_done.store(ticket, std::memory_order_release);
                    }
                    membarrier_issuing.store(false, std::memory_order_release);
                    break;
                }
                CHUNK_CPU_PAUSE();
            }
            // Orders the loads after the barrier as a call of our own would.
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
#endif
    }
}

/// @brief Check builds: set while choose_next_phase_protocol() runs.
inline std::atomic<bool> choosing{false};

/// @brief Entry of choose_next_phase_protocol(), check builds: a second caller
///        while one is choosing breaks its single-threaded contract.
inline void enter_choice() noexcept
{
    if constexpr (build_config::any_check)
    {
        if (choosing.exchange(true, std::memory_order_acquire))
        {
            CHUNK_INVARIANT_FAILED("dekker::choose_next_phase_protocol() called by two threads at once: it runs "
                                   "only at a phase end, where no thread writes or reads through the handshake");
        }
    }
}

/// @brief Exit of choose_next_phase_protocol(), check builds.
inline void leave_choice() noexcept
{
    if constexpr (build_config::any_check)
    {
        choosing.store(false, std::memory_order_release);
    }
}

/// @brief enter_choice() / leave_choice() around the choice, every return.
struct ChoiceGuard
{
    ChoiceGuard() noexcept
    {
        enter_choice();
    }
    ~ChoiceGuard()
    {
        leave_choice();
    }
    ChoiceGuard(const ChoiceGuard&)            = delete ("a scope guard: a copy would end the choice twice");
    ChoiceGuard& operator=(const ChoiceGuard&) = delete ("a scope guard: a copy would end the choice twice");
    ChoiceGuard(ChoiceGuard&&)                 = delete ("a scope guard: a copy would end the choice twice");
    ChoiceGuard& operator=(ChoiceGuard&&)      = delete ("a scope guard: a copy would end the choice twice");
};

/**
 * @brief Between two phases: the shape of the next one, from the cost of the
 *        rare side in the phase just ended.
 * @details The asymmetric shape trades a fence on every write for a membarrier()
 *          on the rare side. That pays while the rare side stays rare; a phase
 *          that compresses densely (bulk fills, short per-rank candidate lists
 *          at high thread counts) issues them back to back, each costing more
 *          with every CPU interrupted (265 us at 256 threads on GH200,
 *          combined). When the membarrier() calls took more than
 *          switch_to_symmetric of the phase, the next phase runs symmetric; once
 *          a symmetric phase's calls, at the cost last measured, would take less
 *          than back_to_asymmetric, the next runs asymmetric again.
 *
 *          SAFE ONLY WHERE NO THREAD WRITES OR READS through the handshake: both
 *          sides of a phase must use one shape. The phase ends of the OpenMP
 *          contract are such points: the application's team has joined, the
 *          end-of-phase passes have not started, and the forks of their regions
 *          and of the next phase's publish the new value. Those passes run in the
 *          new shape and count towards the next phase. Single-threaded: a choice
 *          made while a phase runs could change asymmetric_mode under its
 *          writers, and phase_start and ns_per_request are plain variables. The
 *          counters are taken with exchange(0) and lose nothing either way.
 *          Check builds stop on two callers at once (ChoiceGuard); the callers
 *          (type_state_registry.cpp) run it with no team active.
 */
inline void choose_next_phase_protocol() noexcept
{
    if constexpr (chunk_config::asymmetric_dekker)
    {
        constexpr double switch_to_symmetric = 0.10;
        constexpr double back_to_asymmetric  = 0.05;

        static double ns_per_request = 0.0; // last asymmetric phase's

        const ChoiceGuard _; // P2169: unnamed, alive to the end of the scope

        const auto now      = std::chrono::steady_clock::now();
        const auto requests = phase_heavy_requests.exchange(0, std::memory_order_relaxed);
        const auto chain_ns = phase_membarrier_ns.exchange(0, std::memory_order_relaxed);
        if (!membarrier_ready.load(std::memory_order_relaxed) || protocol_choice() != ProtocolChoice::automatic)
        {
            return;
        }
        const double phase_ns = std::chrono::duration<double, std::nano>(now - phase_start).count();
        phase_start           = now;
        if (phase_ns <= 0.0)
        {
            return;
        }
        const bool asym = asymmetric_mode.load(std::memory_order_relaxed);
        double     cost = 0.0;
        if (asym)
        {
            cost = static_cast<double>(chain_ns);
            if (requests != 0)
            {
                ns_per_request = cost / static_cast<double>(requests);
            }
        }
        else
        {
            cost = static_cast<double>(requests) * ns_per_request;
        }
        const double share = cost / phase_ns;
        bool         next  = asym;
        if (asym && share > switch_to_symmetric)
        {
            next = false;
        }
        else if (!asym && share < back_to_asymmetric)
        {
            next = true;
        }
        asymmetric_mode.store(next, std::memory_order_relaxed);
        CHUNK_LOG(debug, compress,
                  "dekker: phase of {:.1f} ms, {} heavy barriers, {:.1f} % in membarrier ({}): next {}", phase_ns / 1e6,
                  requests, 100.0 * share, asym ? "measured" : "estimated", next ? "asymmetric" : "symmetric");
        chosen_phases.fetch_add(1, std::memory_order_relaxed);
        if (!next)
        {
            symmetric_phases.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

/// @brief Is the writer side running the light (asymmetric) announce?
[[nodiscard]] inline bool asymmetric_active() noexcept
{
    if constexpr (!chunk_config::asymmetric_dekker)
    {
        return false;
    }
    else
    {
        return asymmetric_mode.load(std::memory_order_relaxed);
    }
}

/// @brief What Runtime::chunk_stats() reports as the handshake in use.
[[nodiscard]] inline const char* protocol_name() noexcept
{
    if constexpr (!chunk_config::asymmetric_dekker)
    {
        if constexpr (chunk_config::tsan_build)
        {
            return "symmetric (fences; ThreadSanitizer build)";
        }
        else
        {
            return "symmetric (fences; no membarrier on this platform)";
        }
    }
    else
    {
        if (!membarrier_ready.load(std::memory_order_relaxed))
        {
            return "symmetric (fences; membarrier registration FAILED, kernel < 4.14 or seccomp)";
        }
        switch (protocol_choice())
        {
            case ProtocolChoice::asymmetric:
                return "asymmetric (plain store + membarrier on the rare side; CHUNK_DEKKER)";
            case ProtocolChoice::symmetric:
                return "symmetric (fences; CHUNK_DEKKER)";
            default:
                // The choice per phase is made at OpenMP phase ends only (config.h).
                return build_config::use_openmp
                           ? "per phase (asymmetric, symmetric after a phase dense in membarriers)"
                           : "asymmetric (plain store + membarrier on the rare side; auto: no choice per phase "
                             "outside OpenMP)";
        }
    }
}
} // namespace dekker

/**
 * @brief Dekker handshakes between element writers, compression passes and flushes.
 *
 * @details A compression pass must not steal a chunk while another thread is inside a
 *          write critical section on it: it would free the buffer that writer is about
 *          to touch; nor while a flush replays writes. The write path is hot and has no
 *          lock; the sides use Dekker-style handshakes:
 *
 *          - the writer announces itself (announce_write()), then checks the chunk's
 *            steal mark (CompressionManager::must_defer_write());
 *          - the compressor marks its chunks and counts itself in, issues
 *            dekker::heavy_barrier(), then waits until no writer is on a marked chunk
 *            (any_thread_writing_on_marked());
 *          - the flusher announces itself (announce_flush()), then waits out the
 *            compressors that may steal; the compressor, once it may, looks for
 *            flushers (any_thread_flushing()) and backs off.
 *
 *          Each side needs a full barrier between its announce and its look at
 *          the other: a plain store plus an acquire load lets both proceed, even
 *          on x86. Symmetric shape: a seq_cst fence on both sides; asymmetric: a
 *          compiler barrier on the writer side and a membarrier() on the rare
 *          side (chunk_config::asymmetric_dekker). announce_write() and
 *          announce_flush() exist so that no call site can announce without its
 *          ordering; see announce_write() for both proofs, and
 *          docs/synchronisation_dekker_fr.md.
 *
 *          This class owns only the writers' flags and the count of flushes. The
 *          compressors' own counts (hard_inflight_, stealing_inflight_) live in
 *          CompressionManager.
 *
 *          It exists only in threaded builds (build_config::threaded); the serial
 *          build gets the empty specialisation below.
 *
 * @tparam ProxyT    proxy type: it keys the static state, one independent
 *                 handshake per (variant, T)
 * @tparam Enabled build_config::threaded; never pass it explicitly
 */
template <typename ProxyT, bool Enabled = build_config::threaded>
class WriteCompressSyncPolicy
{
  public:
    /// @brief One writer flag per thread, on its own cache line: the chunk the
    ///        rank is writing, or nullptr.
    /// @details Per thread, not a shared counter, which every write would turn
    ///          into a cache-line storm; the scan cost goes to the rare reader,
    ///          any_thread_writing_on_marked().
    ///
    ///          A pointer rather than a bool: the compressor's writer window
    ///          waits for "no writer on a marked chunk", not "no writer anywhere",
    ///          which at high thread counts waits very often. enqueue_tag() marks an
    ///          enqueue in progress on this rank.
    struct alignas(128) WritingFlag
    {
        std::atomic<const void*> v{nullptr}; ///< The chunk being written, or nullptr.
    };

    WriteCompressSyncPolicy() noexcept = default;

    WriteCompressSyncPolicy(const WriteCompressSyncPolicy&) =
        delete ("the state is static, one per (variant, type): an instance is a handle, not a value");
    WriteCompressSyncPolicy& operator=(const WriteCompressSyncPolicy&) =
        delete ("the state is static, one per (variant, type): an instance is a handle, not a value");
    WriteCompressSyncPolicy(WriteCompressSyncPolicy&&) =
        delete ("the state is static, one per (variant, type): an instance is a handle, not a value");
    WriteCompressSyncPolicy& operator=(WriteCompressSyncPolicy&&) =
        delete ("the state is static, one per (variant, type): an instance is a handle, not a value");

    ~WriteCompressSyncPolicy() = default;

    /**
     * @brief Allocate the per-thread writer flags, once per instantiation.
     * @post per_thread_writing holds CHUNK_PMP_THREAD_CAPACITY flags and
     *       num_thread_flushing is zero.
     * @note Idempotent (std::call_once); callers may invoke it freely.
     */
    static void ensure_initialized();

    /**
     * @brief Writer-side Dekker announce: raise the flag, then order it before
     *        the caller's look at the other side.
     *
     * @details Two shapes, chosen by chunk_config::asymmetric_dekker and
     *          dekker::asymmetric_active():
     *
     *          ASYMMETRIC (the fast one): a RELAXED store of our flag and a
     *          compiler barrier (atomic_signal_fence), no CPU fence. The CPU may
     *          make the store visible after the caller's load -- exactly
     *          what a Dekker forbids, and here the other side repairs it. The
     *          compressor / flusher announces itself with a seq_cst RMW, then
     *          calls dekker::heavy_barrier(): membarrier() runs a full barrier
     *          on every CPU executing one of our threads, at some instant of
     *          each writer's instruction stream, before returning. For a given
     *          writer, its store S and its load L are ordered S before L in
     *          program order, and that instant falls either
     *            - before both: L executes after the barrier, so it sees the
     *              opponent's announce (visible before the syscall) -> slow path;
     *            - between S and L: S is drained by the barrier, the opponent's
     *              scan after the syscall sees our flag -> it waits;
     *            - after both: L was already executed, so S was too (it precedes
     *              L in program order and the barrier drains the store buffer):
     *              the scan sees our flag -> it waits.
     *          Exactly one side proceeds. The compiler barrier keeps S before L
     *          in program order; without it the compiler could hoist the load.
     *          Same argument as membarrier(2) itself (and Folly's
     *          asymmetricHeavyBarrier).
     *
     *          SYMMETRIC (non-Linux and TSan builds, and the run-time fallback
     *          when membarrier registration fails): seq_cst store + seq_cst fence, the
     *          opponent likewise; the caller's load may then be relaxed. By
     *          [atomics.order]: with A our store, X our fence, Y the opponent's
     *          fence and B the opponent's acquire-load of our flag, if X
     *          precedes Y in the total order S then B sees A (the opponent
     *          waits); otherwise Y precedes X, and by the same rule with the
     *          roles swapped OUR load after X sees the opponent's announce (we
     *          take the slow path). Never both.
     *
     * @param thr   calling thread's rank
     * @param chunk the chunk about to be written (or enqueued on): what the
     *              compressor's window looks for, see WritingFlag
     * @see announce_flush for the mirror image on the flush side, and
     *      CompressionManager::start() for the compressor's
     */
    // always_inline: otherwise gcc -O3 may outline it (the fallback branch
    // tips its heuristic), a call on every element write.
    [[gnu::always_inline]] static void announce_write(int thr, const void* chunk) noexcept;

    /**
     * @brief What a deferred enqueue publishes in its writer flag: non-null
     *        (is_thread_writing), but no chunk, so the compressor's window
     *        (any_thread_writing_on_marked) does not wait.
     * @details An enqueue runs because the chunk is marked: with the chunk's
     *          address in the flag, a pass parked in start() would wait, on its yield
     *          budget, for the writers its own mark sent to the slow path.
     *          The enqueue touches no buffer of the chunk (only the deferred maps
     *          and the pending counter, untouched by the passes):
     *          formal/writer_compressor.c lowers the flag before the capture.
     */
    [[nodiscard]] static const void* enqueue_tag() noexcept
    {
        return &enqueue_tag_;
    }

    /**
     * @brief Lower this thread's writer flag, ending its critical section.
     * @param thr calling thread's rank
     */
    static void end_write(int thr) noexcept
    {
        if constexpr (chunk_config::ring_log_debug)
        {
            ring_log(get_tid(), EventCode::policy_end_write, static_cast<uint32_t>(thr));
        }

        per_thread_writing[thr].v.store(nullptr, std::memory_order_release);
    }

    /**
     * @brief Is any rank inside a write critical section ON A MARKED CHUNK?
     * @tparam ChunkT the chunk type the flags point to (the policy's proxy
     *                writes one chunk type)
     * @param max_thr number of ranks to scan
     * @return true as soon as one rank's flag points to a chunk whose
     *         steal_mark_ is set
     * @note The compressor's writer window (CompressionManager::start()): writers of
     *       unmarked chunks are neither waited for nor steered away. The pointer read is
     *       a live chunk: a rank clears its flag before its write returns, and an array
     *       torn down inside a region waits for the caller's read section before it frees
     *       its chunks (ArrayChunkCore::await_chunk_readers()).
     */
    template <typename ChunkT>
    static bool any_thread_writing_on_marked(int max_thr) noexcept;

    /**
     * @brief Is rank @p thr currently inside its write critical section?
     * @param thr rank to test
     * @return true while that rank is writing
     * @note For the write engine's any_check assertions, on the caller's own flag.
     *       A flusher takes the rank's lock instead (CompressionManager::enqueue_lock()).
     */
    static bool is_thread_writing(int thr) noexcept
    {
        return per_thread_writing[thr].v.load(std::memory_order_acquire) != nullptr;
    }

    /**
     * @brief seq_cst flavour of is_thread_writing(), for the any_check Dekker
     *        assertions.
     * @param thr rank to test -- in practice the caller's own
     * @return true while that rank is writing
     * @note A thread verifying its OWN flag must be in the same total order S as
     *       the announce it just performed, which an acquire load does not give.
     */
    static bool is_thread_writing_seq(int thr) noexcept
    {
        return per_thread_writing[thr].v.load(std::memory_order_seq_cst) != nullptr;
    }

    /**
     * @brief Does rank @p thr hold its writer flag on @p chunk -- is it inside
     *        a write critical section on THAT chunk?
     * @tparam ChunkT the chunk type
     * @param thr   rank to test -- the caller's own
     * @param chunk the chunk
     * @return true while that rank's flag is @p chunk's address
     * @note For a thread reading its OWN flag (wait_before_materialise()): a
     *       relaxed load suffices, no other thread writes a rank's flag.
     */
    template <typename ChunkT>
    static bool is_thread_writing_on(int thr, const ChunkT* chunk) noexcept
    {
        return per_thread_writing[thr].v.load(std::memory_order_relaxed) == chunk;
    }

    /**
     * @brief Flusher-side Dekker announce: enter the section, then the heavy
     *        barrier.
     * @details The rare side: seq_cst increment, then dekker::heavy_barrier(),
     *          before the wait for the compressors that may steal. See
     *          announce_write() for the argument.
     */
    static void announce_flush() noexcept
    {
        begin_flush();
        dekker::heavy_barrier();
    }

    /**
     * @brief Leave a flush critical section.
     * @details Release publishes "this flush is done". An RMW, not a store, so
     *          concurrent begin/end cannot lose an update.
     */
    static void end_flush() noexcept
    {
        num_thread_flushing.fetch_sub(1, std::memory_order_release);
    }

    /**
     * @brief Is ANY thread currently inside a flush critical section?
     * @param max_thr unused -- kept for symmetry with any_thread_writing()
     * @return true while at least one flush is in progress
     * @note O(1) counter load. seq_cst to join the Dekker total order with
     *       begin_flush()'s increment.
     */
    static bool any_thread_flushing([[maybe_unused]] int max_thr) noexcept
    {
        return num_thread_flushing.load(std::memory_order_seq_cst) > 0;
    }

    /**
     * @brief Is ANY rank currently inside a write critical section?
     * @param max_thr number of ranks to scan
     * @return true as soon as one raised flag is found
     * @note O(max_thr). The window of a compressor without the per-chunk marks, which
     *       every threaded build has (chunk_config::use_chunk_steal_mark).
     */
    static bool any_thread_writing(int max_thr) noexcept;

  private:
    static constexpr char enqueue_tag_ = 0; ///< Its address is enqueue_tag().

    /**
     * @brief Raise this thread's writer flag.
     * @param thr   calling thread's rank
     * @param chunk the chunk being written, published in the flag
     * @warning Do NOT call directly to announce a write: without the fence that
     *          follows it, the handshake is unsound on weakly-ordered targets.
     *          Use announce_write().
     */
    static void begin_write(int thr, const void* chunk) noexcept
    {
        if constexpr (chunk_config::ring_log_debug)
        {
            ring_log(get_tid(), EventCode::policy_begin_write, static_cast<uint32_t>(thr));
        }

        per_thread_writing[thr].v.store(chunk, std::memory_order_seq_cst);
    }

    /**
     * @brief Enter a flush critical section.
     * @details While any flush is in progress, start() returns false: no compressor
     *          steals under the replay. The increment is seq_cst: the flush side's
     *          place in the Dekker total order start() depends on.
     * @post Must be paired with end_flush().
     * @warning Like begin_write(), this is not an announce: use announce_flush().
     */
    static void begin_flush() noexcept
    {
        // seq_cst: Dekker handshake with CompressionManager::start().
        num_thread_flushing.fetch_add(1, std::memory_order_seq_cst);
    }

    /// @brief One writer flag per thread rank, sized by ensure_initialized().
    static inline constinit internal::Immortal<std::vector<WritingFlag>> per_thread_writing_storage_{};
    static std::vector<WritingFlag>& per_thread_writing; // defined below the class (nvc++)

    /// @brief Number of threads currently inside a flush critical section
    ///        (begin_flush()/end_flush()).
    /// @details A counter, not a per-thread flag array: the only query is "is ANY
    ///          thread flushing?", asked by every pass (start(), block_pass_precheck.h):
    ///          one load instead of an O(max_thr) scan. IsolatedAtomic, not alignas(128)
    ///          on the variable: that aligns its start only, and the compiler may put
    ///          dekker::asymmetric_mode, read by every write, on its line (isolated.h).
    static inline IsolatedAtomic<int> num_thread_flushing{0};
};

// The references, out of the class for nvc++ (chunk/internal/immortal.h).
template <typename ProxyT, bool Enabled>
std::vector<typename WriteCompressSyncPolicy<ProxyT, Enabled>::WritingFlag>&
    WriteCompressSyncPolicy<ProxyT, Enabled>::per_thread_writing =
        WriteCompressSyncPolicy<ProxyT, Enabled>::per_thread_writing_storage_.value;

/**
 * @brief Serial specialisation: empty, since a single thread cannot race itself.
 * @tparam ProxyT proxy type the policy would be instantiated for
 */
template <typename ProxyT>
class WriteCompressSyncPolicy<ProxyT, false>
{
};

} // namespace shrink_array

#include "chunk/internal/write_compress_sync_policy_inline.h" // the template bodies
