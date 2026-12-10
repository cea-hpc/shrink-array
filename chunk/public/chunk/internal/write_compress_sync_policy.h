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
 * @details membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) makes every CPU that
 *          is running a thread of this process execute a full memory barrier
 *          (an IPI, or the barrier a context switch implies) and returns only
 *          once all have. Cost: some tens of microseconds at 64 threads, paid
 *          on the rare side only; chunk_config::asymmetric_dekker explains the
 *          trade, Runtime::chunk_stats() counts the calls (gate start / flush /
 *          driver).
 *
 *          The expedited command must be registered once, before use;
 *          register_membarrier() does so from the policy's ensure_initialized(),
 *          i.e. from the first array's constructor of each element type --
 *          before any parallel write -- and runs its body once per process,
 *          however many policies reach it at once. A failed registration
 *          (kernel < 4.14, seccomp, not Linux) leaves membarrier_ready false
 *          and every announce below keeps its symmetric shape, so the
 *          protocol is never weaker than the symmetric one, only faster when
 *          it can be.
 */
/// @brief A std::atomic<T> alone on its 128 bytes: alignas on the TYPE makes
///        sizeof 128, so nothing follows it on the line (as OmptSuspendCounter).
/// @details For the globals below. alignas on a VARIABLE only aligns its start:
///          the compiler then packs other globals after it, and which ones
///          depends on the compiler. In the llvm build on GH200
///          asymmetric_mode, read by every write, shared its line with
///          num_thread_flushing (fetch_add / fetch_sub per flush) and the
///          heavy-barrier counters: 92 % of the cycles of zero_any
///          assign_impl<double> stalled on that line at 256 threads (41 % at
///          128), the init loops of shrink_bench zero_any@dyn 2.3 s slower
///          than at 128 threads, where gnu's, laid out otherwise, were not.
///          128, not 64: adjacent-line prefetch.
template <typename T>
struct alignas(128) IsolatedAtomic : public std::atomic<T>
{
    using std::atomic<T>::atomic;
    using std::atomic<T>::operator=;
};
static_assert(sizeof(IsolatedAtomic<std::uint64_t>) == 128 && sizeof(IsolatedAtomic<bool>) == 128,
              "IsolatedAtomic must fill its alignment");

namespace dekker
{
/// @brief True once membarrier() is registered and heavy_barrier() may rely on it.
/// Written once per process, before the parallel regions, by register_membarrier();
/// atomic so the readers need no other ordering (a relaxed load is a plain
/// load on every target). Alone on its line (IsolatedAtomic): read on the
/// heavy side, never next to a counter.
inline IsolatedAtomic<bool> membarrier_ready{false};

/// @brief The shape of the CURRENT phase: true = asymmetric (membarrier
///        registered, and choose_next_phase_protocol() kept it). Read by
///        every announce; written only where no thread writes -- at the
///        registration, before the parallel writes, and between two phases --
///        so a phase never sees it change. Alone on its line (IsolatedAtomic):
///        every write reads it, so no counter written during a phase may share it.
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
///        `symmetric`; unset, empty or `0` is `auto` (the rule of
///        docs/environment_variables.md), any other value too, with a warning.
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
///        summed duration of the membarrier() calls issued for them (one
///        issuer at a time: the time the phase spent in a chain of them).
///        choose_next_phase_protocol() takes them with exchange(0): a count
///        added during the choice lands in the next phase, it is not lost.
///        Written during a phase: each alone on its line (IsolatedAtomic).
inline IsolatedAtomic<std::uint64_t> phase_heavy_requests{0};
inline IsolatedAtomic<std::uint64_t> phase_membarrier_ns{0};
/// @brief Phases run symmetric by choose_next_phase_protocol(), for
///        Runtime::chunk_stats().
inline std::atomic<std::uint64_t> symmetric_phases{0};
/// @brief Phases ended with the choice made.
inline std::atomic<std::uint64_t> chosen_phases{0};
/// @brief Start of the current phase, for its share in membarrier() calls:
///        the registration, then each phase end. Written single-threaded.
inline std::chrono::steady_clock::time_point phase_start{};

/// @brief Bodies of register_membarrier() run: 1 once the first array of the
///        process is built, whatever the number of policies (element types)
///        that reach it, and from however many threads at once.
///        membarrier_init_validation checks it.
inline std::atomic<unsigned> registrations{0};

/// @brief Register MEMBARRIER_CMD_PRIVATE_EXPEDITED for this process.
/// @return true if heavy_barrier() will use it.
/// @details Once per PROCESS, not per caller: every policy (one per element
///          type) calls it from its own once-only ensure_initialized(), and
///          the first arrays of two element types may be built on two
///          threads at once. The body is a function-local static's
///          initialiser, so it runs once and the other callers wait for it
///          (and see its stores); a second body would write phase_start
///          under the first and could rewrite asymmetric_mode under a phase
///          another thread had already started. A failed registration is
///          not retried either. The body runs in every threaded build (only
///          the syscall depends on chunk_config::asymmetric_dekker), so
///          `registrations` counts it everywhere: membarrier_init_validation
///          checks the 1.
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

/// @brief Combining of concurrent heavy barriers: tickets handed out to the
///        membarrier() calls, in issue order (one issuer at a time). Written
///        during a phase, as the two below: each alone on its line.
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
    // The writers announce with a compiler barrier only: this call is the
    // whole of their ordering. Registered, it does not fail (membarrier(2):
    // EPERM only unregistered); if it does anyway -- a seccomp filter
    // installed after the registration -- the handshake no longer holds, and
    // a pass could free the buffer a writer is in. Stop, every build.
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
 * @brief The rare side's barrier: a seq_cst fence, and -- asymmetric
 *        protocol, membarrier registered -- a barrier on every other thread
 *        of the process too.
 * @details The fence stays in both shapes: it is what the symmetric proof
 *          needs, and under the asymmetric one it orders this thread's own
 *          announce before the syscall, which membarrier(2) requires of the
 *          caller anyway.
 *
 *          COMBINED: the caller needs a membarrier() that STARTS after its
 *          announce, not one of its own. It takes the ticket count after its
 *          fence; any membarrier whose ticket is above it was issued after
 *          that load (the tickets are a seq_cst RMW, the issuer's syscall
 *          follows it), so it orders every running thread after the caller's
 *          announce, and its return -- published by membarrier_done, acquired
 *          here -- orders their earlier stores before the caller's next loads.
 *          That is the guarantee of a call of its own (the sequence counters
 *          of expedited RCU, the same argument). One thread issues at a time;
 *          the others wait for a ticket that covers them, or issue it.
 *          Without it, at 256 threads on GH200 the kernel serialised the
 *          concurrent calls of the bulk-init passes: ~35 000 calls at 17 ms
 *          each, 1 000 s of system time, 2 s more in init (December 2026).
 */
inline void heavy_barrier() noexcept
{
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if constexpr (chunk_config::asymmetric_dekker)
    {
#if defined(__linux__) && defined(SYS_membarrier)
        // Counted in both shapes: a symmetric phase still tells
        // choose_next_phase_protocol() what the asymmetric one would cost.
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
    ChoiceGuard(const ChoiceGuard&)            = delete;
    ChoiceGuard& operator=(const ChoiceGuard&) = delete;
    ChoiceGuard(ChoiceGuard&&)                 = delete;
    ChoiceGuard& operator=(ChoiceGuard&&)      = delete;
};

/**
 * @brief Between two phases: the shape of the next one, from the cost of the
 *        rare side in the phase just ended.
 * @details The asymmetric shape trades a fence on every write for a
 *          membarrier() on the rare side. That pays while the rare side stays
 *          rare; a phase that compresses densely -- the bulk fills, whose
 *          per-rank candidate lists are short at high thread counts -- issues
 *          them back to back, and each costs more with every CPU it
 *          interrupts (265 us at 256 threads on GH200, combined). When the
 *          chain of membarrier() calls took more than switch_to_symmetric of
 *          the phase, the next phase runs symmetric; once a symmetric phase's
 *          calls, at the cost last measured, would take less than
 *          back_to_asymmetric, the next runs asymmetric again.
 *
 *          SAFE ONLY WHERE NO THREAD WRITES OR READS through the handshake:
 *          both sides of a phase must use one shape. The phase ends of the
 *          OpenMP contract are such points: the application's team has
 *          joined and the end-of-phase passes have not started; the forks of
 *          their regions, and of the next phase's, publish the new value.
 *          Those passes run in the new shape and count towards the next
 *          phase. Elsewhere the shape stays what it was. Single-threaded: the
 *          state below is the caller's alone. That contract carries the
 *          protocol, not only the statistics: a choice made while a phase
 *          runs could change asymmetric_mode under its writers, and
 *          phase_start and ns_per_request are plain variables. The counters
 *          are taken with exchange(0) and lose nothing either way. Check
 *          builds stop on two callers at once (ChoiceGuard); the callers
 *          (type_state_registry.cpp) run it with no team active.
 */
inline void choose_next_phase_protocol() noexcept
{
    if constexpr (chunk_config::asymmetric_dekker)
    {
        constexpr double switch_to_symmetric = 0.10;
        constexpr double back_to_asymmetric  = 0.05;

        static double ns_per_request = 0.0; // last asymmetric phase's

        [[maybe_unused]] const ChoiceGuard guard;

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
 * @brief Dekker handshake between element writers and compression/flush passes.
 *
 * @details A compression pass, or a cross-rank flush, must not run while another
 *          thread is inside a write critical section: it would move or free the
 *          buffer that writer is about to touch. There is no lock on the write
 *          path -- it is the hot path -- so the two sides synchronise with a
 *          Dekker-style handshake instead:
 *
 *          - the writer announces itself (announce_write()) and then checks
 *            whether any flush is in progress;
 *          - the flusher announces itself (announce_flush()) and then checks
 *            whether any writer is active (any_thread_writing()).
 *
 *          A Dekker needs a full barrier between each side's announce and its
 *          look at the other side: a plain store plus an acquire load lets both
 *          sides miss each other and proceed together, even on x86. Where that
 *          barrier sits is the protocol's shape (chunk_config::asymmetric_dekker):
 *          symmetric, a seq_cst fence on both sides; asymmetric, nothing but a
 *          compiler barrier on the writer side and a membarrier() on the rare
 *          side, which runs the barrier on every CPU of the process.
 *          announce_write() and announce_flush() exist precisely so that no call
 *          site can announce without its ordering -- see announce_write() for
 *          both proofs, and docs/synchronisation_dekker_fr.md.
 *
 *          This class owns ONLY the write/flush handshake state. The
 *          compressors' own counts (hard_inflight_, stealing_inflight_) live in
 *          CompressionManager.
 *
 *          The whole policy is OpenMP-only; the serial build gets the empty
 *          specialisation below, since a single thread cannot race with itself.
 *
 * @tparam ProxyT    proxy type the policy is instantiated for -- it keys the static
 *                 state, giving one independent handshake per (variant, T)
 * @tparam Enabled build_config::threaded; never pass it explicitly
 */
template <typename ProxyT, bool Enabled = build_config::threaded>
class WriteCompressSyncPolicy
{
  public:
    /// @brief One writer flag, padded to its own cache line: the chunk the
    ///        rank is writing, or nullptr.
    /// @details Per-thread, not a shared counter: a counter written on every
    ///          write is a cache-line storm. The write side pays only for its
    ///          own line; the scan cost goes to the rare reader,
    ///          any_thread_writing().
    ///
    ///          A pointer rather than a bool (same store, same line): the
    ///          compressor's writer window becomes "no writer on a chunk I
    ///          MARKED" (any_thread_writing_on_marked) instead of "no writer
    ///          anywhere", which at high thread counts makes the compressor wait
    ///          very often. "Non-null" keeps the flag's other meaning, an enqueue
    ///          in progress on this rank, for the flushers (is_thread_writing).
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
     * @details Packaged as one verb so that no call site can announce without
     *          the ordering. Two shapes, chosen by chunk_config::asymmetric_dekker
     *          and dekker::asymmetric_active():
     *
     *          ASYMMETRIC (the fast one): a RELAXED store of our flag and a
     *          compiler barrier (atomic_signal_fence). No CPU fence at all: on
     *          AArch64 this is `str` followed by the caller's plain `ldr`s. The
     *          CPU may make the store visible after the load -- that is exactly
     *          what a Dekker forbids, and here the OTHER side repairs it. The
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
     * @brief What a deferred enqueue publishes in its writer flag: non-null, so
     *        the flushers see the enqueue (is_thread_writing), but no chunk, so
     *        the compressor's window (any_thread_writing_on_marked) does not
     *        wait for it.
     * @details An enqueue runs because the chunk is marked: with the chunk's
     *          address in the flag, a pass parked in start() waited for the very
     *          writers its mark had sent to the slow path, on its yield budget.
     *          The enqueue touches no buffer of the chunk (only the deferred
     *          maps and the pending counter, which the passes do not touch):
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
     * @note The compressor's writer window with the per-chunk marks
     *       (CompressionManager::start()): the writers of unmarked chunks are
     *       not in its way and are not waited for -- nor steered away. The
     *       pointer read here is a live chunk: a rank clears its flag before
     *       its write returns, and chunks die outside parallel regions only.
     */
    template <typename ChunkT>
    static bool any_thread_writing_on_marked(int max_thr) noexcept;

    /**
     * @brief Is rank @p thr currently inside its write critical section?
     * @param thr rank to test
     * @return true while that rank is writing
     * @note Used by flush_chunk_all_ranks() to wait for one specific rank's map
     *       to go quiescent before scanning it cross-thread.
     */
    static bool is_thread_writing(int thr) noexcept
    {
        return per_thread_writing[thr].v.load(std::memory_order_acquire) != nullptr;
    }

    /**
     * @brief seq_cst flavour of is_thread_writing(), for self-diagnostics only.
     * @param thr rank to test -- in practice the caller's own
     * @return true while that rank is writing
     * @note Exists for the any_check Dekker assertions: a thread verifying its
     *       OWN flag must participate in the same total order S as the announce
     *       it just performed, which the acquire-load form does not guarantee.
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
     *       relaxed load returns what this thread stored, in program order;
     *       no other thread writes a rank's flag.
     */
    template <typename ChunkT>
    static bool is_thread_writing_on(int thr, const ChunkT* chunk) noexcept
    {
        return per_thread_writing[thr].v.load(std::memory_order_relaxed) == chunk;
    }

    /**
     * @brief Flusher-side Dekker announce: enter the section, then the heavy
     *        barrier.
     * @details The rare side: seq_cst increment, then dekker::heavy_barrier()
     *          -- a seq_cst fence, plus membarrier() under the asymmetric
     *          protocol -- before scanning the writer flags. See
     *          announce_write() for both arguments; this is their other half.
     */
    static void announce_flush() noexcept
    {
        begin_flush();
        dekker::heavy_barrier();
    }

    /**
     * @brief Leave a flush critical section.
     * @details Release ordering publishes "this flush is done". An atomic RMW
     *          rather than a store, so concurrent begin/end from different
     *          threads can never lose an update.
     */
    static void end_flush() noexcept
    {
        num_thread_flushing.fetch_sub(1, std::memory_order_release);
    }

    /**
     * @brief Is ANY thread currently inside a flush critical section?
     * @param max_thr unused -- kept for symmetry with any_thread_writing()
     * @return true while at least one flush is in progress
     * @note O(1) counter load. seq_cst so it joins the Dekker total order with
     *       begin_flush()'s increment; the writer has already done its own
     *       seq_cst store and fence before reaching here.
     */
    static bool any_thread_flushing([[maybe_unused]] int max_thr) noexcept
    {
        return num_thread_flushing.load(std::memory_order_seq_cst) > 0;
    }

    /**
     * @brief Is ANY rank currently inside a write critical section?
     * @param max_thr number of ranks to scan
     * @return true as soon as one raised flag is found
     * @note O(max_thr). Acceptable because only the rare flush/compress side
     *       calls it; the hot write path never does.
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
     * @details While any flush is in progress, compressors calling start() back
     *          off and return false, giving the flush exclusive write access.
     *          The increment is seq_cst: it is the flush side's place in the
     *          Dekker total order that start() depends on.
     * @post Must be paired with end_flush().
     * @warning Like begin_write(), this is not an announce: use announce_flush()
     *          when the caller then inspects the writer flags.
     */
    static void begin_flush() noexcept
    {
        // seq_cst: Dekker handshake with the deferred-enqueue path
        // (to_be_queued_for_deferred_processing) and start().
        num_thread_flushing.fetch_add(1, std::memory_order_seq_cst);
    }

    /// @brief One writer flag per thread rank, sized by ensure_initialized().
    static inline constinit internal::Immortal<std::vector<WritingFlag>> per_thread_writing_storage_{};
    static std::vector<WritingFlag>& per_thread_writing; // defined below the class (nvc++)

    /// @brief Number of threads currently inside a flush critical section
    ///        (begin_flush()/end_flush()).
    /// @details A counter, not a per-thread flag array: the only query is "is
    ///          ANY thread flushing?". The asymmetry with per_thread_writing is
    ///          deliberate: this is written only on the RARE flush path, and it
    ///          makes the HOT reader any_thread_flushing() (every deferred
    ///          enqueue, start()) one O(1) load instead of an O(max_thr) scan,
    ///          which was a significant share of the enqueue cost at high
    ///          thread counts. IsolatedAtomic, not alignas(128) on the
    ///          variable: that aligned its start only, and the llvm build put
    ///          dekker::asymmetric_mode, read by every write, on its line.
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
