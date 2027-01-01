/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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

#include <algorithm> // std::ranges::contains (the registered sizes), std::copy_n (the registry table),
                     // std::ranges::any_of (the manager fan-outs)
#include <cstddef>   // std::size_t (the reuse-pool byte counts)
#include <mutex>     // std::mutex, std::scoped_lock
#include <atomic>    // std::atomic_flag (the serial flush owner), memory_order_*
#include <memory>    // for unique_ptr
#include <optional>  // SerialFlushOwnership
#include <ranges>    // std::views::transform, std::ranges::to (clear_list_block_free's bucket counts)
#include <utility>   // std::move
#include <vector>    // for vector
#include <malloc.h>  // malloc_trim, mallopt

#include "chunk/config.h"                       // build_config::threaded / use_openmp, chunk_config
#include "chunk/internal/singleton.h"           // Singleton
#include "chunk/internal/type_state.h"          // TypeStateInterface, TypeStateParallelImpl
#include "chunk/internal/type_state_registry.h" // the declarations defined here
#include "chunk/internal/churn_counters.h"      // churn::note_program_phase_end
#include "chunk/internal/pmp_chunk.h" // CHUNK_PMP_THREAD_RANK / _RANK_BOUND / _NUM_THREADS, chunk_rank_cache, pmp::team, current_team

#include "chunk/internal/deferred_op_pool.h"           // for reset_all
#include "chunk/internal/phase_guard.h"                // check-build guard of the phase protocol
#include "chunk/internal/read_reclaim.h"               // read_reclaim::PassScope (force_compress_all)
#include "chunk/internal/write_compress_sync_policy.h" // dekker::choose_next_phase_protocol
#include "chunk/phases.h"                              // the declarations of the phase functions below
#include "chunk/runtime.h"                             // Runtime::init (ensure_ready)

// Must stay a directive: a std-alloc build does not put fast_allocators/public on the
// include path, so the header is unreachable there. Same for the calls into it below.
#if !CHUNK_OPT_STD_ALLOC
    #include "fast_allocators/slab_arena.h" // step-1 arena RSS instrumentation, value_arena (the trim)
#endif

namespace shrink_array
{
/// @brief Empty registry; warns once if the OMPT tool this build relies on is
///        not loaded (check_ompt_tool_loaded).
TypeStateRegistry::TypeStateRegistry()
{
    // Weak: absent from a NO_OMPT_TOOL library (phases.h).
    if (&check_ompt_tool_loaded != nullptr)
    {
        check_ompt_tool_loaded();
    }
    // Defined in gomp_region_end.cpp only. The call also makes the linker take that object
    // from a static library, before a libgomp that would come first on the command line.
    if constexpr (chunk_config::compress_at_region_end || build_config::automatic_phases)
    {
        check_region_end_hook();
    }
}

void TypeStateRegistry::ensure_ready()
{
    static std::once_flag once;

    std::call_once(once,
                   []
                   {
                       auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
                       bool  ready         = false;
                       {
                           const std::scoped_lock lock(type_registry.registry_mutex_);
                           ready = type_registry.ready_;
                       }
                       if (!ready)
                       {
                           Runtime::init(true);
                       }
                   });
}

void TypeStateRegistry::publish_manager(std::unique_ptr<TypeStateInterface> manager)
{
    const auto count = static_cast<std::size_t>(n_managers_.load(std::memory_order_relaxed));
    if (count == table_capacity_)
    {
        // Full (or none yet): a table twice as large, owned (push_back may throw) and
        // then published, before the count that will cover the new slot.
        const std::size_t capacity = table_capacity_ == 0 ? first_table_size : 2 * table_capacity_;
        auto              table    = std::make_unique<TypeStateInterface*[]>(capacity);
        if (table_capacity_ != 0)
        {
            std::copy_n(tables_.back().get(), count, table.get());
        }
        tables_.push_back(std::move(table));
        table_.store(tables_.back().get(), std::memory_order_release);
        table_capacity_ = capacity;
    }
    owned_.push_back(std::move(manager));
    tables_.back()[count] = owned_.back().get();
    n_managers_.store(static_cast<int>(count + 1), std::memory_order_release); // publishes the slot
    phase_guard::teams::arrays_exist.store(true, std::memory_order_release);   // two top-level teams now refused
}

namespace
{
// Cross-thread exclusion of the SERIAL deferred flush. Separate from
// g_need_flush_deferred, a re-entrancy guard toggled per type: as a take-or-give-up
// lock, an inner per-type flush would give up when an outer level held it, silently
// dropping deferred writes. Value-initialised to clear (C++20).
std::atomic_flag g_serial_flush_owner{};

/// Releases g_serial_flush_owner on every exit path of the serial flush.
struct SerialFlushOwnership
{
    SerialFlushOwnership() = default;
    SerialFlushOwnership(const SerialFlushOwnership&) =
        delete ("a scope guard: the serial flush has one owner, which releases it once on exit");
    SerialFlushOwnership& operator=(const SerialFlushOwnership&) =
        delete ("a scope guard: the serial flush has one owner, which releases it once on exit");
    SerialFlushOwnership(SerialFlushOwnership&&) =
        delete ("a scope guard: the serial flush has one owner, which releases it once on exit");
    SerialFlushOwnership& operator=(SerialFlushOwnership&&) =
        delete ("a scope guard: the serial flush has one owner, which releases it once on exit");

    ~SerialFlushOwnership()
    {
        g_serial_flush_owner.clear(std::memory_order_release);
    }
};

/// Check builds: one thread at a time ends the phase. A second one would give up the flush
/// (g_serial_flush_owner) and go on to destroy the op pools the first is still replaying.
class PhaseEndOwnership
{
  public:
    explicit PhaseEndOwnership([[maybe_unused]] const char* caller)
    {
        if constexpr (build_config::any_check)
        {
            const void* seen = nullptr;
            owns_            = owner_.compare_exchange_strong(seen, &this_thread_, std::memory_order_acq_rel);
            if (!owns_ && seen != &this_thread_) [[unlikely]]
            {
                CHUNK_INVARIANT_FAILED("[PHASE PROTOCOL] {} while another thread is ending the phase: one thread does "
                                       "it, once every writer has stopped (chunk/phases.h)",
                                       caller);
            }
        }
    }
    PhaseEndOwnership(const PhaseEndOwnership&)            = delete;
    PhaseEndOwnership& operator=(const PhaseEndOwnership&) = delete;
    PhaseEndOwnership(PhaseEndOwnership&&)                 = delete;
    PhaseEndOwnership& operator=(PhaseEndOwnership&&)      = delete;
    ~PhaseEndOwnership()
    {
        if (owns_)
        {
            owner_.store(nullptr, std::memory_order_release);
        }
    }

  private:
    static inline constinit std::atomic<const void*> owner_{nullptr};  ///< &this_thread_ of the thread ending it
    static inline constinit thread_local char        this_thread_ = 0; ///< its address names the thread
    bool                                             owns_        = false;
};
} // namespace

// chunk_config::aggressive_compression() (run time: CHUNK_AGGRESSIVE_COMPRESSION):
//   false (default): deferred sweep at end-of-parallel-phase (run_compress_pass(true));
//   true: no between-phase sweep, all compression on the in-loop path (heavier MT
//       stress, better bug detection).

void begin_parallel_phase()
{
    if constexpr (build_config::use_openmp)
    {
        // The program's own call in a region that was no phase yet (region_events.h, foreign
        // regions): it is one from here.
        if (internal::t_first_use != nullptr) [[unlikely]]
        {
            internal::first_use(false);
        }
    }
    if constexpr (build_config::threaded)
    {
        // Std backend, from a thread in no team of it: opens the application phase
        // (in_parallel() true) until finalize_parallel_phase(). Otherwise nothing.
        pmp::enter_application_phase();
        chunk_rank_cache() = CHUNK_PMP_THREAD_RANK;
    }
    if constexpr (chunk_config::compress_at_region_end)
    {
        if (CHUNK_PMP_THREAD_RANK == 0)
        {
            churn::g_counted_at_region_end.store(false, std::memory_order_relaxed); // a new phase
        }
    }
    phase_guard::check_begin(); // finalize forgotten before this region: stops, in every build
    chunk_level0_release();     // a phase boundary: no host thread holds level 0 (pmp_chunk.h)
    // One top-level team at a time (phase_guard::teams): each of its threads takes
    // its rank for the phase; a rank held by another thread is refused.
    if constexpr (build_config::use_openmp && build_config::phases_by_call)
    {
        if (CHUNK_PMP_LEVEL == 1)
        {
            phase_guard::teams::manual_begin(g_fast_omp_rank);
        }
    }
}

void finalize_parallel_phase_only_flush()
{
    // use_openmp, not threaded: the barrier is the application's team's, which
    // only OpenMP gives the library (phases.h).
    if constexpr (build_config::use_openmp && chunk_config::is_shrink_enabled)
    {
        // Inside the application's enclosing region:
        //  - barrier: every thread has enqueued its deferred ops before any flushes
        //    (the surrounding #pragma omp for are typically `nowait`);
        //  - flush: each thread drains its OWN queue by its rank.
        pmp::current_team().barrier();

        auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
        type_registry.flush_all_deferred(true);
    }
}

void finalize_parallel_phase_after_flush()
{
    // As finalize_parallel_phase(): inside an active region the enclosing phase is not over.
    // Ending it here would leave the team's other threads unarmed and destroy the queues
    // they write to.
    if (pmp::active_level() > 0)
    {
        return;
    }
    const PhaseEndOwnership ownership("finalize_parallel_phase_after_flush()");
    phase_guard::teams::manual_end(); // the phase is over: the next one may be any team's
    churn::note_program_phase_end();
    if constexpr (build_config::threaded)
    {
        phase_guard::next_phase();
    }
    // The team has joined and no pass runs: choose the protocol shape of the passes
    // below and of the next phase (write_compress_sync_policy.h).
    if constexpr (build_config::use_openmp)
    {
        dekker::choose_next_phase_protocol();
    }
    // use_openmp: a shape of the phase contract only OpenMP has (phases.h).
    if constexpr (build_config::use_openmp && chunk_config::is_shrink_enabled)
    {
        const auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
        type_registry.destroy_after_flush();

        reset_all();
        retire_exited_thread_pools(); // as in finalize_parallel_phase()
        if (!chunk_config::aggressive_compression() && type_registry.has_candidates())
        // run-time switch: chunk/config.h
        {
            type_registry.run_compress_pass(true);
        }
        type_registry.rehome_parked_buffers();
#if !CHUNK_OPT_STD_ALLOC
        fast_alloc::report_all_arenas("after_flush");
#endif
    }
}

void finalize_parallel_phase()
{
    // Inside an active region (a parallel_phase() nested in a phase) the enclosing
    // phase is not over: its threads may still write, and the flush drains every
    // rank's queue without a lock. Its own end finalizes (nested_region_validation D).
    // A team, not CHUNK_PMP_IN_PARALLEL_REGION: the std backend's application phase
    // is in_parallel() too, and closes here.
    if (pmp::active_level() > 0)
    {
        return;
    }
    const PhaseEndOwnership ownership("finalize_parallel_phase()");
    phase_guard::teams::manual_end(); // the phase is over: the next one may be any team's
    churn::note_program_phase_end();
    // The application's threads stopped writing (the contract): close its phase
    // first, so the flush and compression run on teams of the std backend.
    pmp::leave_application_phase();

    if constexpr (build_config::threaded)
    {
        phase_guard::next_phase();
    }
    // OpenMP only: the team has joined and the next forks publish the choice. Std and
    // TBB keep the registered shape (config.h, asymmetric_dekker): an application
    // thread may read outside the phase, in an announced section, while it changes.
    if constexpr (build_config::use_openmp)
    {
        dekker::choose_next_phase_protocol();
    }
    if constexpr (build_config::threaded && chunk_config::is_shrink_enabled)
    {
        auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
        // Observation suspended, as around the compression passes: the drain regions of
        // flush_all_deferred() are top-level, and the end of each, seen by OMPT or the libgomp
        // interposition, would run a phase end of its own, with a compression pass while other
        // queued ops and reset_all() still wait.
        {
            const chunk_config::ObservationPause<chunk_config::observes_regions> pause;
            type_registry.flush_all_deferred(false);
        }

        reset_all();
        // The op pools of the threads that exited in this phase; their ops
        // were just replayed (deferred_op_pool.h).
        retire_exited_thread_pools();

        if (!chunk_config::aggressive_compression() && type_registry.has_candidates())
        // run-time switch: chunk/config.h
        {
            // Drain the deferred-compression backlog: no concurrent writers here
            // (no start() barrier).
            type_registry.run_compress_pass(true);
        }
        type_registry.rehome_parked_buffers();
        chunk_level0_release(); // the replays above may have claimed it (chunk_host_write_claim())
#if !CHUNK_OPT_STD_ALLOC
        fast_alloc::report_all_arenas("finalize_phase");
#endif
    }
    else if constexpr (chunk_config::is_shrink_enabled)
    {
        // Serial build: nothing is deferred, but the zero_any family queues
        // candidates, and the in-loop trigger (perform_compression()) only runs a
        // pass past half the list maximum: chunks written for the last time would
        // stay materialised, constants and pattern's motifs alike. Drain with
        // force_compress_all() (make_block_compression(); no-op on an empty list).
        // has_candidates() and run_compress_pass() are use_fast_block_compression
        // code, compiled out of a serial build.
        if (!chunk_config::aggressive_compression()) // run-time switch: chunk/config.h
        {
            Singleton<TypeStateRegistry>::get_ref().force_compress_all();
        }
    }
}

void replay_deferred_writes()
{
    if constexpr (build_config::threaded && chunk_config::is_shrink_enabled)
    {
        // As finalize_parallel_phase(): inside an active region the threads may still write.
        if (pmp::active_level() > 0)
        {
            return;
        }
        const PhaseEndOwnership ownership("replay_deferred_writes()");
        auto&                   type_registry = Singleton<TypeStateRegistry>::get_ref();
        // Observation suspended: the drain regions are top-level (finalize_parallel_phase()).
        {
            const chunk_config::ObservationPause<chunk_config::observes_regions> pause;
            type_registry.flush_all_deferred(false);
        }
    }
}

void compress_all()
{
    finalize_parallel_phase();
    // The pass a phase end leaves out in aggressive mode: asked for here.
    if constexpr (chunk_config::is_shrink_enabled)
    {
        if (chunk_config::aggressive_compression() && pmp::active_level() == 0)
        {
            const auto& type_registry = Singleton<TypeStateRegistry>::get_ref();
            if constexpr (build_config::threaded)
            {
                if (type_registry.has_candidates())
                {
                    type_registry.run_compress_pass(true);
                }
            }
            else
            {
                type_registry.force_compress_all();
            }
        }
    }
}

bool finalize_barrier_phase()
{
    // use_openmp: a shape of the phase contract only OpenMP has (phases.h).
    if constexpr (build_config::use_openmp && chunk_config::is_shrink_enabled)
    {
        // NOT const: flush_all_deferred() mutates the managers it drains.
        auto&      type_registry = Singleton<TypeStateRegistry>::get_ref();
        const bool flushed       = type_registry.flush_all_deferred(true);

        return flushed;
    }
    return false;
}

void TypeStateRegistry::force_compress_all() const
{
    // Other threads may be reading (Runtime::force_compression() only forbids
    // writers): the buffers released wait for a grace period. One for every type.
    const read_reclaim::PassScope pass_scope;
    for (const auto& elm : get_list_type_chunk())
    {
        elm->force_compress_all();
    }
}

void TypeStateRegistry::run_compress_pass(bool apply) const
{
    // Only the types with a candidate: the callers' gate, has_candidates(), is true
    // as soon as ONE type has one, and each type's pass costs a fork/join.
    const int                        max_thr = CHUNK_PMP_RANK_BOUND;
    std::vector<TypeStateInterface*> work;
    for (const auto& elm : get_list_type_chunk())
    {
        if (elm->has_candidates(max_thr))
        {
            work.push_back(elm);
        }
    }
    if (work.empty())
    {
        return;
    }

    // Inside a region, or without fast block compression (no-op pass): each type's
    // own path.
    if (!chunk_config::use_fast_block_compression || CHUNK_PMP_IN_PARALLEL_REGION)
    {
        for (auto* elm : work)
        {
            elm->run_compress_pass(apply);
        }
        return;
    }

    // One region for every type (as clear_reuse_list), not one per type and per
    // second value: each thread runs every type's body for its own rank, on
    // rank-local lists, so no barrier between types. Then the serial mop-up of the
    // ranks past the team, for the types that ask for it (sweep_mops_up()).
    for (auto* elm : work)
    {
        elm->sweep_prepare();
    }

    const chunk_config::ObservationPause<chunk_config::observes_regions> pause;
    int                                                                  team = 0;

    pmp::team(pmp::Options{},
              [&](pmp::Team& /*team*/)
              {
                  const int thr = CHUNK_PMP_THREAD_RANK;
                  if (thr == 0)
                  {
                      team = CHUNK_PMP_NUM_THREADS;
                  }
                  for (auto* elm : work)
                  {
                      elm->sweep_rank(thr, apply);
                  }
              });

    for (auto* elm : work)
    {
        if (elm->sweep_mops_up(apply))
        {
            for (int thr = team; thr < CHUNK_PMP_RANK_BOUND; ++thr)
            {
                elm->sweep_rank(thr, apply);
            }
        }
    }
}

std::size_t TypeStateRegistry::queued_candidates() const
{
    std::size_t count = 0;
    for (const auto& elm : get_list_type_chunk())
    {
        count += elm->queued_candidates(CHUNK_PMP_RANK_BOUND);
    }
    return count;
}

bool TypeStateRegistry::has_candidates() const
{
    // chunk_rank_bound() in a threaded build, 1 in a serial one: the capture is needed there.
    const int max_thr = CHUNK_PMP_RANK_BOUND;

    const auto has = [max_thr](const auto* elm) { return elm->has_candidates(max_thr); }; // NOSONAR(cpp:S1481)
    return std::ranges::any_of(get_list_type_chunk(), has);
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, true>::destroy_after_flush(this const Derived& self)
{
    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->destroy_after_flush();
    }
}

template <typename Derived>
bool TypeStateRegistryParallelInterface<Derived, true>::flush_all_deferred(this Derived& self, bool in_parallel)
{
    bool have_flushed = false;

    // Only the serial flush owns the global flag (see
    // TypeStateParallelImpl::flush_all_deferred).
    const bool toggle_flag = !in_parallel;

    // Two concurrent serial flushes would race: each drains every rank and destroys the
    // op storage. The loser returns, the owner flushes everything. acquire pairs with
    // the owner's release on exit. The in-region flush is collaborative, not gated.
    if (!in_parallel && g_serial_flush_owner.test_and_set(std::memory_order_acquire))
    {
        return false;
    }
    std::optional<SerialFlushOwnership> serial_ownership;
    if (!in_parallel)
    {
        serial_ownership.emplace();
    }

    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->flush_all_deferred(in_parallel, have_flushed);
    }

    if (toggle_flag)
    {
        g_need_flush_deferred.store(false, std::memory_order_relaxed);
    }

    if (have_flushed && !in_parallel)
    {
        self.destroy_after_flush();
    }

    if (toggle_flag)
    {
        g_need_flush_deferred.store(true, std::memory_order_release);
    }

    return have_flushed;
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, true>::load_balance_reuse_list(this const Derived& self)
{
    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->load_balance_reuse_list();
    }
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, true>::rehome_parked_buffers(this const Derived& self) noexcept
{
    if (!internal::g_rehome_pending.load(std::memory_order_relaxed)) // the region's join orders it
    {
        return;
    }
    internal::g_rehome_pending.store(false, std::memory_order_relaxed);
    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->rehome_parked_buffers();
    }
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, true>::init_manager(TypeStateInterface& manager, int block_size) const
{
    // Per-manager setup at registration, all in rank-indexed slots. Reached through
    // Derived's alias to keep the calls dependent: the other thread model's
    // interface does not declare them.
    typename Derived::ManagerIntT& mm = manager;
    mm.resize_all_reuse_lists();
    // std-alloc: the two below are no-ops on the manager.
    mm.alloc_chunk_allocator_thr();
    mm.init_allocators(block_size);
}

std::size_t TypeStateRegistry::reuse_pool_bytes() const
{
    std::size_t total = 0;
    for (const auto& elm : get_list_type_chunk())
    {
        total += elm->reuse_pool_bytes_int();
    }
    return total;
}

std::size_t TypeStateRegistry::trim_reuse_pools(std::size_t keep_per_thread) const
{
    std::size_t freed = 0;
    for (const auto& elm : get_list_type_chunk())
    {
        freed += elm->trim_reuse_pools_int(keep_per_thread);
    }

#if !CHUNK_OPT_STD_ALLOC
    // The slabs a re-chunk recycled (sweep_old_geometry, recycle_empty_slabs) stay
    // resident in the value arena. A trim wants that memory back: advise those nobody
    // took, one madvise per run of adjacent slabs; they stay listed, without pages.
    // Counted in slabs, so not added to the return value.
    // Observation of the regions suspended: the advice may run on a team of
    // CHUNK_RECLAIM_THREADS opened under the arena's lock (which keeps allocate() off those
    // slabs). The end of its region would run the phase end, whose report_all_arenas takes
    // the same lock: self-deadlock (CHUNK_LOG at info).
    {
        const chunk_config::ObservationPause<chunk_config::observes_regions> pause;
        (void)fast_alloc::value_arena().advise_recycled(0);
    }
#endif

#ifdef __GLIBC__
    // Give the pages back to the kernel: free() alone only moves the memory from our
    // pool to malloc's.
    if (freed != 0)
    {
        malloc_trim(0);
    }
#endif

    return freed;
}

void TypeStateRegistry::print_reuse_pool_breakdown(const char* label) const
{
    for (const auto& elm : get_list_type_chunk())
    {
        elm->print_reuse_pool_breakdown_int(label);
    }
}

void print_all_reuse_pool_breakdown(const char* label)
{
    Singleton<TypeStateRegistry>::get_ref().print_reuse_pool_breakdown(label);
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, true>::clear_reuse_list(this Derived& self)
{
    // One region for every registered element type, four phases separated by
    // barriers (see TypeStateParallelImpl::clear_reuse_list_*):
    //
    //   screen  rank r's reuse lists -> bucket r          (per bucket)
    //   sort    sort bucket r, drop its own repeats       (per bucket)
    //   dedup   repeats across buckets, by address slice  (per slice = thread)
    //   free    release bucket r                          (per bucket)
    //
    // Sorting per bucket and merging per address slice sees every pointer before
    // the first free, with every thread busy and no sequential pre-pass.
    //
    // Per-bucket phases stride the buckets over the team, so a smaller team still
    // covers them; with a full team thread r frees rank r's blocks: glibc has one
    // arena per thread and a block is cheapest to free through its own.
    //
    // Called at teardown, outside any other parallel region.
    const auto& types = self.get_list_type_chunk();

    // One prepare per type, in list order (views::transform is lazy: ranges::to
    // runs it once per element, front to back). ranges::to in its call form, not
    // `| std::ranges::to<std::vector>()`: clang 23.1 (the apt.llvm.org snapshot of
    // the nightly) rejects the pipe's closure object with libstdc++ 14.
    const auto n_buckets = std::ranges::to<std::vector>(
        types | std::views::transform([](const auto& elm) { return elm->clear_reuse_list_prepare(); }));

    pmp::team(pmp::Options{},
              [&](pmp::Team& team)
              {
                  const int thr_rank = CHUNK_PMP_THREAD_RANK;
                  const int nthr     = CHUNK_PMP_NUM_THREADS;

                  const auto for_each_bucket = [&](auto&& phase)
                  {
                      for (std::size_t i = 0; i < types.size(); ++i)
                      {
                          for (auto b = static_cast<std::size_t>(thr_rank); b < n_buckets[i];
                               b += static_cast<std::size_t>(nthr))
                          {
                              phase(types[i], static_cast<int>(b));
                          }
                      }
                  };

                  for_each_bucket([](const auto& elm, int bucket) { elm->clear_reuse_list_screen(bucket); });
                  team.barrier();
                  for_each_bucket([](const auto& elm, int bucket) { elm->clear_reuse_list_sort(bucket); });
                  team.barrier();
                  for (const auto& elm : types)
                  {
                      elm->clear_reuse_list_dedup(thr_rank, nthr);
                  }
                  team.barrier();
                  for_each_bucket([](const auto& elm, int bucket) { elm->clear_reuse_list(bucket); });
              });
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, true>::delete_list_block_chunk_free_itself(this const Derived& self)
{
    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->delete_list_block_chunk_free_itself();
    }
}

template <typename Derived>
bool TypeStateRegistryParallelInterface<Derived, true>::need_load_balance_reuse_list(this const Derived& self)
{
    return std::ranges::any_of(self.get_list_type_chunk(),
                               [](const auto* elm) { return elm->need_load_balance_reuse_list(); });
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, false>::init_manager(const TypeStateInterface& manager,
                                                                      int                       block_size) const
{
    // std-alloc: the manager's init_allocator() is a no-op. Through Derived's alias
    // to keep the call dependent.
    const typename Derived::ManagerIntT& mm = manager;
    mm.init_allocator(block_size);
}

template <typename Derived>
void TypeStateRegistryParallelInterface<Derived, false>::delete_chunk_allocator(this const Derived& self)
{
    // std-alloc: each manager's delete_chunk_allocator() is a no-op.
    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->delete_chunk_allocator();
    }
}

// One definition for both threading modes: the interface is specialised on a bool.
template <typename Derived>
void TypeStateRegistryDynInterface<Derived, true>::register_chunk_size(this Derived& self,
                                                                       unsigned int  size,
                                                                       int           block_size)
{
    // Remembered first, so that a manager registered later gets it (register_manager
    // replays the list), then declared to the existing ones. Under the registry
    // mutex: another thread may be registering a new type.
    const std::scoped_lock lock(self.registry_mutex_);
    if (!std::ranges::contains(self.registered_sizes_, size))
    {
        self.registered_sizes_.push_back(size);
    }
    for (const auto& elm : self.get_list_type_chunk())
    {
        elm->register_chunk_size(size, block_size);
    }
}


bool TypeStateRegistry::chunk_size_registered(unsigned int size)
{
    const std::scoped_lock lock(registry_mutex_);
    return std::ranges::contains(registered_sizes_, size);
}

void TypeStateRegistry::destroy_block_chunk() const
{
    // Each manager's destroy_block_chunk() is a no-op in a threaded build and under std-alloc.
    for (const auto& elm : get_list_type_chunk())
    {
        elm->destroy_block_chunk();
    }
}

bool set_max_malloc_arenas(int max_arenas)
{
#ifdef __GLIBC__
    if (max_arenas <= 0)
    {
        return false;
    }
    return mallopt(M_ARENA_MAX, max_arenas) == 1;
#else
    (void)max_arenas;
    return false; // not glibc: no arena notion to cap
#endif
}

// Instantiate only the selected specialisation: the other's bodies are never
// instantiated, so the threaded ones may call virtuals a serial build lacks.
template class TypeStateRegistryParallelInterface<TypeStateRegistry, build_config::threaded>;
template struct TypeStateRegistryDynInterface<TypeStateRegistry, build_config::chunk_dynamic>;
} // namespace shrink_array
