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

#include <cstddef>  // std::size_t
#include <iostream> // std::cout

#include "chunk/config.h"                       // build_config::threaded, chunk_dynamic
#include "chunk/internal/chunk_size_config.h"   // static_chunk_size, static_chunk_shift, static_chunk_mask
#include "chunk/internal/chunk_size_policy.h"   // active_chunk_size, chunk_size_error
#include "chunk/internal/pow2.h"                // log2int
#include "chunk/internal/singleton.h"           // Singleton
#include "chunk/internal/type_state_registry.h" // TypeStateRegistry
#include "chunk/internal/pool_release.h"        // release_chunk_pools, shutdown_runtime: the shutdown

namespace shrink_array
{

/**
 * @brief Library-wide setup and configuration entry point (all-static, never instantiated).
 *
 * @details Publishes the chunk geometry, sizes the allocation blocks, creates the
 *          value allocators and per-thread reuse structures, and prints the
 *          instrumentation report. A typical program calls at most two verbs:
 *          Runtime::init() at startup (optional, the first array runs init(true)
 *          otherwise) and Runtime::chunk_stats() at exit.
 *
 *          The geometry accessors are compatibility shims: the chunk size is a
 *          compile-time constant (chunk_size_config.h), so that `i >>
 *          static_chunk_shift` and `i & static_chunk_mask` fold into immediates.
 *          Dynamic builds (CHUNK_DYNAMIC) add a per-array runtime geometry; see
 *          Runtime::register_chunk_size() and shrink_array::active_chunk_size().
 * @note Everything here is a sequential-context operation: call it before the
 *       arrays it configures are used in parallel.
 * @see chunk_size_config.h for the compile-time geometry constants
 * @see TypeStateRegistry, which holds the per-type managers this class drives
 */
// ===========================================================================
// Build-dependent halves of the façade: two of Runtime's verbs differ by build in
// their very NAME, which no `if constexpr` can express, so they live in policies.
// Bodies in runtime.cpp, with one explicit instantiation.
// ===========================================================================

/**
 * @brief The thread-model half of the startup: one verb, two bodies.
 * @tparam Enabled build_config::threaded.
 * @tparam Registry    The TypeStateRegistry facade. LOAD-BEARING -- see below.
 *
 * @note Registry (only ever TypeStateRegistry) is not redundant: it keeps the two
 *       bodies TEMPLATES, so only the selected one is instantiated (each calls
 *       TypeStateRegistry verbs that only its own build declares; a `template <>`
 *       full specialisation would be compiled eagerly). The calls must also stay
 *       DEPENDENT (Singleton<Registry>, never Singleton<TypeStateRegistry>), or
 *       phase-1 lookup rejects the other build's body.
 */
template <bool Enabled = build_config::threaded, typename Registry = TypeStateRegistry>
struct RuntimeParallelInterface; // primary left undefined: only the 2 specializations exist

/// @brief OpenMP builds: init_thread_structures() prints the allocator / thread-model banner.
template <typename Registry>
struct RuntimeParallelInterface<true, Registry>
{
    /**
     * @brief What init() prints about the thread model (OpenMP build).
     *
     * @details Only the allocator banner: a type is set up when its first array
     *          registers its manager (TypeStateRegistry::init_manager).
     */
    static void init_thread_structures();
};

/// @brief Serial builds: init_thread_structures() is a no-op.
template <typename Registry>
struct RuntimeParallelInterface<false, Registry>
{
    /**
     * @brief Serial build: nothing to print, nothing to size.
     * @see RuntimeParallelInterface<true>::init_thread_structures
     */
    static void init_thread_structures() {}
};

/**
 * @brief The runtime-geometry verb, present only in dynamic builds.
 * @tparam Enabled build_config::chunk_dynamic.
 * @tparam Registry    The TypeStateRegistry facade. LOAD-BEARING, as on RuntimeParallelInterface
 *                 (see the note there).
 *
 * @note The body calls TypeStateRegistry::register_chunk_size(), which only
 *       TypeStateRegistryDynInterface<Derived, true> declares: keep it a template and the call
 *       dependent on Registry, or the static build fails to compile.
 */
template <bool Enabled = build_config::chunk_dynamic, typename Registry = TypeStateRegistry>
struct RuntimeDynInterface; // primary left undefined: only the 2 specializations exist

/// @brief Dynamic-geometry builds: provides register_chunk_size().
template <typename Registry>
struct RuntimeDynInterface<true, Registry>
{
    /**
     * @brief Declare a runtime chunk size so arrays of that geometry can allocate.
     *
     * @details Dynamic builds only. Registers @p size with every per-type manager:
     *          in a fast-alloc build this creates that size's value allocators, and
     *          in every build it gives the size its own slot in the reuse free-lists.
     *
     * @param size the runtime chunk size to register (a power of two or a multiple of 64)
     *
     * @note Idempotent per size. Call in a sequential context before an array of
     *       that size is used in parallel.
     * @warning The free-list slot is needed even with the standard allocator:
     *          without it a buffer of one geometry is popped for a chunk of
     *          another (overflow in init_block's memset).
     * @see shrink_array::register_runtime_chunk_size, the build-agnostic wrapper
     */
    static void register_chunk_size(unsigned int size);
};

/// @brief Fixed-geometry builds: no runtime size to declare.
template <typename Registry>
struct RuntimeDynInterface<false, Registry>
{
    /**
     * @brief Accepts the call and does nothing (fixed-geometry build).
     *
     * @details A no-op rather than an absent member, so that
     *          register_runtime_chunk_size() needs no <tt>\#ifdef CHUNK_DYNAMIC</tt>.
     *
     * @warning A static build silently ignores the call. Guard on
     *          build_config::chunk_dynamic where it matters
     *          (dyn_geometry_validation checks this at run time).
     */
    static void register_chunk_size(unsigned int /*size*/) {}
};

/// @brief Library-wide setup and configuration entry point (all-static), inheriting the build-dependent verbs
///        of RuntimeParallelInterface and RuntimeDynInterface.
class Runtime : public RuntimeParallelInterface<>, public RuntimeDynInterface<>
{
  public:
    // The policies read the private #block_size. Befriended as TEMPLATES: the access
    // is non-dependent, checked against the template, not the instantiation.
    template <bool, typename>
    friend struct RuntimeParallelInterface;
    template <bool, typename>
    friend struct RuntimeDynInterface;

    /// @brief Lower sanity bound for a configured CHUNK_SIZE.
    static constexpr int size_min = 32;
    /**
     * @brief Upper sanity bound for a configured CHUNK_SIZE.
     *
     * @details NOT the chunk geometry (shrink_array::static_chunk_size): it only
     *          validates a size from an example or config (static_assert in
     *          conditional_counter.h). rechunk_to() goes past it, up to
     *          CHUNK_DYN_MAX_SIZE.
     */
    static constexpr int size_max = 65535;

    /**
     * @brief Check that a candidate chunk size is valid: a power of two or a
     *        multiple of 64, at most const_buffer_size -- the rule of the setters
     *        (chunk_size_error).
     *
     * @details For a size obtained at run time (the build checks CHUNK_SIZE with a
     *          static_assert). Bounds: 1 and const_buffer_size; size_min / size_max
     *          are not applied.
     *
     * @param chunk_size the candidate size
     * @return true if it can be a chunk size
     */
    static bool check_chunk_size(int chunk_size) noexcept
    {
        return chunk_size > 0 && !chunk_size_error(static_cast<unsigned int>(chunk_size));
    }

    /**
     * @brief Print the chunk geometry (size, shift, mask) on stdout.
     *
     * @details A dynamic build reports the active runtime geometry, which may
     *          differ from static_chunk_size.
     */
    static void print_info_chunk()
    {
        if constexpr (build_config::chunk_dynamic)
        {
            const unsigned int cs = active_chunk_size();
            std::cout << "chunk size     : " << cs << " (runtime)\n";
            std::cout << "chunk shift    : " << static_cast<unsigned int>(log2int(static_cast<std::size_t>(cs)))
                      << "\n";
            std::cout << "modulo chunk   : " << (cs - 1u) << "\n";
        }
        else
        {
            std::cout << "chunk size     : " << static_chunk_size << "\n";
            std::cout << "chunk shift    : " << static_chunk_shift << "\n";
            std::cout << "modulo chunk   : " << static_chunk_mask << "\n";
        }
    }

    /**
     * @brief Initialise the library: block size, allocators and per-thread stores.
     *
     * @details Publishes the block size via set_block_size(), then sizes the
     *          per-type structures of the TypeStateRegistry: candidate lists and,
     *          under OpenMP, per-thread free-lists and chunk lists. A fast-alloc
     *          build also creates the chunk allocators (one per thread under
     *          OpenMP). With -DCHUNK_STATS it resets the counters.
     *
     * @param big_chunk_block ask for large allocation blocks (15 MB before the
     *                        per-thread split) instead of 2 MB. The result is
     *                        divided by the thread count, with a floor.
     *
     * @note Optional. Call it in a sequential context before the first array to
     *       choose @p big_chunk_block; otherwise the first array runs init(true)
     *       (TypeStateRegistry::ensure_ready), a global array included.
     * @warning A later call that would change the block size is ignored with a
     *          warning: every allocator must cut its slabs to one size.
     */
    static void init(bool big_chunk_block);

    /**
     * @brief The end of the program's use of the library. Optional (the process
     *        can simply exit), after release_chunk_pools(), once, outside any
     *        parallel region; nothing while an array is alive.
     * @details Gives memory back in a serial build with the fast allocator only:
     *          the slabs of each element type's default allocator (in a dynamic
     *          build, not those of the other chunk sizes).
     */
    static void shutdown()
    {
        internal::shutdown_runtime();
    }

    /**
     * @brief init() plus the registration, up front, of a list of
     *        element types.
     *
     * @details Optional: the first array of a type registers its manager anyway
     *          (TypeStateRegistry::ensure_manager). This registers a list now,
     *          @code
     *          using MyChunkTypes = std::tuple<double, int>;
     *          Runtime::init<MyChunkTypes>(true);
     *          @endcode
     *          so that every manager is in place before the first parallel region.
     *          The process-wide setup runs first (the managers need its block size).
     *
     * @tparam Types a std::tuple of the element types to register now
     * @param big_chunk_block forwarded to init(bool)
     *
     * @note Idempotent: a type already registered, by a list or by an array,
     *       is left alone.
     */
    template <typename Types>
    static void init(bool big_chunk_block)
    {
        init(big_chunk_block); // the process-wide setup first: the managers need its block size
        Singleton<TypeStateRegistry>::get_ref().initialize<Types>();
    }

    /**
     * @brief Compress the calling thread's pending candidate chunks now, instead of waiting.
     *
     * @details Fast block compression queues candidate chunks and sweeps them in
     *          batches. This drains the calling thread's queue on demand, to reach a
     *          stable footprint at a known point. Only its own list: for every
     *          rank's, each thread calls it, or use compress_now_and_trim_pools().
     *
     * @warning A sequential point: no other thread may write any array of the
     *          library while it runs. The sweep has no writer/compressor handshake,
     *          so a write on a candidate being folded is lost, or goes into a buffer
     *          already given back. Call it outside a parallel region, or between two
     *          barriers of a team that writes nothing meanwhile. Other threads may
     *          read: the buffers released are held until their reads are over.
     *          With CHUNK_PHASES=between it does nothing inside a region, where
     *          nothing could hold them: the candidates stay queued.
     *
     * @note Every build, so call sites need no guard: the OpenMP builds'
     *       candidates, and a serial zero_any's (it queues them too); a serial
     *       zero or zero_or_value compresses on the write and has none.
     */
    static void force_compression();

    /**
     * @brief Declare a second compressible value, besides zero.
     *
     * @tparam T the element type concerned
     * @param second_value the additional value to store as a constant
     * @warning Not implemented: deleted, so a use fails at compile time. See
     *          zero_or_value::Array::set_second_value (per array) and zero_any
     *          (per chunk).
     */
    template <typename T>
    static void set_second_value(T second_value) = delete;

    /**
     * @brief Print the instrumentation report accumulated during the run.
     *
     * @details Prints one block per variant (zero, zero_or_value, zero_any) with
     *          activity, after a legend: allocations and reuse, reads/writes with the
     *          share of reads served from the constant, compression attempts and
     *          successes, and in a dynamic build the re-chunk counters and
     *          end-of-life chunk sizes.
     *
     * @note An empty no-op unless the build defines CHUNK_STATS; the counters
     *       themselves are only maintained in that build.
     */
    static void chunk_stats();

  private:
    /**
     * @brief Number of elements per chunk, as fixed at build time.
     * @return shrink_array::static_chunk_size (CHUNK_SIZE, default 64)
     * @note In a CHUNK_DYNAMIC build an individual array may have been re-chunked
     *       to another size; this still returns the compile-time value. Use
     *       shrink_array::active_chunk_size() for the geometry currently in effect.
     */
    static constexpr unsigned int get_chunk_size() noexcept
    {
        return static_chunk_size;
    }

    /**
     * @brief Mask extracting the offset of an element inside its chunk.
     * @return static_chunk_size - 1; `offset = i & get_modulo_chunk()`
     */
    static constexpr unsigned int get_modulo_chunk() noexcept
    {
        return static_chunk_mask;
    }

    /**
     * @brief Set the allocation block size, in bytes.
     * @param bz block size; normally computed by init()
     */
    static void set_block_size(int bz) noexcept
    {
        block_size = bz;
    }

    /// @brief Allocation block size in bytes, as set by init().
    static int get_block_size() noexcept
    {
        return block_size;
    }

    /// @brief Allocation block size in bytes, shared by all types and threads.
    static int block_size;
};

} // namespace shrink_array