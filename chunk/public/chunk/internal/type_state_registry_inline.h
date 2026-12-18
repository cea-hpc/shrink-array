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

// Template method definitions for TypeStateRegistry: the registration of a manager
// (register_manager / ensure_manager, called from the arrays' create) and the
// up-front registration of a type list (initialize<Types>).

#include <memory> // std::make_unique
#include <mutex>  // std::scoped_lock (registry_mutex_)

#include "chunk/internal/type_state_registry_decl.h" // the declarations these bodies belong to
#include "chunk/config.h"                            // build_config::chunk_dynamic, chunk_config::use_zero*
#include "chunk/internal/invariant_check.h"          // CHUNK_INVARIANT_FAILED
#include "chunk/internal/type_state.h"               // TypeState<ChunkT, T>
#include "chunk/internal/singleton.h"                // Singleton<TypeStateRegistry>, for ensure_manager
#include "chunk/internal/chunk_traits.h"             // the variants' declarations initialize<Types> names
#include "chunk/internal/link_check.h"               // CHUNK_LINK_CHECK: the program's settings, the library's
// Not the chunk definitions: register_manager<> is instantiated in the TU that
// builds the array (which has them), and including them here would be a cycle.

namespace shrink_array
{

template <typename ManagerT>
void TypeStateRegistry::register_manager()
{
    const std::scoped_lock lock(registry_mutex_);

    // Idempotent under the lock (initialize<Types>() and a first array may both
    // register). A flag per manager type: no RTTI needed.
    if (registered_<ManagerT>)
    {
        return;
    }

    // ensure_manager() runs ensure_ready() first; initialize<Types>() runs
    // after init(). Reaching here unready is a library bug.
    if (!ready_)
    {
        CHUNK_INVARIANT_FAILED("a manager registered before Runtime::init() ran");
    }

    ManagerT::init_static_state(); // the per-rank structures, before anyone can reach them
    auto manager = std::make_unique<ManagerT>();

    // The whole per-type setup, before the manager is published.
    manager->resize_candidate_lists();
    init_manager(*manager, block_size_);
    if constexpr (build_config::chunk_dynamic)
    {
        for (const unsigned int size : registered_sizes_)
        {
            manager->register_chunk_size(size, block_size_);
        }
    }

    publish_manager(std::move(manager));
    registered_<ManagerT> = true;
}

template <typename ManagerT>
void TypeStateRegistry::ensure_manager()
{
    // A magic static per manager type: concurrent first arrays wait on it.
    [[maybe_unused]] static const bool registered = []
    {
        link_check::CHUNK_LINK_CHECK(); // links only against a library built with this TU's settings
        link_check::shared_settings();  // and the same shared settings (sanitizers, -D layouts)
        ensure_ready();                 // init(true) if the program has not run it
        Singleton<TypeStateRegistry>::get_ref().register_manager<ManagerT>();
        return true;
    }();
}

template <typename Types>
void TypeStateRegistry::initialize()
{
    // Only the variants this build compiles arrays for: a manager is not free
    // (init_manager primes a per-thread allocator, register_chunk_size a set
    // per geometry, and the arena never releases), so registering unused
    // variants multiplies the primed memory. Three independent `if constexpr`:
    // a build may select more than one (chunk_config::use_zero*).
    if constexpr (chunk_config::use_zero)
    {
        fill_type_state<zero::Chunk, Types>();
    }
    if constexpr (chunk_config::use_zero_or_value)
    {
        fill_type_state<zero_or_value::Chunk, Types>();
    }
    if constexpr (chunk_config::use_zero_any)
    {
        fill_type_state<zero_any::Chunk, Types>();
    }
}

} // namespace shrink_array
