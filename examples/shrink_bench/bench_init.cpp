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

/// @file bench_init.cpp
/// @brief Geometry validation and library start-up. See bench_phases.h.

#include <cstdlib> // std::abort
#include <cstdio>  // stderr
#include <print>   // std::println, std::print

#include "bench_phases.h" // bench_init_library (defined here)

// Runtime, zero::ChunkDef and static_chunk_size are named unqualified below.
using namespace shrink_array;

void bench_init_library()
{
    if constexpr (chunk_config::is_shrink_enabled)
    {
        constexpr Int chunk_size = static_cast<Int>(static_chunk_size);

        static_assert(chunk_size <= zero::ChunkDef::size_max);

        if constexpr (chunk_size == 0)
        {
            std::println(stderr, "The chunk size can't be null");
            std::abort();
        }

        if (!Runtime::check_chunk_size(chunk_size))
        {
            std::print(stderr, "The chunk size must be a power of two or a multiple of 64");
            std::abort();
        }

        if constexpr (chunk_size < Runtime::size_min || chunk_size > Runtime::size_max)
        {
            std::println(stderr, "The chunk size must must be superior or equal to {} and inferior or equal to {}",
                         Runtime::size_min, Runtime::size_max);
            std::abort();
        }

        // The checks above only validate static_chunk_size, the compile-time default.
        // In dynamic builds the starting geometry is chunk_dyn_size (seeded just
        // below; CMake's SHRINK_BENCH_DYN_SIZE): the same rules, at compile time
        // (static builds too, where the seed is defined but unused).
        static_assert(shrink_array::is_valid_chunk_size(shrink_array::chunk_dyn_size),
                      "chunk_dyn_size (DYN_CHUNK_SIZE) must be a power of two or a multiple of 64");
        static_assert(shrink_array::chunk_dyn_size >= Runtime::size_min &&
                          shrink_array::chunk_dyn_size <= Runtime::size_max,
                      "chunk_dyn_size (DYN_CHUNK_SIZE) out of [Runtime::size_min, size_max]");

        if constexpr (build_config::chunk_dynamic)
        {
            // Seed the process-wide active chunk size before the allocators are
            // primed by init. In static builds this branch is discarded.
            shrink_array::set_active_chunk_size(shrink_array::chunk_dyn_size);
        }

        Runtime::init(false);
        Runtime::print_info_chunk();
    }
}
