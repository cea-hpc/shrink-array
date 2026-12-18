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

#pragma once

// The settings a program must share with its variant library (CHUNK_VARIANT_ZERO*,
// CHUNK_SIZE, CHUNK_DYNAMIC), spelled into one function name. The
// library defines its own (chunk/private/link_check.cpp); the first array of
// each element type calls the program's (TypeStateRegistry::ensure_manager). A
// mismatch, which would otherwise compile the templates differently in silence,
// fails to link, and the undefined symbol names the program's settings:
//
//     undefined reference to `shrink_array::link_check::variant_zero_0_zero_or_value_0_zero_any_1_size_256_dyn_0()'
//
// The options shared by every library of a build are not here: they are in the
// generated chunk/build_options.h, which the program compiles with.
//
// The settings still read from the program's own command line or compiler
// (internal/abi_settings.h, fast_allocators/internal/abi_settings.h: a sanitizer,
// a -D that changes a layout, a shared table or the allocation) get one function
// template each, named by the setting and instantiated by the library for its own
// value only. A program built with another value does not link either:
//
//     undefined reference to `void shrink_array::link_check::dirty_word_align<256ul>()'
//
// The other -D knobs of the headers (tuning, logging, test hooks) change what the
// program does, not what it shares with the library, and are not checked.
//
// The versions too: most of the engine is in the headers and inlined into the
// program, so a release that changes a layout, even a PATCH, breaks a program
// compiled with the headers of another. The symbol of the headers' version
// (chunk/build_options.h, fast_allocators/build_options.h) is the library's
// only when both come from the same release; otherwise the link fails, or,
// for a shared library replaced under a program, the loader stops at the
// first array:
//
//     undefined symbol: void shrink_array::link_check::shrink_array_version<0, 4, 1>()

#include <cstddef> // std::size_t

#include "chunk/build_options.h"                   // CHUNK_OPT_VERSION_*: the headers' version
#include "chunk/internal/abi_settings.h"           // the chunk settings checked below
#include "chunk/internal/chunk_size_config.h"      // CHUNK_SIZE (its default, when the build gives none)
#include "fast_allocators/internal/abi_settings.h" // the fast_allocators settings checked below
#if CHUNK_OPT_FAST_ALLOC
    #include "fast_allocators/build_options.h" // FAST_ALLOC_OPT_VERSION_*: not in a std-alloc build
#endif

// The 0/1 flags are pasted (##) into the symbol name below, so they must stay macros.
// NOLINTBEGIN(modernize-macro-to-enum)
#ifdef CHUNK_VARIANT_ZERO
    #define CHUNK_LINK_CHECK_ZERO 1
#else
    #define CHUNK_LINK_CHECK_ZERO 0
#endif
#ifdef CHUNK_VARIANT_ZERO_OR_VALUE
    #define CHUNK_LINK_CHECK_ZERO_OR_VALUE 1
#else
    #define CHUNK_LINK_CHECK_ZERO_OR_VALUE 0
#endif
#ifdef CHUNK_VARIANT_ZERO_ANY
    #define CHUNK_LINK_CHECK_ZERO_ANY 1
#else
    #define CHUNK_LINK_CHECK_ZERO_ANY 0
#endif
#ifdef CHUNK_DYNAMIC
    #define CHUNK_LINK_CHECK_DYN 1
#else
    #define CHUNK_LINK_CHECK_DYN 0
#endif
// NOLINTEND(modernize-macro-to-enum)

#define CHUNK_LINK_CHECK_NAME_(zero, zero_or_value, zero_any, size, dyn) \
    variant_zero_##zero##_zero_or_value_##zero_or_value##_zero_any_##zero_any##_size_##size##_dyn_##dyn
#define CHUNK_LINK_CHECK_NAME(zero, zero_or_value, zero_any, size, dyn) \
    CHUNK_LINK_CHECK_NAME_(zero, zero_or_value, zero_any, size, dyn)

/// The function of this TU's settings (see above).
#define CHUNK_LINK_CHECK                                                                                    \
    CHUNK_LINK_CHECK_NAME(CHUNK_LINK_CHECK_ZERO, CHUNK_LINK_CHECK_ZERO_OR_VALUE, CHUNK_LINK_CHECK_ZERO_ANY, \
                          CHUNK_SIZE, CHUNK_LINK_CHECK_DYN)

#ifdef CHUNK_TSAN_BUILD
    #define CHUNK_LINK_CHECK_TSAN true
#else
    #define CHUNK_LINK_CHECK_TSAN false
#endif

namespace shrink_array::link_check
{
/// @brief Does nothing; exists (or not) for the linker. See the top of this file.
void CHUNK_LINK_CHECK() noexcept;

// One per shared setting, instantiated by the library (link_check.cpp) for its value only.
// The names are what the linker prints: keep them the settings' names.
template <int Major, int Minor, int Patch>
void shrink_array_version() noexcept; ///< The release of the chunk headers.
template <int Major, int Minor, int Patch>
void fast_allocators_version() noexcept; ///< The release of the fast_allocators headers.
template <bool On>
void thread_sanitizer() noexcept; ///< CHUNK_TSAN_BUILD: the writers' handshake.
template <bool On>
void address_sanitizer() noexcept; ///< FAST_ALLOC_SLAB_META_GLOBAL: where slab headers come from.
template <std::size_t Bytes>
void dirty_word_align() noexcept; ///< CHUNK_DIRTY_WORD_ALIGN: a word of the dirty bitset.
template <int Slots>
void read_reclaim_slots() noexcept; ///< CHUNK_READ_RECLAIM_SLOTS: the reader slot table.
template <int Threads>
void stats_max_threads() noexcept; ///< CHUNK_STATS_MAX_THR: the statistics table.
template <std::size_t Bytes>
void second_value_region_bytes() noexcept; ///< CHUNK_SECOND_VALUE_REGION_BYTES.
template <std::size_t Ids>
void second_value_max_ids() noexcept; ///< CHUNK_SECOND_VALUE_MAX_IDS.
template <int Log2>
void second_value_lookup_log2() noexcept; ///< CHUNK_SECOND_VALUE_LOOKUP_LOG2.
template <std::size_t Bytes>
void motif_region_bytes() noexcept; ///< CHUNK_MOTIF_REGION_BYTES.
template <std::size_t Bytes>
void motif_segment_bytes() noexcept; ///< CHUNK_MOTIF_SEGMENT_BYTES.
template <bool On>
void fast_alloc_std_alloc() noexcept; ///< FAST_ALLOC_STD_ALLOC: new[] instead of the slabs.
template <std::size_t Bytes>
void fast_alloc_simd_size() noexcept; ///< FAST_ALLOC_SIMD_SZ: the aligned allocations.

/// @brief Calls, for each shared setting, the function of this file's value. Links only
///        against a library built with the same values (see the top of this file).
inline void shared_settings() noexcept
{
    shrink_array_version<CHUNK_OPT_VERSION_MAJOR, CHUNK_OPT_VERSION_MINOR, CHUNK_OPT_VERSION_PATCH>();
#if CHUNK_OPT_FAST_ALLOC
    fast_allocators_version<FAST_ALLOC_OPT_VERSION_MAJOR, FAST_ALLOC_OPT_VERSION_MINOR, FAST_ALLOC_OPT_VERSION_PATCH>();
#endif
    thread_sanitizer<CHUNK_LINK_CHECK_TSAN>();
    address_sanitizer<FAST_ALLOC_SLAB_META_GLOBAL != 0>();
    dirty_word_align<static_cast<std::size_t>(CHUNK_DIRTY_WORD_ALIGN)>();
    read_reclaim_slots<static_cast<int>(CHUNK_READ_RECLAIM_SLOTS)>();
    stats_max_threads<static_cast<int>(CHUNK_STATS_MAX_THR)>();
    second_value_region_bytes<static_cast<std::size_t>(CHUNK_SECOND_VALUE_REGION_BYTES)>();
    second_value_max_ids<static_cast<std::size_t>(CHUNK_SECOND_VALUE_MAX_IDS)>();
    second_value_lookup_log2<static_cast<int>(CHUNK_SECOND_VALUE_LOOKUP_LOG2)>();
    motif_region_bytes<static_cast<std::size_t>(CHUNK_MOTIF_REGION_BYTES)>();
    motif_segment_bytes<static_cast<std::size_t>(CHUNK_MOTIF_SEGMENT_BYTES)>();
    fast_alloc_std_alloc<FAST_ALLOC_ABI_STD_ALLOC != 0>();
    fast_alloc_simd_size<static_cast<std::size_t>(FAST_ALLOC_SIMD_SZ)>();
}
} // namespace shrink_array::link_check
