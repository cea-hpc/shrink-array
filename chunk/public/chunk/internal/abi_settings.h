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

#pragma once

/**
 * @file abi_settings.h
 * @brief The chunk settings read from the including file's command line or
 *        compiler, not from build_options.h, that the library and a program must share.
 *
 * Each one sets a layout, the size of a table shared by every file, or the
 * protocol between writers and the compression pass: a program compiled with
 * another value than its library would go wrong in silence. link_check.h turns
 * a difference into a link error that names the setting. Defaults only here;
 * no other include of the library, so that link_check.h can read them.
 *
 * The settings of fast_allocators are in fast_allocators/internal/abi_settings.h.
 */

#include <cstddef> // std::size_t (the defaults)

/// @brief Defined in a ThreadSanitizer build, whichever compiler spells it. TSan does not
///        model membarrier(), so such a build keeps the symmetric handshake (config.h).
#ifdef __SANITIZE_THREAD__
    #define CHUNK_TSAN_BUILD 1
#elif defined(__has_feature)
    #if __has_feature(thread_sanitizer)
        #define CHUNK_TSAN_BUILD 1
    #endif
#endif

/// @brief Alignment (hence size) of one word of the per-chunk dirty bitset: 64 on aarch64,
///        128 elsewhere (config.h, build_config::dirty_word_align, says why).
#ifndef CHUNK_DIRTY_WORD_ALIGN
    #if defined(__aarch64__)
        #define CHUNK_DIRTY_WORD_ALIGN 64
    #else
        #define CHUNK_DIRTY_WORD_ALIGN 128
    #endif
#endif

/// @brief Reader slots of the optimistic reads (read_reclaim.h): one per reading thread.
#ifndef CHUNK_READ_RECLAIM_SLOTS
    #define CHUNK_READ_RECLAIM_SLOTS 1024
#endif

/// @brief Threads of the statistics table (chunk_stats.h), defined in the library.
#ifndef CHUNK_STATS_MAX_THR
    #define CHUNK_STATS_MAX_THR 1024
#endif

/// @brief Reservation of the second-value region, per element type (second_value_registry.h).
#ifndef CHUNK_SECOND_VALUE_REGION_BYTES
    #define CHUNK_SECOND_VALUE_REGION_BYTES (std::size_t{2} << 30U)
#endif

/// @brief Cap on the second-value identifiers, per element type (second_value_registry.h).
#ifndef CHUNK_SECOND_VALUE_MAX_IDS
    #define CHUNK_SECOND_VALUE_MAX_IDS (std::size_t{4} << 20U)
#endif

/// @brief Log2 of the initial slots of the value->pointer index (second_value_registry.h):
///        2^18 = 262144 slots, 2 MiB per type, about 11 % load at 30k values.
#ifndef CHUNK_SECOND_VALUE_LOOKUP_LOG2
    #define CHUNK_SECOND_VALUE_LOOKUP_LOG2 18
#endif

/// @brief Reservation of the motif region, per element type (motif_region.h): 1 GiB.
#ifndef CHUNK_MOTIF_REGION_BYTES
    #define CHUNK_MOTIF_REGION_BYTES (std::size_t{1} << 30U)
#endif

/// @brief A segment of the motif region, the unit a chunk size owns (motif_region.h): 64 MiB.
#ifndef CHUNK_MOTIF_SEGMENT_BYTES
    #define CHUNK_MOTIF_SEGMENT_BYTES (std::size_t{1} << 26U)
#endif
