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

/**
 * @file abi_settings.h
 * @brief The fast_allocators settings read from the including file's command line
 *        or compiler, not from build_options.h, that the library and a program must share.
 *
 * Each one changes how memory is allocated or freed: an object allocated by a
 * file compiled one way and freed by a file compiled the other way corrupts the
 * heap. chunk/internal/link_check.h turns a difference between a program and the
 * chunk library into a link error. Defaults only here; no other include, so that
 * link_check.h can read them.
 */

/// @brief 1 under -DFAST_ALLOC_STD_ALLOC: `new[]`/`delete[]` instead of the slab allocator.
#ifdef FAST_ALLOC_STD_ALLOC
    #define FAST_ALLOC_ABI_STD_ALLOC 1
#else
    #define FAST_ALLOC_ABI_STD_ALLOC 0
#endif

/// @brief 1 under -DFAST_ALLOC_ALIGN: int_alloc / int_free go through the aligned allocation.
#ifdef FAST_ALLOC_ALIGN
    #define FAST_ALLOC_ABI_ALIGN 1
#else
    #define FAST_ALLOC_ABI_ALIGN 0
#endif

/// @brief Alignment of the aligned allocations and of the aligned bucket ladder, in bytes.
#ifndef FAST_ALLOC_SIMD_SZ
    #define FAST_ALLOC_SIMD_SZ 32u
#endif

/// @brief 1 under AddressSanitizer: slab headers and link arrays come from the global
///        operator new instead of the per-thread chunks (slab_meta_heap.h).
#ifdef __has_feature
    #if __has_feature(address_sanitizer)
        #define FAST_ALLOC_SLAB_META_GLOBAL 1
    #endif
#elif defined(__SANITIZE_ADDRESS__)
    #define FAST_ALLOC_SLAB_META_GLOBAL 1
#endif
#ifndef FAST_ALLOC_SLAB_META_GLOBAL
    #define FAST_ALLOC_SLAB_META_GLOBAL 0
#endif
