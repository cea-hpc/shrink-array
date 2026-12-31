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

#include "chunk/build_options.h" // CHUNK_OPT_DEBUG

#ifdef __INTEL_COMPILER
    #if CHUNK_OPT_DEBUG
        #define CHUNK_FORCE_INLINE inline
    #else
        #define CHUNK_FORCE_INLINE __forceinline
    #endif

#elif defined(__GNUC__) || defined(__clang__)
    #if CHUNK_OPT_DEBUG
        #define CHUNK_FORCE_INLINE inline
    #else
        // `inline` included, as in the DEBUG branch (and as __forceinline
        // implies): GNU warns "always_inline function might not be
        // inlinable" on a function not declared inline -- e.g. a member
        // template defined out of class -- and a caller cannot add `inline`
        // itself without a duplicate-specifier error in DEBUG.
        #define CHUNK_FORCE_INLINE inline __attribute__((always_inline))
    #endif
#elif defined(_MSC_VER) && !CHUNK_OPT_DEBUG
    #define CHUNK_FORCE_INLINE __forceinline
#else
    #define CHUNK_FORCE_INLINE inline
#endif

// ---------------------------------------------------------------------------
// CHUNK_ALWAYS_INLINE_DECL — always_inline on a declaration whose body comes
// later (GNU attribute, after the declarator); empty for MSVC, whose
// __forceinline goes on the definition.
// CHUNK_OPAQUE_VALUE(var) — the compiler may not reason about var's value from
// there on. MSVC x64 has no inline assembly: a compiler barrier, which keeps the
// order of the memory accesses, all that x86's strong ordering asks for.
// ---------------------------------------------------------------------------
#if defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h> // _ReadWriteBarrier

    #define CHUNK_ALWAYS_INLINE_DECL
    #define CHUNK_OPAQUE_VALUE(var) _ReadWriteBarrier()
#else
    #define CHUNK_ALWAYS_INLINE_DECL __attribute__((always_inline))
    #define CHUNK_OPAQUE_VALUE(var) __asm__("" : "+r"(var))
#endif

// ---------------------------------------------------------------------------
// CHUNK_ASSUME(expr) — C++23 [[assume(expr)]], only from C++23 on (__cplusplus >=
// 202302L) and only where the compiler advertises the attribute; a no-op
// otherwise. Also excluded for nvc++ (__NVCOMPILER) as a safety measure.
// expr must be side-effect free; the compiler treats it as UB-if-false and may
// choose not to evaluate it.
// ---------------------------------------------------------------------------
#if defined(__has_cpp_attribute) && !defined(__NVCOMPILER) && (__cplusplus >= 202302L)
    #if __has_cpp_attribute(assume) >= 202207L
        #define CHUNK_ASSUME(expr) [[assume(expr)]]
    #endif
#endif
#ifndef CHUNK_ASSUME
    #define CHUNK_ASSUME(expr) ((void)0)
#endif
