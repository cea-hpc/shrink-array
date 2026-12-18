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

#include <cstddef> // size_t, std::byte

#include "fast_allocators/internal/svalloc.h" // svalloc, svalloc_align, svfree, svfree_align

namespace fast_alloc
{

/// @brief Release a buffer obtained from int_alloc(size_t).
/// @param var Buffer to release.
template <typename T>
void int_free(const T* var)
{
    svfree(var);
}

/// @brief Release a buffer obtained from int_alloc_align(size_t).
/// @param var Buffer to release.
template <typename T>
void int_free_align(const T* var)
{
    svfree_align(var);
}

/// @brief @p size bytes, with malloc's alignment.
/// @param size Number of bytes.
/// @return The buffer; release with int_free().
inline void* int_alloc(size_t size)
{
    return svalloc<std::byte>(size);
}

/// @brief @p size bytes, always aligned.
/// @param size Number of bytes.
/// @return The buffer; release with int_free_align().
inline void* int_alloc_align(size_t size)
{
    return svalloc_align<std::byte>(size);
}

} // namespace fast_alloc
