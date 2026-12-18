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

// The one function whose name spells this library's variant, chunk size and
// geometry mode, and the functions of the shared settings for this library's
// values only: see chunk/internal/link_check.h.

#include "chunk/internal/link_check.h" // CHUNK_LINK_CHECK and the setting templates defined here

namespace shrink_array::link_check
{
void CHUNK_LINK_CHECK() noexcept {}

template <int Major, int Minor, int Patch>
void shrink_array_version() noexcept
{
}
template <int Major, int Minor, int Patch>
void fast_allocators_version() noexcept
{
}

template <bool On>
void thread_sanitizer() noexcept
{
}
template <bool On>
void address_sanitizer() noexcept
{
}
template <std::size_t Bytes>
void dirty_word_align() noexcept
{
}
template <int Slots>
void read_reclaim_slots() noexcept
{
}
template <int Threads>
void stats_max_threads() noexcept
{
}
template <std::size_t Bytes>
void second_value_region_bytes() noexcept
{
}
template <std::size_t Ids>
void second_value_max_ids() noexcept
{
}
template <int Log2>
void second_value_lookup_log2() noexcept
{
}
template <std::size_t Bytes>
void motif_region_bytes() noexcept
{
}
template <std::size_t Bytes>
void motif_segment_bytes() noexcept
{
}
template <bool On>
void fast_alloc_std_alloc() noexcept
{
}
template <std::size_t Bytes>
void fast_alloc_simd_size() noexcept
{
}

// This library's values, and only them: the same expressions as shared_settings().
template void
shrink_array_version<CHUNK_OPT_VERSION_MAJOR, CHUNK_OPT_VERSION_MINOR, CHUNK_OPT_VERSION_PATCH>() noexcept;
#if CHUNK_OPT_FAST_ALLOC
template void fast_allocators_version<FAST_ALLOC_OPT_VERSION_MAJOR,
                                      FAST_ALLOC_OPT_VERSION_MINOR,
                                      FAST_ALLOC_OPT_VERSION_PATCH>() noexcept;
#endif
template void thread_sanitizer<CHUNK_LINK_CHECK_TSAN>() noexcept;
template void address_sanitizer<FAST_ALLOC_SLAB_META_GLOBAL != 0>() noexcept;
template void dirty_word_align<static_cast<std::size_t>(CHUNK_DIRTY_WORD_ALIGN)>() noexcept;
template void read_reclaim_slots<static_cast<int>(CHUNK_READ_RECLAIM_SLOTS)>() noexcept;
template void stats_max_threads<static_cast<int>(CHUNK_STATS_MAX_THR)>() noexcept;
template void second_value_region_bytes<static_cast<std::size_t>(CHUNK_SECOND_VALUE_REGION_BYTES)>() noexcept;
template void second_value_max_ids<static_cast<std::size_t>(CHUNK_SECOND_VALUE_MAX_IDS)>() noexcept;
template void second_value_lookup_log2<static_cast<int>(CHUNK_SECOND_VALUE_LOOKUP_LOG2)>() noexcept;
template void motif_region_bytes<static_cast<std::size_t>(CHUNK_MOTIF_REGION_BYTES)>() noexcept;
template void motif_segment_bytes<static_cast<std::size_t>(CHUNK_MOTIF_SEGMENT_BYTES)>() noexcept;
template void fast_alloc_std_alloc<FAST_ALLOC_ABI_STD_ALLOC != 0>() noexcept;
template void fast_alloc_simd_size<static_cast<std::size_t>(FAST_ALLOC_SIMD_SZ)>() noexcept;
} // namespace shrink_array::link_check
