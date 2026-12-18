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

namespace shrink_array::zero_or_value
{

/**
 * @brief Compile-time settings of zero_or_value: the compression-list thresholds.
 */
struct ChunkDef
{
    // --- Compression List Settings ---
    // zero_any's values. At high thread counts the floor IS the threshold: a higher one
    // keeps threads x floor materialised candidates alive until a rank compresses, and their
    // slabs stay resident (a few hundred MiB more RSS). The levels 1 and 2 of the former
    // CHUNK_TUNING_LEVEL macro (stress, intermediate) were never built or tested.

    /// Floor of the per-thread "to compress" list threshold (entries).
    constexpr static int size_min_list_chunk_to_check_compress = 500;

    /// List threshold = chunks created / (this * max threads), floored by size_min_list_chunk_to_check_compress.
    constexpr static int factor_div_chunk_count_for_compress = 50;
};

} // namespace shrink_array::zero_or_value
