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

/**
 * @file kokkos_shrink_bench_shared.h
 * @brief kokkos_shrink_bench's types and options shared by its translation units: the fused
 *        bench (kokkos_shrink_bench.cu) and, with CHUNK_KOKKOS_SPLIT_KERNELS, one unit per
 *        variant for --split_kernels (kokkos_shrink_bench_split_<variant>.cu). One unit for all
 *        took more than 8 GB in cicc: each variant apart stays far below.
 */

#pragma once

#include <cstdint> // std::int64_t
#include <vector>  // std::vector

namespace ksb
{

using Int = std::int64_t;

/// The arenas start at 1/g_arena_div of the chunks (sixth argument).
inline Int g_arena_div = 64;

/// The window's largest size (third argument): the append-buffers hold a phase's assigns of it.
inline Int g_interval = 0;

/// The advisor's period in iterations (--advisor_period; shrink_bench's default max(10, iters / 20);
/// 0: off) and its decider's dry run (--rechunk_dry_run).
inline Int  g_advisor_period = -1;
inline bool g_rechunk_dry    = false;

/// --expect_demand: before each window, the fifteen main arrays told the chunks its write phases
/// may materialise (device::Array::expect_phase_demand), not left to learn it by overflowing.
inline bool g_expect_demand = false;
/// --compress_only: 0 = none (zero_any as is), 1 = the bench's constants, 2 = {1.0} only.
inline int g_compress_only = 0;
/// --temp: 1 = array_temp's run after the variants, 2 (--temp_only) = it alone.
inline int g_temp = 0;

/// @brief One iteration's window and thresholds, the same for every run.
struct Window
{
    Int start0;
    Int end0;
    Int t1;
    Int t2;
};

/// @brief Wall-clock seconds of the phases, summed over the iterations.
struct Times
{
    double alloc = 0, fill = 0, init_compress = 0, around = 0, rewrite = 0, reads = 0, rmw = 0, reset = 0, compress = 0,
           advise = 0; ///< advise: the fifteen's advisor and re-chunks (--split_kernels)
};

/// @brief The sizes of the extra arrays (0: left out), as shrink_bench.cpp computes them.
struct ExtraSizes
{
    Int point = 0; ///< array_point and array_cell: sz
    Int mask  = 0; ///< mask_scale * sz
    Int conn  = 0; ///< about conn_scale * sz, whole rows
};

/// @brief The sums of the read passes (bench_phase_compute's val_sum, long_val_sum, v_real, v_im).
struct ReadSums
{
    double    val      = 0;
    long long long_val = 0;
    double    v_real   = 0;
    double    v_im     = 0;
};

/// @brief Wall-clock seconds of the extras' phases.
struct ExtraTimes
{
    double alloc = 0, fill = 0, init_compress = 0, structs = 0, mask = 0, conn = 0, reset = 0, compress = 0, advise = 0;
};

struct Result
{
    Times      t;
    ExtraTimes x;
    double     val_sum;
    double     check;
    double     gb_after_init;
    double     gb_end;
    double     tables_end; ///< the part of gb_end in the arrays' tables (table_bytes())
    double     reserved_end;
    double     point_sum;    ///< the struct read sweeps
    long long  mask_count;   ///< the mask read sweeps
    long long  conn_sum;     ///< the conn gathers
    double     extras_check; ///< extras_checksum at the end
    double     extras_gb_after_init;
    double     extras_gb_end;
    double     extras_tables_end;
    double     extras_reserved_end;
    bool       ten;   ///< the ten other arrays in (the fused phases)
    ReadSums   reads; ///< the read passes' sums, with the ten
    bool       split; ///< --split_kernels: the checksums summed array by array
};

/// --split_kernels (the fifteen as DynArrays, one kernel per array) and --advise_main.
inline bool g_split       = false;
inline bool g_advise_main = false;

/// @name --split_kernels' runs, one translation unit each (CHUNK_KOKKOS_SPLIT_KERNELS)
/// @{
Result run_split_zero_any(Int                        sz,
                          Int                        interval,
                          Int                        iters,
                          Int                        compress_every,
                          const std::vector<Window>& windows,
                          const ExtraSizes&          xn,
                          bool                       with_ten);
Result run_split_zero(Int                        sz,
                      Int                        interval,
                      Int                        iters,
                      Int                        compress_every,
                      const std::vector<Window>& windows,
                      const ExtraSizes&          xn,
                      bool                       with_ten);
Result run_split_zero_or_value(Int                        sz,
                               Int                        interval,
                               Int                        iters,
                               Int                        compress_every,
                               const std::vector<Window>& windows,
                               const ExtraSizes&          xn,
                               bool                       with_ten);
/// @}

} // namespace ksb
