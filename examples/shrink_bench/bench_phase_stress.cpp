/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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

/// @file bench_phase_stress.cpp
/// @brief The two per-iteration stress regions. See bench_phases.h.

#include "bench_phases.h" // bench_phase_stress_teams / _dynamic (defined here), BenchArrays

void bench_phase_stress_teams(BenchArrays& bench_arr, [[maybe_unused]] Int team, Int beg_s, Int end_s)
{
    // Short local names for the arrays (see bench_phase_fill.cpp).
    auto& arr1 = bench_arr.arr1;
    auto& arr2 = bench_arr.arr2;
    auto& arr3 = bench_arr.arr3;
    auto& arr4 = bench_arr.arr4;
    auto& arr5 = bench_arr.arr5;

    auto& array_int       = bench_arr.array_int;
    auto& array_bool      = bench_arr.array_bool;
    auto& array_bool_bits = bench_arr.array_bool_bits;
    auto& array_complex   = bench_arr.array_complex;
    auto& array_long      = bench_arr.array_long;
    auto& array_ulong     = bench_arr.array_ulong;

    bench_par::region(static_cast<int>(team - 1),
                      [&]([[maybe_unused]] bench_par::Team& team)
                      {
                          begin_parallel_phase_g();
                          team.for_static<Int>(
                              beg_s, end_s,
                              [&](const Int j) BENCH_INLINE_LAMBDA
                              {
                                  arr1[j] = second_value_d;
                                  arr2[j] = 0;
                                  arr3[j] = second_value_d;
                                  arr4[j] = second_value_d1;
                                  arr5[j] = second_value_d2;

                                  array_int[j]       = second_value_i;
                                  array_bool[j]      = second_value_b;
                                  array_bool_bits[j] = second_value_b;
                                  array_complex[j]   = second_value_c;

                                  array_long[j]  = second_value_l;
                                  array_ulong[j] = second_value_ul;
                              },
                              bench_par::nowait);
                          finalize_parallel_phase_only_flush_g();
                      });
    finalize_parallel_phase_after_flush_g();
}

void bench_phase_stress_dynamic(BenchArrays& bench_arr, [[maybe_unused]] Int grain, Int beg_s, Int end_s)
{
    // Short local names for the arrays (see bench_phase_fill.cpp).
    auto& arr1 = bench_arr.arr1;
    auto& arr2 = bench_arr.arr2;
    auto& arr3 = bench_arr.arr3;
    auto& arr4 = bench_arr.arr4;
    auto& arr5 = bench_arr.arr5;

    auto& array_int       = bench_arr.array_int;
    auto& array_bool      = bench_arr.array_bool;
    auto& array_bool_bits = bench_arr.array_bool_bits;
    auto& array_complex   = bench_arr.array_complex;
    auto& array_float     = bench_arr.array_float;
    auto& array_short     = bench_arr.array_short;
    auto& array_char      = bench_arr.array_char;
    auto& array_long      = bench_arr.array_long;
    auto& array_ulong     = bench_arr.array_ulong;

    bench_par::region(
        [&]([[maybe_unused]] bench_par::Team& team)
        {
            begin_parallel_phase_g();
            team.for_dynamic(
                beg_s, end_s, static_cast<int>(grain),
                [&](Int j)
                {
                    arr1[j] = second_value_d0;
                    arr2[j] = second_value_d0;
                    arr3[j] = second_value_d0;
                    arr4[j] = 2 * second_value_d0;
                    arr5[j] = 3 * second_value_d0;

                    array_float[j] = second_value_f0;
                    array_short[j] = 3 * second_value_s0;
                    array_char[j]  = 4 * second_value_c0;

                    array_int[j]       = other_second_value_i;
                    array_bool[j]      = second_value_b;
                    array_bool_bits[j] = second_value_b;

                    array_complex[j] = other_second_value_c;

                    array_long[j]  = std::int64_t{2} * second_value_l;
                    array_ulong[j] = std::uint64_t{2} * second_value_ul;
                },
                bench_par::nowait);
            finalize_parallel_phase_only_flush_g();
        });
    finalize_parallel_phase_after_flush_g();
}
