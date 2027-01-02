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

// kokkos_shrink_bench --split_kernels, the zero_or_value variant: kokkos_shrink_bench.cu built again with
// only ksb::run_split_zero_or_value out (no main), so that cicc instantiates one variant per unit.

#define KSB_SPLIT_VARIANT zero_or_value
#define KSB_SPLIT_FN      run_split_zero_or_value
#include "kokkos_shrink_bench.cu" // NOLINT(bugprone-suspicious-include): the bench, one variant
