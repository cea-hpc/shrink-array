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

/**
 * @file bench_stl_checks.h
 * @brief The --test_stl self-checks, in their own translation unit.
 */

#pragma once

/**
 * @brief Run the STL-interface and read-idempotence self-checks.
 *
 * @param test_stl the --test_stl flag; false makes this a no-op.
 * @return true when every check passed (or @p test_stl is false); main()
 *         turns false into exit code 1.
 *
 * @details Self-contained on purpose: the checks build their own Array<double>
 *          objects and do not touch main()'s workload.
 */
[[nodiscard]] bool run_stl_self_checks(bool test_stl);
