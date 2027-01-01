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
 * @file example_utils.h
 * @brief What the example programs (simple_array, vectorisation_demo,
 *        multi_mat) and shrink_bench share, none of it about the library: the
 *        memory figure in MiB, also left in memory_mo.txt, and the random seed
 *        kept in a file so that a run can be replayed.
 */

#pragma once

/**
 * @file validation_env.h
 * @brief Setting this process's environment variables, for the harnesses.
 */

#include <stdlib.h> // setenv, unsetenv (POSIX: <cstdlib> need not declare them); _putenv_s

namespace validation
{

/// @brief Set @p name to @p value. Windows has no empty variable: an empty @p value unsets it there.
inline void set_env(const char* name, const char* value)
{
#ifdef _WIN32
    (void)::_putenv_s(name, value);
#else
    (void)::setenv(name, value, 1);
#endif
}

/// @brief Remove @p name.
inline void unset_env(const char* name)
{
#ifdef _WIN32
    (void)::_putenv_s(name, "");
#else
    (void)::unsetenv(name);
#endif
}

} // namespace validation
