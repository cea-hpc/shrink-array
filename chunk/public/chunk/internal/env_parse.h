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

#pragma once

/**
 * @file env_parse.h
 * @brief fast_allocators' checked number parsing (fast_allocators/internal/env_parse.h)
 *        under chunk's namespace, as chunk/log.h does for the log: one parser for
 *        the two libraries.
 */

#include "fast_allocators/internal/env_parse.h" // fast_alloc::parse_number, env_number, ...

namespace shrink_array
{
using fast_alloc::arg_number;
using fast_alloc::env_flag;
using fast_alloc::env_number;
using fast_alloc::env_optional;
using fast_alloc::parse_number;
using fast_alloc::ParseError;
using fast_alloc::to_string;
using fast_alloc::warn_invalid_env;
} // namespace shrink_array
