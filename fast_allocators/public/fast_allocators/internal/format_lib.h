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
 * @file format_lib.h
 * @brief fast_alloc::fmtlib: the text formatting library, std on this branch.
 *
 * The library writes fmtlib::format, fmtlib::format_to_n,
 * fmtlib::format_string, fmtlib::formatter as develop does, where {fmt} stands
 * in for a standard library without `<format>` (GCC 12). This branch needs
 * GCC 16: the alias is always std.
 */

#include <format> // std::format, std::format_to_n, std::format_string, std::formatter

namespace fast_alloc
{
namespace fmtlib = std;
} // namespace fast_alloc
