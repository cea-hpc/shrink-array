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
 * @brief fast_alloc::fmtlib: the text formatting library -- std where the
 *        standard library has `<format>`, {fmt} otherwise (libstdc++ 12).
 *
 * The one place that chooses. The library writes fmtlib::format,
 * fmtlib::format_to_n, fmtlib::format_string, fmtlib::formatter: the names and
 * the behaviour std::format took from {fmt}. With `<format>` the alias IS std,
 * and {fmt} is neither needed nor looked for.
 *
 * {fmt} is used header-only: cmake/shrink_format.cmake finds it and defines
 * FMT_HEADER_ONLY for the library and its consumers.
 *
 * __has_include rather than __cpp_lib_format: libc++ ships a working `<format>`
 * several versions before it defines the macro.
 */

#if __has_include(<format>)
    #include <format> // std::format, std::format_to_n, std::format_string, std::formatter

namespace fast_alloc
{
namespace fmtlib = std;
} // namespace fast_alloc
#elif __has_include(<fmt/format.h>)
    #include <fmt/format.h> // the same names in namespace fmt

namespace fast_alloc
{
namespace fmtlib = fmt;
} // namespace fast_alloc
#else
    #error "This standard library has no <format> (GCC 12): shrink-array needs {fmt} there (https://fmt.dev)"
#endif
