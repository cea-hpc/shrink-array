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

#include "fast_allocators/internal/os_process.h" // os::stdout_is_terminal

namespace shrink_array
{

/// @brief ANSI colour codes, or empty strings when stdout is not a terminal.
///
/// const char*, not std::string: the instance is built at static-init time, where an
/// allocation that throws terminates before main (bugprone-throwing-static-initialization).
struct TermColor
{
    bool        interactive;   ///< stdout is a terminal: the codes below are not empty.
    const char* reset;         ///< Reset all attributes (SGR 0).
    const char* bold;          ///< Bold (SGR 1).
    const char* red;           ///< Red foreground.
    const char* green;         ///< Green foreground.
    const char* yellow;        ///< Yellow foreground.
    const char* cyan;          ///< Cyan foreground.
    const char* white;         ///< White foreground.
    const char* magenta;       ///< Magenta foreground.
    const char* blue;          ///< Blue foreground.
    const char* grey;          ///< Grey (bright black) foreground.
    const char* light_red;     ///< Bright red foreground.
    const char* light_green;   ///< Bright green foreground.
    const char* light_yellow;  ///< Bright yellow foreground.
    const char* light_blue;    ///< Bright blue foreground.
    const char* light_magenta; ///< Bright magenta foreground.
    const char* light_cyan;    ///< Bright cyan foreground.
};

/// @brief The one shared instance.
///
/// `inline`, not `static`: one object for the program, not one per translation unit.
inline const TermColor tc = []() noexcept
{
    const bool interactive = ::fast_alloc::os::stdout_is_terminal();
    return TermColor{
        .interactive   = interactive,
        .reset         = interactive ? "\033[0m" : "",
        .bold          = interactive ? "\033[1m" : "",
        .red           = interactive ? "\033[31m" : "",
        .green         = interactive ? "\033[32m" : "",
        .yellow        = interactive ? "\033[33m" : "",
        .cyan          = interactive ? "\033[36m" : "",
        .white         = interactive ? "\033[37m" : "",
        .magenta       = interactive ? "\033[35m" : "",
        .blue          = interactive ? "\033[34m" : "",
        .grey          = interactive ? "\033[90m" : "",
        .light_red     = interactive ? "\033[91m" : "",
        .light_green   = interactive ? "\033[92m" : "",
        .light_yellow  = interactive ? "\033[93m" : "",
        .light_blue    = interactive ? "\033[94m" : "",
        .light_magenta = interactive ? "\033[95m" : "",
        .light_cyan    = interactive ? "\033[96m" : "",
    };
}();

} // namespace shrink_array
