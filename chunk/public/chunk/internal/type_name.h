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
#include <typeinfo> // typeid

#ifndef _MSC_VER
    #include <cxxabi.h> // abi::__cxa_demangle
#endif
#include <cstdlib> // std::free
#include <string>  // std::string

namespace shrink_array
{

/// @brief Name of type T, demangled when possible.
/// @return The demangled name, or typeid(T).name() when demangling fails.
template <typename T>
std::string type_name()
{
#ifdef _MSC_VER
    return typeid(T).name(); // already readable
#else
    int         status    = -1;
    char* const demangled = abi::__cxa_demangle(typeid(T).name(), nullptr, nullptr, &status);
    std::string result    = (status == 0) ? demangled : typeid(T).name();
    std::free(demangled);
    return result;
#endif
}

} // namespace shrink_array
