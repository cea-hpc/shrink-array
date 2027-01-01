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
 * @file value_identity.h
 * @brief The customisation point of an element type's identity:
 *        shrink_array::ValueIdentity<T> and CHUNK_VALUE_IDENTITY.
 *
 * The library compares stored values by identity, not by operator==: reading
 * back one must give the other (-0.0 and +0.0 differ). Arithmetic types,
 * std::complex and std::array are handled; an aggregate is compared with its
 * operator==, which merges the two zeros. To keep the sign of a zero member,
 * write after the type, with every member in declaration order:
 * @code
 * struct Point3 { double x, y, z; bool operator==(const Point3&) const = default; };
 * CHUNK_VALUE_IDENTITY(Point3, x, y, z);
 * @endcode
 * or specialise ValueIdentity<T> by hand (`static bool same(const T&, const T&)
 * noexcept`, and `less()` for zero_or_value). The full contract is at the
 * definitions; this header is the public way to reach them.
 */

#include "chunk/internal/same_value.h" // ValueIdentity, CHUNK_VALUE_IDENTITY
