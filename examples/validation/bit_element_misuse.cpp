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

// bit_element_misuse: zero::Array<Bit> and zero_any::Array<Bit> must NOT compile.
//
// Their chunks are filled as T objects: with Bit, eight times the size of the buffer, so
// the destruction of one array zeroed the chunks of its neighbours. The ctest builds the
// object target and passes when the compiler output carries the message of the static_assert.

#include "chunk/bit.h"          // Bit
#include "validation_variant.h" // Array

void bit_element_misuse()
{
    const validation::Array<shrink_array::Bit> a(1000);
    static_cast<void>(a);
}
