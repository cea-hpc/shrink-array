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

#include <climits>     // USHRT_MAX
#include <variant>     // std::monostate
#include <type_traits> // std::conditional_t

#include "chunk/internal/chunk_size_config.h" // static_chunk_size (compile-time)
#include "chunk/internal/chunk_size_policy.h" // const_buffer_size (the largest chunk of the build)

namespace shrink_array
{

/// @brief Backing type for the per-chunk counters (n_val_eq_zero_,
///        n_val_eq_*_value).
/// @details These count cells within a chunk, so they must be able to represent values
///          up to the largest chunk size of the build, const_buffer_size (a full chunk
///          of zeros has n_val_eq_zero_ == chunk size, tested by is_full_zero()). Too
///          narrow, the count wraps and is_full_zero() never holds: the chunk stays
///          materialised. `unsigned short`, 2 bytes, unless a dynamic build raises
///          CHUNK_DYN_MAX_SIZE to 65536 or more.
using CounterValueT = std::conditional_t<(const_buffer_size <= USHRT_MAX), unsigned short, unsigned int>;

static_assert(static_chunk_size <= USHRT_MAX,
              "CHUNK_SIZE is limited to 65535 elements; a dynamic build reaches larger "
              "chunks through rechunk_to(), with CHUNK_DYN_MAX_SIZE.");

/// @brief A per-chunk cell counter that is a real CounterValueT when
///        @p Enabled and an empty type otherwise, so the disabled variants
///        cost no storage. @p Tag lets two disabled counters of one class be
///        distinct empty TYPES, so both can sit at offset 0 under
///        [[no_unique_address]] (two members of the same empty type may not
///        share an address) and the class stays empty.
template <bool Enabled, int Tag = 0>
class ConditionalCounter
{
  public:
    /// @name The operators do nothing when disabled; the conversion reads 0.
    /// @{
    void operator++() noexcept
    {
        if constexpr (Enabled)
        {
            ++value_;
        }
    }
    void operator--() noexcept
    {
        if constexpr (Enabled)
        {
            --value_;
        }
    }
    void operator=(CounterValueT value) noexcept
    {
        if constexpr (Enabled)
        {
            value_ = value;
        }
    }

    explicit operator CounterValueT() const noexcept
    {
        if constexpr (Enabled)
        {
            return value_;
        }
        else
        {
            return 0;
        }
    }
    /// @}

  private:
    [[no_unique_address]] std::conditional_t<Enabled, CounterValueT, std::monostate> value_{};
};

} // namespace shrink_array
