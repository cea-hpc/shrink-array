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

#include <utility> // std::forward

#include "chunk/internal/second_value_proxy_base.h" // the declarations these bodies belong to
#include "chunk/internal/in_t.h"                    // InT<T>
#include "chunk/internal/same_value.h"              // same_value

namespace shrink_array
{

/**
 * @brief Core unified logic for 2-value compression marking.
 * Handles both standard and 'pre' checks using variadic args for second_value/first_value.
 */

template <typename Derived, typename T, typename ChunkT>
template <typename... Args>
void SecondValueProxyBase<Derived, T, ChunkT>::mark_for_compression_core(this const Derived& self,
                                                                         InT<T>              old_value,
                                                                         InT<T>              new_value,
                                                                         InT<T>              expected_in_memory,
                                                                         bool                passes_pre_check,
                                                                         Args&&... compression_args)
{
    if constexpr (!chunk_config::write_marking)
    {
        return;
    }
    // Check if transition is valid for compression OR if memory changed unexpectedly (Race)
    // passes_pre_check (Is Valid) guards the entire check for performance.
    if (passes_pre_check &&
        (self.should_mark_for_compression(old_value, new_value, std::forward<Args>(compression_args)...) ||
         !same_value(static_cast<T>(self.Base::load_value()), static_cast<T>(expected_in_memory)))) [[unlikely]]
    {
        self.queue_as_candidate();
    }
}

// ---------------------------------------------------------------------------
// shrink_array::SecondValueProxyBase<Derived, T, ChunkT>
// ---------------------------------------------------------------------------

template <typename Derived, typename T, typename ChunkT>
void SecondValueProxyBase<Derived, T, ChunkT>::mark_for_compression_if_needed(this const Derived& self, bool new_value)
{
    const bool passes_pre_check = self.passes_mark_pre_check(new_value, false, true);
    // Base::read_values() (qualified: dependent base), never values[elem_offset]:
    // it is the write path's read entry and the only one that resolves a
    // compressed chunk's constant (an unbacked identifier slot); indexing
    // reads a zero page and the decision below is taken against 0.
    self.mark_for_compression_impl(self.Base::read_values(), new_value, passes_pre_check, false, true);
}

template <typename Derived, typename T, typename ChunkT>
void SecondValueProxyBase<Derived, T, ChunkT>::mark_for_compression_before_store(this const Derived& self,
                                                                                 InT<T>              second_val,
                                                                                 InT<T>              new_value,
                                                                                 InT<T>              first_value,
                                                                                 const T*            vals)
{
    if constexpr (!chunk_config::write_marking)
    {
        return;
    }
    // passes_pre_check false makes the whole test a no-op: skip the read of the old
    // value too, which mark_for_compression_core() would not look at.
    if (!self.passes_mark_pre_check(new_value, first_value, second_val))
    {
        return;
    }
    const T old = self.Base::read_values_at(vals);
    if (self.should_mark_for_compression(old, new_value, second_val, first_value) ||
        !same_value(static_cast<T>(self.Base::read_values_at(vals)), old)) [[unlikely]]
    {
        self.queue_as_candidate();
    }
}

template <typename Derived, typename T, typename ChunkT>
template <typename WriteFn>
[[nodiscard]] CHUNK_FORCE_INLINE bool
SecondValueProxyBase<Derived, T, ChunkT>::write_with_optional_lock_with_set_ptr(this Derived& self,
                                                                                WriteFn       write_fn) noexcept
{
    const auto lbd_info = [&self]
    {
        if constexpr (chunk_config::use_fast_block_compression)
        {
            self.set_array_id_ptr_is_inside_chunk(); // common initialization required for the fast-path
        }
        else
        {
            // The capture exists for the branch above only. A SERIAL build
            // never instantiates it and clang reports the capture as unused
            // (-Wunused-lambda-capture). Discarding `self` here keeps the
            // capture explicit; do not switch to [&], which hides the intent.
            static_cast<void>(self);
        }
    };

    return self.write_with_optional_lock_impl([&]() noexcept { write_fn(); }, lbd_info);
}

template <typename Derived, typename T, typename ChunkT>
[[nodiscard]] bool SecondValueProxyBase<Derived, T, ChunkT>::passes_mark_pre_check(this const Derived& self,
                                                                                   InT<T>              new_value,
                                                                                   InT<T>              first_value,
                                                                                   InT<T> second_val) noexcept
{
    // CRTP dispatch: each variant owns its fast pre-check. zero_or_value narrows the
    // "a constant is written" test (an array with a candidate list for the value);
    // zero_any widens it (see
    // zero_any::Proxy::pre_check_mark_for_compression) because its
    // should_mark_for_compression() accepts a case this test would reject.
    //
    // INVARIANT: pre_check_mark_for_compression() must never return false
    // for a write that should_mark_for_compression() would accept. `passes_pre_check` is
    // only a performance filter; if it rejects a qualifying write the chunk
    // is silently never queued for compression and its buffer is never
    // returned to the reuse list.
    return self.pre_check_mark_for_compression(new_value, first_value, second_val);
}

} // namespace shrink_array