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

/**
 * @file pointer_map_base.h
 * @brief The core shared by the array→metadata registries of zero and zero_or_value.
 *
 * @details zero::PointerMap (zero_proxy.h) and zero_or_value::PointerMap (zero_or_value_pointer_map.h)
 *          map an array (its ArrayKey) to its metadata: a table number (zero), a
 *          (second_value, second_index, array_id) record (zero_or_value). A hash map:
 *          building, resizing and destroying an array each look it up several times,
 *          and a walk over every live array made 10,000 of them cost up to 15 times more each.
 *
 * @note Every change moves entries, so a lookup copies what it returns under the
 *       registries' lock (cold_path_lock.h).
 *
 * @note NOT used by zero_any::PointerMap (zero_any_proxy.h), which walks a small
 *       vector and turns into the same hash map past a threshold.
 */

#include "chunk/internal/cold_path_lock.h"       // registry_mutex: a lookup against a registration
#include "chunk/vendor/ankerl/unordered_dense.h" // ankerl::unordered_dense::map

namespace shrink_array
{

/**
 * @brief Registry (key → payload) addressed by pointer identity.
 *
 * @tparam KeyT    the key, an ArrayKey.
 * @tparam Payload the metadata stored per key.
 */
template <typename KeyT, typename Payload>
class PointerMapBase
{
  public:
    /// @brief The key: the array's identity.
    using Key = KeyT;

    /**
     * @brief Remove the entry for @p key, if present.
     *
     * @details Called when an array dies: a later array may have the same address
     *          (systematic with rechunk_to's stack tmp). Idempotent.
     *
     * @param key the array address to drop.
     */
    void erase(Key key) noexcept;

    /**
     * @brief Exchange the payloads of two registered keys.
     *
     * @details The identity swap of rechunk_to and swap(): each address then
     *          resolves the other's metadata.
     *
     * @param key_a the first array address.
     * @param key_b the second array address.
     * @return true when both keys were present and their payloads swapped;
     *         false, with nothing changed, when either is missing.
     */
    bool swap_entries(Key key_a, Key key_b) noexcept;

    /**
     * @brief Whether @p key is currently registered.
     * @param key the array address to test.
     */
    [[nodiscard]] bool exists(Key key) const noexcept
    {
        const internal::RegistryReadLock registry_lock(internal::registry_mutex());
        return entries_.contains(key);
    }

    /// @brief Number of registered keys.
    [[nodiscard]] int size() const noexcept
    {
        return static_cast<int>(entries_.size());
    }

    /**
     * @brief Apply @p func to every registered key, in no particular order.
     * @tparam F callable taking the key.
     */
    template <typename F>
    void for_each_key(F&& func) const
    {
        for (const auto& item : entries_)
        {
            func(item.first);
        }
    }

  protected:
    /// @brief Address of the payload registered for @p key, or nullptr.
    /// @pre The caller holds the registries' lock, and keeps it while it uses the payload.
    [[nodiscard]] const Payload* find_payload(Key key) const noexcept
    {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }
    /// @brief The same, to change the payload (lock held exclusive).
    [[nodiscard]] Payload* find_payload(Key key) noexcept
    {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }

    /// The registered arrays.
    ankerl::unordered_dense::map<Key, Payload> entries_;
};

} // namespace shrink_array

#include "chunk/internal/pointer_map_base_inline.h" // the template bodies
