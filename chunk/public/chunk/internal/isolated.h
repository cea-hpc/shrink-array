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

// Globals alone on their 128 bytes, so that nothing the compiler packs after
// them shares their cache line.
//
// Why on the TYPE. alignas(128) on a VARIABLE aligns only its start: the
// compiler packs other globals after it, and which ones depends on the
// compiler. A flag read by every write (dekker::asymmetric_mode) on the line of
// a counter written by every flush (num_thread_flushing) stalls 92 % of the
// cycles of zero_any assign_impl<double> at 256 threads on GH200.
// alignas on the type makes sizeof 128, so the object fills its line.
//
// 128, not 64: the adjacent-line prefetcher pairs lines.
//
// What goes in them: a global WRITTEN while other threads read globals near
// it (a counter, a lock, a cursor), or a global READ on a hot path that no
// written global may share. Not every global: each costs 128 bytes per
// instantiation.
//
//   IsolatedAtomic<T>  a std::atomic<T>
//   IsolatedMutex      a std::mutex (std::scoped_lock takes it as is)
//   IsolatedValue<T>   a plain T, read and assigned through conversions

#include <atomic> // std::atomic
#include <mutex>  // std::mutex

namespace shrink_array
{

/// @brief A std::atomic<T> alone on its 128 bytes (see the top of this file).
template <typename T>
struct alignas(128) IsolatedAtomic : public std::atomic<T>
{
    using std::atomic<T>::atomic;
    using std::atomic<T>::operator=;
};
static_assert(sizeof(IsolatedAtomic<unsigned long long>) == 128 && sizeof(IsolatedAtomic<bool>) == 128,
              "IsolatedAtomic must fill its alignment");

/// @brief A std::mutex alone on its 128 bytes: its waiters and its owner
///        write the line on every lock and unlock.
struct alignas(128) IsolatedMutex : public std::mutex
{
};
static_assert(sizeof(IsolatedMutex) == 128, "IsolatedMutex must fill its alignment");

/// @brief A plain T alone on its 128 bytes, used as a T: `T x = v;`, `v = x;`.
template <typename T>
struct alignas(128) IsolatedValue
{
    T value{}; ///< The object.

    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions): used as a T
    constexpr operator T() const noexcept // NOSONAR(cpp:S1709): used as a T
    {
        return value;
    }
    constexpr IsolatedValue& operator=(T v) noexcept
    {
        value = v;
        return *this;
    }
};
static_assert(sizeof(IsolatedValue<void*>) == 128, "IsolatedValue must fill its alignment");

} // namespace shrink_array
