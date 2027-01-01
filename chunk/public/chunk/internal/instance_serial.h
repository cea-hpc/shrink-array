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

// The number that tells an array object from a later one at the same address, on its own: the
// standard library only, so that the device arrays (chunk/device/, compiled by nvcc or hipcc,
// which cannot include the host arrays' headers) take the same type.

#include <atomic>  // std::atomic (g_next_instance_serial)
#include <cstdint> // std::uint64_t

namespace shrink_array::internal
{

/// @brief The next InstanceSerial (0 is never handed out).
inline std::atomic<std::uint64_t> g_next_instance_serial{1};

/**
 * @brief A number no other array object of the process ever had: what tells
 *        an array from a later one built at the same address.
 * @details It names the OBJECT, not its contents: a copy or a move
 *          construction takes a new number, an assignment (copy, move, swap,
 *          rechunk_to()) leaves both numbers where they are.
 */
class InstanceSerial // NOSONAR(cpp:S3624): a number, no resource
{
  public:
    InstanceSerial() noexcept : value_(g_next_instance_serial.fetch_add(1, std::memory_order_relaxed)) {}
    InstanceSerial(const InstanceSerial& /*other*/) noexcept : InstanceSerial() {}
    InstanceSerial(InstanceSerial&& /*other*/) noexcept : InstanceSerial() {}
    InstanceSerial& operator=(const InstanceSerial& /*other*/) noexcept // NOLINT(cert-oop54-cpp): nothing to copy
    {
        return *this;
    }
    InstanceSerial& operator=(InstanceSerial&& /*other*/) noexcept
    {
        return *this;
    }
    ~InstanceSerial() = default;

    /// @brief The number.
    [[nodiscard]] std::uint64_t value() const noexcept
    {
        return value_;
    }

  private:
    std::uint64_t value_;
};

} // namespace shrink_array::internal
