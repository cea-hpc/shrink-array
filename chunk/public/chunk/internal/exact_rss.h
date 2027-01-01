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
 * @file exact_rss.h
 * @brief The process's resident size, EXACT: /proc/self/smaps_rollup.
 *
 * VmRSS (/proc/self/status), /proc/self/statm and getrusage()'s ru_maxrss all
 * read the kernel's RSS counters, which are kept per thread and folded into
 * the process total only every so many events. With many threads faulting
 * pages the total can trail reality by gigabytes. smaps_rollup walks the page
 * tables when it is read: exact, but the cost grows with the resident size
 * (tens of ms on a large process). Fine for traces and checkpoints; never on a
 * periodic hot path.
 */

#include <atomic>     // std::atomic, std::memory_order
#include <chrono>     // std::chrono::milliseconds
#include <cstdint>    // std::int64_t
#include <stop_token> // std::stop_token (the sampler's stop)
#include <thread>     // std::jthread, std::this_thread::sleep_for

#include "fast_allocators/internal/os_diagnostics.h" // os::exact_resident_kib

namespace shrink_array
{

/// @brief Exact resident size in KiB (smaps_rollup "Rss:"); statm as a
///        fallback when smaps_rollup is missing; -1 if neither is readable.
inline std::int64_t exact_rss_kib() noexcept
{
    return ::fast_alloc::os::exact_resident_kib();
}

/**
 * @brief Exact peak resident size: a background thread samples
 *        exact_rss_kib() every @p period_ms and keeps the maximum.
 * @details The kernel's high-water mark (ru_maxrss, VmHWM) is taken from the
 *          same lagging counters as VmRSS, so an exact peak needs samples.
 *          A peak shorter than the period can be missed; note() folds in the
 *          samples other code takes at the moments that matter.
 */
class RssPeakSampler
{
  public:
    /// @brief Start the sampling thread when @p period_ms is positive.
    /// @param period_ms Sampling period, in milliseconds.
    explicit RssPeakSampler(int period_ms) : period_ms_(period_ms)
    {
        if (period_ms_ > 0)
        {
            thread_ = std::jthread([this](std::stop_token stop) { run(stop); });
        }
    }
    /// @brief The sampling thread is asked to stop and joined (std::jthread).
    ~RssPeakSampler() = default;
    RssPeakSampler(const RssPeakSampler&) =
        delete ("owns a sampling thread that captured this: neither copied nor moved");
    RssPeakSampler&
    operator=(const RssPeakSampler&) = delete ("owns a sampling thread that captured this: neither copied nor moved");
    RssPeakSampler(RssPeakSampler&&) = delete ("owns a sampling thread that captured this: neither copied nor moved");
    RssPeakSampler&
    operator=(RssPeakSampler&&) = delete ("owns a sampling thread that captured this: neither copied nor moved");

    /// @brief Fold in a sample taken elsewhere.
    void note(std::int64_t kib) noexcept
    {
        peak_.fetch_max(kib, std::memory_order_relaxed);
    }
    /// @brief Largest sample so far, in KiB (0 before the first one).
    [[nodiscard]] std::int64_t peak_kib() const noexcept
    {
        return peak_.load(std::memory_order_relaxed);
    }

  private:
    void run(const std::stop_token& stop) noexcept
    {
        while (!stop.stop_requested())
        {
            note(exact_rss_kib());
            std::this_thread::sleep_for(std::chrono::milliseconds(period_ms_));
        }
    }

    int                       period_ms_;
    std::atomic<std::int64_t> peak_{0};
    std::jthread              thread_; ///< Last: destroyed (stopped, joined) first, before what run() reads.
};

} // namespace shrink_array
