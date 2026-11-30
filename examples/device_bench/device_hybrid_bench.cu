/*
 * Copyright 2026 CEA (www.cea.fr)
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

/**
 * @file device_hybrid_bench.cu
 * @brief The hybrid mode measured (docs/gpu_design.md 11, stage 6): GPU and host phases in turn
 *        on one zero_any array of doubles, in shared memory (the host reads and writes it in
 *        place) against device memory (the host goes through copies).
 * @details device_hybrid_bench [log2(n) = 26] [passes = 10] [host threads = all]. Half the
 *          chunks hold a ramp, half zeros. Each pass, in this order:
 *          - GPU read: a sum over view() by a kernel;
 *          - GPU write: parallel_for_chunks over the whole array (the same data again), then
 *            compress() (the chunks the host made non-zero fold back);
 *          - host read: every element, summed by the host threads -- shared: through host_view(),
 *            in place; device: to_host() first (the copy), then the sum;
 *          - host write: one element in 61 set to 1.0 by the host threads -- shared: through
 *            host_writer(), in place (the zero chunks get a buffer); device: to_host(), the
 *            writes into the copy, the copy back and copy_range() into the array.
 *          Medians over the passes; the first pass warms up (pages placed, buffers taken).
 *          What the numbers say depends on the machine: on the GH200 and the MI300A the host
 *          reaches the GPU's memory coherently; elsewhere managed pages migrate on each turn.
 */

#include <algorithm> // std::sort, std::min
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::setvbuf
#include <cstdlib>   // std::atoi
#include <ctime>     // std::timespec_get
#include <exception> // std::exception
#include <thread>    // std::thread
#include <vector>    // std::vector

#include "chunk/device/backend.h"        // allocate, copy, release, synchronize, Memory
#include "chunk/device/range_ops.h"      // copy_range
#include "chunk/device/zero_any_array.h" // zero_any::DeviceArray, device::Array

namespace sd = shrink_array::device;

namespace
{

constexpr unsigned int S = 1024;
using Arr                = sd::Array<double, S, sd::Variant::zero_any>;

/// @brief The data: a ramp in the odd chunks, zeros in the even ones.
struct Data
{
    __host__ __device__ double operator()(std::int64_t i) const noexcept
    {
        return (i / S) % 2 == 1 ? static_cast<double>(1 + i % 13) : 0.0;
    }
};

/// @brief *sum += v(i) over the array (a block sum, one atomic per block).
template <typename ViewT>
__global__ void sum_kernel(ViewT v, double* sum)
{
    __shared__ double part[256];
    double            mine   = 0.0;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        mine += v(i);
    }
    part[threadIdx.x] = mine;
    __syncthreads();
    for (unsigned int k = blockDim.x / 2; k > 0; k /= 2)
    {
        if (threadIdx.x < k)
        {
            part[threadIdx.x] += part[threadIdx.x + k];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        atomicAdd(sum, part[0]);
    }
}

double now_ms()
{
    std::timespec ts{};
    (void)std::timespec_get(&ts, TIME_UTC);
    return (static_cast<double>(ts.tv_sec) * 1e3) + (static_cast<double>(ts.tv_nsec) * 1e-6);
}

double median(std::vector<double> t)
{
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

/// @brief f(t, lo, hi) on @p threads host threads, [0, n) cut in contiguous parts.
template <typename F>
void on_threads(int threads, std::int64_t n, const F& f)
{
    std::vector<std::thread> team;
    for (int t = 0; t < threads; ++t)
    {
        const std::int64_t lo = n * t / threads;
        const std::int64_t hi = n * (t + 1) / threads;
        team.emplace_back([&f, t, lo, hi] { f(t, lo, hi); });
    }
    for (std::thread& th : team)
    {
        th.join();
    }
}

struct Times
{
    std::vector<double> gpu_read, gpu_write, host_read, host_write;
    double              check = 0.0;
};

Times run(sd::Memory where, std::int64_t n, int passes, int threads)
{
    Arr     a(n, where);
    double* d_sum = sd::allocate<double>(1);
    a.parallel_for_chunks(0, n, Data{});
    (void)a.compress();
    Times  t;
    double want = 0.0; // the data's sum, what the host reads after the GPU write
    for (std::int64_t i = 0; i < n; ++i)
    {
        want += Data{}(i);
    }
    for (int p = 0; p <= passes; ++p)
    {
        // GPU read.
        sd::synchronize();
        double t0 = now_ms();
        sd::zero(d_sum, 1);
        sum_kernel<<<1024, 256>>>(a.view(), d_sum);
        double gsum = 0.0;
        sd::copy(&gsum, d_sum, 1);
        const double gr = now_ms() - t0;
        // GPU write, compress().
        t0 = now_ms();
        a.parallel_for_chunks(0, n, Data{});
        (void)a.compress();
        sd::synchronize();
        const double gw = now_ms() - t0;
        // Host read.
        t0 = now_ms();
        std::vector<double> parts(static_cast<std::size_t>(threads), 0.0);
        if (where == sd::Memory::shared)
        {
            const auto v = a.host_view();
            on_threads(threads, n,
                       [&](int k, std::int64_t lo, std::int64_t hi)
                       {
                           double s = 0.0;
                           for (std::int64_t i = lo; i < hi; ++i)
                           {
                               s += v(i);
                           }
                           parts[static_cast<std::size_t>(k)] = s;
                       });
        }
        else
        {
            const std::vector<double> h = a.to_host();
            on_threads(threads, n,
                       [&](int k, std::int64_t lo, std::int64_t hi)
                       {
                           double s = 0.0;
                           for (std::int64_t i = lo; i < hi; ++i)
                           {
                               s += h[static_cast<std::size_t>(i)];
                           }
                           parts[static_cast<std::size_t>(k)] = s;
                       });
        }
        double hsum = 0.0;
        for (const double s : parts)
        {
            hsum += s;
        }
        const double hr = now_ms() - t0;
        // Host write: one element in 61.
        t0 = now_ms();
        if (where == sd::Memory::shared)
        {
            const auto w = a.host_writer();
            on_threads(threads, n,
                       [&](int, std::int64_t lo, std::int64_t hi)
                       {
                           for (std::int64_t i = (lo + 60) / 61 * 61; i < hi; i += 61)
                           {
                               w.assign(i, 1.0);
                           }
                       });
            a.end_host_write();
        }
        else
        {
            std::vector<double> h = a.to_host();
            on_threads(threads, n,
                       [&](int, std::int64_t lo, std::int64_t hi)
                       {
                           for (std::int64_t i = (lo + 60) / 61 * 61; i < hi; i += 61)
                           {
                               h[static_cast<std::size_t>(i)] = 1.0;
                           }
                       });
            double* d = sd::allocate<double>(h.size());
            sd::copy(d, h.data(), h.size());
            sd::copy_range(a, 0, n, d);
            sd::release(d);
        }
        sd::synchronize();
        const double hw = now_ms() - t0;
        if (p > 0) // the first pass warms up
        {
            t.gpu_read.push_back(gr);
            t.gpu_write.push_back(gw);
            t.host_read.push_back(hr);
            t.host_write.push_back(hw);
        }
        t.check += hsum > want ? hsum - want : want - hsum; // the host reads after the GPU rewrote the data
        (void)gsum;
    }
    sd::release(d_sum);
    return t;
}

void line(const char* what, const std::vector<double>& shared, const std::vector<double>& device)
{
    const double s = median(shared);
    const double d = median(device);
    std::printf("  %-52s %10.3f ms %10.3f ms %8.2fx\n", what, s, d, s / d);
}

} // namespace

int main(int argc, char** argv)
{
    (void)std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int log2n   = argc > 1 ? std::atoi(argv[1]) : 26;
    const int passes  = argc > 2 ? std::atoi(argv[2]) : 10;
    const int hw      = static_cast<int>(std::thread::hardware_concurrency());
    const int threads = argc > 3 ? std::atoi(argv[3]) : std::min(hw > 0 ? hw : 1, 64);
    if (log2n < 16 || log2n > 31 || passes < 1 || threads < 1)
    {
        std::printf("device_hybrid_bench [log2(n) 16..31] [passes >= 1] [host threads >= 1]\n");
        return 1;
    }
    const std::int64_t n = std::int64_t{1} << log2n;
    std::printf("device_hybrid_bench: %lld doubles (%.2f GiB flat), zero_any, S = %u, half the chunks a ramp, "
                "%d passes, %d host threads\n",
                static_cast<long long>(n), static_cast<double>(n) * sizeof(double) / (1 << 30), S, passes, threads);
    std::printf("  the host reaches managed memory without migrating it: %s\n",
                sd::host_direct_managed_access() ? "yes (pages kept in GPU memory, mapped by the host)"
                                                 : "no (pages migrate, the driver's default)");
    try
    {
        const Times sh = run(sd::Memory::shared, n, passes, threads);
        const Times dv = run(sd::Memory::device, n, passes, threads);
        std::printf("  %-52s %13s %13s %9s\n", "median per pass", "shared", "device", "ratio");
        line("GPU read (a sum over view())", sh.gpu_read, dv.gpu_read);
        line("GPU write (parallel_for_chunks, compress)", sh.gpu_write, dv.gpu_write);
        line("host read (shared: in place; device: copy)", sh.host_read, dv.host_read);
        line("host write 1/61 (shared: in place; device: copies)", sh.host_write, dv.host_write);
        std::vector<double> ts;
        std::vector<double> td;
        for (std::size_t k = 0; k < sh.gpu_read.size(); ++k)
        {
            ts.push_back(sh.gpu_read[k] + sh.gpu_write[k] + sh.host_read[k] + sh.host_write[k]);
            td.push_back(dv.gpu_read[k] + dv.gpu_write[k] + dv.host_read[k] + dv.host_write[k]);
        }
        line("a whole pass", ts, td);
        std::printf("  check (0: the host read what the GPU wrote): shared %g, device %g\n", sh.check, dv.check);
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    return 0;
}
