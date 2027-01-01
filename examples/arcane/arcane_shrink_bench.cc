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

/**
 * @file arcane_shrink_bench.cc
 * @brief kokkos_shrink_bench for an Arcane code: the same kernels, as RUNCOMMAND_LOOP1 commands
 *        on the default RunQueue, on five NumArray<double> in device memory and on five
 *        device::arcane::Array (the facade, chunk/device/arcane_adaptor.h), timed phase by
 *        phase, memory and checksums compared.
 *
 * @details docs/gpu_journal.md, after the Arcane facade: what the facade's phase calls
 *          cost an Arcane code -- every end_write() and compress() waits for the queue
 *          (RunQueue::barrier()) and then for the library's kernels, which run on the device's
 *          default stream (device::synchronize()) -- against the same loop on flat arrays,
 *          where a write phase ends with one queue barrier. The phases, bands, windows and
 *          constants are kokkos_shrink_bench's (examples/kokkos/kokkos_shrink_bench.cu, its
 *          header): init by the chunk-aligned loop then compress(); every iteration the writes
 *          around a random window, the window rewritten, 20 read passes reduced, 2
 *          read-modify-write passes; every iters / 10 iterations a reset instead; compress()
 *          every `compress_every` iterations. A reduction is a ReducerSum2 in its command.
 *
 *          Usage: arcane_shrink_bench -A,AcceleratorRuntime=cuda (or hip)
 *                                     [log2(sz), default 27, 30 at most: RUNCOMMAND_LOOP1's
 *                                     index is an Int32] [iterations, default 2000]
 *                                     [interval, default sz / 10^4] [compress every, default
 *                                     10] [variants: zero_any, zero, zero_or_value, both
 *                                     (zero_any and zero) or all, default both] [arenas from
 *                                     1/N of the chunks, default 64] [queue: async or sync,
 *                                     default async] [reducer: sum2, sum2:T:P, sum2:T:auto:B,
 *                                     generic or generic_reuse, default sum2]
 *          The arguments starting with '-' are Arcane's. An async queue (RunQueue::setAsync)
 *          returns from a command before the device has run it, as Kokkos does; a sync one
 *          waits at the end of every command (Arcane's default). The flat run comes first; each
 *          run frees its arrays before the next. The reducer: sum2, a ReducerSum2 in a
 *          RUNCOMMAND_LOOP1; generic, a GenericReducer's applySumWithIndex (the backend's own
 *          device reduction, CUB or rocprim) -- a reduction's cost on HIP over long ranges;
 *          sum2:T:P, a ReducerSum2 whose command has T threads a block and P grid-stride
 *          parts (RunCommand::addNbThreadPerBlock, addNbStride, ARCCORE_EXPERIMENTAL_GRID_STRIDE;
 *          0 keeps Arcane's default, refused at start by an Arcane without them);
 *          sum2:T:auto:B, the same with P chosen per reduction over n elements so that the
 *          grid has at most B blocks: P = max(1, ceil(n / (T x B))), T = 256 when 0 (Arcane's
 *          default). A range of at most T x B elements keeps one element a thread; a longer one
 *          gets B blocks, each thread P elements apart by the grid's size. B about k x the
 *          device's compute units (MI300A 228, GH200 132), k = 2 to 4;
 *          generic_reuse, one GenericReducer for every reduction (its temporary storage kept).
 */

// Before Arcane's headers: RunCommand::addNbStride (sum2:T:P).
#define ARCCORE_EXPERIMENTAL_GRID_STRIDE

#include <algorithm>   // std::max, std::min
#include <chrono>      // std::chrono::steady_clock
#include <cmath>       // ::sin, ::cos, ... (host and device)
#include <cstddef>     // std::size_t
#include <cstdint>     // std::int64_t
#include <cstdio>      // std::printf, std::setvbuf, std::sscanf
#include <cstdlib>     // std::atoi, std::atoll
#include <cstring>     // std::strcmp, std::strncmp, std::strstr
#include <exception>   // std::exception
#include <iostream>    // std::cerr
#include <optional>    // std::optional
#include <random>      // std::mt19937_64
#include <type_traits> // std::type_identity
#include <vector>      // std::vector

#include <arcane/launcher/ArcaneLauncher.h>          // ArcaneLauncher, StandaloneAcceleratorMng
#include <arcane/utils/Exception.h>                  // arcaneCallFunctionAndCatchException
#include <arcane/utils/NumArray.h>                   // NumArray, eMemoryResource
#include <arcane/accelerator/core/IAcceleratorMng.h> // IAcceleratorMng::defaultQueue
#include <arcane/accelerator/GenericReducer.h>       // GenericReducer
#include <arcane/accelerator/Reduce.h>               // ReducerSum2
#include <arcane/accelerator/RunCommandLoop.h>       // RUNCOMMAND_LOOP1
#include <arcane/accelerator/RunQueue.h>             // makeCommand, RunQueue

#include "chunk/device/arcane_adaptor.h" // device::arcane::Array

namespace sd = shrink_array::device;
namespace sa = shrink_array::device::arcane;

namespace
{

using Int   = std::int64_t;
using Queue = Arcane::Accelerator::RunQueue;

/// The arenas start at 1/g_arena_div of the chunks (sixth argument).
Int g_arena_div = 64;

/// The reductions by a GenericReducer instead of a ReducerSum2 (eighth argument: generic).
bool g_generic = false;

/// The one GenericReducer every reduction uses (eighth argument: generic_reuse), or null.
Arcane::Accelerator::GenericReducer<double>* g_reused = nullptr;

/// ReducerSum2's threads a block and grid-stride parts (eighth argument sum2:T:P; 0: default).
int g_threads = 0;
int g_stride  = 0;

/// sum2:T:auto:B's most blocks a grid (0: P fixed by sum2:T:P, or Arcane's default).
int g_max_blocks = 0;

/// @brief The grid-stride parts of a reduction over @p n elements: g_stride, or under
///        sum2:T:auto:B the fewest parts that keep the grid within g_max_blocks blocks.
int stride_for(Int n)
{
    if (g_max_blocks <= 0)
    {
        return g_stride;
    }
    const Int threads = g_threads > 0 ? g_threads : 256; // Arcane's default a block
    const Int per_grid = threads * g_max_blocks;
    return static_cast<int>(std::max<Int>(1, (n + per_grid - 1) / per_grid));
}

/// Whether this Arcane's command @p C has addNbThreadPerBlock and addNbStride (sum2:T:P).
template <typename C>
constexpr bool has_launch_options = requires(C& c) {
    c.addNbThreadPerBlock(1);
    c.addNbStride(1);
};

/// The command's launch options of sum2:T:P or sum2:T:auto:B for a loop over @p n elements,
/// where this Arcane has them; false otherwise.
template <typename C>
bool set_launch(C& command, [[maybe_unused]] Int n)
{
    if constexpr (has_launch_options<C>)
    {
        if (g_threads > 0)
        {
            command.addNbThreadPerBlock(g_threads);
        }
        if (const int stride = stride_for(n); stride > 1 || g_stride > 0)
        {
            command.addNbStride(stride);
        }
        return true;
    }
    else
    {
        return false;
    }
}

/// The window's largest size (third argument): the append-buffers hold a phase's assigns of it.
Int g_interval = 0;

constexpr double second_value_d  = 1.;
constexpr double second_value_d0 = 3.5;
constexpr double second_value_d1 = 2;
constexpr double second_value_d2 = 100;

/// @brief f(i) for i in [@p lo, @p hi), one RUNCOMMAND_LOOP1 on @p queue.
template <typename F>
void loop(Queue& queue, Int lo, Int hi, const F& f)
{
    if (hi <= lo)
    {
        return;
    }
    auto command = makeCommand(queue);
    command << RUNCOMMAND_LOOP1(iter, static_cast<Arcane::Int32>(hi - lo))
    {
        auto [k] = iter();
        f(lo + static_cast<Int>(k));
    };
}

/// @brief The sum of f(i) for i in [@p lo, @p hi): one RUNCOMMAND_LOOP1 and its ReducerSum2, or
///        a GenericReducer (g_generic; an instance applies once).
template <typename F>
double reduce(Queue& queue, Int lo, Int hi, const F& f)
{
    if (hi <= lo)
    {
        return 0;
    }
    if (g_reused != nullptr)
    {
        g_reused->applySumWithIndex(static_cast<Arcane::Int32>(hi - lo),
                                    [=] ARCCORE_HOST_DEVICE(Arcane::Int32 k) -> double { return f(lo + static_cast<Int>(k)); });
        return g_reused->reducedValue();
    }
    if (g_generic)
    {
        Arcane::Accelerator::GenericReducer<double> reducer(queue);
        reducer.applySumWithIndex(static_cast<Arcane::Int32>(hi - lo),
                                  [=] ARCCORE_HOST_DEVICE(Arcane::Int32 k) -> double { return f(lo + static_cast<Int>(k)); });
        return reducer.reducedValue();
    }
    auto                                       command = makeCommand(queue);
    Arcane::Accelerator::ReducerSum2<double> sum(command);
    (void)set_launch(command, hi - lo);
    command << RUNCOMMAND_LOOP1(iter, static_cast<Arcane::Int32>(hi - lo), sum)
    {
        auto [k] = iter();
        sum.combine(f(lo + static_cast<Int>(k)));
    };
    return sum.reducedValue();
}

/// @brief The five arrays' accesses of one phase, captured by value by the commands.
template <typename A>
struct Five
{
    A a1, a2, a3, a4, a5;
};

/// @brief A flat array's element access in a command: its device memory, as a NumArray's span.
struct FlatAccess
{
    double* p;

    ARCCORE_HOST_DEVICE double& operator()(Int i) const noexcept
    {
        return p[i];
    }
};

/// @brief The flat baseline: five NumArray<double> in device memory.
struct FlatStore
{
    using W = FlatAccess;
    using R = FlatAccess;

    Queue&                                   q;
    Arcane::NumArray<double, Arcane::MDDim1> v[5];

    FlatStore(Queue& queue, Int n) : q(queue)
    {
        for (auto& x : v)
        {
            x = Arcane::NumArray<double, Arcane::MDDim1>(static_cast<Arcane::Int32>(n), Arcane::eMemoryResource::Device);
            x.fill(0.0, q);
        }
    }
    [[nodiscard]] Five<W> access() const
    {
        const auto at = [&](int k) { return FlatAccess{const_cast<double*>(v[k].to1DSpan().data())}; };
        return {at(0), at(1), at(2), at(3), at(4)};
    }
    [[nodiscard]] Five<W> write() const
    {
        return access();
    }
    void end_write() const
    {
        q.barrier();
    }
    [[nodiscard]] Five<R> read() const
    {
        return access();
    }
    unsigned long long compress() const
    {
        return 0;
    }
    [[nodiscard]] double bytes() const
    {
        return 5.0 * static_cast<double>(v[0].extent0()) * sizeof(double);
    }
    [[nodiscard]] static double reserved()
    {
        return 0;
    }
    [[nodiscard]] static sd::WriteCounters counters()
    {
        return {};
    }
    [[nodiscard]] static const char* name()
    {
        return "NumArray<double> (device memory)";
    }
};

/// @brief Five device::arcane::Array of one chunk size and variant.
template <unsigned int S, sd::Variant V>
struct ShrinkStore
{
    using W = sa::WriteAccess<double, S, V>;
    using R = sd::View<double, S, V>;

    Queue&                           q;
    std::vector<sa::Array<double, S, V>*> a;

    /// @details kokkos_shrink_bench's arenas and append-buffers: 1/64 of the chunks to start,
    ///          2^20 entries or two windows and 1024.
    ShrinkStore(Queue& queue, Int n) : q(queue)
    {
        const auto chunks = static_cast<unsigned long long>((n + S - 1) / S);
        for (int k = 0; k < 5; ++k)
        {
            a.push_back(new sa::Array<double, S, V>(
                n, chunks / static_cast<unsigned long long>(g_arena_div) + 64, 0.0,
                std::max<unsigned long long>(1ULL << 20, (2 * static_cast<unsigned long long>(g_interval)) + 1024)));
        }
        if constexpr (V == sd::Variant::zero_or_value)
        {
            constexpr double second[5] = {1.0, 1.0, 1.0, 2.0, 100.0};
            for (int k = 0; k < 5; ++k)
            {
                a[static_cast<std::size_t>(k)]->set_second_value(second[k]);
            }
        }
    }
    ~ShrinkStore()
    {
        for (auto* x : a)
        {
            delete x;
        }
    }
    ShrinkStore(const ShrinkStore&)            = delete;
    ShrinkStore& operator=(const ShrinkStore&) = delete;

    [[nodiscard]] Five<W> write() const
    {
        return {a[0]->write(q), a[1]->write(q), a[2]->write(q), a[3]->write(q), a[4]->write(q)};
    }
    void end_write() const
    {
        sa::end_write(q, *a[0], *a[1], *a[2], *a[3], *a[4]); // one barrier, one finish_all, one sync
    }
    [[nodiscard]] Five<R> read() const
    {
        return {a[0]->read(q), a[1]->read(q), a[2]->read(q), a[3]->read(q), a[4]->read(q)};
    }
    unsigned long long compress() const
    {
        return sa::compress(q, *a[0], *a[1], *a[2], *a[3], *a[4]);
    }
    [[nodiscard]] double bytes() const
    {
        double b = 0;
        for (auto* x : a)
        {
            b += static_cast<double>(x->bytes());
        }
        return b;
    }
    [[nodiscard]] sd::WriteCounters counters() const
    {
        sd::WriteCounters t{};
        for (auto* x : a)
        {
            const sd::WriteCounters c = x->native().write_counters();
            t.claim_wait += c.claim_wait;
            t.claim_spin += c.claim_spin;
            t.cas_lost += c.cas_lost;
            t.n_append += x->native().appended();
        }
        return t;
    }
    [[nodiscard]] double reserved() const
    {
        double b = 0;
        for (auto* x : a)
        {
            b += static_cast<double>(x->arena_bytes()) -
                 static_cast<double>(x->materialised()) * static_cast<double>(S * sizeof(double));
        }
        return b;
    }
    [[nodiscard]] static const char* name()
    {
        return V == sd::Variant::zero            ? "device::arcane::Array, zero"
               : V == sd::Variant::zero_or_value ? "device::arcane::Array, zero_or_value"
                                                 : "device::arcane::Array, zero_any";
    }
};

/// @brief One iteration's window and thresholds, the same for every run (kokkos_shrink_bench's).
struct Window
{
    Int start0;
    Int end0;
    Int t1;
    Int t2;
};

std::vector<Window> make_windows(Int sz, Int interval, Int iters)
{
    std::mt19937_64     rng(2026);
    std::vector<Window> w;
    for (Int k = 0; k < iters; ++k)
    {
        const Int size   = 1 + static_cast<Int>(rng() % static_cast<unsigned long long>(interval));
        const Int start0 = 1 + static_cast<Int>(rng() % static_cast<unsigned long long>(sz - size - 1));
        const Int t1     = start0 + static_cast<Int>(rng() % static_cast<unsigned long long>(size));
        const Int t2     = start0 + static_cast<Int>(rng() % static_cast<unsigned long long>(size));
        w.push_back({start0, start0 + size, t1, t2});
    }
    return w;
}

/// @brief Wall-clock seconds of the phases, summed over the iterations.
struct Times
{
    double alloc = 0, fill = 0, init_compress = 0, around = 0, rewrite = 0, reads = 0, rmw = 0, reset = 0, compress = 0;
};

/// @brief The value of array @p a (0 to 4) at @p i after the init bands (kokkos_shrink_bench's).
ARCCORE_HOST_DEVICE inline double fill_value(int a, Int i, Int sz, Int interval)
{
    const Int b1 = sz / 2, b2 = sz - (sz / 3), b3 = sz - (sz / 4);
    const Int b4 = b3 + interval < sz ? b3 + interval : sz;
    const Int b5 = b4 + interval < sz ? b4 + interval : sz;
    if (i < 256)
    {
        const bool   third = i % 3 == 0;
        const double s     = ::sin(static_cast<double>(i));
        const double v[5]  = {third ? second_value_d : 0.0, third ? s : 0.0, third ? 0.0 : s, 0.0, 0.0};
        return v[a];
    }
    const double band[6][5] = {
        {second_value_d, second_value_d, 0.0, 0.0, 0.0},
        {second_value_d, 0.0, second_value_d, second_value_d1, second_value_d2},
        {second_value_d0, second_value_d0, second_value_d0, 2 * second_value_d0, 3 * second_value_d0},
        {2.0 * 2.0, 2.0 / 2.0, 1.0 + 1.0, 1.0 - 1.0, second_value_d2 + 10 - 10}, // the read-modify-writes
        {1.0, 2.0, 2.0, second_value_d1, second_value_d2},
        {0.0, 0.0, 0.0, 0.0, 0.0},
    };
    const int b = i < b1 ? 0 : i < b2 ? 1 : i < b3 ? 2 : i < b4 ? 3 : i < b5 ? 4 : 5;
    return band[b][a];
}

/// @brief The init bands, array by array: a RUNCOMMAND_LOOP1 over each flat array, the facade's
///        chunk-aligned parallel_for_chunks for the compressed ones.
void fill(const FlatStore& st, Int sz, Int interval)
{
    const auto w  = st.write();
    const FlatAccess acc[5] = {w.a1, w.a2, w.a3, w.a4, w.a5};
    for (int a = 0; a < 5; ++a)
    {
        const FlatAccess v = acc[a];
        loop(st.q, 0, sz, [=] ARCCORE_HOST_DEVICE(Int i) { v(i) = fill_value(a, i, sz, interval); });
    }
    st.end_write();
}

template <unsigned int S, sd::Variant V>
void fill(const ShrinkStore<S, V>& st, Int sz, Int interval)
{
    for (int a = 0; a < 5; ++a)
    {
        st.a[static_cast<std::size_t>(a)]->parallel_for_chunks(
            st.q, 0, sz, [=] ARCCORE_HOST_DEVICE(std::int64_t i) { return fill_value(a, i, sz, interval); });
    }
}

/// @brief The writes around the window (bench_phase_compute.cpp, its first two loops).
template <typename Store>
void around(const Store& st, Int sz, Int k, const Window& win)
{
    const auto w     = st.write();
    const Int  dec   = k % 16;
    const Int  begin = std::max<Int>(win.start0 - 512, 0);
    const Int  s0    = win.start0;
    const Int  e0    = win.end0;
    const Int  after = std::min(e0 + 256, sz);
    const auto kd    = static_cast<double>(k);
    loop(st.q, begin, s0, [=] ARCCORE_HOST_DEVICE(Int i) {
        const Int    offset = i - begin;
        const double x      = static_cast<double>(i) + kd;
        if (offset < 60 + dec)
        {
            w.a1(i) = 0.0;
            w.a2(i) = second_value_d;
            w.a3(i) = ::tan(x);
            w.a4(i) = 0.0;
            w.a5(i) = ::sin(x);
        }
        else if (offset < 120 + dec)
        {
            w.a1(i) = second_value_d;
            w.a2(i) = 0.0;
            w.a3(i) = 0.0;
            w.a4(i) = second_value_d1;
            w.a5(i) = 0.0;
        }
        else if (offset < 240 + dec)
        {
            w.a1(i) = 0.0;
            w.a2(i) = ::sin(x);
            w.a3(i) = second_value_d;
            w.a4(i) = 0.0;
            w.a5(i) = second_value_d2;
        }
        else if (offset < 360 + dec)
        {
            w.a1(i) = ::cos(x);
            w.a2(i) = 0.0;
            w.a3(i) = 0.0;
            w.a4(i) = 0.0;
            w.a5(i) = 0.0;
        }
        else
        {
            w.a1(i) = 0.0;
            w.a2(i) = second_value_d;
            w.a3(i) = second_value_d;
            w.a4(i) = second_value_d1;
            w.a5(i) = second_value_d2;
        }
    });
    loop(st.q, e0, after, [=] ARCCORE_HOST_DEVICE(Int i) {
        const double x = static_cast<double>(i);
        if (i % 3 == 0)
        {
            w.a1(i) = second_value_d;
            w.a2(i) = ::sin(x + kd);
            w.a3(i) = 0.0;
            w.a4(i) = second_value_d1;
            w.a5(i) = ::cos(x - kd);
        }
        else
        {
            w.a1(i) = 0.0;
            w.a2(i) = 0.0;
            w.a3(i) = ::sin(x + kd);
            w.a4(i) = 0.0;
            w.a5(i) = ::cos(x + 2 * kd);
        }
    });
    st.end_write();
}

/// @brief The window rewritten (heavy math, or constants one iteration in four).
template <typename Store>
void rewrite(const Store& st, Int k, const Window& win)
{
    const auto w  = st.write();
    const Int  t1 = win.t1, t2 = win.t2;
    if (k % 4 != 0)
    {
        loop(st.q, win.start0, win.end0, [=] ARCCORE_HOST_DEVICE(Int i) {
            const double x = static_cast<double>(i);
            w.a1(i)        = ::sqrt(x);
            if (i > t1)
            {
                w.a2(i) = ::cos(2 * x);
            }
            if (i > t2)
            {
                const double a1 = w.a1(i);
                const double a2 = w.a2(i);
                w.a3(i)         = ::sin(a1 + a2);
                w.a4(i) *= static_cast<double>(w.a5(i)) + 1;
            }
        });
    }
    else
    {
        loop(st.q, win.start0, win.end0, [=] ARCCORE_HOST_DEVICE(Int i) {
            w.a2(i) = .5;
            w.a3(i) = 2;
            w.a1(i) = static_cast<double>(w.a2(i)) * static_cast<double>(w.a3(i));
            w.a2(i) = second_value_d;
            w.a3(i) = second_value_d;
            w.a4(i) = second_value_d1;
            w.a5(i) = second_value_d2;
            w.a1(i) *= second_value_d;
        });
    }
    st.end_write();
}

/// @brief 20 read passes over the window, reduced (a read phase: read()).
template <typename Store>
double reads(const Store& st, const Window& win)
{
    const auto r   = st.read();
    double     sum = 0;
    for (int p = 0; p < 20; ++p)
    {
        const double val  = static_cast<double>(p);
        const bool   flag = p % 2 == 0;
        sum += reduce(st.q, win.start0, win.end0, [=] ARCCORE_HOST_DEVICE(Int i) {
            const double t1     = r.a1(i);
            const double t2     = r.a2(i);
            const double t3     = r.a3(i);
            const double t5     = r.a5(i);
            const double common = ::cos(t1) + ::sin(t2) + ::atan(t3) + ::cos(val);
            const double arm    = flag ? common - (::tan(t3) + ::cos(t5))
                                       : (::sin(t1) + ::atan(t2) + ::cos(t3) + ::sin(val)) - (::sin(t3) + ::atan(t5));
            return common + arm;
        });
    }
    return sum;
}

/// @brief 2 read-modify-write passes over the window, reduced; the last tenth rewritten.
template <typename Store>
double rmw(const Store& st, const Window& win)
{
    double    sum   = 0;
    const Int e0    = win.end0;
    const Int tenth = (win.end0 - win.start0) / 10;
    for (int p = 0; p < 2; ++p)
    {
        const auto   w   = st.write();
        const double val = static_cast<double>(p);
        sum += reduce(st.q, win.start0, win.end0, [=] ARCCORE_HOST_DEVICE(Int i) {
            const double a1 = w.a1(i);
            const double a2 = w.a2(i);
            const double a3 = w.a3(i);
            double       s  = ::cos(a1) + ::sin(a2) + ::atan(a3) + ::cos(val);
            s += ::sin(static_cast<double>(w.a4(i))) * ::cos(static_cast<double>(w.a5(i)));
            if (i > e0 - tenth)
            {
                w.a1(i) = (a2 * a3 * ::sin(a1)) + ::cos(val);
                w.a1(i) += a2 - ::exp(::fmod(a3, 700.0));
            }
            return s;
        });
        st.end_write();
    }
    return sum;
}

/// @brief The window and 256 past it back to zero (the reset phase's constant ranges).
template <typename Store>
void reset(const Store& st, Int sz, const Window& win)
{
    const auto w   = st.write();
    const Int  end = std::min(win.end0 + 256, sz);
    loop(st.q, win.start0, end, [=] ARCCORE_HOST_DEVICE(Int i) {
        w.a1(i) = 0.0;
        w.a2(i) = 0.0;
        w.a3(i) = 0.0;
        w.a4(i) = 0.0;
        w.a5(i) = 0.0;
    });
    st.end_write();
}

/// @brief Waits for the queue and for the device's default stream (the library's kernels).
void settle(Queue& q)
{
    q.barrier();
    sd::synchronize();
}

/// @brief Seconds of @p f, settled on both sides.
template <typename F>
double timed(Queue& q, F&& f)
{
    settle(q);
    const auto t0 = std::chrono::steady_clock::now();
    f();
    settle(q);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// @brief The checksum of a whole array set: the sum of every element of the five arrays.
template <typename Store>
double checksum(const Store& st, Int sz)
{
    const auto r = st.read();
    return reduce(st.q, 0, sz,
                  [=] ARCCORE_HOST_DEVICE(Int i) { return r.a1(i) + r.a2(i) + r.a3(i) + r.a4(i) + r.a5(i); });
}

struct Result
{
    Times  t;
    double val_sum;
    double check;
    double gb_after_init;
    double gb_end;
    double reserved_end;
};

template <typename Store>
Result run(Queue& q, Int sz, Int interval, Int iters, Int compress_every, const std::vector<Window>& windows)
{
    std::printf("\n== %s ==\n", Store::name());
    Result               r{};
    std::optional<Store> held;
    r.t.alloc         = timed(q, [&] { held.emplace(q, sz); });
    Store& st         = *held;
    r.t.fill          = timed(q, [&] { fill(st, sz, interval); });
    r.t.init_compress = timed(q, [&] { (void)st.compress(); });
    r.gb_after_init   = st.bytes() / 1e9;
    std::printf("  after init: %.3f GB held\n", r.gb_after_init);
    const Int freq_reset = std::max<Int>(iters / 10, 1);
    double    val_sum    = 0;
    for (Int k = 0; k < iters; ++k)
    {
        const Window& win = windows[static_cast<std::size_t>(k)];
        if (k % freq_reset == 0)
        {
            r.t.reset += timed(q, [&] { reset(st, sz, win); });
        }
        else
        {
            r.t.around += timed(q, [&] { around(st, sz, k, win); });
            r.t.rewrite += timed(q, [&] { rewrite(st, k, win); });
            r.t.reads += timed(q, [&] { val_sum += reads(st, win); });
            r.t.rmw += timed(q, [&] { val_sum += rmw(st, win); });
        }
        if ((k + 1) % compress_every == 0)
        {
            r.t.compress += timed(q, [&] { (void)st.compress(); });
        }
    }
    r.val_sum      = val_sum;
    r.check        = checksum(st, sz);
    r.gb_end       = st.bytes() / 1e9;
    r.reserved_end = st.reserved() / 1e9;
    const sd::WriteCounters wc = st.counters();
    std::printf("  write path: %llu claim waits, %llu given up (appended), %llu appended in all, %llu lost CAS\n",
                wc.claim_wait, wc.claim_spin, wc.n_append, wc.cas_lost);
    std::printf("  end: %.3f GB held, %.3f GB of free arena buffers; val_sum %.12g, checksum %.12g\n", r.gb_end,
                r.reserved_end, r.val_sum, r.check);
    return r;
}

void line(const char* what, double t, double flat)
{
    std::printf("  %-34s %10.3f ms %9.2fx flat\n", what, t * 1e3, flat > 0 ? t / flat : 0.0);
}

void report(const Result& s, const Result& f)
{
    line("init: allocation", s.t.alloc, f.t.alloc);
    line("init: fill (chunk-aligned)", s.t.fill, f.t.fill);
    line("init: allocation + fill", s.t.alloc + s.t.fill, f.t.alloc + f.t.fill);
    line("init: compress()", s.t.init_compress, f.t.init_compress);
    line("loop: writes around the window", s.t.around, f.t.around);
    line("loop: window rewritten", s.t.rewrite, f.t.rewrite);
    line("loop: 20 read passes", s.t.reads, f.t.reads);
    line("loop: 2 read-modify-write passes", s.t.rmw, f.t.rmw);
    line("loop: resets", s.t.reset, f.t.reset);
    line("loop: compress()", s.t.compress, f.t.compress);
    const double ls = s.t.around + s.t.rewrite + s.t.reads + s.t.rmw + s.t.reset + s.t.compress;
    const double lf = f.t.around + f.t.rewrite + f.t.reads + f.t.rmw + f.t.reset + f.t.compress;
    line("loop: total", ls, lf);
    std::printf("  memory at the end: %.3f GB against %.3f GB flat (%.1f%%)\n", s.gb_end, f.gb_end,
                100.0 * s.gb_end / f.gb_end);
    // ReducerSum2 does not promise one summation order: relative gaps, not bitwise equality.
    const auto gap = [](double x, double ref) { return x == ref ? 0.0 : std::fabs(x - ref) / std::fabs(ref); };
    const double gc = gap(s.check, f.check), gv = gap(s.val_sum, f.val_sum);
    std::printf("  checksums %s the flat run's (relative gaps %.1e, %.1e)\n",
                gc <= 1e-12 && gv <= 1e-10 ? "equal to" : "DIFFERENT from", gc, gv);
}

int bench(const std::vector<const char*>& args)
{
    using namespace Arcane;
    using namespace Arcane::Accelerator;

    const auto arg = [&](std::size_t k) -> const char* { return k < args.size() ? args[k] : nullptr; };
    const int  log2sz = arg(0) ? std::atoi(arg(0)) : 27;
    if (log2sz < 12 || log2sz > 30)
    {
        std::printf("arcane_shrink_bench: log2(sz) from 12 to 30 (RUNCOMMAND_LOOP1's index is an Int32), not %d\n",
                    log2sz);
        return 1;
    }
    const Int         sz             = Int{1} << log2sz;
    const Int         iters          = arg(1) ? std::atoll(arg(1)) : 2000;
    const Int         interval       = arg(2) ? std::atoll(arg(2)) : std::max<Int>(sz / 10000, 1000);
    g_interval                       = interval;
    const Int         compress_every = arg(3) ? std::max<Int>(std::atoll(arg(3)), 1) : 10;
    const char* const variants       = arg(4) ? arg(4) : "both";
    g_arena_div                      = arg(5) ? std::max<Int>(std::atoll(arg(5)), 1) : 64;
    const char* const qmode          = arg(6) ? arg(6) : "async";
    const char* const rmode          = arg(7) ? arg(7) : "sum2";
    const auto        is             = [&](const char* v) { return std::strcmp(variants, v) == 0; };
    const bool        any            = is("zero_any") || is("both") || is("all");
    const bool        zero           = is("zero") || is("both") || is("all");
    const bool        zov            = is("zero_or_value") || is("all");
    if (!any && !zero && !zov)
    {
        std::printf("arcane_shrink_bench: variants zero_any, zero, zero_or_value, both or all, not '%s'\n", variants);
        return 1;
    }
    if (std::strcmp(qmode, "async") != 0 && std::strcmp(qmode, "sync") != 0)
    {
        std::printf("arcane_shrink_bench: queue async or sync, not '%s'\n", qmode);
        return 1;
    }

    const bool reuse = std::strcmp(rmode, "generic_reuse") == 0;
    g_generic        = reuse || std::strcmp(rmode, "generic") == 0;
    if (std::strncmp(rmode, "sum2:", 5) == 0)
    {
        const char* const auto_b = std::strstr(rmode + 5, ":auto:");
        if (auto_b != nullptr)
        {
            if (std::sscanf(rmode + 5, "%d:", &g_threads) != 1 || g_threads < 0 ||
                std::sscanf(auto_b + 6, "%d", &g_max_blocks) != 1 || g_max_blocks <= 0)
            {
                std::printf("arcane_shrink_bench: reducer sum2:T:auto:B with T >= 0, B > 0, not '%s'\n", rmode);
                return 1;
            }
        }
        else if (std::sscanf(rmode + 5, "%d:%d", &g_threads, &g_stride) != 2 || g_threads < 0 || g_stride < 0)
        {
            std::printf("arcane_shrink_bench: reducer sum2:T:P with T, P >= 0, not '%s'\n", rmode);
            return 1;
        }
    }
    else if (std::strcmp(rmode, "sum2") != 0 && !g_generic)
    {
        std::printf("arcane_shrink_bench: reducer sum2, sum2:T:P, sum2:T:auto:B, generic or generic_reuse, not '%s'\n",
                    rmode);
        return 1;
    }

    StandaloneAcceleratorMng launcher(ArcaneLauncher::createStandaloneAcceleratorMng());
    IAcceleratorMng*         acc_mng = launcher.acceleratorMng();
    RunQueue&                q       = *acc_mng->defaultQueue();
    q.setAsync(std::strcmp(qmode, "async") == 0);
    if ((g_threads > 0 || g_stride > 0 || g_max_blocks > 0) && !has_launch_options<Arcane::Accelerator::RunCommand>)
    {
        std::printf("arcane_shrink_bench: this Arcane has no addNbThreadPerBlock / addNbStride (sum2:T:P)\n");
        return 1;
    }
    // Declared after the launcher: destroyed before it.
    std::optional<Arcane::Accelerator::GenericReducer<double>> reused;
    if (reuse)
    {
        reused.emplace(q);
        g_reused = &*reused;
    }
    const auto policy = q.executionPolicy();
    if (policy != eExecutionPolicy::CUDA && policy != eExecutionPolicy::HIP)
    {
        std::printf("arcane_shrink_bench: the default queue is not a device one (run with -A,AcceleratorRuntime=cuda or hip)\n");
        return 1;
    }
    std::printf("arcane_shrink_bench (%s, %s queue, %s reducer): sz = %lld doubles x 5 arrays, %lld iterations, interval %lld, "
                "compress() every %lld, arenas from 1/%lld of the chunks\n",
                policy == eExecutionPolicy::CUDA ? "CUDA" : "HIP", qmode, rmode, static_cast<long long>(sz),
                static_cast<long long>(iters), static_cast<long long>(interval), static_cast<long long>(compress_every),
                static_cast<long long>(g_arena_div));

    const std::vector<Window> windows = make_windows(sz, interval, iters);
    const Result              flat    = run<FlatStore>(q, sz, interval, iters, compress_every, windows);
    const auto                one     = [&](auto tag, const char* title)
    {
        using Store    = typename decltype(tag)::type;
        const Result s = run<Store>(q, sz, interval, iters, compress_every, windows);
        std::printf("\n-- %s against the flat NumArrays --\n", title);
        report(s, flat);
    };
    if (any)
    {
        one(std::type_identity<ShrinkStore<1024, sd::Variant::zero_any>>{}, "zero_any, S = 1024");
    }
    if (zero)
    {
        one(std::type_identity<ShrinkStore<1024, sd::Variant::zero>>{}, "zero, S = 1024");
    }
    if (zov)
    {
        one(std::type_identity<ShrinkStore<1024, sd::Variant::zero_or_value>>{}, "zero_or_value, S = 1024");
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[])
{
    (void)std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // The bench's own arguments: those not starting with '-' (Arcane's -A,... are left to it).
    std::vector<const char*> args;
    for (int k = 1; k < argc; ++k)
    {
        if (argv[k][0] != '-')
        {
            args.push_back(argv[k]);
        }
    }
    int  status = 1;
    auto func   = [&] {
        Arcane::ArcaneLauncher::init(Arcane::CommandLineArguments(&argc, &argv));
        status = bench(args);
    };
    const int caught = Arcane::arcaneCallFunctionAndCatchException(func);
    if (caught != 0)
    {
        std::cerr << "arcane_shrink_bench: an exception was caught\n";
        return caught;
    }
    return status;
}
