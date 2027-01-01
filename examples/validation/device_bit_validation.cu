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
 * @file device_bit_validation.cu
 * @brief DeviceBitArray (chunk/device/bit_array.h: device::Array<Bit>, 32 elements per word)
 *        against a host mirror of bools: every write path, where the elements of one word are
 *        written by different threads, and the chunk count after each compress().
 *
 * @details Built with -DCHUNK_DEVICE_CORE_CHECK=ON, for CUDA or HIP. For S = 256 and 1024 and
 *          a size whose last chunk ends inside a word, with an arena of a buffer per chunk and
 *          one of two buffers:
 *          1. parallel_for_chunks over the whole array and over unaligned ranges (a warp writes
 *             32 elements of a word, a partial word at each end: an and and an or);
 *          2. a kernel of Writer::write over random ranges, two blocks per chunk (fresh
 *             buffers, settled after the kernel);
 *          3. Writer::assign of a random half of the elements of some chunks, one thread per
 *             element: the 32 elements of a word written by 32 threads at once;
 *          4. a(i) = !a(i) through Writer::load, on every third element;
 *          5. whole chunks written all true or all false (fold_whole: no buffer) and
 *             compress() (a chunk folds to false or true, the elements below n compared);
 *          6. fill_range, copy_range from another array's view, read_range;
 *          7. image() into a new array (Array(state)) and assign(state) back;
 *          8. the hybrid mode (Memory::shared): four host threads writing interleaved
 *             elements through host_writer(), then a kernel reading them;
 *          9. assign() into a fresh array of a two-buffer arena: the append-buffer and its
 *             replay by finish().
 *          After each step every element is compared, and after each compress() the chunks
 *          holding a buffer against the model (a chunk folds when its elements below n are one
 *          value). Also: a buffer is S / 8 bytes, and the arena holds one per materialised chunk.
 */

#include <algorithm> // std::count, std::fill, std::shuffle
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <random>    // std::mt19937_64
#include <thread>    // std::thread
#include <vector>    // std::vector

#include "chunk/device/backend.h"   // allocate, copy, release, synchronize
#include "chunk/device/bit_array.h" // DeviceBitArray, DeviceBitWriter
#include "chunk/device/range_ops.h" // fill_range, copy_range, read_range

namespace sd = shrink_array::device;
using shrink_array::Bit;
using shrink_array::DeviceBitArray;
using shrink_array::DeviceBitView;
using shrink_array::DeviceBitWriter;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief f(i) = target[i] (one byte per element): a function of i, the same in a span's
///        second pass.
struct FromBytes
{
    const unsigned char* target;

    __device__ Bit operator()(std::int64_t i) const noexcept
    {
        return Bit(target[i] != 0);
    }
};

struct Range
{
    std::int64_t lo;
    std::int64_t hi;
};

/// @brief Each block takes ranges and writes their chunks with Writer::write.
template <int BLOCK, unsigned int S>
__global__ void __launch_bounds__(BLOCK) write_ranges(DeviceBitWriter<S> w, const Range* r, long n, FromBytes f)
{
    for (long k = blockIdx.x; k < n; k += gridDim.x)
    {
        for (std::int64_t c = r[k].lo / S; c * S < r[k].hi; ++c)
        {
            const std::int64_t lo = c * S > r[k].lo ? c * S : r[k].lo;
            const std::int64_t hi = (c + 1) * S < r[k].hi ? (c + 1) * S : r[k].hi;
            w.template write<BLOCK>(c, lo, hi, f);
        }
    }
}

/// @brief a(index[k]) = value[k], one thread per entry (distinct elements).
template <unsigned int S>
__global__ void scatter(DeviceBitWriter<S> w, const std::int64_t* index, const unsigned char* value, std::int64_t m)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t k = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; k < m; k += stride)
    {
        w.assign(index[k], Bit(value[k] != 0));
    }
}

/// @brief a(i) = !a(i) for every third element, through load().
template <unsigned int S>
__global__ void flip_thirds(DeviceBitWriter<S> w, std::int64_t n)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = 3 * (blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x); i < n;
         i += 3 * stride)
    {
        w.assign(i, Bit(!static_cast<bool>(w.load(i))));
    }
}

/// @brief out[i] = view(i), from a read kernel.
template <unsigned int S>
__global__ void read_all(DeviceBitView<S> v, unsigned char* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        out[i] = static_cast<bool>(v(i)) ? 1 : 0;
    }
}

/// @brief The model of the chunks after a compress(): a chunk folds when its elements below n
///        are one value (false or true, both foldable).
std::vector<char> folded_model(const std::vector<char>& m, unsigned int s)
{
    const std::size_t n  = m.size();
    const std::size_t nc = (n + s - 1) / s;
    std::vector<char> mat(nc, 0);
    for (std::size_t c = 0; c < nc; ++c)
    {
        const std::size_t hi = (c + 1) * s < n ? (c + 1) * s : n;
        for (std::size_t i = c * s + 1; i < hi; ++i)
        {
            mat[c] = static_cast<char>(mat[c] || m[i] != m[c * s]);
        }
    }
    return mat;
}

/// @brief Wrong elements of @p a against @p m, by to_host() and by a read kernel.
template <unsigned int S>
long wrong(const DeviceBitArray<S>& a, const std::vector<char>& m)
{
    const std::vector<Bit> got = a.to_host();
    long                   bad = 0;
    for (std::size_t i = 0; i < m.size(); ++i)
    {
        bad += (static_cast<bool>(got[i]) == (m[i] != 0)) ? 0 : 1;
    }
    unsigned char* d = sd::allocate<unsigned char>(m.size() + 1);
    if (!m.empty())
    {
        read_all<S><<<256, 256>>>(a.view(), d);
    }
    sd::synchronize();
    std::vector<unsigned char> h(m.size());
    sd::copy(h.data(), d, h.size());
    sd::release(d);
    for (std::size_t i = 0; i < m.size(); ++i)
    {
        bad += ((h[i] != 0) == (m[i] != 0)) ? 0 : 1;
    }
    return bad;
}

template <unsigned int S>
void check(const DeviceBitArray<S>& a, const std::vector<char>& m, const char* what)
{
    char line[200];
    std::snprintf(line, sizeof line, "%s: %ld wrong", what, wrong(a, m));
    expect(wrong(a, m) == 0, line);
}

/// @brief compress(), then the chunks holding a buffer against the model, and the arena's
///        buffers in use against them.
template <unsigned int S>
void compress_and_check(DeviceBitArray<S>& a, const std::vector<char>& m, const char* what)
{
    (void)a.compress();
    const std::vector<char> mat      = folded_model(m, S);
    const auto              expected = static_cast<unsigned long long>(std::count(mat.begin(), mat.end(), 1));
    const auto              got      = a.materialised();
    const auto              in_use   = a.arena().in_use();
    char                    line[220];
    std::snprintf(line, sizeof line, "%s, compress(): %ld wrong, %llu/%llu chunks, %llu in use", what, wrong(a, m),
                  got, expected, in_use);
    expect(wrong(a, m) == 0 && got == expected && in_use == expected, line);
}

/// @brief The mirror's bytes on the device (FromBytes).
unsigned char* to_device(const std::vector<char>& v)
{
    auto* d = sd::allocate<unsigned char>(v.size() + 1);
    sd::copy(d, reinterpret_cast<const unsigned char*>(v.data()), v.size());
    return d;
}

template <unsigned int S>
void run(unsigned seed, std::int64_t n, unsigned long long arena_buffers, const char* label)
{
    constexpr int BLOCK = 256;
    std::printf("[%s] S=%u n=%lld arena=%llu\n", label, S, static_cast<long long>(n), arena_buffers);
    std::mt19937_64       rng(seed);
    const auto            un = static_cast<std::size_t>(n);
    DeviceBitArray<S>     a(n, arena_buffers != 0 ? arena_buffers : DeviceBitArray<S>::default_arena(n), Bit{}, 2 * un);
    std::vector<char>     m(un, 0);
    std::vector<char>     target(un);
    std::bernoulli_distribution coin(0.5);

    expect(DeviceBitArray<S>::buffer_bytes == S / 8 && static_cast<bool>(a.second_value()),
           "a buffer is S / 8 bytes, the second value is true");

    // 1. The whole array, then unaligned ranges, by parallel_for_chunks.
    for (std::size_t i = 0; i < un; ++i)
    {
        target[i] = static_cast<char>(coin(rng));
    }
    {
        unsigned char* d = to_device(target);
        a.parallel_for_chunks(0, n, FromBytes{d});
        m = target;
        check(a, m, "1. parallel_for_chunks, every element");
        for (int r = 0; r < 6; ++r)
        {
            const std::int64_t lo = static_cast<std::int64_t>(rng() % un);
            const std::int64_t hi = lo + 1 + static_cast<std::int64_t>(rng() % (un - static_cast<std::size_t>(lo)));
            for (std::size_t i = 0; i < un; ++i)
            {
                target[i] = static_cast<char>(coin(rng));
            }
            sd::copy(d, reinterpret_cast<const unsigned char*>(target.data()), un);
            a.parallel_for_chunks(lo, hi, FromBytes{d});
            for (std::int64_t i = lo; i < hi; ++i)
            {
                m[static_cast<std::size_t>(i)] = target[static_cast<std::size_t>(i)];
            }
        }
        sd::release(d);
        check(a, m, "1. parallel_for_chunks, unaligned ranges");
        compress_and_check(a, m, "1.");
    }

    // Back to all false, compressed: the next steps start from constant chunks.
    a.parallel_for_chunks(0, n, sd::FillWith<Bit>{Bit(false)});
    std::fill(m.begin(), m.end(), 0);
    compress_and_check(a, m, "all false");

    // 2. Writer::write over random ranges, two per chunk on average.
    {
        const std::int64_t nc = (n + S - 1) / S;
        std::vector<Range> ranges;
        for (std::int64_t k = 0; k < 2 * nc; ++k)
        {
            const std::int64_t c  = static_cast<std::int64_t>(rng() % static_cast<unsigned long long>(nc));
            const std::int64_t hi = (c + 1) * S < n ? (c + 1) * S : n;
            const std::int64_t lo = c * S + static_cast<std::int64_t>(rng() % static_cast<unsigned long long>(hi - c * S));
            const std::int64_t to = lo + 1 + static_cast<std::int64_t>(rng() % static_cast<unsigned long long>(hi - lo));
            bool overlaps = false; // no element written twice in a kernel
            for (const Range& q : ranges)
            {
                overlaps = overlaps || (lo < q.hi && q.lo < to);
            }
            if (!overlaps)
            {
                ranges.push_back({lo, to});
            }
        }
        for (std::size_t i = 0; i < un; ++i)
        {
            target[i] = static_cast<char>(coin(rng));
        }
        unsigned char* d  = to_device(target);
        Range*         dr = sd::allocate<Range>(ranges.size());
        sd::copy(dr, ranges.data(), ranges.size());
        write_ranges<BLOCK, S><<<64, BLOCK>>>(a.writer(), dr, static_cast<long>(ranges.size()), FromBytes{d});
        a.finish(FromBytes{d});
        sd::release(dr);
        sd::release(d);
        for (const Range& q : ranges)
        {
            for (std::int64_t i = q.lo; i < q.hi; ++i)
            {
                m[static_cast<std::size_t>(i)] = target[static_cast<std::size_t>(i)];
            }
        }
        char line[120];
        std::snprintf(line, sizeof line, "2. Writer::write, %zu ranges", ranges.size());
        check(a, m, line);
        compress_and_check(a, m, "2.");
    }

    // 3. assign() of a random half of the elements of every other chunk, one thread each.
    {
        std::vector<std::int64_t>  index;
        std::vector<unsigned char> value;
        for (std::int64_t i = 0; i < n; ++i)
        {
            if ((i / S) % 2 == 0 && coin(rng))
            {
                index.push_back(i);
                value.push_back(static_cast<unsigned char>(coin(rng)));
            }
        }
        // Shuffled: the threads of a warp on scattered words, and each word's elements on
        // threads of different warps.
        std::vector<std::size_t> order(index.size());
        for (std::size_t k = 0; k < order.size(); ++k)
        {
            order[k] = k;
        }
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<std::int64_t>  si(index.size());
        std::vector<unsigned char> sv(index.size());
        for (std::size_t k = 0; k < order.size(); ++k)
        {
            si[k] = index[order[k]];
            sv[k] = value[order[k]];
        }
        auto* di = sd::allocate<std::int64_t>(si.size() + 1);
        auto* dv = sd::allocate<unsigned char>(sv.size() + 1);
        sd::copy(di, si.data(), si.size());
        sd::copy(dv, sv.data(), sv.size());
        scatter<S><<<128, 256>>>(a.writer(), di, dv, static_cast<std::int64_t>(si.size()));
        a.finish();
        // In order: consecutive threads on consecutive elements, a word by 32 lanes at once.
        std::vector<std::int64_t>  ci;
        std::vector<unsigned char> cv;
        for (std::int64_t i = 0; i < n; ++i)
        {
            if ((i / S) % 2 == 1)
            {
                ci.push_back(i);
                cv.push_back(static_cast<unsigned char>(coin(rng)));
            }
        }
        sd::release(di);
        sd::release(dv);
        di = sd::allocate<std::int64_t>(ci.size() + 1);
        dv = sd::allocate<unsigned char>(cv.size() + 1);
        sd::copy(di, ci.data(), ci.size());
        sd::copy(dv, cv.data(), cv.size());
        scatter<S><<<128, 256>>>(a.writer(), di, dv, static_cast<std::int64_t>(ci.size()));
        a.finish();
        sd::release(di);
        sd::release(dv);
        for (std::size_t k = 0; k < index.size(); ++k)
        {
            m[static_cast<std::size_t>(index[k])] = static_cast<char>(value[k]);
        }
        for (std::size_t k = 0; k < ci.size(); ++k)
        {
            m[static_cast<std::size_t>(ci[k])] = static_cast<char>(cv[k]);
        }
        char line[160];
        std::snprintf(line, sizeof line, "3. assign(), %zu shuffled + %zu in order (%llu appended)", si.size(),
                      ci.size(), a.appended());
        check(a, m, line);
    }

    // 4. a(i) = !a(i) on every third element, through load().
    flip_thirds<S><<<128, 256>>>(a.writer(), n);
    a.finish();
    for (std::size_t i = 0; i < un; i += 3)
    {
        m[i] = static_cast<char>(m[i] == 0);
    }
    check(a, m, "4. a(i) = !a(i) through load(), every third element");
    compress_and_check(a, m, "4.");

    // 5. Whole chunks all true or all false (no buffer), and chunks left with one stray bit.
    {
        const std::int64_t nc = (n + S - 1) / S;
        for (std::int64_t c = 0; c < nc; ++c)
        {
            const std::int64_t hi = (c + 1) * S < n ? (c + 1) * S : n;
            const bool         v  = c % 3 != 0;
            for (std::int64_t i = c * S; i < hi; ++i)
            {
                target[static_cast<std::size_t>(i)] = static_cast<char>(v);
            }
            if (c % 4 == 1)
            {
                target[static_cast<std::size_t>(hi - 1)] = static_cast<char>(!v); // the last element differs
            }
        }
        unsigned char* d = to_device(target);
        a.parallel_for_chunks(0, n, FromBytes{d});
        sd::release(d);
        m = target;
        check(a, m, "5. whole chunks of one value, some with a stray last bit");
        compress_and_check(a, m, "5.");
    }

    // 6. fill_range, copy_range from another array's view, read_range.
    {
        const std::int64_t lo = n / 7 + 3;
        const std::int64_t hi = n - n / 5 - 1;
        sd::fill_range(a, lo, hi, Bit(true));
        for (std::int64_t i = lo; i < hi; ++i)
        {
            m[static_cast<std::size_t>(i)] = 1;
        }
        check(a, m, "6. fill_range true over an unaligned range");
        DeviceBitArray<S> b(n);
        std::vector<char> mb(un);
        for (std::size_t i = 0; i < un; ++i)
        {
            mb[i] = static_cast<char>(i % 5 == 0 || i % 7 == 0);
        }
        unsigned char* d = to_device(mb);
        b.parallel_for_chunks(0, n, FromBytes{d});
        sd::release(d);
        const std::int64_t first = 5;
        const std::int64_t last  = n / 2 + 33;
        sd::copy_range(a, first, last, b.view(), first + 1); // shifted by one element
        for (std::int64_t i = first; i < last; ++i)
        {
            m[static_cast<std::size_t>(i)] = mb[static_cast<std::size_t>(i + 1)];
        }
        check(a, m, "6. copy_range from another array's view, shifted by one");
        Bit* out = sd::allocate<Bit>(un);
        (void)sd::read_range(a, 0, n, out);
        sd::synchronize();
        std::vector<Bit> h(un);
        sd::copy(h.data(), out, un);
        sd::release(out);
        long bad = 0;
        for (std::size_t i = 0; i < un; ++i)
        {
            bad += (static_cast<bool>(h[i]) == (m[i] != 0)) ? 0 : 1;
        }
        expect(bad == 0, "6. read_range of every element");
        compress_and_check(a, m, "6.");
    }

    // 7. image() into a new array, assign() back.
    {
        const auto        img = a.image();
        DeviceBitArray<S> b(img.state);
        check(b, m, "7. Array(image().state)");
        expect(b.materialised() == a.materialised(), "7. the same chunks materialised");
        b.parallel_for_chunks(0, n, sd::FillWith<Bit>{Bit(true)}); // overwritten, then assigned again
        b.assign(img.state);
        check(b, m, "7. assign(image().state) over an all-true array");
    }
}

/// @brief assign() into a fresh array of a two-buffer arena: the arena runs out inside the
///        kernel, the writes go to the append-buffer, finish() replays them; half the chunks
///        read true first (whole-chunk writes, no buffer), so that false is written there too.
template <unsigned int S>
void run_appends(unsigned seed, std::int64_t n)
{
    std::printf("[appends] S=%u n=%lld arena=2\n", S, static_cast<long long>(n));
    std::mt19937_64             rng(seed);
    std::bernoulli_distribution coin(0.5);
    const auto                  un = static_cast<std::size_t>(n);
    DeviceBitArray<S>           a(n, 2, Bit{}, 2 * un);
    std::vector<char>           m(un, 0);
    std::vector<char>           start(un);
    for (std::size_t i = 0; i < un; ++i)
    {
        start[i] = static_cast<char>((i / S) % 2);
    }
    unsigned char* d = to_device(start);
    a.parallel_for_chunks(0, n, FromBytes{d});
    sd::release(d);
    m = start;
    expect(a.materialised() == 0 && wrong(a, m) == 0, "chunks of all true and all false, no buffer");
    std::vector<std::int64_t>  index;
    std::vector<unsigned char> value;
    for (std::int64_t i = 0; i < n; ++i)
    {
        if (coin(rng))
        {
            index.push_back(i);
            value.push_back(static_cast<unsigned char>(coin(rng)));
        }
    }
    auto* di = sd::allocate<std::int64_t>(index.size() + 1);
    auto* dv = sd::allocate<unsigned char>(value.size() + 1);
    sd::copy(di, index.data(), index.size());
    sd::copy(dv, value.data(), value.size());
    scatter<S><<<128, 256>>>(a.writer(), di, dv, static_cast<std::int64_t>(index.size()));
    a.finish();
    sd::release(di);
    sd::release(dv);
    for (std::size_t k = 0; k < index.size(); ++k)
    {
        m[static_cast<std::size_t>(index[k])] = static_cast<char>(value[k]);
    }
    char line[160];
    std::snprintf(line, sizeof line, "assign() of half the elements: %ld wrong, %llu appended", wrong(a, m),
                  a.appended());
    expect(wrong(a, m) == 0 && a.appended() > 0, line);
    compress_and_check(a, m, "appends");
}

/// @brief The hybrid mode: four host threads write interleaved elements (every word shared by
///        the four), then a kernel reads them.
template <unsigned int S>
void run_hybrid(std::int64_t n)
{
    std::printf("[hybrid] S=%u n=%lld, Memory::shared\n", S, static_cast<long long>(n));
    DeviceBitArray<S> a(n, sd::Memory::shared);
    std::vector<char> m(static_cast<std::size_t>(n), 0);
    {
        const auto               w = a.host_writer();
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
        {
            threads.emplace_back(
                [&w, n, t]
                {
                    for (std::int64_t i = t; i < n; i += 4)
                    {
                        if ((i / S) % 3 != 2) // every third chunk stays compressed
                        {
                            w.assign(i, Bit((i * 7 + 3) % 5 < 2));
                        }
                    }
                });
        }
        for (std::thread& th : threads)
        {
            th.join();
        }
        a.end_host_write();
    }
    for (std::int64_t i = 0; i < n; ++i)
    {
        if ((i / S) % 3 != 2)
        {
            m[static_cast<std::size_t>(i)] = static_cast<char>((i * 7 + 3) % 5 < 2);
        }
    }
    check(a, m, "8. host_writer() by four threads, interleaved, read on the device");
    long       bad = 0;
    const auto v   = a.host_view();
    for (std::int64_t i = 0; i < n; ++i)
    {
        bad += (static_cast<bool>(v(i)) == (m[static_cast<std::size_t>(i)] != 0)) ? 0 : 1;
    }
    expect(bad == 0, "8. host_view() of every element");
    compress_and_check(a, m, "8.");
}

} // namespace

int main()
{
    try
    {
        run<1024>(1, 40 * 1024 + 77, 0, "a buffer per chunk");
        run<1024>(2, 40 * 1024 + 77, 2, "an arena of two buffers");
        run<256>(3, 97 * 256 + 13, 0, "a buffer per chunk");
        run<256>(4, 97 * 256 + 13, 2, "an arena of two buffers");
        run_appends<1024>(5, 37 * 1024 + 70);
        run_appends<256>(6, 61 * 256 + 3);
        run_hybrid<1024>(23 * 1024 + 45);
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 1;
    }
    std::printf("%s (%d failure%s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
