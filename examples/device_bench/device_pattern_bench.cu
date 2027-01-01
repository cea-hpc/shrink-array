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
 * @file device_pattern_bench.cu
 * @brief The pattern variant on a mesh connectivity (docs/gpu_design.md 8.4, stage 4's
 *        criterion): a flat device array, device::Array zero_any and pattern, the same kernels.
 *
 * @details The connectivity of a structured hexahedral mesh, 256 x 256 x nz cells, 8 int node
 *          numbers per cell (shrink_bench's array_conn, at S = 1024: a chunk is 128 cells, one
 *          motif for the whole mesh). Timed, wall-clock around calls that wait:
 *          - the connectivity written (parallel_for_chunks; a plain kernel flat), compress();
 *          - the memory held after it (buffers, descriptors, motif table);
 *          - 20 passes of a cell loop, each cell summing its 8 nodes (in order, then cells in a
 *            random order: a gather), reduced -- the median pass;
 *          - 16 renumberings of a band of 1/16 of the cells (node order rotated, then put back),
 *            by Writer::assign one thread per entry with finish(), then compress(): a motif
 *            chunk rewritten, a new motif admitted; then the same by parallel_for_chunks (a
 *            block per chunk, the vote before materialising: the way to rewrite whole chunks);
 *          - compress() of an array of random ints (no motif): the pattern variant hashes every
 *            materialised chunk where zero_any's scan stops at its first differing element.
 *          The sums are compared with the flat array's.
 *
 *          Usage: device_pattern_bench [log2(cells), default 24, 16 at least] [repetitions, default 20]
 */

#include <algorithm> // std::sort
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::setvbuf
#include <cstdlib>   // std::atoi
#include <ctime>     // std::timespec_get (not <chrono>: see device_bench.cu)
#include <exception> // std::exception
#include <optional>  // std::optional
#include <vector>    // std::vector

#include "chunk/device/array.h"   // device::Array, View, Writer
#include "chunk/device/backend.h" // allocate, release, synchronize

namespace sd = shrink_array::device;

namespace
{

constexpr unsigned int S     = 1024;
constexpr unsigned int block = 256;
constexpr unsigned int grid  = 4096;
constexpr std::int64_t nx    = 256;
constexpr std::int64_t ny    = 256;

/// @brief Entry @p e of the connectivity: node q of cell e / 8; @p rot rotates the node order
///        (q -> (q + rot) % 8: a renumbering, the same shape for every cell).
__host__ __device__ inline int conn(std::int64_t e, int rot)
{
    const std::int64_t c  = e / 8;
    const int          q  = static_cast<int>((e + rot) % 8);
    const std::int64_t i  = c % nx;
    const std::int64_t j  = (c / nx) % ny;
    const std::int64_t k  = c / (nx * ny);
    const std::int64_t di = (q == 1 || q == 2 || q == 5 || q == 6) ? 1 : 0;
    const std::int64_t dj = (q == 2 || q == 3 || q == 6 || q == 7) ? 1 : 0;
    const std::int64_t dk = q >= 4 ? 1 : 0;
    return static_cast<int>((i + di) + (nx + 1) * ((j + dj) + (ny + 1) * (k + dk)));
}

struct Conn
{
    __device__ int operator()(std::int64_t e) const noexcept
    {
        return conn(e, 0);
    }
};

/// @brief The connectivity with its node order rotated by @p rot (a band's renumbering).
struct BandConn
{
    int rot;

    __device__ int operator()(std::int64_t e) const noexcept
    {
        return conn(e, rot);
    }
};

struct Random
{
    __device__ int operator()(std::int64_t e) const noexcept
    {
        unsigned long long x = static_cast<unsigned long long>(e) * 0x9e3779b97f4a7c15ULL;
        x ^= x >> 29;
        x *= 0xbf58476d1ce4e5b9ULL;
        return static_cast<int>(x >> 33);
    }
};

/// @brief The flat array's read access.
struct FlatView
{
    const int* p;

    __device__ int operator()(std::int64_t i) const noexcept
    {
        return p[i];
    }
};

__host__ __device__ inline std::int64_t scramble(std::int64_t k, std::int64_t cells)
{
    // An odd multiplier modulo a power of two: a permutation of the cells.
    return static_cast<std::int64_t>((static_cast<unsigned long long>(k) * 0x9e3779b97f4a7c15ULL) &
                                     static_cast<unsigned long long>(cells - 1));
}

/// @brief The sum over the cells of their 8 nodes, cells in order or scrambled.
template <typename R>
__global__ void cell_loop(R r, std::int64_t cells, bool random, unsigned long long* out)
{
    __shared__ unsigned long long part[block];
    unsigned long long            mine   = 0;
    const std::int64_t            stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t k = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; k < cells; k += stride)
    {
        const std::int64_t c = random ? scramble(k, cells) : k;
        for (int q = 0; q < 8; ++q)
        {
            mine += static_cast<unsigned int>(r(8 * c + q));
        }
    }
    part[threadIdx.x] = mine;
    __syncthreads();
    for (unsigned int s = block / 2; s > 0; s /= 2)
    {
        if (threadIdx.x < s)
        {
            part[threadIdx.x] += part[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        atomicAdd(out, part[0]);
    }
}

template <typename F>
__global__ void flat_fill(int* p, std::int64_t n, F f)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n; i += stride)
    {
        p[i] = f(i);
    }
}

__global__ void flat_band(int* p, std::int64_t lo, std::int64_t hi, int rot)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = lo + blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < hi; i += stride)
    {
        p[i] = conn(i, rot);
    }
}

template <sd::Variant V>
__global__ void array_band(sd::Writer<int, S, V> w, std::int64_t lo, std::int64_t hi, int rot)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = lo + blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < hi; i += stride)
    {
        w.assign(i, conn(i, rot));
    }
}

double now_ms()
{
    std::timespec ts{};
    (void)std::timespec_get(&ts, TIME_UTC);
    return (static_cast<double>(ts.tv_sec) * 1e3) + (static_cast<double>(ts.tv_nsec) * 1e-6);
}

template <typename F>
double time_once(F&& f)
{
    sd::synchronize();
    const double t0 = now_ms();
    f();
    sd::synchronize();
    return now_ms() - t0;
}

double median(std::vector<double> t)
{
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

/// @brief A flat int array, as the stores below.
struct Flat
{
    std::int64_t n;
    int*         p;

    explicit Flat(std::int64_t n_) : n(n_), p(sd::allocate<int>(static_cast<std::size_t>(n_)))
    {
        sd::zero(p, static_cast<std::size_t>(n_));
    }
    ~Flat()
    {
        sd::release(p);
    }
    Flat(const Flat&)            = delete;
    Flat& operator=(const Flat&) = delete;
    template <typename F>
    void fill(F f)
    {
        flat_fill<<<grid, block>>>(p, n, f);
    }
    unsigned long long compress()
    {
        return 0;
    }
    void band(std::int64_t lo, std::int64_t hi, int rot)
    {
        flat_band<<<grid, block>>>(p, lo, hi, rot);
    }
    void band_aligned(std::int64_t lo, std::int64_t hi, int rot)
    {
        flat_band<<<grid, block>>>(p, lo, hi, rot);
    }
    [[nodiscard]] FlatView reader() const
    {
        return FlatView{p};
    }
    [[nodiscard]] double bytes() const
    {
        return static_cast<double>(n) * sizeof(int);
    }
    [[nodiscard]] static int motifs()
    {
        return 0;
    }
    static const char* name()
    {
        return "flat int array";
    }
};

template <sd::Variant V>
struct Shrink
{
    sd::Array<int, S, V> a;

    explicit Shrink(std::int64_t n) : a(n) {}
    template <typename F>
    void fill(F f)
    {
        a.parallel_for_chunks(0, a.size(), f);
    }
    unsigned long long compress()
    {
        return a.compress();
    }
    void band(std::int64_t lo, std::int64_t hi, int rot)
    {
        array_band<V><<<grid, block>>>(a.writer(), lo, hi, rot);
        a.finish();
    }
    void band_aligned(std::int64_t lo, std::int64_t hi, int rot)
    {
        a.parallel_for_chunks(lo, hi, BandConn{rot});
    }
    [[nodiscard]] sd::View<int, S, V> reader() const
    {
        return a.view();
    }
    [[nodiscard]] double bytes() const
    {
        double b = static_cast<double>(a.materialised()) * S * sizeof(int) +
                   static_cast<double>(a.n_chunks()) * sizeof(sd::ChunkDesc<int, V>);
        if constexpr (V == sd::Variant::pattern)
        {
            b += static_cast<double>(a.motif_bytes());
        }
        return b;
    }
    [[nodiscard]] int motifs() const
    {
        if constexpr (V == sd::Variant::pattern)
        {
            return a.motif_count();
        }
        return 0;
    }
    static const char* name()
    {
        return V == sd::Variant::pattern ? "device::Array, pattern" : "device::Array, zero_any";
    }
};

struct Result
{
    double             fill, compress, seq, rnd, band_write, band_compress, band_aligned, band_aligned_compress;
    double             random_compress, bytes;
    unsigned long long folded, sum_seq, sum_rnd;
    int                motifs;
};

template <typename R>
unsigned long long loop_sum(R r, std::int64_t cells, bool random, unsigned long long* d_sum)
{
    sd::zero(d_sum, 1);
    cell_loop<<<grid, block>>>(r, cells, random, d_sum);
    sd::synchronize();
    unsigned long long h = 0;
    sd::copy(&h, d_sum, 1);
    return h;
}

template <typename Store>
Result run(std::int64_t cells, int reps, unsigned long long* d_sum)
{
    const std::int64_t n = 8 * cells;
    Result             r{};
    std::printf("\n== %s ==\n", Store::name());
    {
        std::optional<Store> st;
        st.emplace(n);
        r.fill     = time_once([&] { st->fill(Conn{}); });
        r.compress = time_once([&] { r.folded = st->compress(); });
        r.bytes    = st->bytes();
        r.motifs   = st->motifs();
        std::vector<double> ts, tr;
        for (int k = 0; k < reps; ++k)
        {
            ts.push_back(time_once([&] { r.sum_seq = loop_sum(st->reader(), cells, false, d_sum); }));
            tr.push_back(time_once([&] { r.sum_rnd = loop_sum(st->reader(), cells, true, d_sum); }));
        }
        r.seq = median(ts);
        r.rnd = median(tr);
        // 16 renumberings of a band of 1/16 of the cells, then put back, each followed by compress().
        const std::int64_t band = n / 16;
        for (int k = 0; k < 16; ++k)
        {
            const std::int64_t lo  = static_cast<std::int64_t>(k) * band;
            const int          rot = (k % 2 == 0) ? 3 : 0;
            r.band_write += time_once([&] { st->band(lo, lo + band, rot); });
            r.band_compress += time_once([&] { (void)st->compress(); });
            st->band(lo, lo + band, 0);
            (void)st->compress();
        }
        for (int k = 0; k < 16; ++k)
        {
            const std::int64_t lo  = static_cast<std::int64_t>(k) * band;
            const int          rot = (k % 2 == 0) ? 3 : 0;
            r.band_aligned += time_once([&] { st->band_aligned(lo, lo + band, rot); });
            r.band_aligned_compress += time_once([&] { (void)st->compress(); });
            st->band_aligned(lo, lo + band, 0);
            (void)st->compress();
        }
        std::printf("  %llu chunks folded by the first compress(), %d motif(s); %.3f GB held\n", r.folded, r.motifs,
                    r.bytes / 1e9);
    }
    {
        std::optional<Store> st;
        st.emplace(n);
        st->fill(Random{});
        r.random_compress = time_once([&] { (void)st->compress(); });
    }
    return r;
}

void line(const char* what, double ms, double flat)
{
    std::printf("  %-44s %10.3f ms %9.2fx flat\n", what, ms, flat > 0 ? ms / flat : 0.0);
}

void report(const Result& s, const Result& f)
{
    line("connectivity written", s.fill, f.fill);
    line("compress()", s.compress, f.compress);
    line("cell loop, in order (median pass)", s.seq, f.seq);
    line("cell loop, random order (median pass)", s.rnd, f.rnd);
    line("16 band renumberings: writes + finish()", s.band_write, f.band_write);
    line("16 band renumberings: compress()", s.band_compress, f.band_compress);
    line("the same by parallel_for_chunks: writes", s.band_aligned, f.band_aligned);
    line("the same by parallel_for_chunks: compress()", s.band_aligned_compress, f.band_aligned_compress);
    std::printf("  %-44s %10.3f ms\n", "compress() of random ints (no motif)", s.random_compress);
    std::printf("  memory: %.3f GB against %.3f GB flat (%.2f%%)\n", s.bytes / 1e9, f.bytes / 1e9,
                100.0 * s.bytes / f.bytes);
    std::printf("  sums %s the flat array's\n", s.sum_seq == f.sum_seq && s.sum_rnd == f.sum_rnd ? "equal to" : "DIFFERENT from");
}

} // namespace

int main(int argc, char** argv)
{
    (void)std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int          log2c = argc > 1 ? std::atoi(argv[1]) : 24;
    const int          reps  = argc > 2 ? std::atoi(argv[2]) : 20;
    if (log2c < 16 || log2c > 28)
    {
        std::printf("device_pattern_bench: log2(cells) from 16 to 28, not %d\n", log2c);
        return 1;
    }
    const std::int64_t cells = std::int64_t{1} << log2c;
    std::printf("device_pattern_bench: %lld cells (256 x 256 x %lld), %lld ints (%.2f GiB flat), S = %u, %d passes\n",
                static_cast<long long>(cells), static_cast<long long>(cells / (nx * ny)),
                static_cast<long long>(8 * cells), 8.0 * static_cast<double>(cells) * sizeof(int) / (1 << 30), S, reps);
    try
    {
        unsigned long long* d_sum = sd::allocate<unsigned long long>(1);
        const Result        flat  = run<Flat>(cells, reps, d_sum);
        const Result        any   = run<Shrink<sd::Variant::zero_any>>(cells, reps, d_sum);
        std::printf("\n-- zero_any against the flat array --\n");
        report(any, flat);
        const Result pat = run<Shrink<sd::Variant::pattern>>(cells, reps, d_sum);
        std::printf("\n-- pattern against the flat array --\n");
        report(pat, flat);
        sd::release(d_sum);
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    return 0;
}
