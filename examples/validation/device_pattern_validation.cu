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
 * @file device_pattern_validation.cu
 * @brief The pattern variant of device::Array (docs/gpu_design.md 8.4; chunk/device/motif.h)
 *        against a host mirror, on the connectivity of a structured hexahedral mesh.
 *
 * @details Built with -DCHUNK_DEVICE_CORE_CHECK=ON, for CUDA or HIP. For int and long long
 *          (the latter with offsets below -2^32, the motif arithmetic wrapping), S = 1024:
 *          1. the connectivity written by parallel_for_chunks, then compress(): every chunk a
 *             motif chunk of one motif, no buffer left;
 *          2. scattered Writer::assign into motif chunks (fresh buffers settled from the motif),
 *             then `w(i) += 5` through Writer::load in another phase;
 *          3. compress(): the changed chunks stay materialised, the others stay motifs;
 *          4. a partial chunk-aligned write into a motif chunk (a fresh buffer: the rest of the
 *             chunk settled from its motif);
 *          5. the connectivity written back over the changed chunks, compress(): motif chunks
 *             again, still one motif;
 *          6. a constant written over whole motif chunks: they fold to it (fold_whole), no
 *             buffer, and read it;
 *          7. image() and Array(state): the motif chunks exported as ChunkKind::motif, kept as
 *             motif chunks by Array(state) (no buffer), from a motif not normalised too (a
 *             host registry's), and assign(state) over an array with motifs;
 *          8. a partial last chunk (stays materialised) and random data (no motif admitted).
 *          Every step compares every element with the mirror.
 *
 *          Then, S = 256: more repeated shapes (70) than the motif table holds (64), two
 *          passes (the second records the shapes left, which a full table does not admit),
 *          resize(0), assign() of an empty state (the table emptied) and compress(): no pass
 *          runs, and none of the last pass's repeats is admitted (make_motif on a chunk
 *          without a buffer: a device fault); the array then takes a resize() and reads it.
 */

#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <random>    // std::mt19937_64
#include <string>    // std::string
#include <vector>    // std::vector

#include "chunk/device/array.h"     // device::Array, Writer, Variant::pattern
#include "chunk/device/backend.h"   // allocate, copy, release, synchronize
#include "chunk/device/range_ops.h" // copy_range

namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

constexpr unsigned int S  = 1024;
constexpr sd::Variant  P  = sd::Variant::pattern;
constexpr std::int64_t nx = 256; // cells per row: a row is two chunks of 128 cells
constexpr std::int64_t ny = 16;
constexpr std::int64_t nz = 8;

/// @brief Entry @p e of the connectivity: node q = e % 8 of cell e / 8, shifted by @p base.
template <typename T>
__host__ __device__ T conn(std::int64_t e, T base)
{
    const std::int64_t c  = e / 8;
    const int          q  = static_cast<int>(e % 8);
    const std::int64_t i  = c % nx;
    const std::int64_t j  = (c / nx) % ny;
    const std::int64_t k  = c / (nx * ny);
    const std::int64_t di = (q == 1 || q == 2 || q == 5 || q == 6) ? 1 : 0;
    const std::int64_t dj = (q == 2 || q == 3 || q == 6 || q == 7) ? 1 : 0;
    const std::int64_t dk = q >= 4 ? 1 : 0;
    return static_cast<T>((i + di) + (nx + 1) * ((j + dj) + (ny + 1) * (k + dk)) + static_cast<std::int64_t>(base));
}

template <typename T>
struct Conn
{
    T base;

    __host__ __device__ T operator()(std::int64_t e) const
    {
        return conn<T>(e, base);
    }
};

template <typename T>
struct Constant
{
    T v;

    __host__ __device__ T operator()(std::int64_t) const
    {
        return v;
    }
};

template <typename T>
struct Random
{
    __host__ __device__ T operator()(std::int64_t e) const
    {
        unsigned long long x = static_cast<unsigned long long>(e) * 0x9e3779b97f4a7c15ULL;
        x ^= x >> 29;
        x *= 0xbf58476d1ce4e5b9ULL;
        return static_cast<T>(x >> 7);
    }
};

/// @brief a(k * step) = -(k * step) - 1 for every k: scattered assigns.
template <typename T>
__global__ void scatter(sd::Writer<T, S, P> w, std::int64_t n, std::int64_t step)
{
    for (std::int64_t k = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; k * step < n;
         k += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
    {
        w.assign(k * step, static_cast<T>(-(k * step) - 1));
    }
}

/// @brief a(i) += 5 for i = k * step + 3 (elements scatter() did not write): Writer::load.
template <typename T>
__global__ void add_five(sd::Writer<T, S, P> w, std::int64_t n, std::int64_t step)
{
    for (std::int64_t k = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; k * step + 3 < n;
         k += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
    {
        const std::int64_t i = k * step + 3;
        w.assign(i, static_cast<T>(w.load(i) + 5));
    }
}

template <typename T>
long wrong(const sd::Array<T, S, P>& a, const std::vector<T>& mirror)
{
    const std::vector<T> got = a.to_host();
    long                 bad = 0;
    for (std::size_t i = 0; i < mirror.size(); ++i)
    {
        bad += got[i] == mirror[i] ? 0 : 1;
    }
    return bad;
}

template <typename T>
void step(const char*               what,
          const sd::Array<T, S, P>& a,
          const std::vector<T>&     mirror,
          long long                 mat_expected,
          int                       motifs_expected)
{
    const long               bad = wrong(a, mirror);
    const unsigned long long mat = a.materialised();
    char                     line[220];
    std::snprintf(line, sizeof line, "%s: %ld wrong, %llu materialised (%lld), %d motif(s) (%d)", what, bad, mat,
                  mat_expected, a.motif_count(), motifs_expected);
    expect(bad == 0 && (mat_expected < 0 || mat == static_cast<unsigned long long>(mat_expected)) &&
               (motifs_expected < 0 || a.motif_count() == motifs_expected),
           line);
}

template <typename T>
void run(T base, const char* type)
{
    const std::int64_t n      = 8 * nx * ny * nz; // 262144 entries, 256 chunks
    const std::int64_t chunks = n / S;
    std::printf("[%s, base %lld] n = %lld (%lld chunks)\n", type, static_cast<long long>(base),
                static_cast<long long>(n), static_cast<long long>(chunks));
    sd::Array<T, S, P> a(n);
    std::vector<T>     mirror(static_cast<std::size_t>(n));
    for (std::int64_t e = 0; e < n; ++e)
    {
        mirror[static_cast<std::size_t>(e)] = conn<T>(e, base);
    }

    // 1. Written whole, then the pass: every chunk a motif chunk, one motif.
    a.parallel_for_chunks(0, n, Conn<T>{base});
    step("1. connectivity written", a, mirror, chunks, 0);
    const unsigned long long folded = a.compress();
    char                     line[160];
    std::snprintf(line, sizeof line, "1. compress(): %llu chunks became motif chunks (%lld)", folded,
                  static_cast<long long>(chunks));
    expect(folded == static_cast<unsigned long long>(chunks), line);
    step("1. after compress()", a, mirror, 0, 1);

    // 2. Scattered assigns into motif chunks (every 3001st element: most chunks), then += 5.
    const std::int64_t stride = 3001;
    scatter<T><<<64, 256>>>(a.writer(), n, stride);
    a.finish();
    std::vector<char> touched(static_cast<std::size_t>(chunks), 0);
    for (std::int64_t i = 0; i < n; i += stride)
    {
        mirror[static_cast<std::size_t>(i)]      = static_cast<T>(-i - 1);
        touched[static_cast<std::size_t>(i / S)] = 1;
    }
    long long n_touched = 0;
    for (const char t : touched)
    {
        n_touched += t;
    }
    step("2. scattered assign() into motif chunks", a, mirror, n_touched, 1);
    add_five<T><<<64, 256>>>(a.writer(), n, stride);
    a.finish();
    for (std::int64_t i = 3; i < n; i += stride)
    {
        mirror[static_cast<std::size_t>(i)] = static_cast<T>(mirror[static_cast<std::size_t>(i)] + 5);
        if (!touched[static_cast<std::size_t>(i / S)])
        {
            touched[static_cast<std::size_t>(i / S)] = 1; // k * stride + 3 past a chunk's end
            ++n_touched;
        }
    }
    step("2. w(i) += 5 through load()", a, mirror, n_touched, 1);

    // 3. The pass: the changed chunks are no motif any more, the others stay.
    (void)a.compress();
    step("3. compress(): changed chunks stay materialised", a, mirror, n_touched, 1);

    // 4. A partial chunk-aligned write into an untouched motif chunk (fresh, settled from the motif).
    std::int64_t free_chunk = -1;
    for (std::int64_t c = 0; c < chunks && free_chunk < 0; ++c)
    {
        free_chunk = touched[static_cast<std::size_t>(c)] ? -1 : c;
    }
    if (free_chunk >= 0)
    {
        const std::int64_t lo = free_chunk * S + 100;
        const std::int64_t hi = free_chunk * S + 300;
        a.parallel_for_chunks(lo, hi, Constant<T>{static_cast<T>(42)});
        for (std::int64_t i = lo; i < hi; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = static_cast<T>(42);
        }
        step("4. partial write into a motif chunk", a, mirror, n_touched + 1, 1);
    }

    // 5. The connectivity written back over everything, the pass: motif chunks again.
    a.parallel_for_chunks(0, n, Conn<T>{base});
    for (std::int64_t e = 0; e < n; ++e)
    {
        mirror[static_cast<std::size_t>(e)] = conn<T>(e, base);
    }
    (void)a.compress();
    step("5. written back, compress(): motifs again", a, mirror, 0, 1);

    // 6. A constant over whole motif chunks 10 to 19: they fold to it.
    a.parallel_for_chunks(10 * S, 20 * S, Constant<T>{static_cast<T>(-7)});
    for (std::int64_t i = 10 * S; i < 20 * S; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = static_cast<T>(-7);
    }
    step("6. a constant over whole motif chunks (fold_whole)", a, mirror, 0, 1);
    (void)a.compress();
    step("6. after compress()", a, mirror, 0, 1);

    // 7. image() and Array(state).
    {
        const shrink_array::ArrayImage<T> img     = a.image();
        long long                         n_motif = 0;
        for (const auto& cs : img.state.chunks)
        {
            n_motif += cs.kind == shrink_array::ChunkKind::motif ? 1 : 0;
        }
        std::snprintf(line, sizeof line, "7. image(): %lld motif chunks (%lld)", n_motif,
                      static_cast<long long>(chunks - 10));
        expect(n_motif == chunks - 10, line);
        sd::Array<T, S, P> b(img.state);
        step("7. Array(image().state): motif chunks kept", b, mirror, 0, 1);
        (void)b.compress();
        step("7. then compress(): nothing to find", b, mirror, 0, 1);
        // A state whose motif is not normalised (a host pattern array's registry holds the
        // chunk's own values, offset 0): the same chunks, motif + 7, offset - 7.
        std::vector<T>              shifted(S);
        shrink_array::ArrayState<T> st  = img.state;
        const T*                    src = nullptr;
        for (auto& cs : st.chunks)
        {
            if (cs.kind == shrink_array::ChunkKind::motif)
            {
                if (src == nullptr)
                {
                    src = cs.data;
                    for (unsigned int e = 0; e < S; ++e)
                    {
                        shifted[e] = static_cast<T>(src[e] + 7);
                    }
                }
                cs.data  = shifted.data();
                cs.value = static_cast<T>(cs.value - 7);
            }
        }
        sd::Array<T, S, P> b2(st);
        step("7. Array(state), a motif not normalised: kept, normalised", b2, mirror, 0, 1);
        (void)b2.compress();
        step("7. then compress(): the same table", b2, mirror, 0, 1);
        // Into an array that holds motifs already: the table is replaced.
        b2.assign(img.state);
        step("7. assign(state) over a motif array", b2, mirror, 0, 1);
    }

    // 8. A partial last chunk, and random data.
    {
        const std::int64_t m = n - 100;
        sd::Array<T, S, P> c(m);
        std::vector<T>     mm(mirror.begin(), mirror.begin() + m);
        for (std::int64_t e = 0; e < m; ++e)
        {
            mm[static_cast<std::size_t>(e)] = conn<T>(e, base);
        }
        c.parallel_for_chunks(0, m, Conn<T>{base});
        (void)c.compress();
        step("8. a partial last chunk stays materialised", c, mm, 1, 1);

        sd::Array<T, S, P> r(n);
        std::vector<T>     rm(static_cast<std::size_t>(n));
        for (std::int64_t e = 0; e < n; ++e)
        {
            rm[static_cast<std::size_t>(e)] = Random<T>{}(e);
        }
        r.parallel_for_chunks(0, n, Random<T>{});
        const unsigned long long rf = r.compress();
        std::snprintf(line, sizeof line, "8. random data: %llu folded, %d motif(s)", rf, r.motif_count());
        expect(rf == 0 && r.motif_count() == 0, line);
        step("8. random data read back", r, rm, chunks, 0);
    }
}

/// @brief The repeats a pass recorded and a full table left, after the array is emptied and
///        its table reset (the file's details).
void run_stale_repeats()
{
    std::printf("[more repeated shapes than the table, then an empty state]\n");
    constexpr unsigned int S      = 256;
    constexpr std::int64_t shapes = 70;
    constexpr std::int64_t chunks = 2 * shapes;
    constexpr std::int64_t n      = chunks * S;
    using Arr                     = sd::Array<int, S, sd::Variant::pattern>;
    char             line[200];
    Arr              a(n);
    std::vector<int> h(static_cast<std::size_t>(n));
    for (std::int64_t c = 0; c < chunks; ++c)
    {
        for (std::int64_t j = 0; j < S; ++j)
        {
            h[static_cast<std::size_t>(c * S + j)] = static_cast<int>((j * (c % shapes + 1)) % 97 + 1000 * c);
        }
    }
    int* const d = sd::allocate<int>(h.size());
    sd::copy(d, h.data(), h.size());
    sd::copy_range(a, 0, n, d);
    sd::release(d);
    (void)a.compress();
    (void)a.compress();
    std::snprintf(line, sizeof line, "%lld shapes twice each, two passes: %d motifs, %llu chunks materialised",
                  static_cast<long long>(shapes), a.motif_count(), a.materialised());
    expect(a.motif_count() == Arr::max_motifs && a.materialised() == 2 * (shapes - Arr::max_motifs) && a.to_host() == h,
           line);
    std::string error;
    try
    {
        a.resize(0);
        shrink_array::ArrayState<int> empty{};
        empty.chunk_size = S;
        a.assign(empty);
        const unsigned long long folded = a.compress();
        std::snprintf(line, sizeof line, "resize(0), assign(empty state), compress(): %llu folded, %d motifs", folded,
                      a.motif_count());
        expect(folded == 0 && a.motif_count() == 0, line);
        a.resize(4 * S, 3);
        expect(a.to_host() == std::vector<int>(4 * S, 3), "then resize(4S, 3): every element reads 3");
    }
    catch (const std::exception& e)
    {
        error = e.what();
    }
    std::snprintf(line, sizeof line, "no device error%s%s", error.empty() ? "" : ": ", error.c_str());
    expect(error.empty(), line);
}

} // namespace

int main()
{
    run<int>(0, "int");
    run<int>(-1000000, "int, negative base");
    run<long long>(-(5LL << 32), "long long");
    run_stale_repeats();
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
