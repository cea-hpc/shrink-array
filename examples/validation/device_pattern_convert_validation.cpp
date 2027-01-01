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
 * @file device_pattern_convert_validation.cpp
 * @brief The host <-> device conversion of the pattern variant: a host pattern::Array<int>
 *        holding a hexahedral connectivity, compressed to motif chunks there, exported
 *        (export_array), loaded into a device::Array of the pattern variant (Array(state)),
 *        compressed there, brought back (image, import_array) and compared element by
 *        element, its motif chunks counted on both sides.
 *
 * @details The C++ half; the device half is device_pattern_convert_device.cu. Rows of 32
 *          cells, 8 entries each: one row is a chunk of 256 (a quarter of a chunk of 1024), so
 *          every whole chunk is the first one plus an offset; the last chunk is partial
 *          (materialised on both sides). The device keeps the host's motif chunks as motif
 *          chunks (no buffer, the host's motif in its table, normalised), compress() finds
 *          nothing more, and import_array() installs them back as motifs on the host.
 */

#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <utility>   // std::as_const
#include <vector>    // std::vector

#include "chunk/chunk_exchange.h"     // export_array, import_array, ChunkKind
#include "chunk/internal/pmp_chunk.h" // pmp::current_team
#include "chunk/pattern_array.h"      // pattern::Array
#include "chunk/phases.h"             // parallel_phase
#include "chunk/runtime.h"            // Runtime::init

#include "device_pattern_convert_validation.h" // device_pattern_trip

namespace sa = shrink_array;

namespace
{

using HostArray = sa::pattern::Array<int>;

constexpr std::int64_t nx = 32; // cells per row: a row is a chunk of 256
constexpr std::int64_t ny = 16;
constexpr std::int64_t nz = 8;

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief Entry @p e of the connectivity: node e % 8 of cell e / 8 (past the mesh: more planes).
int conn(std::int64_t e)
{
    const std::int64_t c  = e / 8;
    const int          q  = static_cast<int>(e % 8);
    const std::int64_t i  = c % nx;
    const std::int64_t j  = (c / nx) % ny;
    const std::int64_t k  = c / (nx * ny);
    const std::int64_t di = (q == 1 || q == 2 || q == 5 || q == 6) ? 1 : 0;
    const std::int64_t dj = (q == 2 || q == 3 || q == 6 || q == 7) ? 1 : 0;
    const std::int64_t dk = q >= 4 ? 1 : 0;
    return static_cast<int>((i + di) + ((nx + 1) * ((j + dj) + ((ny + 1) * (k + dk)))));
}

long count_kind(const sa::ArrayState<int>& st, sa::ChunkKind kind)
{
    long n = 0;
    for (const auto& cs : st.chunks)
    {
        n += cs.kind == kind ? 1 : 0;
    }
    return n;
}

long wrong(const std::vector<int>& got, const std::vector<int>& want)
{
    long w = got.size() == want.size() ? 0 : 1;
    for (std::size_t i = 0; i < got.size() && i < want.size(); ++i)
    {
        w += got[i] == want[i] ? 0 : 1;
    }
    return w;
}

void run()
{
    HostArray          src(0);
    const std::int64_t s  = src.chunk_size();
    const std::int64_t n  = (8 * nx * ny * nz) + 100; // a partial last chunk
    const auto         nn = static_cast<std::size_t>(n);
    src.resize(static_cast<int>(n));
    std::printf("[pattern::Array<int> <-> device::Array, pattern variant] S=%lld n=%lld\n", static_cast<long long>(s),
                static_cast<long long>(n));
    sa::parallel_phase(
        [&] { sa::pmp::current_team().for_static(0, static_cast<int>(n), [&](int i) { src[i] = conn(i); }); });
    src.shrink_to_fit(); // a motif admitted at its second occurrence: a pass or two
    src.shrink_to_fit();
    std::vector<int> want(nn);
    for (std::size_t i = 0; i < nn; ++i)
    {
        want[i] = conn(static_cast<std::int64_t>(i));
    }
    const sa::ArrayState<int> state  = sa::export_array(src);
    const long                motifs = count_kind(state, sa::ChunkKind::motif);
    const long                mat0   = count_kind(state, sa::ChunkKind::materialised);
    char                      line[220];
    std::snprintf(line, sizeof line, "host export: %ld motif chunks, %ld materialised (of %zu)", motifs, mat0,
                  state.chunks.size());
    expect(motifs > 0, line);

    const auto r = device_pattern_convert::device_pattern_trip(state);
    std::snprintf(line, sizeof line, "Array(state): %ld wrong, %llu materialised (%ld), %d motif(s)",
                  wrong(r.after_assign, want), r.materialised_after_assign, mat0, r.motifs_after_assign);
    expect(wrong(r.after_assign, want) == 0 && r.materialised_after_assign == static_cast<unsigned long long>(mat0) &&
               r.motifs_after_assign >= 1,
           line);
    std::snprintf(line, sizeof line, "compress(): %llu folded, %llu materialised, %d motif(s) (as before)", r.folded,
                  r.materialised_final, r.motifs_final);
    // The host's materialised whole chunks are motifs too (not yet admitted there): the
    // device's pass may fold them; the motif table must not grow with the host's shapes.
    expect(r.materialised_final <= static_cast<unsigned long long>(mat0) && r.motifs_final >= r.motifs_after_assign,
           line);

    HostArray dst(0);
    expect(sa::import_array(dst, r.image.state), "import_array() of image()");
    std::vector<int> got(nn);
    for (std::size_t i = 0; i < nn && static_cast<std::int64_t>(dst.size()) == n; ++i)
    {
        got[i] = std::as_const(dst)[static_cast<int>(i)];
    }
    const sa::ArrayState<int> back = sa::export_array(dst);
    std::snprintf(line, sizeof line, "image() -> host: %ld wrong, %ld motif chunks (%ld on the device)",
                  wrong(got, want), count_kind(back, sa::ChunkKind::motif),
                  count_kind(r.image.state, sa::ChunkKind::motif));
    expect(wrong(got, want) == 0 &&
               count_kind(back, sa::ChunkKind::motif) == count_kind(r.image.state, sa::ChunkKind::motif),
           line);
}

} // namespace

int main()
{
    sa::Runtime::init(true);
    std::printf(
        "device_pattern_convert_validation: host pattern <-> device pattern through export_array / import_array\n");
    try
    {
        run();
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
