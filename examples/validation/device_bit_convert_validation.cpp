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
 * @file device_bit_convert_validation.cpp
 * @brief The host <-> device conversion of the bit-packed bools: a host BitArray exported
 *        (export_array: a materialised chunk is its 64-bit words), loaded into a DeviceBitArray
 *        (assign: the same bytes as 32-bit words), written and compressed there, brought back
 *        (image, import_array) and compared with a host mirror, element by element and chunk
 *        kind by chunk kind.
 *
 * @details The C++ half; the device half is device_bit_convert_device.cu. Built with
 *          -DCHUNK_DEVICE_CORE_CHECK=ON, for CUDA or HIP. The source has, every five chunks: a
 *          chunk never written (false), a chunk all true (the second value after
 *          shrink_to_fit), a chunk of mixed bits, a chunk false but one bit, a chunk half true;
 *          and a partial last chunk. On the device: true over ten whole chunks (they fold back
 *          to true, materialised ones included), a(i) = (i % 3 == 0) over a span across four
 *          chunks; then compress().
 */

#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <utility>   // std::as_const
#include <vector>    // std::vector

#include "chunk/bit_array.h"          // BitArray
#include "chunk/chunk_exchange.h"     // export_array, import_array, ChunkKind
#include "chunk/internal/pmp_chunk.h" // pmp::current_team
#include "chunk/phases.h"             // parallel_phase
#include "chunk/runtime.h"            // Runtime::init

#include "device_bit_convert_validation.h" // device_round_trip

namespace sa = shrink_array;

namespace
{

using HostArray = sa::BitArray<>;

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

bool source(std::int64_t i, std::int64_t s)
{
    const std::int64_t k = i % s;
    switch ((i / s) % 5)
    {
        case 0:
            return false;
        case 1:
            return true;
        case 2:
            return ((i * 7) + (i / 3)) % 5 < 2;
        case 3:
            return k == 37;
        default:
            return k < s / 2;
    }
}

long wrong(const std::vector<unsigned char>& got, const std::vector<unsigned char>& want)
{
    long w = got.size() == want.size() ? 0 : 1;
    for (std::size_t i = 0; i < got.size() && i < want.size(); ++i)
    {
        w += ((got[i] != 0) == (want[i] != 0)) ? 0 : 1;
    }
    return w;
}

long count_kind(const sa::ArrayState<sa::Bit>& st, sa::ChunkKind kind, std::size_t used)
{
    long n = 0;
    for (std::size_t c = 0; c < used; ++c)
    {
        n += st.chunks[c].kind == kind ? 1 : 0;
    }
    return n;
}

void run()
{
    HostArray          src(0);
    const std::int64_t s    = src.chunk_size();
    const std::int64_t n    = (50 * s) + 17;
    const auto         nn   = static_cast<std::size_t>(n);
    const auto         used = static_cast<std::size_t>((n + s - 1) / s);
    src.resize(static_cast<int>(n));
    std::printf("[BitArray <-> DeviceBitArray] S=%lld n=%lld\n", static_cast<long long>(s), static_cast<long long>(n));
    sa::parallel_phase(
        [&]
        {
            sa::pmp::current_team().for_static(0, static_cast<int>(n),
                                               [&](int i)
                                               {
                                                   if ((i / s) % 5 != 0)
                                                   {
                                                       src[i] = source(i, s);
                                                   }
                                               });
        });
    src.shrink_to_fit();
    std::vector<unsigned char> want(nn);
    for (std::size_t i = 0; i < nn; ++i)
    {
        want[i] = source(static_cast<std::int64_t>(i), s) ? 1 : 0;
    }
    const sa::ArrayState<sa::Bit> state = sa::export_array(src);
    const long                    mat0  = count_kind(state, sa::ChunkKind::materialised, used);
    char                          line[200];
    std::snprintf(line, sizeof line, "host export: %ld first value, %ld second value, %ld materialised",
                  count_kind(state, sa::ChunkKind::first_value, used),
                  count_kind(state, sa::ChunkKind::second_value, used), mat0);
    expect(count_kind(state, sa::ChunkKind::second_value, used) == 10 && mat0 == 30, line);

    // The device half: assign, two writes, compress, image, assign again.
    const std::int64_t lo1 = 10 * s, hi1 = 20 * s, lo2 = (30 * s) + 5, hi2 = (33 * s) + 9;
    const auto         r = device_bit_convert::device_round_trip(state, lo1, hi1, lo2, hi2);
    std::snprintf(line, sizeof line, "assign(): %ld wrong, %llu/%ld chunks materialised", wrong(r.after_assign, want),
                  r.materialised_after_assign, mat0);
    expect(wrong(r.after_assign, want) == 0 && r.materialised_after_assign == static_cast<unsigned long long>(mat0),
           line);

    std::vector<unsigned char> mirror = want;
    for (std::int64_t i = lo1; i < hi1; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = 1;
    }
    for (std::int64_t i = lo2; i < hi2; ++i)
    {
        mirror[static_cast<std::size_t>(i)] = i % 3 == 0 ? 1 : 0;
    }

    // Back on the host.
    HostArray dst(0);
    expect(sa::import_array(dst, r.image.state), "import_array() of image()");
    std::vector<unsigned char> got(nn);
    for (std::size_t i = 0; i < nn && static_cast<std::int64_t>(dst.size()) == n; ++i)
    {
        got[i] = static_cast<bool>(std::as_const(dst)[static_cast<int>(i)]) ? 1 : 0;
    }
    const sa::ArrayState<sa::Bit> back = sa::export_array(dst);
    std::snprintf(line, sizeof line, "image() -> host: %ld wrong, %ld/%llu chunks materialised", wrong(got, mirror),
                  count_kind(back, sa::ChunkKind::materialised, used), r.materialised_final);
    expect(wrong(got, mirror) == 0 &&
               count_kind(back, sa::ChunkKind::materialised, used) == static_cast<long>(r.materialised_final),
           line);
    bool folded_to_true = true;
    for (std::int64_t c = 10; c < 20; ++c)
    {
        folded_to_true = folded_to_true && back.chunks[static_cast<std::size_t>(c)].kind == sa::ChunkKind::second_value;
    }
    std::snprintf(line, sizeof line,
                  "the ten chunks of true folded on the device, second value on the host (%llu folds)", r.folded);
    expect(folded_to_true, line);
    std::snprintf(line, sizeof line, "assign() over held buffers: %ld wrong", wrong(r.after_reassign, want));
    expect(wrong(r.after_reassign, want) == 0, line);
    expect(r.arena_consistent, "device arena: one buffer per materialised chunk");
    expect(!r.image.state.has_second_value, "image(): no second value declared (Bit: true, implied)");
}

} // namespace

int main()
{
    sa::Runtime::init(true);
    std::printf("device_bit_convert_validation: BitArray <-> DeviceBitArray through export_array / import_array\n");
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
