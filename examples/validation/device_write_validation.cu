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
 * @file device_write_validation.cu
 * @brief The chunk-aligned write of device::Array (chunk/device/block_write.h, array.h) and
 *        its compress() (compress.h) against a host mirror: whole-array writes by
 *        parallel_for_chunks, random spans by a kernel that calls Writer::write itself (two
 *        kernels per round, the second meeting the first one's unsettled fresh buffers),
 *        writes of the constant only (votes, no buffer), a small arena (failed spans written
 *        again after growth), a tail chunk and a constant other than zero.
 *
 * @details Built with -DCHUNK_DEVICE_CORE_CHECK=ON, for CUDA or HIP
 *          (-DCHUNK_DEVICE_LANGUAGE). Each round checks every element and the materialised
 *          chunks against a host model: a chunk materialises when a value other than its
 *          constant is written into it (same_value: -0.0 is not 0.0). With compress() after
 *          each round, the model folds every materialised chunk whose elements below n are one
 *          value, which takes it as its constant (every even chunk at 2.5 in round 3, and every
 *          chunk 4k + 1 at 3.5 in zero_any); the
 *          number of folds, the elements, the materialised chunks and the buffers in use are
 *          checked again after the pass.
 *
 *          zero_or_value: the same rounds with the second value 2.5, then 1.5 from round 4 on;
 *          the model folds only to +0.0 and the current second value, and the chunks folded to
 *          2.5 keep reading it once the second value has changed.
 *
 *          Four spans per chunk on an arena of one buffer overflow the failed-span list (two
 *          per chunk): finish(f), or finish() then finish(f), reports the spans lost once, the
 *          array holds the others and takes the next phases.
 *
 *          finish_all() over arrays of which one or two overflow their append-buffer: the
 *          others are finished all the same (appends replayed, fresh buffers settled), one
 *          error is rethrown as it was, two in one message naming each.
 *
 *          A phase left open across a growth of the arena: a kernel of Writer::assign on an
 *          arena of 4 buffers (most writes appended), expect_phase_demand() and writer() again
 *          (the arena and its fresh and lost lists grow), a second kernel over the same elements
 *          (written directly now), then compress() before finish(): no device fault (the lists
 *          had lost their entries), and every element reads the second kernel's value (the
 *          finish() after the pass replayed the first one's appends over them).
 */

#include <algorithm> // std::all_of, std::count, std::equal, std::fill, std::max, std::min, std::shuffle
#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <cstring>   // std::memcmp
#include <exception> // std::exception
#include <stdexcept> // std::invalid_argument, std::out_of_range, std::runtime_error
#include <random>    // std::mt19937_64
#include <string>    // std::string
#include <vector>    // std::vector

#include "chunk/device/array.h"   // device::Array, Writer
#include "chunk/device/backend.h" // allocate, copy, release, synchronize

namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-62s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief f(i) = target[i]: a function of i, the same in a span's second pass.
struct FromArray
{
    const double* target;

    __device__ double operator()(std::int64_t i) const noexcept
    {
        return target[i];
    }
};

struct Range
{
    std::int64_t lo;
    std::int64_t hi;
};

/// @brief Each block takes ranges and writes their chunks with Writer::write: two ranges
///        may share a chunk, written by two blocks of the kernel.
template <int BLOCK, unsigned int S, sd::Variant V>
__global__ void __launch_bounds__(BLOCK) write_ranges(sd::Writer<double, S, V> w, const Range* r, long n, FromArray f)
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

bool same_bits(double a, double b)
{
    return std::memcmp(&a, &b, sizeof a) == 0;
}

/// @brief Every element against the mirror, and the materialised chunks against the model.
template <unsigned int S, sd::Variant V>
void check(const sd::Array<double, S, V>& a,
           const std::vector<double>&     mirror,
           const std::vector<char>&       mat,
           const char*                    what)
{
    const std::vector<double> got   = a.to_host();
    long                      wrong = 0;
    for (std::size_t i = 0; i < mirror.size(); ++i)
    {
        wrong += same_bits(got[i], mirror[i]) ? 0 : 1;
    }
    const auto expected = static_cast<unsigned long long>(std::count(mat.begin(), mat.end(), 1));
    const auto got_mat  = a.materialised();
    char       line[200];
    std::snprintf(line, sizeof line, "%s: %ld wrong, %llu/%llu chunks materialised", what, wrong, got_mat, expected);
    expect(wrong == 0 && got_mat == expected, line);
}

/// @brief The variant's name, for the logs.
const char* variant_name(sd::Variant v)
{
    return v == sd::Variant::zero ? "zero, " : v == sd::Variant::zero_or_value ? "zero_or_value, " : "";
}

template <unsigned int S, sd::Variant V = sd::Variant::zero_any>
void run(unsigned           seed,
         std::int64_t       n,
         unsigned long long arena_buffers,
         double             constant,
         const char*        label,
         bool               with_compress = false)
{
    constexpr int BLOCK = 256;
    std::printf("[%s%s%s] S=%u n=%lld arena=%llu constant=%g\n", variant_name(V), label,
                with_compress ? ", compress() each round" : "", S, static_cast<long long>(n), arena_buffers, constant);
    sd::Array<double, S, V> a(n, arena_buffers, constant);
    // zero_or_value: the second value, 2.5 (round 3's) until round 4, then 1.5 (folds_to).
    double second = constant;
    if constexpr (V == sd::Variant::zero_or_value)
    {
        second = 2.5;
        a.set_second_value(second);
    }
    const auto folds = [&](double v)
    {
        return V == sd::Variant::zero_any || same_bits(v, 0.0) ||
               (V == sd::Variant::zero_or_value && same_bits(v, second));
    };
    const auto          nn = static_cast<std::size_t>(n);
    std::vector<double> mirror(nn, constant), target(nn);
    // The host model of the chunks: materialised or not, and the constant of each.
    std::vector<char>   mat(static_cast<std::size_t>(a.n_chunks()), 0);
    std::vector<double> cst(static_cast<std::size_t>(a.n_chunks()), constant);
    std::mt19937_64     rng(seed);
    const double        palette[] = {0.0, -0.0, 1.5, 2.5};
    double*             d_target  = sd::allocate<double>(nn);
    const FromArray     f{d_target};
    // One Writer::write call on [lo, hi) of chunk c. zero_any, zero_or_value: a compressed chunk
    // written whole with one value it folds to takes it as its constant, no buffer
    // (Writer::fold_whole).
    const auto note_chunk = [&](std::int64_t c, std::int64_t lo, std::int64_t hi)
    {
        const auto         cc       = static_cast<std::size_t>(c);
        const std::int64_t valid_hi = std::min<std::int64_t>((c + 1) * S, n);
        if (V != sd::Variant::zero && mat[cc] == 0 && lo <= c * S && hi >= valid_hi)
        {
            const double v       = target[static_cast<std::size_t>(c * S)];
            bool         uniform = folds(v);
            for (std::int64_t i = c * S; i < valid_hi && uniform; ++i)
            {
                uniform = same_bits(target[static_cast<std::size_t>(i)], v);
            }
            if (uniform)
            {
                std::fill(mirror.begin() + c * S, mirror.begin() + valid_hi, v);
                cst[cc] = v;
                return;
            }
        }
        for (std::int64_t i = lo; i < hi; ++i)
        {
            mirror[static_cast<std::size_t>(i)] = target[static_cast<std::size_t>(i)];
            if (!same_bits(target[static_cast<std::size_t>(i)], cst[cc]))
            {
                mat[cc] = 1;
            }
        }
    };
    // A span split into its chunks, as write_ranges and parallel_for_chunks call Writer::write.
    const auto note = [&](std::int64_t lo, std::int64_t hi)
    {
        for (std::int64_t c = lo / S; c * S < hi; ++c)
        {
            note_chunk(c, std::max<std::int64_t>(lo, c * S), std::min<std::int64_t>(hi, (c + 1) * S));
        }
    };

    for (int round = 0; round < 6; ++round)
    {
        if constexpr (V == sd::Variant::zero_or_value)
        {
            if (round == 4)
            {
                second = 1.5; // the chunks at 2.5 keep it
                a.set_second_value(second);
                expect(a.second_value() == 1.5, "set_second_value(1.5)");
            }
        }
        for (auto& x : target)
        {
            const auto r = rng() % 8;
            x            = r < 4 ? palette[r] : static_cast<double>(rng() % 1000) / 7.0;
        }
        // Rounds 0, 2, 4: ranges, the first on a compressed array (fresh buffers shared by
        // two blocks, lost CAS); 1 and 5: the constant everywhere (votes only, no buffer);
        // 3: the whole array, every even chunk 2.5 throughout (folds back to 2.5), every chunk
        // 4k + 1 3.5 throughout (zero_any folds it, zero and zero_or_value do not).
        const bool ranges_round = round % 2 == 0;
        if (round == 1 || round == 5)
        {
            std::fill(target.begin(), target.end(), constant);
        }
        if (round == 3)
        {
            for (std::int64_t c = 0; c * S < n; c += 2)
            {
                std::fill(target.begin() + c * S, target.begin() + std::min<std::int64_t>((c + 1) * S, n), 2.5);
            }
            for (std::int64_t c = 1; c * S < n; c += 4)
            {
                std::fill(target.begin() + c * S, target.begin() + std::min<std::int64_t>((c + 1) * S, n), 3.5);
            }
        }
        sd::copy(d_target, target.data(), nn);
        if (!ranges_round)
        {
            a.template parallel_for_chunks<BLOCK>(0, n, f);
            note(0, n);
        }
        else
        {
            std::vector<Range> ranges;
            for (std::int64_t lo = 0; lo < n;)
            {
                const std::int64_t hi =
                    std::min<std::int64_t>(n, lo + 1 + static_cast<std::int64_t>(rng() % (3ULL * S)));
                if (rng() % 3 != 0) // a third of the gaps not written
                {
                    ranges.push_back({lo, hi});
                    note(lo, hi);
                }
                lo = hi;
            }
            std::shuffle(ranges.begin(), ranges.end(), rng);
            Range* d_ranges = sd::allocate<Range>(ranges.size());
            sd::copy(d_ranges, ranges.data(), ranges.size());
            // Two kernels, half the ranges each, then one finish(): the second kernel meets
            // the first one's fresh buffers, not settled yet.
            const auto half = static_cast<long>(ranges.size() / 2);
            write_ranges<BLOCK, S, V><<<1024, BLOCK>>>(a.writer(), d_ranges, half, f);
            write_ranges<BLOCK, S, V>
                <<<1024, BLOCK>>>(a.writer(), d_ranges + half, static_cast<long>(ranges.size()) - half, f);
            a.template finish<BLOCK>(f);
            sd::release(d_ranges);
        }
        char line[160];
        std::snprintf(line, sizeof line, "round %d (%s)", round,
                      ranges_round ? "ranges"
                      : round == 3 ? "whole array"
                                   : "the constant");
        check(a, mirror, mat, line);
        if (with_compress)
        {
            // The model: a materialised chunk whose elements below n are one value folds (zero:
            // only when that value is +0.0; -0.0 is another value, round 3's 2.5 stays;
            // zero_or_value: +0.0 or the second value).
            unsigned long long expected_folds = 0;
            for (std::size_t c = 0; c < mat.size(); ++c)
            {
                const std::size_t lo   = c * S;
                const std::size_t hi   = std::min<std::size_t>(lo + S, nn);
                const double      head = V == sd::Variant::zero ? 0.0 : mirror[lo];
                if (mat[c] != 0 && folds(head) &&
                    std::all_of(mirror.begin() + static_cast<long>(lo), mirror.begin() + static_cast<long>(hi),
                                [&](double x) { return same_bits(x, head); }))
                {
                    mat[c] = 0;
                    cst[c] = head;
                    ++expected_folds;
                }
            }
            const unsigned long long folds = a.compress();
            std::snprintf(line, sizeof line, "  compress(): %llu/%llu folded", folds, expected_folds);
            expect(folds == expected_folds, line);
            check(a, mirror, mat, "  after compress()");
            expect(a.arena().in_use() == a.materialised(), "  the buffers of the folded chunks back in the arena");
        }
    }
    std::printf("  arena %llu buffers in %d arena(s), %llu in use, %llu lost CAS\n", a.arena().buffers(),
                a.arena().arenas(), a.arena().in_use(), a.cas_lost());
    expect(a.arena().in_use() == a.materialised(), "one buffer per materialised chunk, the lost ones given back");
    sd::release(d_target);
}

/// @brief What @p finish threw, empty if nothing.
template <typename Finish>
std::string thrown_by(const Finish& finish)
{
    try
    {
        finish();
    }
    catch (const std::runtime_error& e)
    {
        return e.what();
    }
    return {};
}

/// @brief Writer::assign of base + i for i in [@p lo, @p hi).
template <unsigned int S, sd::Variant V>
__global__ void assign_range(sd::Writer<double, S, V> w, std::int64_t lo, std::int64_t hi, double base)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = lo + static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < hi; i += stride)
    {
        w.assign(i, base + static_cast<double>(i));
    }
}

/// @brief finish_all() over arrays of which some throw (an append-buffer of 16 entries that
///        overflows): every array is still finished -- the appends of the others replayed,
///        their buffers settled --, then one error is rethrown as it was, or several in one
///        message naming each. @p two: two arrays overflow, the second one last.
template <sd::Variant V>
void run_finish_all_errors(bool two)
{
    constexpr unsigned int S = 256;
    constexpr std::int64_t n = 64 * S;
    std::printf("[%sfinish_all, %s]\n", variant_name(V), two ? "two arrays throw" : "the first array throws");
    sd::Array<double, S, V> a(n, 1, 0.0, 16);    // one buffer, 16 appends: overflows
    sd::Array<double, S, V> b(n);                // half written, fresh buffers to settle
    sd::Array<double, S, V> c(n, 1, 0.0, 4 * n); // one buffer, appends to replay
    sd::Array<double, S, V> d(n, 1, 0.0, 16);    // overflows too, when two
    assign_range<S, V><<<16, 256>>>(a.writer(), 0, n, 1.0);
    assign_range<S, V><<<16, 256>>>(b.writer(), 0, n / 2, 1.0);
    assign_range<S, V><<<16, 256>>>(c.writer(), 0, n, 1.0);
    if (two)
    {
        assign_range<S, V><<<16, 256>>>(d.writer(), 0, n, 1.0);
    }
    sd::synchronize();
    const std::string what = thrown_by([&] { two ? sd::finish_all(a, b, c, d) : sd::finish_all(a, b, c); });
    expect(!what.empty(), "finish_all() reports the overflow");
    if (two)
    {
        expect(what.find("2 arrays failed") != std::string::npos && what.find("array 0: ") != std::string::npos &&
                   what.find("array 3: ") != std::string::npos,
               "two errors: one message naming arrays 0 and 3");
    }
    else
    {
        expect(what.find("finish_all") == std::string::npos, "one error: rethrown as it was");
    }
    const auto is = [](const sd::Array<double, S, V>& x, auto want)
    {
        const std::vector<double> h = x.to_host();
        for (std::size_t i = 0; i < h.size(); ++i)
        {
            if (h[i] != want(static_cast<std::int64_t>(i)))
            {
                return false;
            }
        }
        return true;
    };
    expect(is(b, [](std::int64_t i) { return i < n / 2 ? 1.0 + static_cast<double>(i) : 0.0; }),
           "an array after the one that threw is finished (its writes read back)");
    expect(c.write_counters().n_append == 0 && is(c, [](std::int64_t i) { return 1.0 + static_cast<double>(i); }),
           "its appends replayed");
    expect(thrown_by(
               [&]
               {
                   b.finish();
                   c.finish();
               })
               .empty(),
           "nothing left for their next finish()");
}

/// @brief More failed spans than their list holds. @p bare: finish() first, then finish(f).
template <sd::Variant V>
void run_span_overflow(bool bare)
{
    constexpr int          BLOCK  = sd::warp_size; // 32 (CUDA) or 64 (HIP): Writer::write needs a whole warp
    constexpr unsigned int S      = 256;
    constexpr std::int64_t chunks = 64;
    constexpr std::int64_t n      = chunks * S;
    constexpr std::int64_t span   = S / 4;
    constexpr long         spans  = 4 * chunks;
    std::printf("[%sfour spans a chunk, arena of one buffer%s]\n", variant_name(V), bare ? ", finish() first" : "");
    sd::Array<double, S, V> a(n, 1);
    std::vector<double>     target(static_cast<std::size_t>(n));
    std::vector<Range>      ranges;
    for (std::int64_t i = 0; i < n; ++i)
    {
        target[static_cast<std::size_t>(i)] = static_cast<double>(1 + i);
    }
    for (std::int64_t lo = 0; lo < n; lo += span)
    {
        ranges.push_back({lo, lo + span});
    }
    double* const d_target = sd::allocate<double>(target.size());
    Range* const  d_ranges = sd::allocate<Range>(ranges.size());
    sd::copy(d_target, target.data(), target.size());
    sd::copy(d_ranges, ranges.data(), ranges.size());
    const FromArray f{d_target};
    const auto      phase = [&] { write_ranges<BLOCK, S, V><<<64, BLOCK>>>(a.writer(), d_ranges, spans, f); };
    const auto      whole = [&]
    {
        const std::vector<double> got = a.to_host();
        return std::equal(got.begin(), got.end(), target.begin(), same_bits);
    };

    phase();
    sd::synchronize();
    const unsigned long long failed   = a.write_counters().n_failed;
    const unsigned long long listed   = 2 * static_cast<unsigned long long>(chunks) + 1;
    const unsigned long long expected = failed > listed ? failed - listed : 0;
    expect(expected != 0, "the list overflows");
    const std::string lost = std::to_string(expected) + " Writer::write spans lost";
    if (bare)
    {
        const std::string what = thrown_by([&] { a.finish(); });
        expect(what.find(lost) != std::string::npos, "finish() reports the spans lost");
        expect(a.spans_pending() == listed, "and keeps those of the list for finish(f)");
        expect(thrown_by([&] { a.template finish<BLOCK>(f); }).empty(),
               "finish(f) writes them, nothing reported again");
    }
    else
    {
        const std::string what = thrown_by([&] { a.template finish<BLOCK>(f); });
        expect(what.find(lost) != std::string::npos, "finish(f) reports the spans lost");
    }
    expect(a.spans_pending() == 0, "no span left");
    const std::vector<double> got     = a.to_host();
    unsigned long long        missing = 0;
    bool                      others  = true;
    for (const Range& r : ranges)
    {
        // A span is written whole or not at all.
        const bool none =
            std::all_of(got.begin() + r.lo, got.begin() + r.hi, [](double x) { return same_bits(x, 0.0); });
        missing += none ? 1 : 0;
        others =
            others && (none || std::equal(got.begin() + r.lo, got.begin() + r.hi, target.begin() + r.lo, same_bits));
    }
    expect(others && missing == expected, "the array holds every other span");
    expect(thrown_by([&] { a.finish(); }).empty(), "the next finish() has nothing to report");
    phase();
    expect(thrown_by([&] { a.template finish<BLOCK>(f); }).empty() && whole(),
           "the same phase again: every span written");
    sd::release(d_ranges);
    sd::release(d_target);
}

/// @brief A phase left open across a growth of the arena, then compress() before finish()
///        (the file's details). @p second: a second kernel after the growth.
template <sd::Variant V>
void run_growth_in_phase(bool second)
{
    constexpr unsigned int  S      = 256;
    constexpr std::int64_t  chunks = 64;
    constexpr std::int64_t  n      = chunks * S;
    sd::Array<double, S, V> a(n, 4, 0.0, 1ULL << 15);
    std::string             error;
    std::vector<double>     got;
    try
    {
        assign_range<S, V><<<8, 256>>>(a.writer(), 0, n, 1.0);
        sd::synchronize();
        a.expect_phase_demand(chunks);
        const sd::Writer<double, S, V> w = a.writer(); // grows the arena: the phase is still open
        if (second)
        {
            assign_range<S, V><<<8, 256>>>(w, 0, n, 5.0);
            sd::synchronize();
        }
        (void)a.compress();
        a.finish();
        got = a.to_host();
    }
    catch (const std::exception& e)
    {
        error = e.what();
    }
    long bad = got.size() == static_cast<std::size_t>(n) ? 0 : 1;
    for (std::size_t i = 0; i < got.size(); ++i)
    {
        bad += got[i] == (second ? 5.0 : 1.0) + static_cast<double>(i) ? 0 : 1;
    }
    char line[200];
    std::snprintf(line, sizeof line, "a growth in an open phase%s, compress(), finish(): %ld wrong, %llu buffers%s%s",
                  second ? ", a second kernel" : "", bad, a.arena().buffers(),
                  error.empty() ? "" : ", error: ", error.c_str());
    expect(error.empty() && bad == 0 && a.arena().buffers() >= static_cast<unsigned long long>(chunks), line);
}

} // namespace

int main()
{
    std::printf("device_write_validation: device::Array, the chunk-aligned write and compress()\n");
    try
    {
        run<256>(11, 1L << 20, 1L << 12, 0.0, "exact arena");
        run<1024>(12, (1L << 20) + 300, (1L << 10) + 1, 0.0, "exact arena, tail chunk");
        run<256>(13, 1L << 18, 16, 0.0, "small arena: failed spans written again");
        run<1024>(14, (1L << 18) + 77, 4, 2.5, "small arena, tail chunk, constant 2.5");
        run<256>(15, 1L << 20, 1L << 12, 0.0, "exact arena", true);
        run<1024>(16, (1L << 20) + 300, (1L << 10) + 1, 0.0, "exact arena, tail chunk", true);
        run<1024>(17, (1L << 18) + 77, 4, 2.5, "small arena, tail chunk, constant 2.5", true);
        // The zero variant: the same rounds, folds to +0.0 only.
        constexpr auto zero = sd::Variant::zero;
        run<256, zero>(21, 1L << 20, 1L << 12, 0.0, "exact arena", true);
        run<1024, zero>(22, (1L << 20) + 300, (1L << 10) + 1, 0.0, "exact arena, tail chunk", true);
        run<256, zero>(23, 1L << 18, 16, 0.0, "small arena: failed spans written again", true);
        run<1024, zero>(24, (1L << 18) + 77, 4, 0.0, "small arena, tail chunk", true);
        bool refused = false;
        try
        {
            sd::Array<double, 256, zero> bad(1024, 4, 2.5);
        }
        catch (const std::invalid_argument&)
        {
            refused = true;
        }
        expect(refused, "zero variant: a constant other than T{} refused");
        {
            // parallel_for_chunks() outside the array: refused before the kernel indexes the
            // descriptors past their table; an empty range is nothing, wherever it lies.
            sd::Array<double, 256, sd::Variant::zero_any> b(1000);
            const sd::FillWith<double>                    two{2.0};
            const auto                                    outside = [&](std::int64_t lo, std::int64_t hi)
            {
                try
                {
                    b.parallel_for_chunks(lo, hi, two);
                }
                catch (const std::out_of_range&)
                {
                    return true;
                }
                return false;
            };
            const bool past  = outside(900, 1001);
            const bool below = outside(-1, 10);
            const bool empty = !outside(2000, 2000);
            b.parallel_for_chunks(900, 1000, two, 0); // a grid of 0: one block
            const std::vector<double> got = b.to_host();
            expect(past && below && empty && got[899] == 0.0 && got[900] == 2.0 && got[999] == 2.0,
                   "parallel_for_chunks: a range outside the array refused, a grid of 0 taken as 1");
        }
        // zero_or_value: folds to +0.0 and the second value only.
        constexpr auto zov = sd::Variant::zero_or_value;
        run<256, zov>(31, 1L << 20, 1L << 12, 0.0, "exact arena", true);
        run<1024, zov>(32, (1L << 20) + 300, (1L << 10) + 1, 0.0, "exact arena, tail chunk", true);
        run<256, zov>(33, 1L << 18, 16, 0.0, "small arena: failed spans written again", true);
        run<1024, zov>(34, (1L << 18) + 77, 4, 0.0, "small arena, tail chunk", true);
        run<1024, zov>(35, (1L << 18) + 77, 4, 0.0, "small arena, tail chunk, no compress()");
        {
            sd::Array<double, 256, zov> b(1024, 4, 2.5);
            expect(b.second_value() == 2.5, "zero_or_value: a constant other than T{} is the second value");
        }
        for (const bool two : {false, true})
        {
            run_finish_all_errors<sd::Variant::zero_any>(two);
            run_finish_all_errors<zov>(two);
        }
        for (const bool bare : {false, true})
        {
            run_span_overflow<sd::Variant::zero_any>(bare);
            run_span_overflow<zero>(bare);
            run_span_overflow<zov>(bare);
        }
        for (const bool second : {false, true})
        {
            run_growth_in_phase<sd::Variant::zero_any>(second);
            run_growth_in_phase<zero>(second);
        }
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
