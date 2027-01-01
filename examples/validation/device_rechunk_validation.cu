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
 * @file device_rechunk_validation.cu
 * @brief The dynamic chunk size of the GPU arrays (docs/gpu_design.md 9.3, stage 5):
 *        ChunkSizeAdvisor::analyze() and device::DynArray (chunk/device/rechunk.h,
 *        dyn_array.h) against a host model of the same data.
 * @details For zero, zero_or_value, zero_any (int and double) and pattern (int), DynArray over
 *          256, 512, 1024 and 2048, starting at 256 and at 1024, on data whose regions are
 *          uniform at every size (zeros, a run of 5), per 64 elements, per 512, or not at all:
 *          - analyze(): every row's materialised windows equal the host model's (the windows
 *            that do not read one value the variant folds to); pattern, where compress() may
 *            find motifs, at most the model at the current size and at least elsewhere;
 *          - rechunk_to() each size: the elements kept, materialised() the model's at that
 *            size (pattern: at most);
 *          - adapt(0, 0) picks the size of least model memory; a deadband it does not clear
 *            leaves the size alone;
 *          - set_chunk_size(): refused with elements, done on an empty array; a size not
 *            instantiated: invalid_argument;
 *          - DynArray(image().state) and assign(state) take the state's chunk size;
 *          - zero_or_value keeps its second value across re-chunks;
 *          - the range operations through the DynArray overloads, and a kernel through visit();
 *          - RechunkDecider (rechunk_decider.h) on reports made up for each rule -- stability,
 *            deadbands, the coarsening's multiple and cap, cooldown, anti-reversal, back-off --
 *            then consider() on a DynArray, applied and under dry_run (a dry-run decision
 *            counts as applied: it does not come back after each cooldown);
 *          - an array built at the address of a destroyed one starts afresh in the decider,
 *            the same array keeps its back-off until forget();
 *          - the phase demand across a re-chunk: a phase of Writer::assign over 4 x 10^5
 *            elements, the window folded back, rechunk_to(256), the same phase again (zero_any
 *            double): the new array's arena started at the one buffer the copy needed and its
 *            append-buffer at 4096 entries, the phase lost its writes before rechunk_copy handed
 *            the demand on (kokkos_shrink_bench, windows of 3 x 10^5: "writes lost").
 *          - DynArray(n)'s promise across a re-chunk: compressed, re-chunked, then every element
 *            written by one assign() phase, larger than any before it: no write lost. The arena
 *            stays small until that phase; an Array(n, arena_buffers)'s copy keeps its append-buffer.
 *          - analyze() after the second value changed: the chunks folded to the old one (which
 *            keep reading it) count as materialised at the other sizes, as rechunk_copy makes
 *            them, and adapt(0, 0) stays -- counted compressed, they sent it to the largest
 *            size, every chunk materialised;
 *          - RechunkDecider on a DynArray with a gap in its sizes (256 and 1024) under a
 *            coarsening cap of 2: consider() moves to 1024, the array's nearest coarser size --
 *            the capped step picked 512 and rechunk_to() threw.
 *          Built with -DCHUNK_DEVICE_CORE_CHECK=ON, CUDA or HIP.
 */

#include <cstdint>   // std::int64_t
#include <cstdio>    // std::printf, std::snprintf
#include <exception> // std::exception
#include <optional>  // std::optional (run_decider_reuse: two arrays at one address)
#include <stdexcept> // std::invalid_argument
#include <string>    // std::string (run_demand)
#include <vector>    // std::vector

#include "chunk/device/backend.h"         // allocate, copy, release, synchronize
#include "chunk/device/dyn_array.h"       // DynArray, the per-variant DeviceDynArray
#include "chunk/device/rechunk_decider.h" // RechunkDecider, RechunkPolicy

namespace sa = shrink_array;
namespace sd = shrink_array::device;

namespace
{

int g_failures = 0;

void expect(bool ok, const char* what)
{
    std::printf("  %-80s %s\n", what, ok ? "ok" : "FAILED");
    g_failures += ok ? 0 : 1;
}

/// @brief The data: zeros, a run of 5, values uniform per 64 then per 512, a ramp, zeros.
template <typename T>
T datum(std::int64_t i)
{
    if (i < 8192)
    {
        return T{};
    }
    if (i < 12288)
    {
        return T{5};
    }
    if (i < 16384)
    {
        return static_cast<T>(1 + (i / 64) % 3);
    }
    if (i < 20480)
    {
        return static_cast<T>(7 + (i / 512) % 2);
    }
    if (i < 24576)
    {
        return static_cast<T>(i % 7);
    }
    return T{};
}

/// @brief The host model: windows of @p s over @p m that do not read one value @p V folds to.
template <sd::Variant V, typename T>
long long model(const std::vector<T>& m, unsigned int s, T second)
{
    long long mat = 0;
    for (std::size_t lo = 0; lo < m.size(); lo += s)
    {
        const std::size_t hi   = lo + s < m.size() ? lo + s : m.size();
        bool              flat = sd::folds_to<V>(m[lo], second);
        for (std::size_t i = lo + 1; flat && i < hi; ++i)
        {
            flat = m[i] == m[lo];
        }
        mat += flat ? 0 : 1;
    }
    return mat;
}

/// @brief out[i] = 2 v(i), a caller's kernel through visit().
template <typename ViewT, typename T>
__global__ void twice(ViewT v, T* out)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < v.size(); i += stride)
    {
        out[i] = T{2} * v(i);
    }
}

/// @brief a(i) = i + 1 for i in [0, m), through Writer::assign.
template <typename W>
__global__ void ramp(W w, std::int64_t m)
{
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < m; i += stride)
    {
        w.assign(i, static_cast<double>(i + 1));
    }
}

/// @brief The largest phase's demand handed on by rechunk_to (rechunk_copy).
void run_demand()
{
    std::printf("[phase demand across a re-chunk, zero_any double]\n");
    const std::int64_t                   n = std::int64_t{1} << 20;
    const std::int64_t                   m = 400000;
    sa::zero_any::DeviceDynArray<double> a(n, 1024);
    const auto                           phase = [&]()
    {
        a.visit([&](auto& x) { ramp<<<512, 256>>>(x.writer(), m); });
        a.visit([](auto& x) { x.finish(); });
    };
    phase();
    sd::fill_range(a, 0, m, 0.0);
    (void)a.compress();
    const unsigned long long before = a.visit([](const auto& x) { return x.phase_demand(); });
    a.rechunk_to(256);
    const unsigned long long after = a.visit([](const auto& x) { return x.phase_demand(); });
    bool                     threw = false;
    std::string              what;
    try
    {
        phase();
    }
    catch (const std::exception& e)
    {
        threw = true;
        what  = e.what();
    }
    std::vector<double> want(static_cast<std::size_t>(n), 0.0);
    for (std::int64_t i = 0; i < m; ++i)
    {
        want[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
    }
    const bool ok = !threw && a.to_host() == want;
    char       line[200];
    std::snprintf(line, sizeof line, "demand %llu at 1024 -> %llu at 256; the phase again: %s", before, after,
                  threw ? what.substr(0, 60).c_str() : (ok ? "every write kept" : "wrong elements"));
    expect(ok && after >= 4 * before, line);
}

template <typename A>
void run(const char* name, unsigned int start)
{
    using T              = typename A::value_type;
    constexpr auto     V = A::variant;
    const std::int64_t n = 40000 + 37;
    std::printf("[%s, %s, from S=%u] n=%lld\n", name, sizeof(T) == 8 ? "double" : "int", start,
                static_cast<long long>(n));
    char line[200];

    std::vector<T> m(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = datum<T>(i);
    }
    T* const d = sd::allocate<T>(m.size());
    sd::copy(d, m.data(), m.size());

    A a(n, start);
    T second{};
    if constexpr (V == sd::Variant::zero_or_value)
    {
        a.set_second_value(T{5});
        second = T{5};
    }
    sd::copy_range(a, 0, n, d);
    (void)a.compress();
    expect(a.chunk_size() == start && a.to_host() == m, "DynArray(n, S), copy_range, compress(): reads back");

    // analyze() against the model.
    {
        const sd::ChunkSizeReport rep = a.analyze();
        long                      bad = rep.table.size() == 5 ? 0 : 1;
        for (std::size_t i = 0; i < rep.table.size(); ++i)
        {
            const auto&     row  = rep.table[i];
            const long long want = model<V>(m, row.size, second);
            const bool      cur  = static_cast<int>(i) == rep.cur;
            if constexpr (V == sd::Variant::pattern)
            {
                bad += (cur ? row.mat <= want : row.mat >= want) ? 0 : 1;
            }
            else
            {
                bad += row.mat == want ? 0 : 1;
            }
            bad += row.n_chunks == (n + row.size - 1) / row.size ? 0 : 1;
        }
        bad += rep.table[static_cast<std::size_t>(rep.cur)].size == start ? 0 : 1;
        std::snprintf(line, sizeof line, "analyze(): %zu rows (S/4 .. 4S) against the host model, %ld wrong",
                      rep.table.size(), bad);
        expect(bad == 0, line);
    }

    // rechunk_to() every size.
    for (const unsigned int s : A::sizes)
    {
        a.rechunk_to(s);
        const long long want = model<V>(m, s, second);
        const auto      mats = static_cast<long long>(a.materialised());
        const bool      ok   = V == sd::Variant::pattern ? mats <= want : mats == want;
        std::snprintf(line, sizeof line, "rechunk_to(%u): reads back, %lld chunks hold a buffer (model %lld)", s, mats,
                      want);
        expect(a.chunk_size() == s && a.size() == n && a.to_host() == m && ok, line);
    }
    if constexpr (V == sd::Variant::zero_or_value)
    {
        expect(a.second_value() == T{5}, "zero_or_value: the second value kept across re-chunks");
    }

    // adapt(): the least model memory among the sizes, or nothing under a deadband.
    {
        a.rechunk_to(1024);
        const sd::ChunkSizeReport rep  = a.analyze();
        int                       best = rep.cur;
        for (std::size_t i = 0; i < rep.table.size(); ++i)
        {
            if (A::supports(rep.table[i].size) && rep.table[i].bytes < rep.table[static_cast<std::size_t>(best)].bytes)
            {
                best = static_cast<int>(i);
            }
        }
        const unsigned int want = rep.table[static_cast<std::size_t>(best)].size;
        const unsigned int kept = a.adapt(0.0, 1e18);
        const unsigned int got  = a.adapt(0.0, 0.0);
        std::snprintf(line, sizeof line, "adapt(): %u under a deadband it does not clear, then %u (least memory: %u)",
                      kept, got, want);
        expect(kept == 1024 && got == want && a.to_host() == m, line);
    }

    // set_chunk_size(), a size not instantiated.
    {
        const bool refused = !a.set_chunk_size(a.chunk_size() == 512 ? 256 : 512);
        bool       threw   = false;
        try
        {
            a.rechunk_to(300);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        A          e(0, 256);
        const bool done = e.set_chunk_size(2048) && e.chunk_size() == 2048;
        expect(refused && threw && done && a.to_host() == m,
               "set_chunk_size(): refused with elements, done when empty; rechunk_to(300) throws");
    }

    // The conversion keeps the chunk size.
    {
        a.rechunk_to(2048);
        A b(a.image().state);
        A c(n, 256);
        c.assign(a.image().state);
        expect(b.chunk_size() == 2048 && b.to_host() == m && c.chunk_size() == 2048 && c.to_host() == m,
               "DynArray(image().state), assign(state): the state's chunk size and elements");
    }

    // The range operations, and a kernel through visit().
    {
        a.rechunk_to(512);
        std::vector<T> mm = m;
        sd::fill_range(a, 100, 3000, T{4});
        for (std::int64_t i = 100; i < 3000; ++i)
        {
            mm[static_cast<std::size_t>(i)] = T{4};
        }
        A b(n, 1024);
        sd::copy_range(b, 0, n, a, 0);
        T* const out = sd::allocate<T>(m.size());
        b.visit([&](auto& x) { twice<<<256, 256>>>(x.view(), out); });
        sd::synchronize();
        std::vector<T> got(m.size());
        sd::copy(got.data(), out, got.size());
        sd::release(out);
        long bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i)
        {
            bad += got[i] == T{2} * mm[i] ? 0 : 1;
        }
        std::snprintf(line, sizeof line, "fill_range, copy_range between DynArrays (512 into 1024), visit(): %ld wrong",
                      bad);
        expect(a.to_host() == mm && b.to_host() == mm && bad == 0, line);
    }
    sd::release(d);
}

/// @brief An ArrayState of @p n elements at chunk size @p cs, every chunk at T{}, no second
///        value: what assign() at another chunk size gets.
template <typename T>
sa::ArrayState<T> zero_state(std::int64_t n, unsigned int cs)
{
    sa::ArrayState<T> st;
    st.size       = static_cast<std::size_t>(n);
    st.chunk_size = cs;
    st.chunks.resize(static_cast<std::size_t>((n + cs - 1) / cs));
    return st;
}

/// @brief set_chunk_size() and assign() at another chunk size build a new device::Array: the
///        second value (zero_or_value) and the CompressOnly list (zero_any) go with it, as
///        with a re-chunk or assign() at the same size. Each is checked by its value and by
///        what a compression then folds: a whole array at 2.5 folds to a second value of
///        2.5; one at 7.0, outside the list {2.5}, stays materialised.
void run_settings_kept()
{
    std::printf("[settings kept: set_chunk_size, assign at another size]\n");
    constexpr std::int64_t n = 8 * 2048;
    char                   line[200];
    {
        using A = sa::zero_or_value::DeviceDynArray<double>;
        A e(0, 256);
        e.set_second_value(2.5);
        const bool moved = e.set_chunk_size(1024);
        e.resize(n);
        sd::fill_range(e, 0, n, 2.5);
        e.compress();
        std::snprintf(line, sizeof line, "zero_or_value, set_chunk_size(): second value %g, %llu materialised (0)",
                      e.second_value(), e.materialised());
        expect(moved && e.chunk_size() == 1024 && e.second_value() == 2.5 && e.materialised() == 0, line);

        A a(n, 256);
        a.set_second_value(2.5);
        a.assign(zero_state<double>(n, 1024));
        sd::fill_range(a, 0, n, 2.5);
        a.compress();
        std::snprintf(line, sizeof line,
                      "zero_or_value, assign() at 1024 from 256: second value %g, %llu materialised (0)",
                      a.second_value(), a.materialised());
        expect(a.chunk_size() == 1024 && a.second_value() == 2.5 && a.materialised() == 0, line);
    }
    {
        using A           = sa::zero_any::DeviceDynArray<double>;
        const auto listed = [](const A& x)
        { return x.compress_only_values().size() == 1 && x.compress_only_values()[0] == 2.5; };
        constexpr unsigned chunks = n / 1024;
        A                  e(0, sa::CompressOnly<double>{2.5}, 256);
        const bool         moved = e.set_chunk_size(1024);
        e.resize(n);
        sd::fill_range(e, 0, n, 7.0);
        e.compress();
        std::snprintf(line, sizeof line, "zero_any, set_chunk_size(): the list {2.5} kept, %llu materialised (%u)",
                      e.materialised(), chunks);
        expect(moved && e.chunk_size() == 1024 && listed(e) && e.materialised() == chunks, line);

        A a(n, sa::CompressOnly<double>{2.5}, 256);
        a.assign(zero_state<double>(n, 1024));
        sd::fill_range(a, 0, n, 7.0);
        a.compress();
        std::snprintf(line, sizeof line, "zero_any, assign() at 1024 from 256: the list kept, %llu materialised (%u)",
                      a.materialised(), chunks);
        expect(a.chunk_size() == 1024 && listed(a) && a.materialised() == chunks, line);
    }
}

/// @brief A report at current size @p cur over 256..2048 whose model memory is @p mib (MiB)
///        per size; best: the least.
sd::ChunkSizeReport report(unsigned int cur, const double (&mib)[4])
{
    sd::ChunkSizeReport rep;
    rep.current_size = cur;
    for (int k = 0; k < 4; ++k)
    {
        sd::ChunkSizeEstimate e;
        e.size  = 256U << k;
        e.bytes = mib[k] * 1048576.0;
        rep.table.push_back(e);
        rep.cur  = e.size == cur ? k : rep.cur;
        rep.best = rep.best < 0 || e.bytes < rep.table[static_cast<std::size_t>(rep.best)].bytes ? k : rep.best;
    }
    return rep;
}

/// @brief The decider's rules, one report sequence each, then consider() on a DynArray.
void run_decider()
{
    std::printf("[RechunkDecider]\n");
    const double fine[4]   = {100, 200, 400, 800}; // 256 the best by far
    const double coarse[4] = {800, 400, 200, 100}; // 2048 the best by far
    {
        // Under dry_run the array stays at 1024 and its reports say so; the decision to 256
        // counts as applied: no decision again once the cooldown has passed (ticks 3 to 20).
        sd::RechunkPolicy pol;
        pol.dry_run = true;
        sd::RechunkDecider d(pol);
        const int          key   = 0;
        int                acted = 0;
        unsigned           from  = 0;
        for (int t = 0; t <= 20; ++t)
        {
            const sd::RechunkDecider::Verdict v = d.observe(&key, t, report(1024, fine));
            acted += v.act ? 1 : 0;
            from = v.from;
        }
        expect(acted == 1 && d.events().empty() && from == 256,
               "dry_run: one decision 1024 -> 256 over 21 reports, later ones judged from 256");
    }
    {
        sd::RechunkDecider d;
        const int          key = 0;
        const bool a0 = d.observe(&key, 0, report(1024, fine)).act, a1 = d.observe(&key, 1, report(1024, fine)).act;
        const sd::RechunkDecider::Verdict v2 = d.observe(&key, 2, report(1024, fine));
        expect(!a0 && !a1 && v2.act && v2.target == 256, "stability: the third report in a row moves, to the best");
        // Now at 256, the best 512 at once: no move within the cooldown (5 ticks), then the move.
        const double to512[4] = {800, 100, 400, 800};
        bool         early    = false;
        for (int t = 3; t < 7; ++t)
        {
            early = early || d.observe(&key, t, report(256, to512)).act;
        }
        const sd::RechunkDecider::Verdict v7 = d.observe(&key, 7, report(256, to512));
        expect(!early && v7.act && v7.target == 512, "cooldown: no move within 5 ticks of the last, then the move");
        // Now at 512, the best 256 again, the size left at tick 7: held until tick 37.
        bool held = true;
        for (int t = 8; t < 37; ++t)
        {
            held = held && !d.observe(&key, t, report(512, fine)).act;
        }
        const sd::RechunkDecider::Verdict v37 = d.observe(&key, 37, report(512, fine));
        expect(held && v37.act && v37.target == 256, "anti-reversal: no move back to a size left within 30 ticks");
    }
    {
        sd::RechunkDecider d;
        const int          key      = 0;
        const double       small[4] = {95, 100, 100, 100}; // 5 % from 512: under the 15 % deadband
        const bool         moved    = d.observe(&key, 0, report(512, small)).act;
        const bool         due1 = d.due(&key, 1), due2 = d.due(&key, 2);
        (void)d.observe(&key, 2, report(512, small)); // settled again: next look 4 ticks on
        const bool due5 = d.due(&key, 5), due6 = d.due(&key, 6);
        expect(!moved && !due1 && due2 && !due5 && due6, "deadband: no move; back-off 2 then 4 ticks between analyses");
    }
    {
        sd::RechunkDecider d;
        const int          key = 0;
        // Coarsening from 256, capped at 1024: a gain of 20 % of 100 MiB clears the fining
        // gate (15 %), not three times it (45 %).
        const double mid[4] = {100, 90, 80, 70};
        bool         m      = false;
        for (int t = 0; t < 4; ++t)
        {
            m = m || d.observe(&key, t, report(256, mid)).act;
        }
        sd::RechunkDecider          d2;
        sd::RechunkDecider::Verdict v{};
        for (int t = 0; t < 3; ++t)
        {
            v = d2.observe(&key, t, report(256, coarse));
        }
        expect(!m && v.act && v.target == 1024,
               "coarsening: three times the deadband; a step capped at 4x the size (2048 -> 1024)");
    }
    {
        // consider() on a DynArray of 2^20 ints, half constant runs of 300 (uniform at 256,
        // not above), half materialised: the best is a fine size; applied, then under dry run.
        using A              = sa::zero_any::DeviceDynArray<int>;
        const std::int64_t n = std::int64_t{1} << 20;
        std::vector<int>   m(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i)
        {
            m[static_cast<std::size_t>(i)] =
                i < n / 2 ? static_cast<int>((i / 256) % 7) : static_cast<int>(i * 7919 % 1000);
        }
        sd::RechunkPolicy pol;
        pol.stability_ticks = 1;
        pol.cooldown_ticks  = 0;
        pol.min_gain_bytes  = 0;
        pol.min_gain_frac   = 0;
        for (const bool dry : {false, true})
        {
            pol.dry_run = dry;
            A    a(n, 1024);
            int* d = sd::allocate<int>(static_cast<std::size_t>(n));
            sd::copy(d, m.data(), static_cast<std::size_t>(n));
            sd::copy_range(a, 0, n, d);
            (void)a.compress();
            sd::release(d);
            const sd::ChunkSizeReport rep   = a.analyze();
            const unsigned int        best  = rep.table[static_cast<std::size_t>(rep.best)].size;
            const unsigned long long  bound = a.materialised() * 1024 / best + 1; // rechunk_to()'s upper bound
            sd::RechunkDecider        dec(pol);
            const bool                act = dec.consider(a, 0, "a");
            const unsigned int        now = a.chunk_size();
            char                      line[200];
            std::snprintf(line, sizeof line, "consider()%s: best %u, decided %d, chunk size now %u, %zu event(s)",
                          dry ? " under dry_run" : "", best, act ? 1 : 0, now, dec.events().size());
            expect(best != 1024 && act && dec.events().size() == 1 && now == (dry ? 1024U : best) && a.to_host() == m &&
                       dec.analyses() == 1,
                   line);
            if (!dry)
            {
                // The new arena from the report: the chunks materialised at the new size and an
                // eighth, not the upper bound (every new chunk inside a materialised one).
                const unsigned long long want = sd::rechunk_buffers(rep, best);
                const unsigned long long got  = a.visit([](auto& x) { return x.arena().buffers(); });
                std::snprintf(line, sizeof line, "consider(): arena of %llu buffers (report %llu, upper bound %llu)",
                              got, want, bound);
                expect(want > 0 && got == want && want < bound, line);
            }
        }
    }
}

/// @brief Ticks first..last of consider(): whether one of them decided a move.
template <typename A>
bool decides(sd::RechunkDecider& dec, A& a, int first, int last)
{
    bool decided = false;
    for (int t = first; t <= last; ++t)
    {
        decided = dec.consider(a, t, "a") || decided;
    }
    return decided;
}

/// @brief The decider's state is the array object's, not its address's: a settled array (looked
///        at again at tick 14) destroyed, then another one at the same address, which a move
///        pays for at once; the same array, refilled, waits until forget().
void run_decider_reuse()
{
    std::printf("[RechunkDecider, address reuse]\n");
    using A              = sa::zero_any::DeviceDynArray<int>;
    const std::int64_t n = std::int64_t{1} << 20;
    std::vector<int>   m(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i)
    {
        m[static_cast<std::size_t>(i)] = static_cast<int>((i / 256) % 7); // uniform at 256, not above
    }
    int* d = sd::allocate<int>(static_cast<std::size_t>(n));
    sd::copy(d, m.data(), static_cast<std::size_t>(n));
    sd::RechunkPolicy pol;
    pol.stability_ticks = 1;
    pol.cooldown_ticks  = 0;
    pol.min_gain_bytes  = 1048576.; // the zeros gain less at any size, the runs of 256 more
    pol.dry_run         = true;
    {
        sd::RechunkDecider dec(pol);
        std::optional<A>   room;
        const A* const     first        = &room.emplace(n, 1024);
        const bool         moved        = decides(dec, *room, 0, 6); // analysed at 0, 2, 6
        const long         looks        = dec.analyses();
        const auto         first_serial = room->instance_serial();
        room.reset();
        const A* const second = &room.emplace(n, 1024);
        sd::copy_range(*room, 0, n, d);
        (void)room->compress();
        expect(first == second && room->instance_serial() != first_serial,
               "a second array at the same address: another number");
        expect(!moved && looks == 3 && decides(dec, *room, 7, 9) && dec.tracked() == 1,
               "the second array starts afresh: decided before the first one's next look");
    }
    {
        sd::RechunkDecider dec(pol);
        A                  a(n, 1024);
        const bool         moved = decides(dec, a, 0, 6);
        sd::copy_range(a, 0, n, d);
        (void)a.compress();
        const bool early = decides(dec, a, 7, 9);
        dec.forget(&a);
        const std::size_t left = dec.tracked();
        expect(!moved && !early && left == 0 && decides(dec, a, 10, 12), "the same array backs off until forget()");
        const auto serial = a.instance_serial();
        a.rechunk_to(256);
        expect(a.instance_serial() == serial, "a re-chunk keeps the array's number");
    }
    sd::release(d);
}

/// @brief A DynArray(n) re-chunked while compressed, then one assign() phase over every element.
void run_full_arena()
{
    std::printf("[DynArray(n) across a re-chunk, zero_any double]\n");
    const std::int64_t n = std::int64_t{1} << 20;
    char               line[200];
    for (const unsigned int to : {256U, 1024U})
    {
        sa::zero_any::DeviceDynArray<double> a(n, 512);
        a.rechunk_to(to);
        const auto               buffers = [&] { return a.visit([](const auto& x) { return x.arena().buffers(); }); };
        const unsigned long long small   = buffers();
        std::string              what;
        try
        {
            a.visit([&](auto& x) { ramp<<<512, 256>>>(x.writer(), n); });
            a.visit([](auto& x) { x.finish(); });
        }
        catch (const std::exception& e)
        {
            what = e.what();
        }
        const std::vector<double>            got = a.to_host();
        sa::zero_any::DeviceDynArray<double> want(n, 512);
        want.visit([&](auto& x) { ramp<<<512, 256>>>(x.writer(), n); });
        want.visit([](auto& x) { x.finish(); });
        std::snprintf(line, sizeof line, "512 -> %u: %llu buffers, %llu after the whole phase: %s", to, small,
                      buffers(), what.empty() ? "no write lost" : what.c_str());
        expect(what.empty() && got == want.to_host() && small < 8 &&
                   buffers() == static_cast<unsigned long long>(n / to),
               line);
    }
    const sd::Array<double, 1024, sd::Variant::zero_any> b(n, 4, 0.0, 50000);
    const auto                                           c = sd::rechunked<256>(b, 4);
    expect(c->size() == n && c->append_capacity() == 50000 && !c->full_arena(),
           "Array(n, 4 buffers, 50000 appends): the append-buffer kept, the arena the caller's");
}

/// @brief analyze() and adapt() over chunks folded to a second value changed since, and the
///        decider on a DynArray with a gap in its sizes (the file's details).
void run_audit()
{
    std::printf("[a second value changed since the fold; a gap in the sizes]\n");
    char line[200];
    {
        constexpr std::int64_t n = 64 * 2048;
        using A                  = sa::zero_or_value::DeviceDynArray<double>;
        A a(n, 1024);
        a.set_second_value(5.0);
        sd::fill_range(a, 0, n, 5.0);
        a.compress();
        a.set_second_value(7.0);
        const sd::ChunkSizeReport rep     = a.analyze();
        bool                      counted = a.materialised() == 0;
        for (const sd::ChunkSizeEstimate& r : rep.table)
        {
            counted = counted && r.mat == (r.size == 1024 ? 0 : r.n_chunks);
        }
        const unsigned int got = a.adapt(0.0, 0.0);
        std::snprintf(line, sizeof line,
                      "chunks folded to the old second value: materialised at the other sizes, adapt() %u (1024), %llu "
                      "materialised (0)",
                      got, a.materialised());
        expect(counted && got == 1024 && a.materialised() == 0, line);
    }
    {
        constexpr std::int64_t                                 n = 64 * 4096;
        sd::DynArray<double, sd::Variant::zero_any, 256, 1024> a(n, 256);
        sd::fill_range(a, 0, n, 5.0);
        a.compress();
        sd::RechunkPolicy pol;
        pol.max_coarsen_factor    = 2;
        pol.min_gain_bytes        = 0;
        pol.min_gain_frac         = 0;
        pol.stability_ticks       = 0;
        pol.coarsen_gain_multiple = 1;
        sd::RechunkDecider d(pol);
        std::string        error;
        bool               moved = false;
        try
        {
            moved = d.consider(a, 1, "gap");
        }
        catch (const std::exception& e)
        {
            error = e.what();
        }
        std::snprintf(line, sizeof line, "sizes 256 and 1024, a cap of 2: consider() moves to %u (1024)%s%s",
                      a.chunk_size(), error.empty() ? "" : ", exception: ", error.c_str());
        expect(error.empty() && moved && a.chunk_size() == 1024, line);
    }
}

} // namespace

int main()
{
    try
    {
        for (const unsigned int start : {256U, 1024U})
        {
            run<sa::zero::DeviceDynArray<int>>("zero", start);
            run<sa::zero::DeviceDynArray<double>>("zero", start);
            run<sa::zero_or_value::DeviceDynArray<int>>("zero_or_value", start);
            run<sa::zero_or_value::DeviceDynArray<double>>("zero_or_value", start);
            run<sa::zero_any::DeviceDynArray<int>>("zero_any", start);
            run<sa::zero_any::DeviceDynArray<double>>("zero_any", start);
            run<sa::pattern::DeviceDynArray<int>>("pattern", start);
        }
        run_decider();
        run_decider_reuse();
        run_demand();
        run_full_arena();
        run_settings_kept();
        run_audit();
    }
    catch (const std::exception& e)
    {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "PASSED" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
