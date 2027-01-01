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
 * @file rechunk.h
 * @brief The chunk size of a device array (docs/gpu_design.md 9.3, stage 5): what it would
 *        hold at other chunk sizes (ChunkSizeAdvisor::analyze), and the copy into an array of
 *        another chunk size (rechunk_copy).
 * @details The host's chunk_size_advisor.h for the GPU arrays, exact where the host samples:
 *          the device reads every materialised chunk once.
 *          - At a finer size S / 2^l (l <= finer_levels), a window stays materialised if it
 *            lies in a materialised chunk and does not read one value the variant folds to
 *            (folds_to: any value in zero_any and pattern, T{} in zero, T{} or the second value
 *            in zero_or_value); a compressed chunk's windows are its constant, if that
 *            constant still folds -- a chunk folded to a second value or a CompressOnly value
 *            changed since counts as materialised at the other sizes, as rechunk_copy makes it.
 *          - At a coarser size S * 2^k (k <= coarser_levels), a window is constant if every
 *            chunk of it reads one foldable value, the same.
 *          - At S, the chunks that a compress() would leave materialised: a materialised chunk
 *            that reads one foldable value counts as constant. In pattern a motif chunk counts
 *            as held at S (no buffer, its motif in the table) and as materialised at the other
 *            sizes (a forecast: compress() may find motifs there too).
 *          Only the elements below size() count (the last chunk's tail is ignored). The model
 *          memory of a size: its materialised windows' buffers plus a descriptor per window
 *          (plus, at S in pattern, the motif table).
 *
 *          rechunk_copy(src, dst): dst gets src's size and elements, by copy_range from src's
 *          view: a whole window that reads one foldable value folds as it is written (no
 *          buffer), so dst comes out compressed; zero_or_value's second value is carried over;
 *          pattern runs dst.compress() for its motifs. src is left as it was: the memory peak
 *          is both arrays (an arena is freed whole, not by buffer: freeing src's chunks as the
 *          copy goes would not lower it).
 *          dst also takes src's phase demand (Array::phase_demand(), in its own chunks): its
 *          arena starts at the chunks the copy materialises, and the next phase as large as
 *          src's largest would find it short and send its writes to the append-buffer, sized
 *          from that small arena -- writes lost (kokkos_shrink_bench, windows of 3 x 10^5
 *          elements, the extras re-chunked by the advisor: "20739 writes lost").
 *
 *          A dynamic chunk size over these: chunk/device/dyn_array.h.
 */

#include <cstddef> // std::size_t
#include <cstdint> // std::int64_t
#include <memory>  // std::unique_ptr, std::make_unique (rechunked)
#include <vector>  // std::vector

#include "chunk/device/array.h"        // device::Array
#include "chunk/device/atomics.h"      // fetch_add
#include "chunk/device/backend.h"      // allocate, copy, release, zero, synchronize
#include "chunk/device/chunk_desc.h"   // ChunkDesc, Variant, folds_to, constant_of
#include "chunk/device/packed.h"       // elem_load, unit_t, Storage
#include "chunk/device/range_ops.h"    // copy_range
#include "chunk/device/view.h"         // View
#include "chunk/internal/same_value.h" // same_value

namespace shrink_array::device
{

/// @brief One candidate chunk size of ChunkSizeAdvisor::analyze().
struct ChunkSizeEstimate
{
    unsigned int size     = 0;  ///< chunk size (elements)
    std::int64_t n_chunks = 0;  ///< chunks at that size
    std::int64_t mat      = 0;  ///< of them materialised (exact)
    std::int64_t constant = 0;  ///< of them compressed (motif chunks included at the current size)
    double       bytes    = 0.; ///< model memory: buffers, descriptors (and the motif table)
    /// Whether the array can take this size: false in the rows restrict_best() refused (a
    /// DynArray's report: the sizes it is not instantiated for). RechunkDecider moves to none.
    bool allowed = true;
};

/// @brief ChunkSizeAdvisor::analyze()'s result: the candidates, ascending sizes.
struct ChunkSizeReport
{
    unsigned int                   current_size = 0;
    std::vector<ChunkSizeEstimate> table;
    int                            cur  = -1; ///< index of the current size
    int                            best = -1; ///< index of the least memory

    /// @brief Bytes the best size would save over the current one.
    [[nodiscard]] double best_gain_bytes() const noexcept
    {
        return best >= 0 && cur >= 0
                   ? table[static_cast<std::size_t>(cur)].bytes - table[static_cast<std::size_t>(best)].bytes
                   : 0.;
    }
};

namespace internal
{

/// Finer levels analyze() counts at most (S / 2^l: sub-windows of a chunk, one block each).
inline constexpr int max_finer = 4;

/// @brief For each chunk: whether it reads one foldable value (uni), that value (val), and per
///        level l in [0, finer] the windows of S / 2^l in it that stay materialised (count[l]).
template <int BLOCK, typename T, unsigned int S, Variant V>
__global__ void __launch_bounds__(BLOCK) advise_chunks(View<T, S, V>       v,
                                                       T                   second,
                                                       FoldOnly<T>         only,
                                                       int                 finer,
                                                       unsigned char*      uni,
                                                       T*                  val,
                                                       unsigned long long* count)
{
    __shared__ unsigned long long s_count[max_finer + 1];
    const int                     t  = static_cast<int>(threadIdx.x);
    const std::int64_t            nc = v.n_chunks();
    if (t <= finer)
    {
        s_count[t] = 0;
    }
    __syncthreads();
    for (std::int64_t c = blockIdx.x; c < nc; c += gridDim.x)
    {
        const ChunkDesc<T, V>& d     = v.desc[c];
        const std::int64_t     base  = c * S;
        const auto             valid = static_cast<unsigned int>(v.n - base < S ? v.n - base : S);
        if (d.buf == nullptr)
        {
            if (t == 0)
            {
                // A chunk that would not fold again: a motif chunk, or a chunk folded to a value
                // that folds no more (a second value or a CompressOnly list changed since: the
                // chunk keeps reading it, but rechunk_copy materialises it). Counted compressed
                // at every size, such chunks sent adapt() to the largest size, where every one
                // of them took a buffer.
                bool stays = !folds_to<V>(constant_of(d), second, only);
                if constexpr (V == Variant::pattern)
                {
                    stays = stays || d.motif != nullptr;
                }
                uni[c] = stays ? 0 : 1;
                val[c] = constant_of(d);
                for (int l = 1; stays && l <= finer; ++l)
                {
                    const unsigned int w = S >> l;
                    s_count[l] += (valid + w - 1) / w; // a forecast: materialised at the other sizes
                }
            }
            continue;
        }
        const unit_t<T>* const buf = d.buf;
        for (int l = 0; l <= finer; ++l)
        {
            const unsigned int w = S >> l;
            for (unsigned int lo = 0; lo < valid; lo += w)
            {
                const unsigned int hi      = lo + w < valid ? lo + w : valid;
                const T            first   = elem_load<T>(buf, lo);
                bool               differs = false;
                for (unsigned int i = lo + static_cast<unsigned int>(t); i < hi; i += BLOCK)
                {
                    differs = differs || !same_value(elem_load<T>(buf, i), first);
                }
                differs        = differs || !folds_to<V>(first, second, only);
                const bool any = __syncthreads_or(differs ? 1 : 0) != 0;
                if (t == 0)
                {
                    s_count[l] += any ? 1 : 0;
                    if (l == 0)
                    {
                        uni[c] = any ? 0 : 1;
                        val[c] = first;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (t <= finer && s_count[t] != 0)
    {
        (void)fetch_add(&count[t], s_count[t]);
    }
}

/// @brief The windows of 2^k chunks that do not read one foldable value, the same: count[0].
template <typename T>
__global__ void
advise_coarser(const unsigned char* uni, const T* val, std::int64_t nc, int k, unsigned long long* count)
{
    const std::int64_t windows = (nc + (std::int64_t{1} << k) - 1) >> k;
    unsigned long long mine    = 0;
    const std::int64_t stride  = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t g = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; g < windows; g += stride)
    {
        const std::int64_t lo   = g << k;
        const std::int64_t hi   = (g + 1) << k < nc ? (g + 1) << k : nc;
        bool               flat = uni[lo] != 0;
        for (std::int64_t c = lo + 1; flat && c < hi; ++c)
        {
            flat = uni[c] != 0 && same_value(val[c], val[lo]);
        }
        mine += flat ? 0 : 1;
    }
    if (mine != 0)
    {
        (void)fetch_add(count, mine);
    }
}

} // namespace internal

/// @brief ChunkSizeAdvisor::analyze()'s candidates: S / 2^finer_levels .. S * 2^coarser_levels,
///        none below min_size. At namespace scope: a nested struct with default member
///        initializers cannot be a default argument `= {}` inside its enclosing class (clang,
///        hipcc: "default member initializer needed within definition of enclosing class").
struct ChunkSizeAdvisorOptions
{
    int          finer_levels   = 2; ///< at most internal::max_finer
    int          coarser_levels = 2;
    unsigned int min_size       = 32; ///< the smallest chunk a device::Array has
};

/// @brief The device ChunkSizeAdvisor: an array's model memory at other chunk sizes.
struct ChunkSizeAdvisor
{
    /// @brief The candidates (ChunkSizeAdvisorOptions).
    using Options = ChunkSizeAdvisorOptions;

    /**
     * @brief The memory @p a would hold at each candidate chunk size (see the header comment),
     *        exact. Between phases, after compress() for a current size that compares with the
     *        others on the same footing. Waits. best: the least memory among the candidates.
     */
    template <typename T, unsigned int S, Variant V>
    static ChunkSizeReport analyze(const Array<T, S, V>& a, const Options& opt = {})
    {
        ChunkSizeReport rep;
        rep.current_size       = S;
        constexpr int most     = internal::max_finer;
        const int     finer    = opt.finer_levels < most ? opt.finer_levels : most;
        int           levels_f = 0;
        while (levels_f < finer && (S >> (levels_f + 1)) >= opt.min_size && (S >> (levels_f + 1)) >= 1)
        {
            ++levels_f;
        }
        const std::int64_t              n  = a.size();
        const std::int64_t              nc = a.n_chunks();
        std::vector<unsigned long long> fine(static_cast<std::size_t>(levels_f) + 1, 0);
        std::vector<unsigned long long> coarse(static_cast<std::size_t>(opt.coarser_levels) + 1, 0);
        if (nc > 0)
        {
            T second{};
            if constexpr (V == Variant::zero_or_value)
            {
                second = a.second_value();
            }
            const DeviceBuffer<unsigned char>      uni(static_cast<std::size_t>(nc));
            const DeviceBuffer<T>                  val(static_cast<std::size_t>(nc));
            const DeviceBuffer<unsigned long long> cnt(fine.size() + coarse.size());
            zero(cnt.get(), fine.size() + coarse.size());
            constexpr int block  = static_cast<int>(S < 256 ? S : 256);
            const auto    blocks = static_cast<unsigned int>(nc < 65536 ? nc : 65536);
            internal::advise_chunks<block>
                <<<blocks, block>>>(a.view(), second, a.fold_only(), levels_f, uni.get(), val.get(), cnt.get());
            for (int k = 1; k <= opt.coarser_levels; ++k)
            {
                internal::advise_coarser<<<1024, 256>>>(uni.get(), val.get(), nc, k, cnt.get() + fine.size() + k);
            }
            synchronize();
            copy(fine.data(), cnt.get(), fine.size());
            copy(coarse.data(), cnt.get() + fine.size(), coarse.size());
        }
        const double desc = static_cast<double>(sizeof(ChunkDesc<T, V>));
        auto         row  = [&](unsigned int size, unsigned long long mat, double extra)
        {
            ChunkSizeEstimate e;
            e.size     = size;
            e.n_chunks = (n + size - 1) / size;
            e.mat      = static_cast<std::int64_t>(mat);
            e.constant = e.n_chunks - e.mat;
            // Bit: a buffer of size elements is size / 8 bytes (packed.h).
            e.bytes = static_cast<double>(e.mat) * size * sizeof(unit_t<T>) / Storage<T>::per_unit +
                      static_cast<double>(e.n_chunks) * desc + extra;
            return e;
        };
        for (int l = levels_f; l >= 1; --l)
        {
            rep.table.push_back(row(S >> l, fine[static_cast<std::size_t>(l)], 0.));
        }
        double motifs = 0.;
        if constexpr (V == Variant::pattern)
        {
            motifs = static_cast<double>(a.motif_bytes());
        }
        rep.cur = static_cast<int>(rep.table.size());
        rep.table.push_back(row(S, fine[0], motifs));
        for (int k = 1; k <= opt.coarser_levels; ++k)
        {
            rep.table.push_back(row(S << k, coarse[static_cast<std::size_t>(k)], 0.));
        }
        rep.best = rep.cur;
        for (std::size_t i = 0; i < rep.table.size(); ++i)
        {
            if (rep.table[i].bytes < rep.table[static_cast<std::size_t>(rep.best)].bytes)
            {
                rep.best = static_cast<int>(i);
            }
        }
        return rep;
    }
};

/// @brief @p rep.best set again to the least memory among the rows whose size @p allowed
///        accepts (a DynArray's instantiated sizes), the current size when none is less; each
///        row's `allowed` says which.
template <typename Allowed>
void restrict_best(ChunkSizeReport& rep, Allowed&& allowed)
{
    rep.best = rep.cur;
    for (std::size_t i = 0; i < rep.table.size(); ++i)
    {
        rep.table[i].allowed = allowed(rep.table[i].size);
        if (rep.table[i].allowed && rep.table[i].bytes < rep.table[static_cast<std::size_t>(rep.best)].bytes)
        {
            rep.best = static_cast<int>(i);
        }
    }
}

/// @brief The chunk size adapt() moves to: the best row's if it saves @p min_gain_frac of the
///        current model memory and @p min_gain_bytes at least (the host RechunkPolicy's
///        deadbands), else the current size.
[[nodiscard]] inline unsigned int adapt_size(const ChunkSizeReport& rep, double min_gain_frac, double min_gain_bytes)
{
    if (rep.best < 0 || rep.cur < 0 || rep.best == rep.cur)
    {
        return rep.current_size;
    }
    const double gain = rep.best_gain_bytes();
    const double cur  = rep.table[static_cast<std::size_t>(rep.cur)].bytes;
    return gain >= min_gain_bytes && gain >= min_gain_frac * cur ? rep.table[static_cast<std::size_t>(rep.best)].size
                                                                 : rep.current_size;
}

/// @brief The first arena of a re-chunk to @p s, from @p rep measured on the array as it is:
///        the chunks materialised at @p s, with grow_arena's eighth of reserve; 0 when @p rep
///        has no row for @p s (rechunk_to() then takes its upper bound). The upper bound,
///        every chunk of the new size inside a materialised one, held the windows the move
///        folds back as free buffers that release_free() never gave back: one arena, in use
///        (kokkos_shrink_bench, GH200, zero_any: array_point 1024 -> 256, 52.6 MB reserved for
///        29.8 MB used). A copy that needs more grows the arena as any phase does.
[[nodiscard]] inline unsigned long long rechunk_buffers(const ChunkSizeReport& rep, unsigned int s)
{
    for (const ChunkSizeEstimate& e : rep.table)
    {
        if (e.size == s)
        {
            const auto m = static_cast<unsigned long long>(e.mat > 0 ? e.mat : 0);
            return m + m / 8 + 1;
        }
    }
    return 0;
}

/**
 * @brief @p dst becomes @p src at @p dst's chunk size: its size, its elements, in
 *        zero_or_value its second value, in zero_any its CompressOnly list; whole windows
 *        that read one foldable value hold no buffer (pattern: dst.compress() finds the
 *        motifs). @p src is unchanged. Between phases. Waits.
 */
template <typename T, unsigned int S, Variant V, unsigned int S2>
void rechunk_copy(const Array<T, S, V>& src, Array<T, S2, V>& dst)
{
    if constexpr (V == Variant::zero_or_value && !is_packed_bit_v<T>) // Bit: true in every array
    {
        dst.set_second_value(src.second_value());
    }
    if constexpr (V == Variant::zero_any)
    {
        dst.set_compress_only(src.compress_only_values()); // before the copy, which folds
    }
    dst.resize(0);
    dst.resize(src.size());
    if (src.size() > 0)
    {
        copy_range(dst, 0, src.size(), src.view(), 0);
    }
    if constexpr (V == Variant::pattern)
    {
        (void)dst.compress();
    }
    // src's largest phase in dst's chunks, rounded up: kept free by dst's next writer().
    const unsigned long long d = src.phase_demand();
    if (d > 0)
    {
        dst.expect_phase_demand((d * S + S2 - 1) / S2 + 1);
    }
}

/**
 * @brief A new array of chunk size @p S2 that replaces @p src in a DynArray: rechunk_copy() into
 *        it, its first arena of @p buffers buffers, in src's memory.
 * @details It takes what src promises its write phases: full_arena() (after the copy, which
 *          needs no more than the chunks it materialises: the next writer() grows the arena),
 *          and an append-buffer as large as src's at least. Without them a DynArray(n) re-chunked
 *          while it was compressed had an arena of a few buffers and 1024 appends, and its next
 *          phase lost nearly every write. Between phases. Waits.
 */
template <unsigned int S2, typename T, unsigned int S, Variant V>
[[nodiscard]] std::unique_ptr<Array<T, S2, V>> rechunked(const Array<T, S, V>& src, unsigned long long buffers)
{
    const unsigned long long fresh   = Array<T, S2, V>::default_append(src.size(), buffers);
    const unsigned long long appends = src.append_capacity() > fresh ? src.append_capacity() : fresh;
    auto                     dst     = std::make_unique<Array<T, S2, V>>(0, buffers, T{}, appends, src.memory());
    rechunk_copy(src, *dst);
    if (src.full_arena())
    {
        dst->keep_full_arena();
    }
    return dst;
}

} // namespace shrink_array::device
