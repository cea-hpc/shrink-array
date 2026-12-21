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

#pragma once

/**
 * @file range_ops.h
 * @brief Bulk range operations: one decision per CHUNK instead of per element.
 *
 * @details WHY THESE EXIST
 *
 *          Every write through `arr[i] = v` builds a Proxy, arms ptr_on_array /
 *          chunk_index, runs the compression-candidacy bookkeeping and only then
 *          stores. For a bulk fill that is paid chunk_size times for a decision
 *          that is the same across the chunk: a bulk copy through these
 *          functions is about an order of magnitude faster than through the
 *          proxy (the re-chunk refill uses them).
 *
 *          Arm the chunk once with real proxy writes, write straight into its
 *          buffer, then restore the invariants the bulk write bypassed.
 *
 *          NOT MEMBER FUNCTIONS, on purpose: zero::Array does not promise
 *          std::vector's interface (no data(), no stable element address), but
 *          a caller should not care which container it holds. Free functions
 *          with a generic fallback send a std::vector to std::fill and an
 *          zero::Array to the fast path.
 *
 *          Filling a range with the compressible constant (first_value) through
 *          operator[] materialises every chunk and waits for a pass to reclaim
 *          them. Here a fully covered chunk is set constant directly: no
 *          allocation, and a materialised chunk releases its buffer at once.
 *
 * @warning Serial contract. These are bulk operations over an array the caller
 *          owns; they do not synchronise with concurrent writers or with a
 *          compression pass running on the same array. Call them from a
 *          quiescent point -- the same contract clear_core() and rechunk_to()
 *          already carry.
 */

#include <array>       // std::array (the shared edge offsets)
#include <atomic>      // std::atomic_thread_fence (the filter's second look)
#include <algorithm>   // std::min (the range clamps)
#include <cstddef>     // std::size_t, std::ptrdiff_t
#include <type_traits> // std::is_same_v, std::conditional_t
#include <memory> // std::unique_ptr, std::make_unique_for_overwrite (the span buffer of copy_range_mt / transform_range_mt)
#include <concepts> // std::convertible_to (transform_ranges_mt's contiguous sources)
#include <tuple>    // std::tuple, std::get (transform_ranges_mt: one span per source)
#include <utility>  // std::index_sequence, std::index_sequence_for (transform_ranges_mt)

#include "chunk/bit.h"                     // is_bool_like_v: bool and Bit share the bool path
#include "chunk/internal/element_access.h" // internal::as_words: Bit chunks are words of bits
#include "chunk/internal/bit_words.h" // bits::count_ones, bits::scan_words, bits::fill_bit_range(_atomic), bits::store_bit_range_atomic
#include "chunk/internal/in_t.h"                // InT<T>: the element snapshots
#include "chunk/internal/pmp_chunk.h"           // get_thr_rank_fast
#include "chunk/internal/chunk_size_policy.h"   // set_thread_chunk_size
#include "chunk/internal/conditional_counter.h" // CounterValueT
#include "chunk/config.h"                       // build_config::threaded, chunk_config
#include "chunk/internal/chunk_stats.h"         // inc_chunk_* (used directly, not via compression_manager.h)
#include "chunk/internal/chunk_traits.h" // zero / zero_or_value / is_zero_any_family_v, has_motif_state_v: the type traits below
#include "chunk/vector_range_ops.h"                    // internal::ChunkedArray + the std::vector fallback
#include "chunk/internal/write_compress_sync_policy.h" // fill_range_mt: the writer side of the Dekker handshake
#include "chunk/internal/relaxed_element.h"            // fill_range_mt: zero_any's shared elements
#include "chunk/internal/same_value.h"                 // same_value

namespace shrink_array
{
// Forward declaration: only named here, in contexts that depend on T. The
// definition (chunk/internal/compression_manager.h) comes with the _inline tails.
template <typename T, typename ChunkT>
struct CompressionManager;

// assume_drained_t / assume_drained: in vector_range_ops.h, so the tag form
// of the call compiles against std::vector too.

namespace internal
{

/**
 * @brief Can this variant be raw-filled, or must every element go through the
 *        proxy?
 *
 * @details bool only: its chunks are bit-packed. zero_or_value takes the raw paths
 *          under three conditions:
 *           - the materialised test asks written(second_index): the index-less
 *             written() is bool-only, false for every other T;
 *           - queue_for_compression() loads the second value before queueing
 *             (set_info_on_chunk): zero_or_value's candidate lists are keyed by it,
 *             and an entry in the list of T{} is drained by no pass (the
 *             teardown of a rechunk's temporary array then fails);
 *           - in counter mode (serial builds) a raw store recounts zero_or_value's
 *             two per-chunk counters (resync_counters), as zero's zero count --
 *             otherwise runs of the second value are lost to chunks
 *             compressed to the first one.
 */
template <typename T>
inline constexpr bool raw_fillable_v = !is_bool_like_v<T>;

/**
 * @brief Which chunk variant does array type @p Arr hold?
 *
 * @details Dispatch on the TYPE, never on chunk_config::use_zero /
 *          use_zero_or_value / use_zero_any: those say which variants the BUILD
 *          contains, and a build may contain several (CHUNK_VARIANT_ZERO=1 with
 *          CHUNK_VARIANT_ZERO_OR_VALUE=1): testing the flags sends a zero_or_value::Array down
 *          zero's paths and a zero::Array down zero_or_value's.
 */
template <typename Arr>
inline constexpr bool is_zero_array_v = std::is_same_v<typename Arr::ChunkType, zero::Chunk<typename Arr::value_type>>;

/// @brief True when @p Arr holds zero_or_value chunks (see is_zero_array_v: dispatch on the type).
template <typename Arr>
inline constexpr bool is_zero_or_value_array_v =
    std::is_same_v<typename Arr::ChunkType, zero_or_value::Chunk<typename Arr::value_type>>;

/// @brief True when @p Arr holds chunks of the zero_any family (chunk_traits.h).
template <typename Arr>
inline constexpr bool is_zero_any_family_array_v = is_zero_any_family_v<typename Arr::ChunkType>;

/// @brief zero_any::Array itself, not another member of its family: the arrays
///        zero_any::Chunk::fill_constant_st can serve. It reads zero_any::Proxy's
///        second-value and type tables at (array_id, chunk_index); pattern::Array
///        keeps tables of its own, where array_id means another array -- and a
///        motif chunk is no constant to switch.
template <typename Arr>
inline constexpr bool fills_constant_by_state_v =
    is_zero_any_family_array_v<Arr> && !has_motif_state_v<typename Arr::ChunkType>;

/**
 * @brief The completion rule of pattern's element path for a bulk write of [@p lo, @p hi) in
 *        the chunk starting at @p c_begin: the span writes the chunk's first element or its
 *        last one below size(). A motif is not uniform, so the uniformity filters never queue
 *        it; without this a chunk rewritten in bulk stayed materialised (audit B6). The pass
 *        scans the chunk and drops it if it is no motif. false for the other variants.
 */
template <typename Arr>
[[nodiscard]] bool completes_pattern_chunk(const Arr&   arr,
                                           std::size_t  c_begin,
                                           std::size_t  lo,
                                           std::size_t  hi,
                                           unsigned int chunk_sz) noexcept;

/** @brief zero_or_value on a non-bool T: the variant with a second value (and written(second_index)). */
template <typename Arr>
inline constexpr bool has_second_value_v =
    is_zero_or_value_array_v<Arr> && !is_bool_like_v<typename Arr::value_type>; // bool, Bit: no index

/** @brief Only zero in counter mode carries a per-chunk zero count to restore. */
template <typename Arr>
inline constexpr bool track_zeros_v = is_zero_array_v<Arr> && chunk_config::use_compression_with_counter;

/** @brief zero_or_value in counter mode carries two: first-value and second-value counts. */
template <typename Arr>
inline constexpr bool track_zero_or_value_counts_v =
    is_zero_or_value_array_v<Arr> && chunk_config::use_compression_with_counter;

/**
 * @brief Recount the per-chunk element counters after a raw store into
 *        [c_begin, c_begin + S), which bypassed them.
 *
 * @details In counter mode (use_compression_with_counter, i.e. without fast
 *          block compression -- the serial builds) the compression of a chunk
 *          is decided by counters the proxy maintains INCREMENTALLY: zero's
 *          n_val_eq_zero_, zero_or_value's n_val_eq_first_value_ and
 *          n_val_eq_second_value_. A raw store moves none of them, and nothing
 *          detects the drift: the full tests compare to chunk_size() exactly,
 *          so a chunk that is NOT all constant compresses when a count lands
 *          there, and every read then returns the constant. Recount, don't
 *          adjust (as rechunk_refill). zero_or_value's second-value count is taken
 *          against the array's second value, as zero_or_value::Proxy counts it.
 */
template <typename Arr, typename ChunkClass, typename T>
void resync_counters(Arr& arr, ChunkClass& ch, std::size_t c_begin, const T* dst, unsigned int chunk_sz)
{
    if constexpr (track_zeros_v<Arr>)
    {
        CounterValueT nz = 0;
        for (unsigned int k = 0; k < chunk_sz; ++k)
        {
            if (same_value(dst[k], static_cast<T>(ChunkClass::first_value)))
            {
                ++nz;
            }
        }
        arr.element_proxy(static_cast<Arr::IndexType>(c_begin)).resync_n_val_eq_zero(nz);
    }
    else if constexpr (track_zero_or_value_counts_v<Arr> && requires { arr.second_value(); })
    {
        const auto    sv = static_cast<T>(arr.second_value());
        CounterValueT n1 = 0;
        CounterValueT n2 = 0;
        for (unsigned int k = 0; k < chunk_sz; ++k)
        {
            if (same_value(dst[k], static_cast<T>(ChunkClass::first_value)))
            {
                ++n1;
            }
            if (same_value(dst[k], sv))
            {
                ++n2;
            }
        }
        ch.set_n_val_eq_first_value(n1);
        ch.set_n_val_eq_second_value(n2);
    }
}

/**
 * @brief Counter mode, zero_or_value and zero: fold a chunk the bulk store left uniform.
 *
 * @details In a serial build the compression of a zero_or_value chunk is the element
 *          write that brings one of its counters to S (manage_full_*): there
 *          is no pass, and queue_for_compression() does nothing. A raw store
 *          bypasses that write, so after resync_counters() a chunk whose count
 *          is S must be folded here, as that last write would have done --
 *          what packed_chunk_store() does for bit-packed chunks. Without it,
 *          every chunk a re-chunk rebuilds from second-value sources stays
 *          materialised (rechunk_refill()'s own fold-back is fast-block only).
 *          The second value is folded only when it is designated (differs from
 *          first_value).
 * @return true when the chunk was folded: its buffer is gone, the caller must
 *         not read it again.
 */
template <typename Arr, typename ChunkClass>
[[nodiscard]] bool fold_if_full(Arr& arr, ChunkClass& ch, std::size_t c_begin, unsigned int chunk_sz)
{
    if constexpr (track_zero_or_value_counts_v<Arr> && has_second_value_v<Arr> && requires { arr.second_value(); })
    {
        using IndexType = decltype(arr.size());
        using T         = Arr::value_type;
        auto proxy      = arr.element_proxy(static_cast<IndexType>(c_begin));
        // counter_says_full(): a partial last chunk folds on its elements below size().
        // There the counters also count the tail, which keeps the old constant: BOTH
        // may say full, and manage_full_*() confirms on the elements below size(). A
        // refused first constant must not hide the second.
        const bool first  = proxy.counter_says_full(ch.get_n_first_value());
        const bool second = proxy.counter_says_full(ch.get_n_second_value()) &&
                            !same_value(static_cast<T>(arr.second_value()), static_cast<T>(ChunkClass::first_value));
        if (!first && !second)
        {
            return false;
        }
        // element_proxy() leaves the proxy's second-value index unset; the
        // write path loads it first (assign_impl), and manage_full_*() pass it
        // to compress_to_constant(): a stale index points the chunk at ANOTHER value's
        // constant array, which the next write then scribbles over.
        proxy.set_info_second_value_idx();
        if constexpr (build_config::chunk_dynamic)
        {
            // The ambient geometry and allocator set the free routes by, as the
            // write path pins them (zero_or_value::Proxy::execute_simple_operation).
            shrink_array::set_thread_chunk_size(chunk_sz);
            shrink_array::set_thread_alloc_key(proxy.alloc_key());
        }
        const T* const before = ch.values_load(); // a fold moves the pointer to a constant
        if (first)
        {
            proxy.manage_full_first_value();
        }
        if (second && ch.values_load() == before)
        {
            proxy.manage_full_second_value();
        }
        return ch.values_load() != before;
    }
    else if constexpr (track_zeros_v<Arr>)
    {
        // zero: one constant, zero (resync_counters() set the count).
        (void)ch;
        return arr.element_proxy(static_cast<decltype(arr.size())>(c_begin)).fold_if_full_zero();
    }
    else
    {
        (void)arr;
        (void)ch;
        (void)c_begin;
        (void)chunk_sz;
    }
    return false;
}

/**
 * @brief The elements of the chunk starting at @p c_begin that lie below size():
 *        @p chunk_sz, less the tail past size() of an array's partial last chunk.
 * @details The count the element path's filter compares (ChunkElems::scan_count(),
 *          zero_any::Proxy::may_become_uniform) and the pass scans: the tail keeps the
 *          old constant, and a filter reading it would refuse every such chunk.
 *          The range ops clamp to size(), so a chunk they touch has c_begin < size().
 */
template <typename Arr>
[[nodiscard]] unsigned int scan_elems_from(const Arr& arr, std::size_t c_begin, unsigned int chunk_sz) noexcept
{
    const auto size = static_cast<std::size_t>(arr.size());
    return c_begin + chunk_sz <= size ? chunk_sz : static_cast<unsigned int>(size - c_begin);
}

template <typename Arr>
bool completes_pattern_chunk(const Arr&   arr,
                             std::size_t  c_begin,
                             std::size_t  lo,
                             std::size_t  hi,
                             unsigned int chunk_sz) noexcept
{
    // The motif state is pattern's: its element path queues on the completion writes
    // (pattern::Proxy::is_completion_write(), docs/algo_pattern.md section 4).
    if constexpr (has_motif_state_v<typename Arr::ChunkType>)
    {
        return lo == c_begin || hi == c_begin + scan_elems_from(arr, c_begin, chunk_sz);
    }
    else
    {
        (void)arr, (void)c_begin, (void)lo, (void)hi, (void)chunk_sz;
        return false;
    }
}

/**
 * @brief Can the chunk whose buffer is @p dst (@p chunk_sz elements below size(),
 *        scan_elems_from()) be uniform?
 * @details NECESSARY condition only -- first, middle and last element equal.
 *          A uniform chunk always passes; a chunk that fails cannot be
 *          compressed, so queueing it would only cost the next pass a full
 *          scan (and, in a parallel run, push the lists to "dangerous" and the
 *          scans onto the writers' slow path).
 */
template <typename T>
[[nodiscard]] bool may_be_uniform(const T* dst, unsigned int chunk_sz) noexcept
{
    return chunk_sz == 0 || (same_value(dst[0], dst[chunk_sz / 2]) && same_value(dst[0], dst[chunk_sz - 1]));
}

/**
 * @brief may_be_uniform() on a buffer other threads are writing (fill_range_mt).
 * @details Same three elements (of the @p chunk_sz below size()), read as relaxed
 *          atomics: other writers of the chunk store them concurrently (relaxed_element.h).
 */
template <typename T>
[[nodiscard]] bool may_be_uniform_relaxed(const T* dst, unsigned int chunk_sz) noexcept
{
    if (chunk_sz == 0)
    {
        return true;
    }
    const T v0 = load_parts_relaxed(dst);
    return same_value(v0, static_cast<T>(load_parts_relaxed(dst + (chunk_sz / 2)))) &&
           same_value(v0, static_cast<T>(load_parts_relaxed(dst + chunk_sz - 1)));
}

/**
 * @brief Store @p value into offsets [@p o_lo, @p o_hi) of a chunk buffer other
 *        threads are writing and reading (fill_range_mt, zero_any).
 * @details Only five offsets are ever read by a thread that does not own them,
 *          with n the chunk's elements below size() (@p chunk_sz, scan_elems_from()):
 *          0, 1, n-2, n-1 (the marking filter, zero_any::Proxy::may_become_uniform)
 *          and 0, n/2, n-1 (may_be_uniform_relaxed). Those are stored as
 *          relaxed atomics; the runs between them stay plain stores, so the
 *          bulk of the fill still vectorises. On a partial last chunk n is not
 *          the chunk size: the full-chunk offsets would leave the ones read plain.
 */
template <typename T>
void fill_span_relaxed_edges(T* dst, std::size_t o_lo, std::size_t o_hi, std::size_t chunk_sz, T value) noexcept
{
    // Ascending for S >= 4; for a smaller S the out-of-order or duplicate
    // entries are skipped by `edge < o`, and S - 2 wrapping for S == 1 by `edge >= o_hi`.
    const std::array<std::size_t, 5> shared = {0, 1, chunk_sz / 2, chunk_sz - 2, chunk_sz - 1};
    std::size_t                      off    = o_lo;
    for (const std::size_t edge : shared)
    {
        if (edge < off)
        {
            continue;
        }
        if (edge >= o_hi)
        {
            break;
        }
        for (; off < edge; ++off)
        {
            dst[off] = value;
        }
        store_parts_relaxed(dst + edge, value);
        off = edge + 1;
    }
    for (; off < o_hi; ++off)
    {
        dst[off] = value;
    }
}

/// @brief The one door range_ops has into zero_or_value::Array's private registry mirror.
struct RangeOpsAccess
{
    template <typename Arr>
    [[nodiscard]] static const auto* registry_mirror(const Arr& arr) noexcept
    {
        return arr.registry_mirror();
    }
};

// Defined in zero_or_value_proxy_inline.h, which this header does not include: declared
// here for the call in second_value_info(), which the module build (the whole library in one
// purview, this header ahead of that one) would otherwise not find.
template <typename Derived, typename Ptr, typename ArrayInfo>
void verify_armed_second_value_mirror(Ptr ptr, const ArrayInfo& armed);

/**
 * @brief zero_or_value (non-bool): the array's (second value, second_index, array_id),
 *        read from its registry mirror -- what operator[] arms the write
 *        proxies with -- not from the registry.
 * @details A registry lookup takes registry_mutex() shared: every caller
 *          increments the one reader count, and its cache line bounces between
 *          the cores. A rechunk's refill calls copy_range() once per NEW chunk
 *          from every thread: on a 288-core GH200 that lock was 51 % of the run
 *          at 64 threads and 70 % at 128, the dyn curves getting SLOWER past 64
 *          threads. The mirror is re-read after every registry write
 *          (sync_registry_mirror()), and the write path already trusts it; the
 *          check builds compare it with the registry, once per registry
 *          generation, as the armed proxies do.
 */
template <typename Arr>
    requires has_second_value_v<Arr>
[[nodiscard]] const auto& second_value_info(const Arr& arr) noexcept
{
    const auto& info = *RangeOpsAccess::registry_mirror(arr);
    if constexpr (build_config::any_check)
    {
        verify_armed_second_value_mirror<typename Arr::ProxyType>(arr.registry_key(), info);
    }
    return info;
}

/// @brief The array's second-value index for zero_or_value (non-bool), -1 otherwise.
///        From the registry mirror (second_value_info): no lock.
template <typename Arr>
[[nodiscard]] int second_value_index(const Arr& arr) noexcept
{
    if constexpr (has_second_value_v<Arr>)
    {
        return second_value_info(arr).second_index;
    }
    else
    {
        return -1;
    }
}

/**
 * @brief Does this chunk own a buffer the bulk store may write into?
 *
 * @details NOT `!is_first_value()`. A zero_any chunk parked on its SECOND constant is
 *          not first_value either, and its values pointer is a second-value slot,
 *          not a buffer: stores through it are lost, and the chunk keeps
 *          reading its constant.
 *          written() is each variant's own "materialised" test -- zero: not
 *          first_value; zero_any: neither constant. zero_or_value's index-less written()
 *          is bool-only (false for every other T), so it is asked with @p second_index.
 */
template <typename Arr, typename ChunkClass>
[[nodiscard]] bool materialised(const Arr& /*arr*/, const ChunkClass& ch, [[maybe_unused]] int second_index) noexcept
{
    if constexpr (has_second_value_v<Arr>)
    {
        return ch.written(second_index);
    }
    else
    {
        return ch.written();
    }
}

/**
 * @brief The constant a zero or zero_or_value chunk is compressed at, if it is: every
 *        element reads @p c, with no buffer.
 *
 * @details zero: first_value. zero_or_value (non-bool): first_value, or the array's
 *          second value (index @p second_index). Other variants: false (their
 *          whole-chunk paths are their own: fill_constant_st on zero_any::Chunk; bool
 *          and Bit element by element or word by word).
 *          A state read, as materialised(): the callers also check that no
 *          deferred write is pending on the chunk.
 * @return true and @p c set when the chunk is compressed; false otherwise.
 */
template <typename Arr, typename ChunkClass>
[[nodiscard]] bool held_constant(const Arr&                                 arr,
                                 const ChunkClass&                          ch,
                                 [[maybe_unused]] int                       second_index,
                                 [[maybe_unused]] typename Arr::value_type& c) noexcept
{
    using T = typename Arr::value_type;
    if constexpr (!raw_fillable_v<T> || is_packed_bit_v<T>)
    {
        return false;
    }
    else if constexpr (is_zero_array_v<Arr>)
    {
        c = static_cast<T>(ChunkClass::first_value);
        return ch.is_first_value();
    }
    else if constexpr (is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
    {
        if (ch.is_first_value())
        {
            c = static_cast<T>(ChunkClass::first_value);
            return true;
        }
        if (second_index >= 0 && ch.is_second_value(second_index))
        {
            c = static_cast<T>(arr.second_value());
            return true;
        }
        return false;
    }
    else
    {
        return false;
    }
}

/**
 * @brief Is this chunk compressed at @p v already -- every element reads @p v
 *        with no buffer? Then a fill of @p v over any part of it has nothing
 *        to do. See held_constant().
 */
template <typename Arr, typename ChunkClass>
[[nodiscard]] bool
holds_constant(const Arr& arr, const ChunkClass& ch, int second_index, const typename Arr::value_type& v) noexcept
{
    typename Arr::value_type c{};
    return held_constant(arr, ch, second_index, c) && same_value(v, c);
}

/**
 * @brief zero_any family: is this chunk at its own second constant, and is it
 *        @p value? Its values pointer is a second-value slot whose value is
 *        @p value -- each chunk has its own. A motif chunk (pattern::Array) is
 *        no constant, whatever its pointer: false. Other variants: false (see
 *        holds_constant()).
 */
template <typename Arr, typename ChunkClass>
[[nodiscard]] bool at_second_constant(const ChunkClass& ch, InT<typename Arr::value_type> value) noexcept
{
    using T = typename Arr::value_type;
    if constexpr (is_zero_any_family_array_v<Arr> && !is_bool_like_v<T>)
    {
        const T* const vals = ch.values_load();
        if constexpr (has_motif_state_v<ChunkClass>)
        {
            if (ChunkClass::is_motif_ptr(vals))
            {
                return false;
            }
        }
        return ch.is_second_value_ptr_of(vals) &&
               same_value(static_cast<T>(ch.second_value_from_ptr(vals)), static_cast<T>(value));
    }
    else
    {
        return false;
    }
}

/**
 * @brief Queue the chunk holding element @p index for the next compression pass.
 *
 * @details The raw stores of the bulk paths below go straight into a
 *          materialised chunk's buffer, past the write path and its marking:
 *          a chunk they leave constant would otherwise stay materialised. This
 *          does what the span's last write would have done: the flag's CAS
 *          and, the first time, one entry in the caller's candidate list; the
 *          pass drops the chunk if it is not constant. Fast-block builds,
 *          and zero_any in every build: it has no counters, its serial build
 *          compresses through the same list and pass. The serial zero / zero_or_value
 *          counters are resynced by the caller instead (fold_if_full, when
 *          present). In a serial build the proxy is armed by
 *          set_info_on_chunk(): set_array_id_ptr_is_inside_chunk() is a
 *          fast-block member.
 */
template <typename Arr>
void queue_for_compression(Arr& arr, std::size_t index)
{
    // zero_any: a candidate list in serial builds too (no counters there).
    if constexpr (chunk_config::use_fast_block_compression || is_zero_any_family_array_v<Arr>)
    {
        // zero_or_value: candidate lists are keyed by second value and exist only for
        // arrays that called set_second_value() -- skip the others, as the
        // element path's pre-check does (zero_or_value::Proxy::has_candidate_list).
        // The second value from the registry mirror, not arr.second_value(): that one is a
        // registry lookup under its shared lock, once per queued chunk (second_value_info).
        if constexpr (has_second_value_v<Arr> && requires { Arr::ProxyType::has_candidate_list(arr.second_value()); })
        {
            if (!Arr::ProxyType::has_candidate_list(second_value_info(arr).second_value))
            {
                return;
            }
        }
        auto proxy = arr.element_proxy(static_cast<decltype(arr.size())>(index));
        // Not for zero_or_value::Proxy: it also has set_array_id_ptr_is_inside_chunk() (from
        // the shared base), but that does not load the second value -- the key
        // of zero_or_value's candidate list -- and the chunk would land in the list of
        // T{}, which no pass drains. set_info_on_chunk() loads (second_value,
        // second_index, array_id) and the flag pointer.
        if constexpr (constexpr bool is_proxy2 =
                          std::is_same_v<typename Arr::ProxyType, zero_or_value::Proxy<typename Arr::value_type>>;
                      !is_proxy2 && requires { proxy.set_array_id_ptr_is_inside_chunk(); })
        {
            proxy.set_array_id_ptr_is_inside_chunk(); // zero_any::Proxy
        }
        else
        {
            proxy.set_info_on_chunk(); // zero_or_value::Proxy, zero::Proxy
        }
        proxy.queue_as_candidate();
    }
}

/**
 * @brief BitArray (T = Bit): store [@p lo, @p hi) of one chunk, bits
 *        packed 64 per word.
 *
 * @details Same shape as the byte path: real proxy writes (@p value_at) until
 *          the chunk materialises -- which allocates its buffer and registers
 *          the bookkeeping -- then the rest in one go through @p store_bits
 *          (word-wide stores, masked edges), under fill_range's serial
 *          contract. Then what the bypassed element writes would have done:
 *          the counters recounted (one popcount, serial builds), and the chunk
 *          queued if it came out uniform -- an exact word scan, not a
 *          three-element guess.
 */
template <typename Arr, typename ChunkClass, typename ValueAt, typename StoreBits>
void packed_chunk_store(Arr&         arr,
                        ChunkClass&  ch,
                        std::size_t  c_begin,
                        std::size_t  lo,
                        std::size_t  hi,
                        unsigned int chunk_sz,
                        int          second_index,
                        ValueAt&&    value_at,
                        StoreBits&&  store_bits)
{
    using IndexType = decltype(arr.size());
    std::size_t i   = lo;
    while (i < hi && !materialised(arr, ch, second_index))
    {
        arr[static_cast<IndexType>(i)] = value_at(i);
        ++i;
    }
    if (!materialised(arr, ch, second_index))
    {
        return; // the whole span was the chunk's constant
    }

    bits::WordT* const words = shrink_array::internal::as_words(ch.values_load());
    store_bits(words, i - c_begin, hi - c_begin);

    if constexpr (track_zero_or_value_counts_v<Arr>)
    {
        // Counter mode (serial builds): the element write that brings a count
        // to S compresses the chunk on the spot (manage_full_*), and there is
        // no pass to queue for -- so do what that last write would have done.
        // The counters count the whole buffer; the fold test is the element path's,
        // counter_says_full(), which folds a partial last chunk on its bits below size().
        // There both counts may say full (the tail keeps the old constant), and
        // manage_full_*() confirms on the bits below size(): a refused one must not hide
        // the other.
        const auto ones   = static_cast<CounterValueT>(bits::count_ones(words, chunk_sz));
        const auto zeroes = static_cast<CounterValueT>(static_cast<CounterValueT>(chunk_sz) - ones);
        ch.set_n_val_eq_first_value(zeroes);
        ch.set_n_val_eq_second_value(ones);
        auto       proxy  = arr.element_proxy(static_cast<IndexType>(c_begin));
        const auto before = ch.values_load(); // a fold moves the pointer to a constant
        if (proxy.counter_says_full(ones))
        {
            proxy.manage_full_second_value();
        }
        if (ch.values_load() == before && proxy.counter_says_full(zeroes))
        {
            proxy.manage_full_first_value();
        }
    }
    else if (bits::scan_words(words, scan_elems_from(arr, c_begin, chunk_sz)) != bits::Uniform::mixed)
    {
        queue_for_compression(arr, c_begin);
    }
}

} // namespace internal

// ─────────────────────────────────────────────────────────────────────────────
// Chunked-array overloads (every variant)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Bulk fill, one decision per chunk.
 *
 * @details Per chunk in the range:
 *          - fully covered and @p fill_value is the compressible constant: make the
 *            chunk constant outright. A materialised chunk releases its buffer;
 *            an already-constant one costs nothing. No allocation either way
 *            (zero; zero_any::Chunk below).
 *          - zero at first_value, zero_or_value at either of its constants, zero_any
 *            at its own second constant, and @p v that constant (whole chunk or
 *            part of it), no deferred write pending on it: nothing to do, O(1).
 *          - zero_or_value::Chunk, fully covered, @p v one of its constants: a materialised
 *            chunk releases its buffer at once (compress_to_constant, the pass's clear);
 *            one compressed at the other constant is armed, then compressed
 *            at once rather than queued.
 *          - zero_any::Chunk, fully covered, any value: the chunk takes @p v as its
 *            constant by state alone (zero_any::Chunk::fill_constant_st): a
 *            materialised chunk releases its buffer, a compressed one
 *            switches its constant in place. No buffer allocated, stored or
 *            scanned.
 *          - otherwise: arm the chunk with real proxy writes until it
 *            materialises, then store the remainder straight into its buffer
 *            and restore the zero counter the bulk store bypassed; queue the
 *            chunk for the pass if it may be uniform at a compressible value.
 *
 *          bool (one byte per element, its second-value state in the proxy)
 *          takes the per-element path throughout -- still correct, just
 *          without the speedup. See internal::raw_fillable_v. BitArray
 *          (Bit) stores 64 elements per word: internal::packed_chunk_store.
 *
 * @param arr   target array
 * @param first first index, inclusive (clamped to size())
 * @param last  last index, exclusive (clamped to size())
 * @param fill_value     value to store
 * @param drain flush the array's deferred writes first (true); pass false, or
 *              use the assume_drained tag, when the caller already did
 */
template <internal::ChunkedArray Arr, typename U>
void fill_range(Arr& arr, std::size_t first, std::size_t last, const U& fill_value, bool drain = true)
{
    using T         = Arr::value_type;
    using IndexType = decltype(arr.size());
    using ChunkType = Arr::ChunkType;

    const auto size = static_cast<std::size_t>(arr.size());
    if (first >= last || first >= size)
    {
        return;
    }
    last = std::min(last, size);

    // Drain this array's pending deferred writes FIRST: the bulk stores below
    // bypass the deferred machinery, and an op still queued on one of these
    // chunks would replay AFTER them and restore the old value. Forced: the
    // pending-ops counter can read 0 while ops are still queued, so do not
    // rely on the usual gate here.
    if (drain)
    {
        arr.flush_pending_deferred_ops(/*force=*/true);
    }

    const unsigned int chunk_sz     = arr.chunk_size();
    const InT<T>       value        = static_cast<T>(fill_value);
    const int          second_index = internal::second_value_index(arr); // zero_or_value's written(second_index)

    // Pin the ambient geometry once for the whole operation: every
    // materialisation below must size its buffer from THIS array's chunk_size,
    // not from whichever array wrote last (see Proxy::create_value).
    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(chunk_sz);
    }

    const bool value_is_first = same_value(static_cast<T>(value), static_cast<T>(ChunkType::first_value));

    // zero_or_value::Chunk: which of the array'chunk_sz constants the value is -- 0 the first, 1
    // the second (index second_index), -1 neither. A whole chunk filled with one of
    // them is compressed at once (below).
    [[maybe_unused]] int chunk2_const = -1;
    if constexpr (internal::is_zero_or_value_array_v<Arr> && internal::raw_fillable_v<T> &&
                  requires { arr.second_value(); })
    {
        if (value_is_first)
        {
            chunk2_const = 0;
        }
        else if (second_index >= 0 && same_value(static_cast<T>(value), static_cast<T>(arr.second_value())))
        {
            chunk2_const = 1;
        }
    }

    const std::size_t first_chunk = first / chunk_sz;
    const std::size_t last_chunk  = (last - 1) / chunk_sz;

    for (std::size_t ci = first_chunk; ci <= last_chunk; ++ci)
    {
        const std::size_t c_begin = ci * chunk_sz;
        const std::size_t c_end   = c_begin + chunk_sz;
        const std::size_t lo      = first > c_begin ? first : c_begin;
        const std::size_t hi      = last < c_end ? last : c_end;
        const bool        whole   = (lo == c_begin) && (hi == c_end);

        auto& ch = arr.chunk_ref(ci);

        // ── Whole chunk set to the compressible constant: no storage needed ──
        //
        // zero only, named by its chunk type (internal::is_zero_array_v), not by the
        // compress_and_release spellings it offers: zero_or_value::Chunk's compress_to_constant(int const_index,
        // int second_index) accepts (thr, n) by conversion and would take a THREAD RANK
        // as the constant to compress to, and zero has one spelling per build
        // (threaded policy: compress_and_release(thr, n); serial: compress_and_release()) -- a test
        // asking for both was false everywhere and the shortcut never ran.
        // zero_any::Chunk takes fill_constant_st below; zero_or_value::Chunk the paths below.
        if constexpr (constexpr bool can_release =
                          internal::is_zero_array_v<Arr> && internal::raw_fillable_v<T> && !is_packed_bit_v<T>;
                      can_release)
        {
            if constexpr (build_config::threaded)
            {
                static_assert(
                    requires(ChunkType& chunk, int thr, unsigned int count) { chunk.compress_and_release(thr, count); },
                    "fill_range: zero's threaded policy no longer offers compress_and_release(thr, n_elems)");
            }
            else
            {
                static_assert(
                    requires(ChunkType& chunk) { chunk.compress_and_release(); },
                    "fill_range: zero's serial policy no longer offers compress_and_release()");
            }
            if (whole && value_is_first)
            {
                if (ch.written()) // compress_and_release's precondition
                {
                    // CHUNK_STATS: a compression reached without a scan -- count
                    // its (trivially successful) attempt with it, so the
                    // attempts/compress yield stays a yield.
                    if constexpr (chunk_config::stats)
                    {
                        inc_chunk_compress_attempt<ChunkType>();
                    }
                    if constexpr (build_config::threaded)
                    {
                        ch.compress_and_release(get_thr_rank_fast(), chunk_sz); // frees the buffer, marks first value
                    }
                    else
                    {
                        ch.compress_and_release();
                    }
                }
                continue;
            }
        }

        // ── BitArray: word-wide stores ─────────────────────────────────
        if constexpr (is_packed_bit_v<T>)
        {
            // Whole chunk already at that constant: nothing to write.
            if (whole && (value_is_first ? ch.is_first_value() : ch.is_second_value()))
            {
                continue;
            }
            const auto bit = static_cast<bool>(value);
            internal::packed_chunk_store(
                arr, ch, c_begin, lo, hi, chunk_sz, second_index, [&](std::size_t) { return static_cast<T>(value); },
                [bit](bits::WordT* words, std::size_t from, std::size_t to)
                { bits::fill_bit_range(words, from, to, bit); });
        }
        // ── Variants whose second-value state lives in the proxy ─────────────
        else if constexpr (!internal::raw_fillable_v<T>)
        {
            // Already at the fill value: every write below would take the
            // proxy's early-out, so none is made (the raw path's test below).
            // The first constant only: bool has no second-value index
            // (held_constant()).
            bool at_value = value_is_first && ch.is_first_value();
            if constexpr (requires { ch.pending_any(); })
            {
                at_value = at_value && !ch.pending_any();
            }
            if (at_value)
            {
                continue;
            }
            for (std::size_t i = lo; i < hi; ++i)
            {
                arr[static_cast<IndexType>(i)] = value;
            }
        }
        else
        {
            // ── zero_any::Chunk, whole chunk: a constant, no buffer ──────────────────
            // Whatever the value and the chunk's state: a materialised chunk
            // releases its buffer, a compressed one switches its constant in
            // place (zero_any::Chunk::fill_constant_st). Nothing allocated, stored or
            // scanned; nothing queued for a pass. zero_any::Array only
            // (internal::fills_constant_by_state_v): pattern::Array takes the paths below.
            // A value outside the array's CompressOnly list is no constant it may hold:
            // the element path below materialises the chunk, as a write would.
            if constexpr (internal::fills_constant_by_state_v<Arr>)
            {
                if (whole && (value_is_first || Arr::ProxyType::allows_second_value(arr.array_id_, value)))
                {
                    ch.fill_constant_st(get_thr_rank_fast(), static_cast<int>(ci), arr.array_id_, value);
                    continue;
                }
            }

            // ── Already that constant: nothing to write ──────────────────────
            // zero at first_value, zero_or_value at either constant (whole or part of
            // the chunk). The arming loop below would walk every element of the
            // range through the proxy to find that no write materialises it.
            // Not while an op is pending on the chunk: an older op would replay
            // over the fill (the proxy's own early-out has the same condition).
            if (internal::holds_constant(arr, ch, second_index, static_cast<T>(value)) && !ch.pending_any())
            {
                continue;
            }

            // ── zero_or_value::Chunk, whole chunk, one of its constants: compressed at once ──
            // A chunk that owns a buffer releases it through the pass's own
            // clear (compress_to_constant(const_index, second_index)), as zero above: nothing stored, scanned
            // or queued. owns_live_buffer(), not written(second_index): a chunk at the
            // second-value block of an earlier second value is not a buffer. A pass
            // that still holds the chunk in its list skips it (compressed).
            if constexpr (internal::is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
            {
                if (whole && chunk2_const >= 0 && ch.owns_live_buffer())
                {
                    if constexpr (chunk_config::stats)
                    {
                        inc_chunk_compress_attempt<ChunkType>();
                    }
                    ch.compress_to_constant(chunk2_const, second_index);
                    continue;
                }
            }

            // ── Arm, then bulk-store ────────────────────────────────────────
            // Real proxy writes until the chunk materialises: that allocates the
            // buffer and registers the compression bookkeeping. If the loop
            // walks the whole range without materialising, the chunk is
            // constant and nothing is left to do. "Materialises" is written(),
            // not !is_first_value(): see internal::materialised.
            //
            // zero_any family, part of a chunk at its own second constant and
            // filled with it: every one of those writes would take the proxy's
            // early-out (handle_no_bool_assignment), so none is made. A whole
            // chunk took fill_constant_st above. Not while an op is pending, as
            // above.
            if (internal::at_second_constant<Arr>(ch, value) && !ch.pending_any())
            {
                continue;
            }
            std::size_t i = lo;
            while (i < hi && !internal::materialised(arr, ch, second_index))
            {
                arr[static_cast<IndexType>(i)] = value;
                ++i;
            }
            if (!internal::materialised(arr, ch, second_index))
            {
                continue; // still constant: the range held only that constant
            }

            T* const dst = ch.values_load();
            for (std::size_t k = i; k < hi; ++k)
            {
                dst[k - c_begin] = value;
            }

            // Restore the per-chunk counters the bulk store bypassed.
            internal::resync_counters(arr, ch, c_begin, dst, chunk_sz);
            // Serial builds: the chunk is constant now -> folded here (no pass).
            if (internal::fold_if_full(arr, ch, c_begin, chunk_sz))
            {
                continue;
            }

            // zero_or_value::Chunk, a whole chunk the arming took from its other constant to
            // this one: compressed now rather than left to a pass.
            if constexpr (internal::is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
            {
                if (whole && chunk2_const >= 0 && ch.owns_live_buffer())
                {
                    if constexpr (chunk_config::stats)
                    {
                        inc_chunk_compress_attempt<ChunkType>();
                    }
                    ch.compress_to_constant(chunk2_const, second_index);
                    continue;
                }
            }

            // The chunk may be constant now: a fill of first_value, or on
            // zero_any of any value (a uniform run is its second constant).
            bool compressible_value = value_is_first || internal::is_zero_any_family_array_v<Arr>;
            if constexpr (internal::is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
            {
                compressible_value =
                    compressible_value || same_value(static_cast<T>(value), static_cast<T>(arr.second_value()));
            }
            if (compressible_value && internal::may_be_uniform(dst, internal::scan_elems_from(arr, c_begin, chunk_sz)))
            {
                internal::queue_for_compression(arr, c_begin); // a chunk covered in part
            }
        }
    }
}

/**
 * @brief Bulk copy into [first, last) from a source iterator.
 *
 * @details Same per-chunk strategy as fill_range, minus the constant shortcut:
 *          the source values are not known to be uniform, so a chunk is set
 *          constant only when the arming loop finds every value to be the
 *          compressible constant. A zero or zero_or_value chunk compressed at c skips
 *          the source elements equal to c before arming (a span equal to c
 *          writes nothing). zero_any::Chunk, a fully covered chunk: its source
 *          span is read first (three elements, then all of it if they agree);
 *          uniform, the chunk is set to that constant by state alone, as
 *          fill_range does (no buffer); mixed, it is copied and not queued.
 *          The others queue a chunk that may be uniform for the pass.
 *
 * @param arr       target array
 * @param first     first target index, inclusive (clamped to size())
 * @param last      last target index, exclusive (clamped to size())
 * @param src_first source iterator; must not alias @p arr
 * @param drain     flush the array's deferred writes first (true); pass false,
 *                  or use the assume_drained tag, when the caller already did
 */
template <internal::ChunkedArray Arr, typename It>
void copy_range(Arr& arr, std::size_t first, std::size_t last, It src_first, bool drain = true)
{
    using T         = Arr::value_type;
    using IndexType = decltype(arr.size());

    const auto size = static_cast<std::size_t>(arr.size());
    if (first >= last || first >= size)
    {
        return;
    }
    last = std::min(last, size);

    // Drain first, forced: see fill_range.
    if (drain)
    {
        arr.flush_pending_deferred_ops(/*force=*/true);
    }

    const unsigned int chunk_sz     = arr.chunk_size();
    const int          second_index = internal::second_value_index(arr); // zero_or_value's written(second_index)

    if constexpr (build_config::chunk_dynamic)
    {
        set_thread_chunk_size(chunk_sz);
    }

    const std::size_t first_chunk = first / chunk_sz;
    const std::size_t last_chunk  = (last - 1) / chunk_sz;

    for (std::size_t ci = first_chunk; ci <= last_chunk; ++ci)
    {
        const std::size_t c_begin = ci * chunk_sz;
        const std::size_t c_end   = c_begin + chunk_sz;
        const std::size_t lo      = first > c_begin ? first : c_begin;
        const std::size_t hi      = last < c_end ? last : c_end;
        const bool        whole   = (lo == c_begin) && (hi == c_end);

        auto& ch = arr.chunk_ref(ci);

        if constexpr (is_packed_bit_v<T>)
        {
            // BitArray: the source read once per element, stored 64 at a time.
            const auto src_at = [&](std::size_t index)
            { return static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(index - first))); };
            internal::packed_chunk_store(arr, ch, c_begin, lo, hi, chunk_sz, second_index, src_at,
                                         [&](bits::WordT* words, std::size_t from, std::size_t to)
                                         {
                                             bits::store_bit_range(words, from, to, [&](std::size_t bi)
                                                                   { return static_cast<bool>(src_at(c_begin + bi)); });
                                         });
        }
        else if constexpr (!internal::raw_fillable_v<T>)
        {
            for (std::size_t i = lo; i < hi; ++i)
            {
                arr[static_cast<IndexType>(i)] = static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(i - first)));
            }
        }
        else
        {
            // ── zero_any::Chunk, whole chunk: a uniform source span is a constant ────
            // Read the span first (the three-element guess, then all of it):
            // uniform, the chunk takes its constant by state alone
            // (zero_any::Chunk::fill_constant_st: no buffer allocated, stored, scanned
            // and freed); mixed, it is copied below and stays materialised --
            // the copy is exactly the span, so the copied chunk is mixed too.
            bool span_mixed = false;
            if constexpr (internal::fills_constant_by_state_v<Arr>)
            {
                if (whole)
                {
                    const auto src_at = [&](std::size_t k)
                    { return static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(k - first))); };
                    const T v0 = src_at(lo);
                    span_mixed = !(same_value(v0, src_at(lo + chunk_sz / 2)) && same_value(v0, src_at(hi - 1)));
                    if (!span_mixed)
                    {
                        // No early exit: the guess has passed, the span is
                        // most likely uniform, and a branch-free count
                        // vectorises over a contiguous source.
                        std::size_t differ = 0;
                        for (std::size_t k = lo; k < hi; ++k)
                        {
                            differ += static_cast<std::size_t>(!same_value(src_at(k), v0));
                        }
                        span_mixed = (differ != 0);
                    }
                    // A value outside the array's CompressOnly list is no constant
                    // it may hold (as fill_range): the copy below materialises the
                    // chunk, and the pass it is queued for refuses it.
                    if (!span_mixed && (same_value(v0, static_cast<T>(Arr::ChunkType::first_value)) ||
                                        Arr::ProxyType::allows_second_value(arr.array_id_, v0)))
                    {
                        ch.fill_constant_st(get_thr_rank_fast(), static_cast<int>(ci), arr.array_id_, v0);
                        continue;
                    }
                }
            }

            std::size_t i = lo;

            // ── zero / zero_or_value compressed at c: the source elements equal to c
            // are already right. Start at the first that is not -- a plain
            // read of the source each, where the arming loop below writes
            // each through the proxy -- and nothing to do if none is.
            {
                T c{};
                if (internal::held_constant(arr, ch, second_index, c))
                {
                    while (i < hi && static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(i - first))) == c)
                    {
                        ++i;
                    }
                    if (i == hi)
                    {
                        continue;
                    }
                }
            }

            while (i < hi && !internal::materialised(arr, ch, second_index))
            {
                arr[static_cast<IndexType>(i)] = static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(i - first)));
                ++i;
            }
            if (!internal::materialised(arr, ch, second_index))
            {
                continue; // the whole span was the chunk's constant
            }

            T* const dst = ch.values_load();
            for (std::size_t k = i; k < hi; ++k)
            {
                dst[k - c_begin] = static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(k - first)));
            }

            internal::resync_counters(arr, ch, c_begin, dst, chunk_sz); // as fill_range
            if (internal::fold_if_full(arr, ch, c_begin, chunk_sz))     // serial builds: as fill_range
            {
                continue;
            }

            // The source is not known to be uniform: the pass decides -- for
            // the chunks that can be. Not a zero_any::Chunk chunk covered whole: its
            // span was read above and is mixed. A pattern chunk whose first or last
            // element the span writes: the completion rule (no motif is uniform).
            if ((!span_mixed && internal::may_be_uniform(dst, internal::scan_elems_from(arr, c_begin, chunk_sz))) ||
                internal::completes_pattern_chunk(arr, c_begin, lo, hi, chunk_sz))
            {
                internal::queue_for_compression(arr, c_begin);
            }
        }
    }
}

/// @brief fill_range() on an array whose deferred queue the caller has already
///        drained (the assume_drained tag): no flush first.
template <internal::ChunkedArray Arr, typename U>
void fill_range(Arr& arr, std::size_t first, std::size_t last, const U& value, assume_drained_t /*tag*/)
{
    fill_range(arr, first, last, value, /*drain=*/false);
}

/// @brief copy_range() on an array whose deferred queue the caller has already
///        drained (the assume_drained tag): no flush first.
template <internal::ChunkedArray Arr, typename It>
void copy_range(Arr& arr, std::size_t first, std::size_t last, It src_first, assume_drained_t /*tag*/)
{
    copy_range(arr, first, last, src_first, /*drain=*/false);
}


// ─────────────────────────────────────────────────────────────────────────────
// fill_range_mt / copy_range_mt / transform_range_mt: the parallel forms --
// one write SESSION per chunk
// ─────────────────────────────────────────────────────────────────────────────

namespace internal
{

/**
 * @brief fill_span_relaxed_edges() for values that differ: offset o gets
 *        @p at(o). Same five shared offsets stored as relaxed atomics, the
 *        runs between them plain.
 */
template <typename T, typename At>
void store_span_relaxed_edges(T* dst, std::size_t o_lo, std::size_t o_hi, std::size_t chunk_sz, At&& at) noexcept
{
    const std::array<std::size_t, 5> shared = {0, 1, chunk_sz / 2, chunk_sz - 2, chunk_sz - 1};
    std::size_t                      off    = o_lo;
    for (const std::size_t edge : shared)
    {
        if (edge < off)
        {
            continue;
        }
        if (edge >= o_hi)
        {
            break;
        }
        for (; off < edge; ++off)
        {
            dst[off] = at(off);
        }
        store_parts_relaxed(dst + edge, at(edge));
        off = edge + 1;
    }
    for (; off < o_hi; ++off)
    {
        dst[off] = at(off);
    }
}

/**
 * @brief The engine of fill_range_mt, copy_range_mt and transform_range_mt:
 *        element i of [first, last) gets @p value_at(i), with one write
 *        session per chunk span instead of one per element.
 *
 * @details Per chunk span:
 *            1. pending deferred ops on the chunk -> the span goes through the
 *               element path (it syncs foreign ops, erases/excludes own ones);
 *            2. a compressor on the chunk -> wait it out (bounded, before
 *               announcing, like the element path);
 *            3. announce this thread as a writer of the chunk (Dekker, the
 *               write side of WriteCompressSyncPolicy);
 *            4. re-check (compressor, pending ops, still materialised); any
 *               doubt -> retire and take the element path for the span;
 *            5. raw stores into the chunk's buffer;
 *            6. retire;
 *            7. queue the chunk as a compression candidate when it can be
 *               uniform (the pass drops it if it is not).
 *          Before those steps, for a span whose values are all one value v:
 *            - v is the constant a zero or zero_or_value chunk already holds, no
 *              deferred write pending on it: the span is skipped
 *              (holds_constant);
 *            - zero_any::Chunk, the span covers the whole chunk and the chunk is
 *              compressed: it switches to v in place (fill_constant_st's
 *              compressed branch) within a session -- steps 1 to 4 and 6,
 *              no buffer.
 *          Otherwise a chunk that is not materialised is first materialised
 *          through the element path, outside any session (a proxy write
 *          inside a session would re-announce and then clear this thread's
 *          writer flag).
 *          A chunk is never RELEASED here: another thread may be writing other
 *          elements of the same chunk, into that very buffer, or reading it --
 *          a compression pass frees it, after its grace period.
 *
 *          @p value_at is the CALLER's code (an iterator, a user operation):
 *          it never runs inside a session, where a read of a chunked array or
 *          a long computation would hold the compressor off, and a write
 *          through a proxy would clear this thread's writer flag. Unless
 *          @p Constant, a span's values are computed into a buffer first, and
 *          the session only stores them. Each value_at(i) is called once.
 *
 *          The queueing rule only looks at the span's own values (reading the
 *          elements other threads write is a race, except zero_any's relaxed
 *          ones): zero compresses only to first_value, zero_or_value to first_value or
 *          the array's second value, zero_any (an element type without relaxed
 *          access: the aggregates) any uniform span, whole chunk or not -- it
 *          may complete a chunk whose other elements already hold its value,
 *          and the pass drops the chunk if they do not. A fill is a uniform
 *          span of v, so the rule reduces to fill_range_mt's.
 *
 * @tparam Constant value_at returns one value for every index (fill_range_mt):
 *                  no buffer
 * @param arr       the array written
 * @param first     first index of the range
 * @param last      one past its last index
 * @param value_at  called as value_at(i), i the global index; returns a value
 *                  convertible to the element type
 */
template <bool Constant, ChunkedArray Arr, typename ValueAt>
void store_range_mt(Arr& arr, std::size_t first, std::size_t last, ValueAt&& value_at)
{
    using T         = Arr::value_type;
    using IndexType = decltype(arr.size());
    using ChunkType = Arr::ChunkType;

    const auto size = static_cast<std::size_t>(arr.size());
    if (first >= last || first >= size)
    {
        return;
    }
    last = std::min(last, size);

    constexpr bool session =
        (is_zero_any_family_array_v<Arr> || is_zero_or_value_array_v<Arr> || is_zero_array_v<Arr>) &&
        build_config::threaded && chunk_config::use_fast_block_compression && (raw_fillable_v<T> || is_packed_bit_v<T>);
    if constexpr (!session)
    {
        for (std::size_t i = first; i < last; ++i)
        {
            arr[static_cast<IndexType>(i)] = static_cast<T>(value_at(i));
        }
    }
    else
    {
        using Policy = WriteCompressSyncPolicy<typename Arr::ProxyType>;
        using Mgr    = CompressionManager<T, ChunkType>;
        // The span's values, computed before the session (not for a constant).
        // bool, not Bit, for BitArray: a Bit is a packed reference type.
        using BufValueT = std::conditional_t<is_packed_bit_v<T>, bool, T>;

        const unsigned int chunk_sz     = arr.chunk_size();
        const int          second_index = second_value_index(arr); // zero_or_value's written(second_index)
        if constexpr (build_config::chunk_dynamic)
        {
            set_thread_chunk_size(chunk_sz);
        }
        const int thr = get_thr_rank_fast();

        // One buffer per thread and element type, reused across calls: callers
        // cut a range into small spans, and an allocation per call (malloc
        // contention, zeroing a chunk's worth) costs more than the copy. Not a
        // std::vector: std::vector<bool> (BitArray) packs its bits and
        // has no data(). Not zeroed: a span writes each slot before reading it.
        BufValueT* buf = nullptr;
        if constexpr (!Constant)
        {
            thread_local std::unique_ptr<BufValueT[]> tl_buf;
            if (thread_local unsigned int tl_cap = 0; tl_cap < chunk_sz)
            {
                tl_buf = std::make_unique_for_overwrite<BufValueT[]>(chunk_sz);
                tl_cap = chunk_sz;
            }
            buf = tl_buf.get();
        }

        const std::size_t first_chunk = first / chunk_sz;
        const std::size_t last_chunk  = (last - 1) / chunk_sz;

        for (std::size_t ci = first_chunk; ci <= last_chunk; ++ci)
        {
            const std::size_t c_begin = ci * chunk_sz;
            const std::size_t c_end   = c_begin + chunk_sz;
            const std::size_t lo      = first > c_begin ? first : c_begin;
            const std::size_t hi      = last < c_end ? last : c_end;

            auto& ch = arr.chunk_ref(ci);

            // The span's values (offsets into the chunk), and whether they are
            // all one value: once, before any write -- the element path below
            // stores them too, so value_at runs once per element.
            bool      same = true;
            BufValueT v0{};
            if constexpr (Constant)
            {
                v0 = static_cast<BufValueT>(static_cast<T>(value_at(lo)));
            }
            else
            {
                // Copy, then compare: two loops the compiler vectorises (a
                // short-circuit `same && v == v0` in the copy kept both scalar).
                for (std::size_t k = lo; k < hi; ++k)
                {
                    buf[k - c_begin] = static_cast<BufValueT>(static_cast<T>(value_at(k)));
                }
                v0                  = buf[lo - c_begin];
                unsigned int differ = 0;
                for (std::size_t k = lo + 1; k < hi; ++k)
                {
                    differ |= static_cast<unsigned int>(!same_value(buf[k - c_begin], v0));
                }
                same = differ == 0;
            }
            const auto at = [&](std::size_t off) -> BufValueT
            {
                if constexpr (Constant)
                {
                    static_cast<void>(off);
                    return v0;
                }
                else
                {
                    return buf[off];
                }
            };

            // A uniform span of the constant the chunk already holds: nothing
            // to write (zero, zero_or_value; see holds_constant). Not with deferred
            // writes pending on the chunk: one of this thread's on the span
            // would replay after and win -- the element path, below, erases
            // those.
            if constexpr (!is_packed_bit_v<T>)
            {
                if (same && !ch.pending_any() && holds_constant(arr, ch, second_index, static_cast<T>(v0)))
                {
                    continue;
                }
            }

            // zero_any::Chunk, a uniform span over the whole of a compressed chunk:
            // the chunk switches its constant in place (fill_constant_st's
            // compressed branch: second-value slot, type, values pointer), no
            // buffer allocated, filled, queued and scanned again by a pass.
            // The span covers every element, so no other thread writes this
            // chunk in the phase; the session keeps a compressor off it, as
            // for a store. A materialised chunk takes the store below (its
            // buffer is freed by a pass, which waits out the readers).
            if constexpr (fills_constant_by_state_v<Arr> && raw_fillable_v<T>)
            {
                // Not to a value outside the array's CompressOnly list (as
                // fill_range): the store below materialises the chunk.
                const bool allowed = same_value(static_cast<T>(v0), static_cast<T>(ChunkType::first_value)) ||
                                     Arr::ProxyType::allows_second_value(arr.array_id_, static_cast<T>(v0));
                if (same && allowed && lo == c_begin && hi == c_end && !materialised(arr, ch, second_index) &&
                    !ch.pending_any())
                {
                    if (Mgr::must_defer_write(ch))
                    {
                        Mgr::wait_out_compressor(ch);
                    }
                    Policy::announce_write(thr, &ch);
                    const bool switched =
                        !Mgr::must_defer_write(ch) && !ch.pending_any() && !materialised(arr, ch, second_index);
                    if (switched)
                    {
                        ch.fill_constant_st(thr, static_cast<int>(ci), arr.array_id_, static_cast<T>(v0));
                    }
                    Policy::end_write(thr);
                    if (switched)
                    {
                        continue;
                    }
                }
            }

            // Materialise through the element path, outside any session.
            std::size_t i = lo;
            while (i < hi && !materialised(arr, ch, second_index))
            {
                arr[static_cast<IndexType>(i)] = static_cast<T>(at(i - c_begin));
                ++i;
            }
            if (i == hi)
            {
                continue;
            }

            bool done    = false;
            bool uniform = false;  // may the chunk be uniform? (step 7)
            if (!ch.pending_any()) // 1. deferred ops on the chunk: element path
            {
                if (Mgr::must_defer_write(ch)) // 2. a compressor on it: wait (bounded)
                {
                    Mgr::wait_out_compressor(ch);
                }

                if constexpr (chunk_config::concurrent_passes)
                {
                    Policy::announce_write(thr, &ch); // 3.
                }
                if (!Mgr::must_defer_write(ch) && !ch.pending_any() && materialised(arr, ch, second_index)) // 4.
                {
                    T* const dst = ch.values_load(); // 5.
                    if constexpr (is_packed_bit_v<T>)
                    {
                        // BitArray: other threads write the other bits of
                        // the span's edge words -- atomic updates there, a
                        // store for the words the span owns whole. false and
                        // true are both compressible.
                        if constexpr (Constant)
                        {
                            bits::fill_bit_range_atomic(as_words(dst), i - c_begin, hi - c_begin, v0);
                        }
                        else
                        {
                            bits::store_bit_range_atomic(as_words(dst), i - c_begin, hi - c_begin, at);
                        }
                        uniform = same;
                    }
                    else if constexpr (relaxed_element_stores_v<ChunkType, T>)
                    {
                        // Other writers of this chunk read some of these
                        // elements, and write the ones this span reads.
                        // The offsets shared with the other writers' filters: those of the
                        // chunk's elements below size() (a partial last chunk has fewer).
                        const unsigned int scan_n = scan_elems_from(arr, c_begin, chunk_sz);
                        if constexpr (Constant)
                        {
                            fill_span_relaxed_edges(dst, i - c_begin, hi - c_begin, scan_n, static_cast<T>(v0));
                        }
                        else
                        {
                            store_span_relaxed_edges(dst, i - c_begin, hi - c_begin, scan_n, at);
                        }
                        // Buffer pinned by the session. Two threads filling the two
                        // ends of one chunk each store, then load the other's edge:
                        // store buffering (x86-TSO and AArch64 allow it) lets BOTH
                        // read the old edge, and neither queue the chunk they left
                        // uniform. So on a "no", a seq_cst fence and a second look:
                        // with the fence on both sides, one of them sees the other's
                        // stores (formal/range_edges.c). Paid only when the first
                        // look says "no".
                        uniform = may_be_uniform_relaxed(dst, scan_n);
                        if (!uniform)
                        {
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            uniform = may_be_uniform_relaxed(dst, scan_n);
                        }
                    }
                    else
                    {
                        // One block store (a fill or a copy of the span's values).
                        if constexpr (Constant)
                        {
                            std::fill(dst + (i - c_begin), dst + (hi - c_begin), static_cast<T>(v0));
                        }
                        else
                        {
                            std::copy(buf + (i - c_begin), buf + (hi - c_begin), dst + (i - c_begin));
                        }
                        // Do not read elements this span does not own: other
                        // writers store them PLAIN here (only zero_any's are
                        // relaxed atomics), so a read is a data race. Queue on
                        // the span's values, as the element paths mark: zero
                        // compresses only to first_value, zero_or_value to first_value
                        // or the second value; zero_any aggregates (no lock-free
                        // atomic_ref) any uniform span. Not only a whole chunk:
                        // a partial span -- the ends of a range that does not
                        // fall on chunk boundaries -- may complete a chunk the
                        // rest of which already holds its value, and that chunk
                        // would stay materialised for the run (the check builds'
                        // audit counted it: "never queued for compression"). The
                        // pass scans the chunk and drops it if it is not uniform.
                        if constexpr (is_zero_array_v<Arr>)
                        {
                            uniform = same && same_value(static_cast<T>(v0), static_cast<T>(ChunkType::first_value));
                        }
                        else if constexpr (is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
                        {
                            uniform = same && (same_value(static_cast<T>(v0), static_cast<T>(ChunkType::first_value)) ||
                                               same_value(static_cast<T>(v0), static_cast<T>(arr.second_value())));
                        }
                        else
                        {
                            uniform = same;
                        }
                    }
                    done = true;
                }
                if constexpr (chunk_config::concurrent_passes)
                {
                    Policy::end_write(thr); // 6.
                }
            }

            if (!done)
            {
                for (; i < hi; ++i)
                {
                    arr[static_cast<IndexType>(i)] = static_cast<T>(at(i - c_begin));
                }
                continue; // the element path queued the chunk itself
            }

            // 7. only a chunk that can be uniform -- or, on pattern, a motif (the completion rule)
            if (uniform || completes_pattern_chunk(arr, c_begin, lo, hi, chunk_sz))
            {
                queue_for_compression(arr, c_begin);
            }
        }
    }
}

} // namespace internal

/**
 * @brief Bulk fill callable concurrently from several threads, each on its own
 *        indices: one write session per chunk instead of one per element.
 *
 * @details fill_range() writes raw into a chunk's buffer under a SERIAL
 *          contract (no concurrent writer, no compression pass). This variant
 *          keeps the per-element write path's guarantees by taking its steps
 *          once per chunk span: see internal::store_range_mt. Unlike
 *          fill_range, a chunk is never RELEASED here (a whole-chunk fill of
 *          the constant leaves it materialised and queued). A chunk already
 *          at the value is skipped (zero, zero_or_value), and on zero_any::Chunk a compressed
 *          chunk covered whole switches its constant in place, as fill_range
 *          does.
 *
 *          zero_any, zero_or_value and zero under OpenMP with fast block compression
 *          (BitArray too: one atomic update per word); elsewhere (bool,
 *          serial builds) the element loop -- correct, without the speed-up.
 *          Chunk qualifies because its zero counter does not exist with fast
 *          block compression, and the null sentinel its element path adds
 *          during the slow compression path is never reached (the flag is
 *          raised on WriteCompressSyncPolicy<Proxy<T>> but tested on
 *          WriteCompressSyncPolicy<Chunk<T>>).
 *
 * @pre   Called inside or outside a parallel region; concurrent callers write
 *        DISJOINT indices (any chunk may be shared). No rechunk_to() / resize /
 *        clear of @p arr meanwhile (the usual contract of those).
 * @param arr   target array
 * @param first first index, inclusive (clamped to size())
 * @param last  last index, exclusive (clamped to size())
 * @param fill_value     value to store
 */
template <internal::ChunkedArray Arr, typename U>
void fill_range_mt(Arr& arr, std::size_t first, std::size_t last, const U& fill_value)
{
    using T            = Arr::value_type;
    const InT<T> value = static_cast<T>(fill_value);
    internal::store_range_mt<true>(arr, first, last, [&value](std::size_t) { return static_cast<T>(value); });
}

/**
 * @brief copy_range() callable concurrently from several threads, each on its
 *        own indices: [first, last) gets [src_first, src_first + (last - first)),
 *        with one write session per chunk span.
 *
 * @details fill_range_mt's protocol (internal::store_range_mt); a span's source
 *          values are read before its session, never inside it. Same variants
 *          and builds as fill_range_mt; elsewhere the element loop.
 *
 * @pre   fill_range_mt's. The source does not alias @p arr; it may be another
 *        chunked array's const iterator (read outside the sessions), provided
 *        nothing writes that array meanwhile.
 * @param arr       target array
 * @param first     first target index, inclusive (clamped to size())
 * @param last      last target index, exclusive (clamped to size())
 * @param src_first random-access source iterator: element i reads
 *                  *(src_first + (i - first))
 */
template <internal::ChunkedArray Arr, typename It>
void copy_range_mt(Arr& arr, std::size_t first, std::size_t last, It src_first)
{
    internal::store_range_mt<false>(arr, first, last, [&src_first, first](std::size_t i)
                                    { return *(src_first + static_cast<std::ptrdiff_t>(i - first)); });
}

/**
 * @brief std::transform into a chunked array, callable concurrently from
 *        several threads, each on its own indices: element i of [first, last)
 *        gets op(*(src_first + (i - first))), with one write session per chunk
 *        span.
 *
 * @details copy_range_mt with an operation: @p op runs before the span's
 *          session, once per element, in index order within a chunk span.
 *
 * @pre   copy_range_mt's. @p op does not touch @p arr (it runs between the
 *        element writes of the span's materialisation and the session).
 * @param arr       target array
 * @param first     first target index, inclusive (clamped to size())
 * @param last      last target index, exclusive (clamped to size())
 * @param src_first random-access source iterator
 * @param op        called as op(source value); returns a value convertible to
 *                  the element type
 */
template <internal::ChunkedArray Arr, typename It, typename Op>
void transform_range_mt(Arr& arr, std::size_t first, std::size_t last, It src_first, Op&& op)
{
    internal::store_range_mt<false>(arr, first, last, [&src_first, &op, first](std::size_t i)
                                    { return op(*(src_first + static_cast<std::ptrdiff_t>(i - first))); });
}

namespace internal
{

/// @brief True for a source transform_ranges_mt() reads by blocks: a chunked
///        array or a contiguous container (std::vector, std::span, std::array)
///        whose elements are plain values (not bool, not Bit).
template <typename Src>
inline constexpr bool block_source_v =
    raw_fillable_v<typename Src::value_type> && (ChunkedArray<Src> || requires(const Src& src) {
        { src.data() } -> std::convertible_to<const typename Src::value_type*>;
    });

/// @brief What one source of transform_ranges_mt() holds on the span being
///        computed: one value (a compressed chunk), or its elements.
template <typename V>
struct SourceSpan
{
    const V* data        = nullptr; ///< the span's elements, unless is_constant
    V        constant    = V{};     ///< what every element reads, when is_constant
    bool     is_constant = false;
};

/// @brief The calling thread's buffer of source @p Slot of
///        transform_ranges_mt(), at least @p chunk_sz elements. One per
///        thread, element type and position in the call, reused across calls
///        (store_range_mt's reasons); not zeroed.
template <typename V, std::size_t Slot>
[[nodiscard]] V* source_span_buffer(unsigned int chunk_sz)
{
    thread_local std::unique_ptr<V[]> tl_buf;
    if (thread_local unsigned int tl_cap = 0; tl_cap < chunk_sz)
    {
        tl_buf = std::make_unique_for_overwrite<V[]>(chunk_sz);
        tl_cap = chunk_sz;
    }
    return tl_buf.get();
}

/// @brief Source @p Slot on [lo, hi): a chunked array is read into the
///        thread's buffer, or reported constant when the span lies in one of
///        its compressed chunks; a contiguous container is used in place.
template <std::size_t Slot, typename Src>
[[nodiscard]] SourceSpan<typename Src::value_type>
load_source_span(const Src& src, std::size_t lo, std::size_t hi, unsigned int chunk_sz)
{
    using V = Src::value_type;
    SourceSpan<V> span;
    if constexpr (ChunkedArray<Src>)
    {
        using IndexType = decltype(src.size());
        V* const buf    = source_span_buffer<V, Slot>(chunk_sz);
        span.is_constant =
            src.read_range_or_constant(static_cast<IndexType>(lo), static_cast<IndexType>(hi), buf, span.constant);
        span.data = buf;
    }
    else
    {
        span.data = src.data() + lo;
    }
    return span;
}

/// @brief Makes @p span readable element by element: a constant chunked
///        source is written out into its buffer (the span is then computed
///        with a source that is not constant).
template <std::size_t Slot, typename V>
void expand_source_span(SourceSpan<V>& span, std::size_t count, unsigned int chunk_sz)
{
    if (span.is_constant)
    {
        V* const buf = source_span_buffer<V, Slot>(chunk_sz);
        for (std::size_t k = 0; k < count; ++k)
        {
            buf[k] = span.constant;
        }
        span.data        = buf;
        span.is_constant = false;
    }
}

/// @brief transform_ranges_mt() by blocks (every source a block_source_v).
template <ChunkedArray Arr, typename Op, typename... Srcs, std::size_t... Slot>
void transform_ranges_by_blocks(Arr&        arr,
                                std::size_t first,
                                std::size_t last,
                                Op&         op,
                                std::index_sequence<Slot...> /*slots*/,
                                const Srcs&... srcs)
{
    using T                     = Arr::value_type;
    const unsigned int chunk_sz = arr.chunk_size();
    for (std::size_t lo = first; lo < last;)
    {
        const std::size_t hi = std::min(last, (lo / chunk_sz + 1) * chunk_sz);
        // The sources are read here, before any write session of the span
        // (store_range_mt's rule for the caller's code).
        if (std::tuple spans{load_source_span<Slot>(srcs, lo, hi, chunk_sz)...};
            (std::get<Slot>(spans).is_constant && ...))
        {
            // Every source compressed on this span: op once, one value. The target
            // chunk is left as it is if it holds that constant already; otherwise
            // it is materialised, filled and queued (fill_range_mt).
            const auto value = static_cast<T>(op(std::get<Slot>(spans).constant...));
            store_range_mt<true>(arr, lo, hi, [&value](std::size_t) -> const T& { return value; });
        }
        else
        {
            (expand_source_span<Slot>(std::get<Slot>(spans), hi - lo, chunk_sz), ...);
            store_range_mt<false>(arr, lo, hi, [&op, &spans, lo](std::size_t i)
                                  { return op(std::get<Slot>(spans).data[i - lo]...); });
        }
        lo = hi;
    }
}

} // namespace internal

/**
 * @brief dst[i] = op(a[i], b[i], ...) for i in [first, last), computed chunk
 *        by chunk; callable concurrently from several threads, each on its own
 *        indices.
 *
 * @details For each chunk span of @p arr the sources are read by blocks, the
 *          operation runs in a plain loop over contiguous values (one the
 *          compiler can vectorise), and the results are stored with one write
 *          session (copy_range_mt's protocol). Where every source is
 *          compressed on the span -- a chunked source whose chunk holds one
 *          value -- @p op is called once and the span is filled with its
 *          result (fill_range_mt's protocol): nothing is written when the
 *          target chunk already holds that constant; otherwise the chunk is
 *          materialised, filled and queued, and the next compression pass
 *          folds it back to the constant.
 *
 *          A source is a chunked array (any variant, any chunk size, any
 *          element type @p op accepts) or a contiguous container
 *          (std::vector, std::span, std::array); a scalar goes in @p op's
 *          capture. Sources of bool or Bit, and other containers with
 *          operator[], are read element by element.
 *
 * @pre   fill_range_mt's. Every source holds at least @p last elements, is
 *        none of @p arr, and is not written during the call (another chunked
 *        array is read as read_range() reads it). @p op does not touch
 *        @p arr; it must give the same result for the same arguments (it is
 *        called once for a span of compressed sources).
 * @param arr   target array
 * @param first first index, inclusive (clamped to size())
 * @param last  last index, exclusive (clamped to size())
 * @param op    called as op(a[i], b[i], ...), the sources in the order given;
 *              returns a value convertible to the element type
 * @param srcs  the sources, at least one
 */
template <internal::ChunkedArray Arr, typename Op, typename... Srcs>
    requires(sizeof...(Srcs) >= 1)
void transform_ranges_mt(Arr& arr, std::size_t first, std::size_t last, Op&& op, const Srcs&... srcs)
{
    using T         = Arr::value_type;
    const auto size = static_cast<std::size_t>(arr.size());
    if (first >= last || first >= size)
    {
        return;
    }
    last = std::min(last, size);
    if constexpr ((internal::block_source_v<Srcs> && ...) && internal::raw_fillable_v<T>)
    {
        internal::transform_ranges_by_blocks(arr, first, last, op, std::index_sequence_for<Srcs...>{}, srcs...);
    }
    else
    {
        internal::store_range_mt<false>(arr, first, last, [&op, &srcs...](std::size_t i)
                                        { return op(srcs[static_cast<decltype(srcs.size())>(i)]...); });
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Bulk reads, chunked half (the generic one is in vector_range_ops.h).
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief for_each_value() on a chunked array: chunk by chunk, one read section
 *        per block of elements (ArrayChunkBase::for_each_value).
 * @warning No other thread may write @p arr during the call (the iterator's
 *          contract). Callable from a parallel region on disjoint slices.
 */
template <internal::ChunkedArray Arr, typename F>
void for_each_value(const Arr& arr, std::size_t first, std::size_t last, F&& func)
{
    using IndexType = decltype(arr.size());
    const auto size = static_cast<std::size_t>(arr.size());
    last            = std::min(last, size);
    if (first >= last)
    {
        return;
    }
    arr.for_each_value(static_cast<IndexType>(first), static_cast<IndexType>(last), std::forward<F>(func));
}

/// @brief for_each_value() over every element of a chunked array.
template <internal::ChunkedArray Arr, typename F>
void for_each_value(const Arr& arr, F&& func)
{
    arr.for_each_value(std::forward<F>(func));
}

/**
 * @brief for_each_span() on a chunked array: @p func(std::span<const T>) block by
 *        block, and func(value, count) on a compressed chunk when func accepts it
 *        (ArrayChunkBase::for_each_span).
 * @warning No other thread may write @p arr during the call (the iterator's
 *          contract). Callable from a parallel region on disjoint slices.
 */
template <internal::ChunkedArray Arr, typename F>
void for_each_span(const Arr& arr, std::size_t first, std::size_t last, F&& func)
{
    using IndexType = decltype(arr.size());
    const auto size = static_cast<std::size_t>(arr.size());
    last            = std::min(last, size);
    if (first >= last)
    {
        return;
    }
    arr.for_each_span(static_cast<IndexType>(first), static_cast<IndexType>(last), std::forward<F>(func));
}

/// @brief for_each_span() over every element of a chunked array.
template <internal::ChunkedArray Arr, typename F>
void for_each_span(const Arr& arr, F&& func)
{
    arr.for_each_span(std::forward<F>(func));
}

/**
 * @brief read_range() on a chunked array: into a T*, each block is read
 *        straight into the destination (ArrayChunkBase::read_range).
 * @return @p out advanced past the last element written.
 */
template <internal::ChunkedArray Arr, typename OutIt>
OutIt read_range(const Arr& arr, std::size_t first, std::size_t last, OutIt out)
{
    using IndexType = decltype(arr.size());
    const auto size = static_cast<std::size_t>(arr.size());
    last            = std::min(last, size);
    if (first >= last)
    {
        return out;
    }
    return arr.read_range(static_cast<IndexType>(first), static_cast<IndexType>(last), out);
}

} // namespace shrink_array
