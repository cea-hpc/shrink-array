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
 * @file range_ops.h
 * @brief Bulk range operations: one decision per CHUNK instead of per element.
 *
 * @details Arm the chunk once with real proxy writes, write straight into its
 *          buffer, then restore the invariants the bulk write bypassed. A chunk
 *          fully filled with the compressible constant is made constant at once.
 *
 *          Free functions, not members: zero::Array promises neither data() nor
 *          stable element addresses, and a std::vector gets the generic fallback.
 *
 * @warning Serial contract. These bulk operations do not synchronise with
 *          concurrent writers or with a compression pass on the same array.
 *          Call them from a quiescent point, as clear_core() and rechunk_to().
 */

#include <array>       // std::array (the shared edge offsets)
#include <atomic>      // std::atomic_thread_fence (the filter's second look)
#include <algorithm>   // std::min (the range clamps), std::ranges::fill
#include <cstddef>     // std::size_t, std::ptrdiff_t
#include <type_traits> // std::is_same_v, std::conditional_t
#include <memory> // std::unique_ptr, std::make_unique_for_overwrite (the span buffer of copy_range_mt / transform_range_mt)
#include <concepts> // std::convertible_to (transform_ranges_mt's contiguous sources)
#include <tuple>    // std::tuple, std::get (transform_ranges_mt: one span per source)
#include <utility>  // std::index_sequence, std::index_sequence_for (transform_ranges_mt)
#include <span>     // std::span (transform_ranges_mt: the buffer of each source)

#include "chunk/bit.h"                     // is_bool_like_v: bool and Bit share the bool path
#include "chunk/internal/exclusive_step.h" // ExclusiveStep::check_write (check builds)
#include "chunk/internal/element_access.h" // internal::as_words: Bit chunks are words of bits
#include "chunk/internal/bit_words.h" // bits::count_ones, bits::scan_words, bits::fill_bit_range(_atomic), bits::store_bit_range_atomic
#include "chunk/internal/in_t.h"                // InT<T>: the element snapshots
#include "chunk/internal/immortal.h"            // internal::reusable_thread_local (ThreadBuffer's cache)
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
#include "chunk/internal/test_hooks.h"                 // maybe_read_delay

namespace shrink_array
{
// Declared only: named here in contexts that depend on T; the definition comes with the _inline tails.
template <typename T, typename ChunkT>
struct CompressionManager;

// assume_drained_t / assume_drained: in vector_range_ops.h, for std::vector too.

namespace internal
{
// Declared only, as above (zero_or_value_proxy_inline.h): the check builds' second_value_info().
template <typename Derived, typename Ptr, typename ArrayInfo>
void verify_armed_second_value_mirror(Ptr ptr, const ArrayInfo& armed);

/**
 * @brief Can this variant be raw-filled, or must every element go through the
 *        proxy?
 *
 * @details bool and Bit are not: bool goes through the proxy, BitArray has word-wide
 *          stores of its own (packed_chunk_store()). The raw paths take zero_or_value
 *          under three conditions:
 *           - the materialised test asks written(second_index): the index-less
 *             written() is bool-only, false for every other T;
 *           - queue_for_compression() loads the second value before queueing
 *             (set_info_on_chunk): the candidate lists are keyed by it, and an
 *             entry in the list of T{} is drained by no pass;
 *           - in counter mode (serial builds) a raw store recounts the two
 *             per-chunk counters (resync_counters).
 */
template <typename T>
inline constexpr bool raw_fillable_v = !is_bool_like_v<T>;

/**
 * @brief Which chunk variant does array type @p Arr hold?
 *
 * @details Dispatch on the TYPE, never on chunk_config::use_zero /
 *          use_zero_or_value / use_zero_any: those say which variants the BUILD
 *          contains, and it may contain several.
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
 * @brief pattern's completion rule for a bulk write of [@p lo, @p hi) in the chunk
 *        starting at @p c_begin: the span writes the chunk's first element or its
 *        last one below size(). A motif is not uniform, so the uniformity filters
 *        never queue it; the pass drops the chunk if it is no motif. false for the
 *        other variants.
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
 * @details In counter mode (no fast block compression: the serial builds) a
 *          chunk is compressed on counters the proxy maintains incrementally. A
 *          raw store moves none, undetected: a chunk that is not all constant
 *          would compress. Recount, don't adjust. zero_or_value's second-value
 *          count is taken against the array's second value.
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
 * @details In a serial build a chunk is compressed by the element write that
 *          brings a counter to S (manage_full_*): there is no pass. After a raw
 *          store and resync_counters(), do here what that last write would have
 *          done. The second value is folded only when it differs from first_value.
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
        // The counters also count the tail, which keeps the old constant, so BOTH may
        // say full; manage_full_*() confirms. A refused first constant must not hide
        // the second.
        const bool first  = proxy.counter_says_full(ch.get_n_first_value());
        const bool second = proxy.counter_says_full(ch.get_n_second_value()) &&
                            !same_value(static_cast<T>(arr.second_value()), static_cast<T>(ChunkClass::first_value));
        if (!first && !second)
        {
            return false;
        }
        // element_proxy() leaves the second-value index unset; load it before
        // manage_full_*() pass it to compress_to_constant(): a stale index points
        // the chunk at ANOTHER value's constant array, which is then scribbled over.
        proxy.set_info_second_value_idx();
        if constexpr (build_config::chunk_dynamic)
        {
            // The fold's release routes by the ambient geometry and allocator: pin them.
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
 * @details What the element path's filter and the pass count: the tail keeps the
 *          old constant, and a filter reading it would refuse every such chunk.
 *          A chunk the range ops touch has c_begin < size().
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
 * @details NECESSARY condition only -- first, middle and last element equal. A
 *          chunk that fails cannot be compressed: queueing it would only cost the
 *          next pass a full scan.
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
 *          0, 1, n-2, n-1 (zero_any::Proxy::may_become_uniform) and 0, n/2, n-1
 *          (may_be_uniform_relaxed). Those are stored as relaxed atomics; the runs
 *          between them stay plain stores, so the fill still vectorises.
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
 *        read from its registry mirror, which arms operator[]'s write proxies too.
 * @details Not from the registry: a lookup takes registry_mutex() shared, whose
 *          reader count bounces between the cores, once per chunk span of every
 *          thread. The mirror is re-read after every registry write
 *          (sync_registry_mirror()); the check builds compare the two.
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
 * @details NOT `!is_first_value()`: a zero_any chunk on its SECOND constant is not
 *          first_value either, and its values pointer is a second-value slot, not a
 *          buffer: stores through it are lost. written() is each variant's own
 *          "materialised" test; zero_or_value's index-less written() is bool-only,
 *          so it is asked with @p second_index.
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
 * @brief Real proxy writes from @p lo while the chunk has no buffer of its own:
 *        the write that materialises it allocates the buffer and registers the
 *        bookkeeping (written(), see materialised()).
 * @param arr          the array written
 * @param ch           its chunk holding [@p lo, @p hi)
 * @param second_index zero_or_value's written(second_index), see second_value_index()
 * @param lo           first index, inclusive
 * @param hi           last index, exclusive
 * @param value_at     the value of index i, as the caller stores it
 * @return the first index not written; @p hi when the whole span went through
 *         the proxy, the chunk then possibly still constant
 */
template <typename Arr, typename ChunkClass, typename ValueAt>
[[nodiscard]] std::size_t arm_until_materialised(Arr&              arr,
                                                 const ChunkClass& ch,
                                                 int               second_index,
                                                 std::size_t       lo,
                                                 std::size_t       hi,
                                                 ValueAt&&         value_at)
{
    using IndexType = decltype(arr.size());
    std::size_t i   = lo;
    while (i < hi && !materialised(arr, ch, second_index))
    {
        arr[static_cast<IndexType>(i)] = value_at(i);
        ++i;
    }
    return i;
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
 * @brief Is this chunk compressed to a second constant equal to @p value?
 *
 * @details zero_or_value: at the array's second value (@p second_index), and @p value
 *          is it. zero_any family: its values pointer is a second-value slot,
 *          and the slot's value is @p value -- each chunk has its own. A motif
 *          chunk (pattern::Array) is no constant, whatever its pointer: false.
 *          zero, bool, Bit: always false.
 */
template <typename Arr, typename ChunkClass>
[[nodiscard]] bool at_second_constant(const Arr&                    arr,
                                      const ChunkClass&             ch,
                                      [[maybe_unused]] int          second_index,
                                      InT<typename Arr::value_type> value) noexcept
{
    using T = Arr::value_type;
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
    else if constexpr (has_second_value_v<Arr>)
    {
        return ch.is_second_value(second_index) &&
               same_value(static_cast<T>(value), static_cast<T>(arr.second_value()));
    }
    else
    {
        return false;
    }
}

/**
 * @brief Queue the chunk holding element @p index for the next compression pass.
 *
 * @details The raw stores bypass the write path's marking, so do what the span's
 *          last write would have done: the flag's CAS and, the first time, one
 *          entry in the caller's candidate list; the pass drops the chunk if it
 *          is not constant. Fast-block builds, and zero_any in every build (it has
 *          no counters). Serial zero / zero_or_value callers resync the counters
 *          instead (fold_if_full). A serial proxy is armed by set_info_on_chunk():
 *          set_array_id_ptr_is_inside_chunk() is a fast-block member.
 */
template <typename Arr>
void queue_for_compression(Arr& arr, std::size_t index)
{
    // zero_any: a candidate list in serial builds too (no counters there).
    if constexpr (chunk_config::use_fast_block_compression || is_zero_any_family_array_v<Arr>)
    {
        // zero_or_value: candidate lists are keyed by second value and exist only for
        // arrays that called set_second_value() -- skip the others
        // (zero_or_value::Proxy::has_candidate_list). The second value comes from the
        // registry mirror, without the registry's lock (second_value_info).
        if constexpr (has_second_value_v<Arr> && requires { Arr::ProxyType::has_candidate_list(arr.second_value()); })
        {
            if (!Arr::ProxyType::has_candidate_list(second_value_info(arr).second_value))
            {
                return;
            }
        }
        auto proxy = arr.element_proxy(static_cast<decltype(arr.size())>(index));
        // Not for zero_or_value::Proxy: its set_array_id_ptr_is_inside_chunk() does not
        // load the second value, the key of its candidate list, and no pass drains the
        // list of T{}. set_info_on_chunk() loads it.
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
 * @details Same shape as the byte path: real proxy writes (@p value_at) until the
 *          chunk materialises, then the rest in one go through @p store_bits, under
 *          fill_range's serial contract. Then the counters recounted (serial
 *          builds) and the chunk queued if it came out uniform (exact word scan).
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
    using IndexType     = decltype(arr.size());
    const std::size_t i = arm_until_materialised(arr, ch, second_index, lo, hi, value_at);
    if (!materialised(arr, ch, second_index))
    {
        return; // the whole span was the chunk's constant
    }

    bits::WordT* const words = shrink_array::internal::as_words(ch.values_load());
    store_bits(words, i - c_begin, hi - c_begin);

    if constexpr (track_zero_or_value_counts_v<Arr>)
    {
        // Serial builds: no pass to queue for, so fold as the last element write
        // would have (counter_says_full()). On a partial last chunk both counts may
        // say full; manage_full_*() confirms, and a refused one must not hide the other.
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

/// @brief One chunk's share [lo, hi) of a serial range op, and what the walk
///        read once for the whole range.
struct ChunkSpan
{
    std::size_t  c_begin;      ///< the chunk's first index
    std::size_t  lo;           ///< first index of the span, inclusive
    std::size_t  hi;           ///< last index of the span, exclusive
    unsigned int chunk_sz;     ///< the array's chunk size
    int          second_index; ///< zero_or_value's written(second_index), see second_value_index()

    /// @brief The span covers the whole chunk.
    [[nodiscard]] bool whole() const noexcept
    {
        return lo == c_begin && hi == c_begin + chunk_sz;
    }
};

/**
 * @brief The walk of fill_range() and copy_range(): @p per_chunk(chunk, span)
 *        for each chunk [@p first, @p last) touches, in order.
 *
 * @details Before the walk:
 *          - the range clamped to size(); an empty one walks nothing;
 *          - with @p drain, the deferred writes flushed FIRST: an op still queued
 *            would replay AFTER the bulk stores and restore the old value. Forced:
 *            the pending-ops counter can read 0 while ops are still queued;
 *          - the ambient geometry pinned (pin_alloc_geometry()): every
 *            materialisation below must size and route its buffer by THIS array.
 *          @p per_chunk returns to go on with the next chunk.
 * @param arr       the array written
 * @param first     first index, inclusive (clamped to size())
 * @param last      last index, exclusive (clamped to size())
 * @param drain     flush the array's deferred writes first
 * @param per_chunk called as per_chunk(chunk, span)
 */
template <typename Arr, typename PerChunk>
void for_each_chunk_span(Arr& arr, std::size_t first, std::size_t last, bool drain, PerChunk&& per_chunk)
{
    const auto size = static_cast<std::size_t>(arr.size());
    if (first >= last || first >= size)
    {
        return;
    }
    last = std::min(last, size);

    if (drain)
    {
        arr.flush_deferred_ops_of_array();
    }

    const unsigned int chunk_sz     = arr.chunk_size();
    const int          second_index = second_value_index(arr); // after the drain
    arr.pin_alloc_geometry();

    const std::size_t first_chunk = first / chunk_sz;
    const std::size_t last_chunk  = (last - 1) / chunk_sz;
    for (std::size_t ci = first_chunk; ci <= last_chunk; ++ci)
    {
        const std::size_t c_begin = ci * chunk_sz;
        const std::size_t c_end   = c_begin + chunk_sz;
        per_chunk(arr.chunk_ref(ci), ChunkSpan{c_begin, first > c_begin ? first : c_begin, last < c_end ? last : c_end,
                                               chunk_sz, second_index});
    }
}

/**
 * @brief The raw path of fill_range() / copy_range() on one span: arm, then
 *        bulk-store.
 *
 * @details Real proxy writes until the chunk materialises
 *          (arm_until_materialised()); if it never does, the span held only the
 *          chunk's constant and nothing is left. Then the rest of the span stored
 *          straight into the buffer, the per-chunk counters the bulk store
 *          bypassed restored and, in serial builds, a chunk now constant folded
 *          here (no pass).
 * @param arr      the array written
 * @param ch       the span's chunk
 * @param s        the span
 * @param value_at the value of index i
 * @return the chunk's buffer, for the caller's compression decision; nullptr
 *         when none is left to take (never materialised, or folded)
 */
template <typename Arr, typename ChunkClass, typename ValueAt>
[[nodiscard]] auto arm_then_store(Arr& arr, ChunkClass& ch, const ChunkSpan& s, ValueAt&& value_at)
    -> decltype(ch.values_load())
{
    const std::size_t i = arm_until_materialised(arr, ch, s.second_index, s.lo, s.hi, value_at);
    if (!materialised(arr, ch, s.second_index))
    {
        return nullptr;
    }

    auto* const dst = ch.values_load();
    for (std::size_t k = i; k < s.hi; ++k)
    {
        dst[k - s.c_begin] = value_at(k);
    }

    resync_counters(arr, ch, s.c_begin, dst, s.chunk_sz);
    if (fold_if_full(arr, ch, s.c_begin, s.chunk_sz))
    {
        return nullptr;
    }
    return dst;
}

} // namespace internal

// Chunked-array overloads (every variant)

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

    const InT<T> value          = static_cast<T>(fill_value);
    const bool   value_is_first = same_value(static_cast<T>(value), static_cast<T>(ChunkType::first_value));

    // zero_or_value::Chunk: which of the array's constants the value is -- 0 the
    // first, 1 the second, -1 neither. A whole chunk filled with one of them is
    // compressed at once: through the pass's own clear, nothing scanned or queued.
    [[maybe_unused]] const auto compress_at_once = [&](auto& ch, const internal::ChunkSpan& s)
    {
        if constexpr (internal::is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
        {
            int constant = -1;
            if (value_is_first)
            {
                constant = 0;
            }
            else if (s.second_index >= 0 && same_value(static_cast<T>(value), static_cast<T>(arr.second_value())))
            {
                constant = 1;
            }
            // owns_live_buffer(), not written(second_index): a chunk at the second-value
            // block of an earlier second value is not a buffer. A pass that still holds
            // the chunk in its list skips it (compressed).
            if (s.whole() && constant >= 0 && ch.owns_live_buffer())
            {
                if constexpr (chunk_config::stats)
                {
                    inc_chunk_compress_attempt<ChunkType>();
                }
                ch.compress_to_constant(constant, s.second_index);
                return true;
            }
        }
        return false;
    };

    internal::for_each_chunk_span(
        arr, first, last, drain,
        [&](auto& ch, const internal::ChunkSpan& s)
        {
            // ── Whole chunk set to the compressible constant: no storage needed ──
            //
            // zero only: zero_any's compress_to_constant also takes the compression
            // state, which this loop must not synthesise. Dispatch on the chunk type, not
            // on a signature: zero_or_value's compress_to_constant(const_index, second_index)
            // would accept (thr, n) by conversion.
            if constexpr (internal::is_zero_array_v<Arr>)
            {
                if (s.whole() && value_is_first)
                {
                    if (ch.written()) // compress_and_release's precondition
                    {
                        // CHUNK_STATS: no scan, yet count the attempt, so attempts/compress stays a yield.
                        if constexpr (chunk_config::stats)
                        {
                            inc_chunk_compress_attempt<ChunkType>();
                        }
                        if constexpr (build_config::threaded)
                        {
                            ch.compress_and_release(get_thr_rank_fast(),
                                                    s.chunk_sz); // frees the buffer, marks first value
                        }
                        else
                        {
                            ch.compress_and_release();
                        }
                    }
                    return;
                }
            }

            // ── BitArray: word-wide stores ─────────────────────────────────
            if constexpr (is_packed_bit_v<T>)
            {
                // Whole chunk already at that constant: nothing to write.
                if (s.whole() && (value_is_first ? ch.is_first_value() : ch.is_second_value()))
                {
                    return;
                }
                const auto bit = static_cast<bool>(value);
                internal::packed_chunk_store(
                    arr, ch, s.c_begin, s.lo, s.hi, s.chunk_sz, s.second_index, [&](std::size_t)
                    { return static_cast<T>(value); }, [bit](bits::WordT* words, std::size_t from, std::size_t to)
                    { bits::fill_bit_range(words, from, to, bit); });
            }
            // ── bool: element by element, through the proxy ──────────────────────
            else if constexpr (!internal::raw_fillable_v<T>)
            {
                // Already at the fill value: every write below would early-out (as in the raw path).
                bool at_value =
                    value_is_first ? ch.is_first_value() : internal::at_second_constant(arr, ch, s.second_index, value);
                if constexpr (requires { ch.pending_any(); })
                {
                    at_value = at_value && !ch.pending_any();
                }
                if (at_value)
                {
                    return;
                }
                for (std::size_t i = s.lo; i < s.hi; ++i)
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
                    if (s.whole() && (value_is_first || Arr::ProxyType::allows_second_value(arr.array_id_, value)))
                    {
                        // False: no identifier left for this value. The paths below store it.
                        if (ch.fill_constant_st(get_thr_rank_fast(), static_cast<int>(s.c_begin / s.chunk_sz),
                                                arr.array_id_, value))
                        {
                            return;
                        }
                    }
                }

                // Already at the fill value: every write would take the proxy's early-out,
                // so none is made. Not while an op is pending: it would replay over the fill.
                if (const bool at_value = value_is_first ? ch.is_first_value()
                                                         : internal::at_second_constant(arr, ch, s.second_index, value);
                    at_value && !ch.pending_any())
                {
                    return;
                }
                if (compress_at_once(ch, s))
                {
                    return;
                }

                // ── Arm, then bulk-store (internal::arm_then_store) ─────────────
                T* const dst = internal::arm_then_store(arr, ch, s, [&](std::size_t) { return value; });
                // A whole chunk the arming took from its other constant to this one:
                // compressed now rather than left to a pass.
                if (dst == nullptr || compress_at_once(ch, s))
                {
                    return;
                }

                // The chunk may be constant now: first_value, or on zero_any any value.
                bool compressible_value = value_is_first || internal::is_zero_any_family_array_v<Arr>;
                if constexpr (internal::is_zero_or_value_array_v<Arr> && requires { arr.second_value(); })
                {
                    compressible_value =
                        compressible_value || same_value(static_cast<T>(value), static_cast<T>(arr.second_value()));
                }
                if (compressible_value &&
                    internal::may_be_uniform(dst, internal::scan_elems_from(arr, s.c_begin, s.chunk_sz)))
                {
                    internal::queue_for_compression(arr, s.c_begin);
                }
            }
        });
}

/**
 * @brief Bulk copy into [first, last) from a source iterator.
 *
 * @details Same per-chunk strategy as fill_range, without the constant shortcut:
 *          a chunk is set constant only when the arming loop finds every value to
 *          be the compressible constant.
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

    // The source value of target index @p index.
    const auto src_at = [&](std::size_t index)
    { return static_cast<T>(*(src_first + static_cast<std::ptrdiff_t>(index - first))); };

    internal::for_each_chunk_span(
        arr, first, last, drain,
        [&](auto& ch, const internal::ChunkSpan& s)
        {
            if constexpr (is_packed_bit_v<T>)
            {
                // BitArray: the source read once per element, stored 64 at a time.
                const std::size_t c_begin = s.c_begin;
                internal::packed_chunk_store(
                    arr, ch, c_begin, s.lo, s.hi, s.chunk_sz, s.second_index, src_at,
                    [&](bits::WordT* words, std::size_t from, std::size_t to)
                    {
                        bits::store_bit_range(words, from, to,
                                              [&](std::size_t bi) { return static_cast<bool>(src_at(c_begin + bi)); });
                    });
            }
            else if constexpr (!internal::raw_fillable_v<T>)
            {
                for (std::size_t i = s.lo; i < s.hi; ++i)
                {
                    arr[static_cast<IndexType>(i)] = src_at(i);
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
                    if (s.whole())
                    {
                        const T v0 = src_at(s.lo);
                        span_mixed =
                            !(same_value(v0, src_at(s.lo + s.chunk_sz / 2)) && same_value(v0, src_at(s.hi - 1)));
                        if (!span_mixed)
                        {
                            // No early exit: the guess has passed, the span is
                            // most likely uniform, and a branch-free count
                            // vectorises over a contiguous source.
                            std::size_t differ = 0;
                            for (std::size_t k = s.lo; k < s.hi; ++k)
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
                            // False: no identifier left for this value. The copy below stores it.
                            if (ch.fill_constant_st(get_thr_rank_fast(), static_cast<int>(s.c_begin / s.chunk_sz),
                                                    arr.array_id_, v0))
                            {
                                return;
                            }
                        }
                    }
                }

                // ── zero / zero_or_value compressed at c: the source elements equal to c
                // are already right. Start at the first that is not -- a plain
                // read of the source each, where the arming would write each
                // through the proxy -- and nothing to do if none is. same_value(),
                // not ==: a -0.0 is no +0.0. Not while an op is pending (as fill_range).
                internal::ChunkSpan rest = s;
                if (T c{}; !ch.pending_any() && internal::held_constant(arr, ch, s.second_index, c))
                {
                    while (rest.lo < rest.hi && same_value(src_at(rest.lo), c))
                    {
                        ++rest.lo;
                    }
                    if (rest.lo == rest.hi)
                    {
                        return;
                    }
                }

                T* const dst = internal::arm_then_store(arr, ch, rest, src_at);
                if (dst == nullptr)
                {
                    return;
                }

                // Not known to be uniform: the pass decides, for the chunks that can be.
                // Not a zero_any::Chunk chunk covered whole: its span was read above and is mixed.
                if ((!span_mixed &&
                     internal::may_be_uniform(dst, internal::scan_elems_from(arr, s.c_begin, s.chunk_sz))) ||
                    internal::completes_pattern_chunk(arr, s.c_begin, s.lo, s.hi, s.chunk_sz))
                {
                    internal::queue_for_compression(arr, s.c_begin);
                }
            }
        });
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
// fill_range_mt / copy_range_mt / transform_range_mt: one write SESSION per chunk
// ─────────────────────────────────────────────────────────────────────────────

namespace internal
{

/// @brief A buffer of the calling thread, for the life of the object: one per thread,
///        element type and @p Slot, reused across calls, not zeroed. Asked for again while
///        lent (the caller's operation makes a range call of its own), a buffer of its own.
template <typename V, std::size_t Slot>
class ThreadBuffer
{
  public:
    /// @param size elements; 0: no buffer, data() is null
    explicit ThreadBuffer(unsigned int size);
    ~ThreadBuffer()
    {
        if (cache_ != nullptr)
        {
            cache_->lent = false;
        }
    }
    ThreadBuffer(const ThreadBuffer&)            = delete ("a loan of the thread's buffer, given back once");
    ThreadBuffer& operator=(const ThreadBuffer&) = delete ("a loan of the thread's buffer, given back once");
    ThreadBuffer(ThreadBuffer&&)                 = delete ("a loan of the thread's buffer, given back once");
    ThreadBuffer& operator=(ThreadBuffer&&)      = delete ("a loan of the thread's buffer, given back once");

    [[nodiscard]] V* data() const noexcept
    {
        return data_;
    }

  private:
    struct Cache
    {
        std::unique_ptr<V[]> values;
        unsigned int         capacity = 0;
        bool                 lent     = false;
    };
    Cache*               cache_ = nullptr; ///< the thread's, when this object holds it
    std::unique_ptr<V[]> own_;             ///< otherwise
    V*                   data_ = nullptr;
};

template <typename V, std::size_t Slot>
ThreadBuffer<V, Slot>::ThreadBuffer(unsigned int size)
{
    if (size == 0)
    {
        return;
    }
    // Still usable from a static destructor: see internal::reusable_thread_local().
    Cache& cache = internal::reusable_thread_local<Cache, ThreadBuffer>();
    if (cache.lent) [[unlikely]]
    {
        own_  = std::make_unique_for_overwrite<V[]>(size);
        data_ = own_.get();
        return;
    }
    if (cache.capacity < size)
    {
        cache.values   = std::make_unique_for_overwrite<V[]>(size);
        cache.capacity = size;
    }
    cache.lent = true;
    cache_     = &cache;
    data_      = cache.values.get();
}

/// @brief ThreadBuffer's Slot of store_range_mt(); 0, 1, ... are the sources of
///        transform_ranges_mt().
inline constexpr std::size_t store_slot = static_cast<std::size_t>(-1);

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
 *            1. pending deferred ops on the chunk -> element path for the span;
 *            2. a compressor on the chunk -> wait it out (bounded, before
 *               announcing, like the element path);
 *            3. announce this thread as a writer of the chunk (Dekker, the write
 *               side of WriteCompressSyncPolicy);
 *            4. re-check (compressor, pending ops, still materialised); any
 *               doubt -> retire and take the element path;
 *            5. raw stores into the chunk's buffer;
 *            6. retire;
 *            7. queue the chunk as a compression candidate when it can be
 *               uniform (the pass drops it if it is not).
 *          Before those steps, for a span whose values are all one value v:
 *            - v is the constant a zero or zero_or_value chunk already holds, no
 *              deferred write pending on it: the span is skipped
 *              (at_second_constant);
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
 *          @p value_at is the CALLER's code: it never runs inside a session, where
 *          it could hold the compressor off or, writing through a proxy, clear the
 *          writer flag. Unless @p Constant, a span's values go into a buffer first.
 *          Each value_at(i) is called once.
 *
 *          Queueing looks only at the span's own values (reading other threads'
 *          elements is a race, except zero_any's relaxed ones): zero compresses
 *          only to first_value, zero_or_value to first_value or the second value,
 *          zero_any to any uniform span, whole chunk or not -- the span may
 *          complete a chunk.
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

        // One buffer per thread and element type, reused across calls: an allocation
        // per call costs more than the copy. Not a std::vector (std::vector<bool> has
        // no data()). Not zeroed: a span writes each slot before reading it.
        const ThreadBuffer<BufValueT, store_slot> lent(Constant ? 0U : chunk_sz);
        BufValueT* const                          buf = lent.data();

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

            // A uniform span of the constant the chunk already holds: nothing to
            // write (fill_range's test). Racing writers of other indices change
            // nothing: a materialisation copies the constant into the buffer. Not
            // while an op is pending: it would replay over the span (the element path,
            // below, erases it). Read before the state, as in
            // ProxyBase::is_first_value_equal_to().
            if (same)
            {
                bool at_value = true;
                if constexpr (requires { ch.pending_any(); })
                {
                    at_value = !ch.pending_any();
                }
                test_hooks::maybe_read_delay(); // TEST KNOB (test_hooks.h)
                const InT<T> fill     = static_cast<T>(v0);
                const bool   is_first = same_value(static_cast<T>(fill), static_cast<T>(ChunkType::first_value));
                if constexpr (is_packed_bit_v<T>)
                {
                    at_value = at_value && (is_first ? ch.is_first_value() : ch.is_second_value());
                }
                else
                {
                    at_value =
                        at_value && (is_first ? ch.is_first_value() : at_second_constant(arr, ch, second_index, fill));
                }
                if (at_value)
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
                    // Not switched either when no identifier is left for v0: the store below.
                    const bool switched =
                        !Mgr::must_defer_write(ch) && !ch.pending_any() && !materialised(arr, ch, second_index) &&
                        ch.fill_constant_st(thr, static_cast<int>(ci), arr.array_id_, static_cast<T>(v0));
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

                internal::ExclusiveStep<ChunkType>::check_write(); // check builds
                if constexpr (chunk_config::concurrent_passes)
                {
                    Policy::announce_write(thr, &ch); // 3.
                }
                if (!Mgr::must_defer_write(ch) && !ch.pending_any() && materialised(arr, ch, second_index)) // 4.
                {
                    T* const dst = ch.values_load(); // 5.
                    if constexpr (is_packed_bit_v<T>)
                    {
                        // BitArray: other threads write the other bits of the edge
                        // words -- atomic updates there, plain stores elsewhere.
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
                        // Other writers of this chunk read some of these elements, and write
                        // the ones this span reads; the shared offsets are those of the
                        // elements below size().
                        const unsigned int scan_n = scan_elems_from(arr, c_begin, chunk_sz);
                        if constexpr (Constant)
                        {
                            fill_span_relaxed_edges(dst, i - c_begin, hi - c_begin, scan_n, static_cast<T>(v0));
                        }
                        else
                        {
                            store_span_relaxed_edges(dst, i - c_begin, hi - c_begin, scan_n, at);
                        }
                        // Two threads filling the two ends of one chunk each store, then
                        // load the other's edge: store buffering lets BOTH read the old
                        // edge and neither queue. So on a "no", a seq_cst fence and a
                        // second look: one of them sees the other's stores
                        // (formal/range_edges.c).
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
                        // Do not read elements this span does not own: other writers
                        // store them PLAIN here, a data race. Queue on the span's values,
                        // as the element paths mark. A partial span too: it may complete
                        // a chunk the rest of which already holds its value.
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
 *          zero_any, zero_or_value and zero in threaded builds (BitArray too);
 *          elsewhere (bool, serial builds) the element loop.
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

/// @brief A source on [lo, hi): a chunked array is read into @p buf (hi - lo
///        elements), or reported constant when the span lies in one of
///        its compressed chunks; a contiguous container is used in place
///        (@p buf empty).
template <typename Src>
[[nodiscard]] SourceSpan<typename Src::value_type>
load_source_span(const Src&                                           src,
                 std::size_t                                          lo,
                 std::size_t                                          hi,
                 [[maybe_unused]] std::span<typename Src::value_type> buf)
{
    using V = Src::value_type;
    SourceSpan<V> span;
    if constexpr (ChunkedArray<Src>)
    {
        using IndexType  = decltype(src.size());
        span.is_constant = src.read_range_or_constant(static_cast<IndexType>(lo), static_cast<IndexType>(hi),
                                                      buf.data(), span.constant);
        span.data        = buf.data();
    }
    else
    {
        span.data = src.data() + lo;
    }
    return span;
}

/// @brief Makes @p span readable element by element: a constant chunked
///        source is written out into its buffer @p buf, that load_source_span()
///        was given (the span is then computed with a source that is not constant).
template <typename V>
void expand_source_span(SourceSpan<V>& span, std::span<V> buf)
{
    if (span.is_constant)
    {
        std::ranges::fill(buf, span.constant);
        span.data        = buf.data();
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
    // Held for the whole call: op may itself call transform_ranges_mt() on other arrays.
    const std::tuple<ThreadBuffer<typename Srcs::value_type, Slot>...> buffers(
        (ChunkedArray<Srcs> ? chunk_sz : 0U)...); // NOSONAR(cpp:S1110): the pack expands the whole ?:
    for (std::size_t lo = first; lo < last;)
    {
        const std::size_t hi = std::min(last, (lo / chunk_sz + 1) * chunk_sz);
        // Each chunked source's buffer on [lo, hi); none for a contiguous one.
        const std::tuple bufs{
            std::span<typename Srcs::value_type>(std::get<Slot>(buffers).data(), ChunkedArray<Srcs> ? hi - lo : 0)...};
        // The sources are read here, before any write session of the span
        // (store_range_mt's rule for the caller's code).
        if (std::tuple spans{load_source_span(srcs, lo, hi, std::get<Slot>(bufs))...};
            (std::get<Slot>(spans).is_constant && ...))
        {
            // Every source compressed on this span: op once, one value
            // (fill_range_mt: nothing written if the target already holds it).
            const auto value = static_cast<T>(op(std::get<Slot>(spans).constant...));
            store_range_mt<true>(arr, lo, hi, [&value](std::size_t) -> const T& { return value; });
        }
        else
        {
            (expand_source_span(std::get<Slot>(spans), std::get<Slot>(bufs)), ...);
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
 *          operation runs in a vectorisable loop over contiguous values, and the
 *          results are stored with one write session (copy_range_mt's protocol).
 *          Where every source is compressed on the span, @p op is called once and
 *          the span is filled with its result (fill_range_mt's protocol).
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
