/*
 * Copyright 2024-2027 CEA (www.cea.fr)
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
 * @file proxy_base.h
 * @brief Common CRTP base of the write proxies: zero::Proxy, zero_or_value::Proxy and zero_any::Proxy
 *        (pattern::Proxy through zero_any::ProxyImpl).
 */

#include <type_traits> // std::is_integral_v, std::is_same_v, std::conditional_t, std::remove_reference_t
#include <atomic>      // std::atomic
#include <complex>     // std::complex
#include <cstdlib>     // std::size_t
#include <functional>  // std::plus, std::minus, std::multiplies, std::divides
#include <cstdint>     // std::intmax_t, std::uintmax_t (divisor_outside_element)
#include <limits>      // std::numeric_limits (same)

#include "chunk/internal/element_access.h" // elem_get / elem_set, is_packed_bit_v: Bit buffers are words of bits
#include "chunk/config.h"                  // chunk_config::use_fast_block_compression, build_config::any_check
#include "chunk/internal/chunk_stats.h" // inc_chunk_* in the bodies (dependent calls the include tools cannot attribute)
#include "chunk/internal/def_force_inline.h"            // CHUNK_FORCE_INLINE: the write engine and its wrappers
#include "chunk/internal/array_chunk_for.h"             // ArrayKey (ptr_on_array_)
#include "chunk/internal/in_t.h"                        // InT<T>
#include "chunk/internal/invariant_check.h"             // CHUNK_INVARIANT_FAILED
#include "chunk/internal/proxy_operators.h"             // ProxyOperators
#include "chunk/internal/second_value_registry.h"       // SecondValueRegistry: second-value identifiers
#include "chunk/internal/relaxed_element.h"             // store_value: zero_any's relaxed element stores
#include "chunk/internal/concept_is_clean_assignment.h" // IsCleanCompoundOp, IsCleanShiftOp, BaseT
#include "chunk/internal/test_hooks.h"                  // TEST KNOB: CHUNK_TEST_READ_DELAY_EVERY (read_values)
#include "chunk/internal/read_reclaim.h"                // ReadSection: read_values_outside_session
#include "chunk/internal/stable_table.h"                // StableTable: the outer per-array tables
#include "chunk/internal/immortal.h"                    // Immortal / LazyImmortal: statics safe for global arrays
#include "chunk/internal/parallel_storage_init.h"       // NoInitVector, make_filled: the candidate-flag rows
#include "chunk/internal/same_value.h"                  // same_value
#include "chunk/internal/chunk_size_policy.h"           // ChunkElems (candidate_elems)
#include "chunk/internal/queue_flag.h"                  // queue_flag::try_queue (try_queue_chunk)

namespace shrink_array
{
/// @brief One array's per-chunk candidate flags ("already in a compression
///        list"): one atomic<char> per chunk, built by make_filled (a team for
///        a large array).
using ChunkFlagRowT = parallel_storage_init::NoInitVector<std::atomic<char>>;

// Forward declaration: the definition (chunk/internal/compression_manager.h) comes with the _inline tails.
template <typename T, typename ChunkT>
struct CompressionManager;

template <typename T>
struct ArithmeticProxyContext;

template <typename T, typename Op, typename OperandT = T>
struct ArithmeticOperationProxyContext;

namespace zero
{

template <typename T>
class Proxy;

} // namespace zero

/// @brief Whether T is a zero::Proxy\<U\> (zero_or_value::Proxy and zero_any::Proxy are not): false by default.
template <typename T>
struct is_simple_proxy : public std::false_type
{
};

/// @brief Proxy<T> is a simple proxy.
template <typename T>
struct is_simple_proxy<zero::Proxy<T>> : public std::true_type
{
};
namespace internal
{
/// @brief Element @p index behind a values pointer the caller has loaded: the
///        raw read of ProxyBase::read_values() and read_values_async().
/// @details NOT raw for a zero_any second constant: its pointer names an
///          identifier in a region that is never written, so indexing it reads
///          a zero page; the value comes from the registry instead. Ask the
///          POINTER, not the chunk: the callers run with a write or a replay in
///          flight, so the chunk's state and the pointer can disagree, and
///          converting a pointer outside the region indexes value_by_id[] out
///          of bounds.
template <typename T>
[[nodiscard]] CHUNK_FORCE_INLINE T element_of(const T* vals, std::size_t index) noexcept
{
    if constexpr (requires(const T* ptr) {
                      SecondValueRegistry<T>::is_second_value_ptr(ptr);
                      SecondValueRegistry<T>::value_of_ptr_checked(ptr);
                  })
    {
        if (SecondValueRegistry<T>::is_second_value_ptr(vals)) [[unlikely]]
        {
            return SecondValueRegistry<T>::value_of_ptr_checked(vals);
        }
    }
    // elem_get, not vals[index]: for Bit, vals[index] indexes BYTES past the
    // chunk_size / 8 byte buffer.
    // raw-read: element_of -- callers hold the write session, a ReadSection, or replay after materialisation
    return elem_get(vals, index);
}

/// @brief Check builds: stop on an integer `/=` or `%=` by zero, which is
///        undefined behaviour (for a floating T the result is defined).
///        Compiled out of release builds. Shared by zero::Proxy and
///        SecondValueProxyBase (zero_or_value, zero_any).
/// @tparam T Element type.
/// @param divisor Divisor (a value or a proxy).
/// @param op "/=" or "%=", for the message.
template <typename T, typename U>
CHUNK_FORCE_INLINE void check_integer_divisor([[maybe_unused]] const U&    divisor,
                                              [[maybe_unused]] const char* op) noexcept
{
    if constexpr (build_config::any_check && std::is_integral_v<T> && !std::is_same_v<T, bool>)
    {
        if (static_cast<BaseT<U>>(divisor) == BaseT<U>{}) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("integer element {} by zero (undefined behaviour)", op);
        }
    }
}

/**
 * @brief Integer `/=` or `%=` whose divisor does not fit the element type.
 * @details The clean overloads take an `int` operand on a short / char /
 *          unsigned char element (IsCleanAssignment, rule 5), and the write
 *          paths carry the operand as T: `s /= 70000` on a short would become
 *          s / 4464. When this is true, the operator reads the element, computes
 *          in the promoted type as built-in `s /= d` does, and assigns the
 *          result: a synchronous read-modify-write, not deferred.
 * @tparam T Element type.
 * @param divisor Divisor, already read (BaseT of the operand).
 */
template <typename T, typename D>
[[nodiscard]] constexpr bool divisor_outside_element(const D& divisor) noexcept
{
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool> && std::is_integral_v<D> &&
                  !std::is_same_v<D, bool> && !std::is_same_v<T, D>)
    {
        // By hand, not std::in_range: that one refuses plain char, an
        // element type of rule 5.
        using Lim = std::numeric_limits<T>;
        if constexpr (std::is_signed_v<D>)
        {
            if (divisor < 0)
            {
                return !std::is_signed_v<T> ||
                       static_cast<std::intmax_t>(divisor) < static_cast<std::intmax_t>(Lim::min());
            }
        }
        return static_cast<std::uintmax_t>(divisor) > static_cast<std::uintmax_t>(Lim::max());
    }
    else
    {
        return false;
    }
}
} // namespace internal

/**
 * @brief The compression-bookkeeping half of ProxyBase.
 *
 * @tparam Derived The concrete proxy (CRTP).
 * @tparam T Element type.
 * @tparam ChunkT The chunk this proxy points into.
 * @tparam Enabled chunk_config::use_fast_block_compression.
 *
 * @details The false specialisation below keeps the member names, so that
 *          ProxyBase compiles.
 *
 * @note The `*_async` members take a context rather than reading the proxy's
 *       fields: on the deferred-replay path the proxy that enqueued the write
 *       is gone. @see make_proxy_with_info
 */
template <typename Derived, typename T, typename ChunkT, bool Enabled>
class ProxyBaseFastCompPolicy
{
  public:
    /// @brief bind_candidate_flag() for the replay path,
    ///        taking the array/chunk indices from @p ctx.
    void bind_candidate_flag_async(auto* ctx);

    /**
     * @brief Grow the per-array table of candidate-flag arrays to @p array_count entries.
     * @param array_count Number of arrays to make room for.
     */
    static void resize_chunk_tables(int array_count)
    {
        candidate_flags.resize(array_count);
    }

    /**
     * @brief Allocate and zero one array's per-chunk candidate flags.
     * @param array_id Which array's flags to (re)allocate.
     * @param chunk_count How many chunks it holds.
     * @note Replacing the vector frees the previous flags, so this doubles as
     *       the release path on a re-chunk.
     */
    static void resize_chunk_tables(int array_id, int chunk_count);

    /**
     * @brief Release one array's candidate flags (its teardown).
     * @details Called once the array's candidates are purged and its chunks
     *          freed. Required: a re-chunk builds the new storage under a NEW
     *          array_id, so an old row is never replaced otherwise. Swapped with
     *          an empty row to free the capacity.
     * @param array_id The dying array's index.
     */
    static void release_chunk_tables(int array_id) noexcept
    {
        using RowT = std::remove_reference_t<decltype(candidate_flags)>::value_type;
        if (array_id >= 0 && static_cast<std::size_t>(array_id) < candidate_flags.size())
        {
            RowT{}.swap(candidate_flags[static_cast<std::size_t>(array_id)]);
        }
    }

    /// @brief Raise a chunk's queue flag, for a pass that lists the chunk itself
    ///        (CompressCandidates::list_materialised()).
    /// @return false when it was up: the chunk is in a list already.
    [[nodiscard]] static bool try_queue_chunk(int array_id, int chunk_index) noexcept
    {
        return queue_flag::try_queue(
            candidate_flags[static_cast<std::size_t>(array_id)][static_cast<std::size_t>(chunk_index)]);
    }

    /// @brief Write @p value at the offset @p ctx recorded, on the replay path.
    /// @warning Reloads the chunk's value pointer from @p ctx: the one captured
    ///          when the write was enqueued may since have been reallocated.
    static void store_value_async(auto* ctx, InT<T> value) noexcept
    {
        T* const values_loc = ctx->chunk.values_load();
        elem_set(values_loc, static_cast<std::size_t>(ctx->elem_offset), static_cast<T>(value));
        check_nan_written_async(ctx, value);
    }

    /// @brief CHUNK_DO_CHECK builds: abort if @p value, written on the replay
    ///        path at the element @p ctx recorded, is NaN. Reports its index in
    ///        the array, from the geometry frozen at enqueue.
    static void check_nan_written_async([[maybe_unused]] const auto* ctx, [[maybe_unused]] InT<T> value) noexcept;

    /// @brief Read at the offset @p ctx recorded, on the replay path.
    /// @warning Same reload caveat as store_value_async().
    /// @details Through internal::element_of(), like read_values(): a raw read
    ///          of a zero_any chunk compressed to its second value gives 0 (the
    ///          identifier region).
    [[nodiscard]] static T read_values_async(auto* ctx) noexcept;

  protected:
    /**
     * @brief Rebuild a usable proxy from a deferred operation's context.
     * @tparam ProxyT The concrete proxy to produce.
     * @param ctx The context captured when the write was enqueued.
     * @return The rebuilt proxy, ready for the replayed write body.
     * @details The replayed write uses the chunk geometry in force when it was
     *          enqueued, not the current one.
     */
    template <typename ProxyT, typename Ctx>
    static ProxyT make_proxy_with_info(Ctx* ctx);

    /// @brief The one compression manager for this (T, ChunkT) pair.
    static inline constinit internal::Immortal<CompressionManager<T, ChunkT>> compression_mgr_storage_{};
    static CompressionManager<T, ChunkT>& compression_mgr; // defined below the class (nvc++)

    /// @brief This proxy's entry in #candidate_flags, or
    ///        null before bind_candidate_flag() runs.
    std::atomic<char>* candidate_flag_ = nullptr;

    /// @brief Per-array row of chunk_count atomic flags: is the chunk queued for
    ///        compression (queue_flag.h). Rows are built whole by make_filled (atomics
    ///        are not movable).
    static inline constinit internal::Immortal<internal::StableTable<ChunkFlagRowT>> candidate_flags_storage_{};
    static internal::StableTable<ChunkFlagRowT>& candidate_flags; // defined below the class (nvc++)
};

// The references, out of the class for nvc++ (chunk/internal/immortal.h).
template <typename Derived, typename T, typename ChunkT, bool Enabled>
CompressionManager<T, ChunkT>& ProxyBaseFastCompPolicy<Derived, T, ChunkT, Enabled>::compression_mgr =
    ProxyBaseFastCompPolicy<Derived, T, ChunkT, Enabled>::compression_mgr_storage_.value;
template <typename Derived, typename T, typename ChunkT, bool Enabled>
internal::StableTable<ChunkFlagRowT>& ProxyBaseFastCompPolicy<Derived, T, ChunkT, Enabled>::candidate_flags =
    ProxyBaseFastCompPolicy<Derived, T, ChunkT, Enabled>::candidate_flags_storage_.value;

/**
 * @brief ProxyBaseFastCompPolicy with fast block compression compiled out.
 *
 * @details Keeps the member names so ProxyBase's `using` declarations resolve. The
 *          sizing of the tables does nothing; make_proxy_with_info() aborts.
 */
template <typename Derived, typename T, typename ChunkT>
class ProxyBaseFastCompPolicy<Derived, T, ChunkT, false>
{
  public:
    /// @brief No candidate flags in this configuration; nothing to size.
    /// @note Still declared: ArrayChunkBase::create_common() calls it
    ///       unconditionally.
    static void resize_chunk_tables([[maybe_unused]] int array_count) noexcept {}
    /// @brief No candidate flags in this configuration; nothing to size.
    static void resize_chunk_tables([[maybe_unused]] int array_id, [[maybe_unused]] int chunk_count) noexcept {}
    /// @brief Release one array's candidate flags, as the enabled policy does.
    /// @details Do not make this a no-op: zero_any's serial build has candidate
    ///          lists and sizes these rows itself (zero_any::Proxy::resize_chunk_tables).
    ///          Otherwise a cleared array's flags stay at 1 with no list entry
    ///          and the next resize_chunk_tables() on that array fails its
    ///          "still queued" check. zero and zero_or_value never fill a row
    ///          here: the guard makes it free.
    static void release_chunk_tables(int array_id) noexcept
    {
        using RowT = std::remove_reference_t<decltype(candidate_flags)>::value_type;
        if (array_id >= 0 && static_cast<std::size_t>(array_id) < candidate_flags.size())
        {
            RowT{}.swap(candidate_flags[static_cast<std::size_t>(array_id)]);
        }
    }

  protected:
    /// @brief Never callable in this configuration. Aborts.
    template <typename ProxyT, typename Ctx>
    static ProxyT make_proxy_with_info(Ctx* /*ctx*/)
    {
        CHUNK_INVARIANT_FAILED("make_proxy_with_info: no deferred replay in a build without fast block compression");
    }

    // Management members
    static inline constinit internal::Immortal<CompressionManager<T, ChunkT>> compression_mgr_storage_{};
    static CompressionManager<T, ChunkT>& compression_mgr; // defined below the class (nvc++)
    std::atomic<char>*                    candidate_flag_;
    static inline constinit internal::Immortal<internal::StableTable<ChunkFlagRowT>> candidate_flags_storage_{};
    static internal::StableTable<ChunkFlagRowT>& candidate_flags; // defined below the class (nvc++)
};

// The references, out of the class for nvc++ (chunk/internal/immortal.h).
template <typename Derived, typename T, typename ChunkT>
CompressionManager<T, ChunkT>& ProxyBaseFastCompPolicy<Derived, T, ChunkT, false>::compression_mgr =
    ProxyBaseFastCompPolicy<Derived, T, ChunkT, false>::compression_mgr_storage_.value;
template <typename Derived, typename T, typename ChunkT>
internal::StableTable<ChunkFlagRowT>& ProxyBaseFastCompPolicy<Derived, T, ChunkT, false>::candidate_flags =
    ProxyBaseFastCompPolicy<Derived, T, ChunkT, false>::candidate_flags_storage_.value;

namespace internal
{
/**
 * @brief A proxy's handle on its chunk's values pointer (threaded builds):
 *        every read is load(acquire).
 *
 * @details The pointer publishes a buffer (filled, then values_store(release)),
 *          so a reader needs acquire, as ChunkBase::values_load() does. NOT
 *          seq_cst: no ordering here needs it (the Dekker handshake has its own
 *          fences), and on AArch64 RCpc acquire (LDAPR) does not wait for
 *          earlier STLR stores. NOT relaxed: nothing else orders a writer with
 *          another thread's materialisation of the buffer.
 *
 *          Converts to T*, so subscript, +, ==, casts and T* arguments compile
 *          unchanged. Holds a reference: the chunk may reallocate, so each use
 *          reloads.
 */
template <typename T>
class AcquireValuesRef
{
  public:
    // NOLINTNEXTLINE(google-explicit-constructor): built from chunk.values at every proxy construction
    AcquireValuesRef(std::atomic<T*>& ptr) noexcept : ptr_(ptr) {}

    // NOLINTNEXTLINE(google-explicit-constructor): stands for the T* it holds
    operator T*() const noexcept
    {
        return ptr_.load(std::memory_order_acquire);
    }

  private:
    std::atomic<T*>& ptr_;
};
} // namespace internal


/**
 * @brief Base class for proxy types using CRTP pattern
 * @tparam Derived The derived proxy class (zero::Proxy, zero_or_value::Proxy or zero_any::Proxy)
 * @tparam T The underlying value type
 * @tparam ChunkT The chunk type (zero::Chunk<T>, zero_or_value::Chunk<T> or zero_any::Chunk<T>)
 *
 * A proxy stands for ONE element of an array and behaves like a value: it
 * converts to T by reading the element (operator T() -> read_pure(), which
 * first synchronises any deferred write to it), and every write goes through
 * it. It is a handle, not a copy:
 *   - it holds references into the array's chunk storage, so it must not
 *     outlive an operation that rebuilds that storage, in particular a
 *     re-chunk (full list on the array's non-const operator[]);
 *   - `auto v = a[i];` keeps the proxy, which then follows the element;
 *     `T v = a[i];` takes the value.
 * The compound operators (+= -= *= /= %= &= |= ^= <<= >>=) and the prefix
 * ++/-- return the proxy by value: discarding it, as `a[i] += x;` does, keeps
 * the operation fully deferrable, while `T y = (a[i] += x);` reads the result.
 * The postfix ++/-- return the old value as a T.
 *
 * Those operators take the proxy as an explicit object parameter deduced as
 * `this auto&& self` (C++23), not the `this Derived& self` ArrayChunkBase
 * uses: `a[i]` is a prvalue, which a typed lvalue reference would not bind.
 * The reason ArrayChunkBase types its self -- a deduced one would outrank the
 * const read overloads -- does not arise, none of them having a const form.
 */
template <typename Derived, typename T, typename ChunkT>
// A copy rebinds to the same element; the derived proxies define what
// assignment means, so no assignment or move is declared here.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class ProxyBase : public ProxyOperators<Derived, T>,
                  public ProxyBaseFastCompPolicy<Derived, T, ChunkT, chunk_config::use_fast_block_compression>

{
  protected:
    template <typename U, typename D, typename C, bool E>
    friend class ProxyBaseFastCompPolicy;

    // ========================================================================
    // Common type aliases
    // ========================================================================
    // Threaded builds: every read of the chunk's pointer is load(acquire), see
    // internal::AcquireValuesRef.
    using AtomicPtrRefT = std::conditional_t<build_config::threaded, internal::AcquireValuesRef<T>, T*&>;

    using CompressionManagerType = CompressionManager<T, ChunkT>;

    /// @brief Record which array this proxy points into. @see get_array_id
    void set_array_id(int nt) noexcept
    {
        array_id_ = nt;
    }

    // ========================================================================
    // Common chunk state queries
    // ========================================================================

    /// @brief Is the chunk compressed to its single first value?
    [[nodiscard]] bool is_first_value() const noexcept
    {
        return chunk_.is_first_value();
    }

    /// @brief is_first_value() judged from an already-loaded value pointer.
    /// @param values_loc The pointer the caller loaded; saves a reload on a path
    ///        that has one in hand, and keeps the whole test on ONE snapshot.
    [[nodiscard]] bool is_first_value(const T* values_loc) const noexcept
    {
        return chunk_.is_first_value(values_loc);
    }

    /// @brief Complement of is_first_value().
    [[nodiscard]] bool is_not_first_value() const noexcept
    {
        return !chunk_.is_first_value();
    }

    /// @brief Would writing @p value leave the chunk compressed exactly as it is?
    /// @details The write fast path's early-out. Never while the chunk has a
    ///          deferred op pending (pending_any()): that op is OLDER than this
    ///          write in program order and would replay after it, so the write
    ///          must reach the engine, whose WAW guard retires the op before the
    ///          store; otherwise the write is silently lost.
    ///          pending_any() is read BEFORE the state: a thread reading another element of
    ///          the chunk may replay the op between the two reads. In the other order the
    ///          state is the one before the replay, the count the one after it.
    [[nodiscard]] bool is_first_value_equal_to(InT<T> value) const noexcept;

    /// @brief Point this proxy at an already-known candidate flag.
    void bind_candidate_flag(std::atomic<char>* pt) noexcept
    {
        candidate_flag_ = pt;
    }
    /**
     * @brief Set up pointer to this chunk's compression tracking flag
     * @pre array_id and chunk_index must be valid
     * @post candidate_flag_ points to correct atomic flag
     */
    void bind_candidate_flag() noexcept
    {
        candidate_flag_ = &FastCompPolicy::candidate_flags[array_id_][chunk_index_];
    }

    /// @brief queue_as_candidate() on the calling thread's own list.
    void queue_as_candidate(this const Derived& self);

    // ========================================================================
    // Common I/O operations
    // ========================================================================

    /// @brief This element, read raw: `values[elem_offset]`, or its bit for Bit
    ///        (element_access.h). No sync, no check.
    [[nodiscard]] T raw_elem() const noexcept;

    /// @brief Serial counter mode: how many elements of the chunk's buffer, over its full
    ///        chunk_size() window, hold @p value, this proxy's element counted as
    ///        holding it when @p pending (a write about to store it).
    /// @details Confirms a counter that says "full": a raw store (arr(i) = v after
    ///          alloc_chunk(), a bulk fill) bypasses the counters.
    [[nodiscard]] unsigned int count_raw_equal(InT<T> value, bool pending) const noexcept
    {
        return count_raw_equal(value, pending, this->chunk_size());
    }

    /// @brief count_raw_equal() over the first @p extent elements of the buffer only.
    [[nodiscard]] unsigned int count_raw_equal(InT<T> value, bool pending, unsigned int extent) const noexcept;

    /// @brief The elements a fold of this chunk compares: chunk_size(), less the tail
    ///        past size() of an array's partial last chunk (ChunkElems::at(); the replay
    ///        path, which does not read ptr_on_array_, says chunk_size()).
    [[nodiscard]] unsigned int fold_extent() const noexcept
    {
        return candidate_elems().at(chunk_index_).scan_count();
    }

  public:
    /// @brief Serial counter mode: does a constant's counter @p n say the chunk may fold?
    ///        n == chunk_size(), or, on an array's partial last chunk, n at least the
    ///        elements below size(): the counters count the whole buffer, and the tail
    ///        keeps the old constant. manage_full_*() then confirms on the buffer.
    ///        Public for range_ops' fold_if_full(), as manage_full_*().
    [[nodiscard]] bool counter_says_full(unsigned int n) const noexcept
    {
        return n == this->chunk_size() || counter_says_full_partial(n);
    }

  protected:
    /// @brief counter_says_full() once n != chunk_size(): the partial last chunk's case,
    ///        out of line (the write path's common case pays one compare).
    [[gnu::cold, gnu::noinline]] bool counter_says_full_partial(unsigned int n) const noexcept;

    /// @brief This element, written raw: `values[elem_offset] = value`, or an atomic RMW
    ///        of its word for Bit. No sync; the NaN check of CHUNK_DO_CHECK builds.
    void raw_elem_set(InT<T> value) const noexcept
    {
        elem_set(static_cast<T*>(values_), static_cast<std::size_t>(elem_offset_), static_cast<T>(value));
        check_nan_written(value);
    }

    /// @brief CHUNK_DO_CHECK builds: abort if @p value, just written at this
    ///        proxy's element, is NaN. Every write path ends here or in
    ///        check_nan_written_async(): assignments and compound operations
    ///        (`a[i] += NAN`) alike, direct or replayed.
    /// @details Reports the index in the array when the proxy was armed by one
    ///          (operator[], a replay: chunk_index_ set), the position in the
    ///          chunk otherwise.
    void check_nan_written([[maybe_unused]] InT<T> value) const noexcept;

    /// @brief Write @p value straight through the chunk's `values`, with no synchronisation.
    /// @pre The chunk is materialised and the caller holds the write path.
    void store_value(InT<T> value) const noexcept
    {
        store_value_at(values_, value);
    }

    /// @brief store_value() through a pointer the caller has already loaded.
    /// @param vals The chunk's values pointer, loaded inside the write session
    ///        (after the materialisation, if there was one); saves a reload.
    /// @param value The value to store.
    /// @pre As store_value().
    void store_value_at(T* vals, InT<T> value) const noexcept;

    /// @brief Raw read for the WRITE path only. Deliberately does not sync.
    /// @warning Not an ordinary read, use read_pure(). The reason it must not
    ///          sync is in the body comment.
    [[nodiscard]] T read_values() const noexcept;
    /// @brief read_values() through a pointer the caller has already loaded.
    /// @param vals The chunk's values pointer, loaded inside the write session;
    ///        saves the reload when the write path has one in hand.
    [[nodiscard]] T read_values_at(const T* vals) const noexcept;
    /// @brief read_values() for a pre-check made BEFORE the write session
    ///        (the `0 * x` shortcut of the compound operations): inside a
    ///        read_reclaim::ReadSection.
    /// @details Outside the session a pass in the region may compress the chunk
    ///          and release its buffer between the pointer load and the element
    ///          load; the buffer may then be reused (zeros, for a first constant)
    ///          and the shortcut would wrongly drop the operation. The section
    ///          makes that pass wait for this read before it releases anything.
    [[nodiscard]] T read_values_outside_session() const noexcept;

    /// @brief Whether the compound operation @p operation(element, operand) leaves the element as
    ///        it is, so that the write can be skipped (it would materialise a compressed chunk that
    ///        an old == new write never queues). Reads the element outside the write session;
    ///        false while a deferred op is queued on the chunk, and for zero's serial counter
    ///        build.
    template <typename ComputeType, typename U, typename Op>
    [[nodiscard]] bool write_leaves_zero_alone(const U& operand, Op operation) const noexcept;
    /// @brief Read through the chunk WITHOUT synchronising first, inside the
    ///        write session (no ReadSection: ChunkBase::read_value_in_session(),
    ///        no pass can release the buffer there).
    /// @warning Returns a stale value if a deferred write on this offset has
    ///          not been applied. Use read_pure() unless you know otherwise.
    [[nodiscard]] T load_value() const noexcept
    {
        return chunk_.read_value_in_session(elem_offset_);
    }

    /**
     * @brief Run @p write_body on the fast path, or defer it.
     * @tparam WriteCallable The write itself.
     * @tparam LbdInfo Callable arming whatever metadata the write needs.
     * @return TRUE if the write did NOT happen and the caller must defer it
     *         (enqueue); FALSE if it was applied.
     * @note @p lbd_info runs BEFORE the body, and only when the metadata is
     *       actually needed (no-op without fast block compression).
     * @note Force-inlined, else GCC emits one out-of-line copy per (proxy, type,
     *       write lambda). The slow-path callees stay calls: do NOT add
     *       __attribute__((flatten)).
     */
    template <typename WriteCallable, typename LbdInfo>
    [[nodiscard]] CHUNK_FORCE_INLINE bool write_with_optional_lock_impl(this Derived&            self,
                                                                        WriteCallable&&          write_body,
                                                                        [[maybe_unused]] LbdInfo lbd_info) noexcept;

    /**
     * @brief Record a write to be applied later, when the fast path refuses it.
     * @param ctx Captures everything the replay needs -- offset, chunk indices,
     *        and the frozen geometry; already pool-allocated by the caller.
     * @param body The write, run at replay time against a proxy rebuilt by
     *        make_proxy_with_info().
     */
    template <typename CtxType, typename LambdaBody>
    void enqueue_deferred_write(CtxType* ctx, LambdaBody&& body) const;

    /**
     * @brief Apply @p operation to the element: load, compute in
     *        common_type_t<T, U>, store, inside the write protocol, deferred
     *        when the fast path refuses. Not a hardware atomic read-modify-write:
     *        two threads updating the same element race as on a plain T.
     * @param operation Operation to apply.
     * @param operand   Operand.
     * @param v_old     The element's value before the operation, for the compression
     *                  marking.
     */
    template <typename U, typename Op>
        requires std::is_invocable_r_v<T, Op, T, U>
    void apply_atomic_op(this Derived& self, Op operation, const U& operand, InT<T> v_old);

    /**
     * @brief Generic helper for compound arithmetic operations (+= and -=).
     *
     * @tparam U Type of the value to apply
     * @tparam Op Operation type (callable: T(T, U))
     * @param operand Value to use in the operation
     * @param operation Binary function applying the operation (e.g., a + b)
     * @note Returns nothing: the operators return the proxy, whose conversion
     *       to T reads the resulting value (synchronised).
     * @note Thread-safe via write_with_optional_lock_info()
     * @note Increments CHUNK_STATS statistics if enabled
     */
    template <typename U, typename Op>
    void
    arithmetic_assign(this Derived& self, InT<U> operand, Op operation) noexcept; // InT: see assign_impl in the proxies

    /**
     * @brief Has a thread's candidate list grown past the point where it must be drained?
     *
     * Shared by the trigger_compression_if_needed() of zero::Proxy and
     * zero_any::Proxy; zero_or_value writes the same comparison inline in
     * note_candidate_pushed().
     *
     * @param sz  Current candidate count for the thread.
     * @param szm Maximum tolerated before the list is flagged dangerous.
     * @return True when the list must be flagged.
     */
    static bool should_trigger_compression(int sz, int szm) noexcept
    {
        return sz > szm;
    }

    // ========================================================================
    // Common member variables
    // ========================================================================
    /// @brief Reference to the chunk's value pointer; in a threaded build an
    ///        AcquireValuesRef, read with acquire on every use.
    /// @warning A REFERENCE, captured at construction. The chunk may reallocate
    ///          under it, so a write path must reload through it, never cache it.
    AtomicPtrRefT values_;

    const int elem_offset_; ///< Offset of this element WITHIN its chunk.
    ChunkT&   chunk_;       ///< The chunk that owns the element.

    mutable ArrayKey<ChunkT> ptr_on_array_ = nullptr; ///< The array the chunk belongs to; null until set.
    mutable int              chunk_index_  = -1;      ///< Index of the chunk within that array; -1 until set.
    mutable int              array_id_     = -1;      ///< Index of the array in the registry; -1 until armed.

    // Frozen chunk geometry for the deferred-replay path, armed from
    // ctx->chunk_size_frozen: chunk_size() then does not dereference a
    // possibly-dead ptr_on_array. 0 = "not armed": live ptr_on_array read
    // (direct write path, array alive).
    mutable unsigned int chunk_size_frozen_ = 0;
    /// @brief Affinity key captured with chunk_size_frozen_ for the same reason:
    ///        on a deferred replay ptr_on_array may be dead. 0 until frozen.
    mutable unsigned int alloc_key_frozen_ = 0;

    /// @brief Check builds: the array's storage generation, and its value when
    ///        operator[] built this proxy (ArrayChunkBase::storage_generation_).
    ///        Empty elsewhere. gen stays null on the proxies the library builds
    ///        for itself (deferred replays): those are never stale.
    struct StaleGuardOn
    {
        const unsigned int* gen  = nullptr;
        unsigned int        seen = 0;
    };
    struct StaleGuardOff
    {
    };
    [[no_unique_address]] mutable std::conditional_t<build_config::any_check, StaleGuardOn, StaleGuardOff>
        stale_guard_{};

    /// @brief Check builds: abort when the array rebuilt its storage after
    ///        operator[] built this proxy -- the proxy then points into
    ///        swapped-out or released chunks. Called first by every read and
    ///        write entry (read_pure, operator T, assign_impl, the compound and
    ///        in-place funnels). Nothing in other builds.
    void check_not_stale() const noexcept;

  public:
    // Required for template concepts to recognize this as a Proxy
    using is_shrink_proxy_tag = void;
    using value_type          = T;

    using FastCompPolicy = ProxyBaseFastCompPolicy<Derived, T, ChunkT, chunk_config::use_fast_block_compression>;

    using FastCompPolicy::candidate_flag_;
    using FastCompPolicy::compression_mgr;

    /**
     * @brief Modulo struct for compound modulo operation
     * @details Wrapper for % operator to fit execute_arithmetic_compound_operation interface
     */
    struct modulo
    {
        /**
         * @brief Apply modulo operation
         * @param lhs Dividend
         * @param rhs Divisor
         * @return lhs % rhs
         */
        static constexpr T operator()(T lhs, T rhs) noexcept
        {
            return lhs % rhs;
        }
    };

    /// @brief The operand kinds the Bit operators take: bool, Bit, or a proxy
    ///        of either.
    template <typename U>
    static constexpr bool bit_operand_v = std::is_same_v<BaseT<U>, bool> || is_packed_bit_v<BaseT<U>>;

    /// @brief Bind a proxy to one element.
    /// @note #ptr_on_array_, #chunk_index_ and #array_id_ stay at "not set"
    ///       (null, -1, -1): set_this_and_chunk_index() and set_array_id()
    ///       finish the job, and the compression paths need them. A proxy
    ///       rebuilt from a deferred-write context (make_proxy_with_info()) never
    ///       gets #ptr_on_array_ (its array may be gone since the enqueue):
    ///       #chunk_size_frozen_, frozen non-zero at enqueue, keeps chunk_size(),
    ///       alloc_key() and their callers from reading it.
    explicit ProxyBase(AtomicPtrRefT values, int elem_offset, ChunkT& chunk) noexcept
        : values_(values), elem_offset_(elem_offset), chunk_(chunk)
    {
    }

    // ========================================================================
    // DELETED OPERATORS
    // ========================================================================

    /// @brief Deleted: proxy-to-proxy assignment would be ambiguous (rebind or
    ///        copy the value?). The derived classes define what `a[i] = b[j]` means.
    const Derived& operator=(const Derived& from) = delete ("ambiguous: rebind or copy the value?");

    /// @brief Deleted: there is no stable address to take. The chunk may be
    ///        compressed, or reallocate under the proxy.
    T* operator&() = delete ("no stable address: the chunk may be compressed or moved");

    /// @brief Deleted, as the non-const overload: no stable address to take.
    const T* operator&() const = delete ("no stable address: the chunk may be compressed or moved");

    /// @brief Copying a proxy is fine: it rebinds to the same element.
    ProxyBase(const ProxyBase& other) = default;

    // ========================================================================
    // Common getters
    // ========================================================================

    /// @brief Index of this element's chunk within its array.
    [[nodiscard]] int get_chunk_index() const noexcept
    {
        return chunk_index_;
    }

    /**
     * @brief Elements per chunk, as this proxy sees them.
     *
     * @details A compile-time constant with a static chunk size; with a dynamic
     *          one, read through #ptr_on_array_, unless the replay path armed
     *          set_chunk_size_frozen().
     *
     * @note Use this rather than the process-wide geometry on any write path:
     *       during a re-chunk the two disagree.
     */
    [[nodiscard]] unsigned int chunk_size() const noexcept;
    /// @brief The ChunkElems a queued candidate carries: chunk_size() and the array's
    ///        size cell, read when the pass scans the chunk (ChunkElems::at()):
    ///        push_back() grows the size without emptying the lists, so a count
    ///        taken here could go stale.
    [[nodiscard]] ChunkElems candidate_elems() const noexcept;
    /// @brief The owning array's slab-affinity key (0 = shared pool); frozen
    ///        twin on the replay path like chunk_size().
    [[nodiscard]] unsigned int alloc_key() const noexcept;
    /// @brief Dynamic builds: point the calling thread's allocations and frees at
    ///        this array's geometry, chunk_size() and alloc_key(), before it
    ///        materialises or releases a buffer of this chunk (the per-thread
    ///        values may be another array's). A no-op with a static chunk size.
    void pin_alloc_geometry() const noexcept
    {
        if constexpr (build_config::chunk_dynamic)
        {
            shrink_array::set_thread_chunk_size(chunk_size());
            shrink_array::set_thread_alloc_key(alloc_key());
        }
    }

    /// @brief Offset of this element within its chunk.
    [[nodiscard]] int get_elem_offset() const noexcept
    {
        return elem_offset_;
    }

    /// @brief Index of this element's array in the proxy registry.
    [[nodiscard]] int get_array_id() const noexcept
    {
        return array_id_;
    }

    /// @brief The chunk that owns this element.
    [[nodiscard]] ChunkT& get_chunk() const noexcept
    {
        return chunk_;
    }

    /// @brief Queue this chunk as a compression candidate in @p vec_tuple.
    void queue_as_candidate([[maybe_unused]] auto& vec_tuple) const;

    /// @brief The ordinary read (behind `operator T()`): synchronise this offset, then read it live.
    [[nodiscard]] T read_pure() const noexcept;
    // ========================================================================
    // Common metadata management
    // ========================================================================

    /// @brief Check builds: arm the stale-proxy check with the array's storage
    ///        generation (see check_not_stale). Nothing in other builds.
    /// @param gen the array's ArrayChunkBase::storage_generation_
    void arm_storage_generation([[maybe_unused]] const unsigned int* gen) const noexcept
    {
        if constexpr (build_config::any_check)
        {
            stale_guard_.gen  = gen;
            stale_guard_.seen = *gen;
        }
    }

    /// @brief Arm the proxy with its array and chunk index; the table number
    ///        is left unresolved (set_array_id() looks it up).
    /// @param array_ptr The owning array (its registry key).
    /// @param chunk_index Chunk index within that array.
    void set_this_and_chunk_index(ArrayKey<ChunkT> array_ptr, int chunk_index) const noexcept
    {
        ptr_on_array_ = array_ptr;
        chunk_index_  = chunk_index;
        array_id_     = -1; // not armed: set_array_id() looks the registry up
    }

    /// @brief Same, with the array's own table number, so the write path
    ///        needs no registry lookup.
    /// @param array_ptr  the owning array (its registry key)
    /// @param chunk_index chunk index
    /// @param array_id    the array's table number in the registry
    /// @note Avoids a registry lookup on every write. The value is checked
    ///       against the registry under any_check (zero_any::Proxy::set_array_id).
    void set_this_and_chunk_index(ArrayKey<ChunkT> array_ptr, int chunk_index, int array_id) const noexcept
    {
        ptr_on_array_ = array_ptr;
        chunk_index_  = chunk_index;
        array_id_     = array_id;
    }

    /// @brief Compare the element's value with @p operand. Reads through read_pure().
    template <typename U>
    [[nodiscard]] bool operator==(const U& operand) const noexcept
    {
        return read_pure() == operand;
    }

    /// @brief Compare with a @p operand already of the element type. Also serves
    ///        `!=` (C++20 rewrites it as `!(p == v)`).
    [[nodiscard]] bool operator==(T operand) const noexcept
    {
        return read_pure() == operand;
    }

    /// @brief Is the element's value falsy?
    [[nodiscard]] bool operator!() const noexcept
    {
        return !read_pure();
    }

    /// @brief The element's value, negated. Does not modify it.
    [[nodiscard]] T operator-() const noexcept
    {
        return -read_pure();
    }

    /// @brief The element's value divided by @p operand. Does not modify it.
    template <typename U>
    [[nodiscard]] T operator/(const U& operand) const noexcept
        requires(!std::is_same_v<U, std::complex<T>>)
    {
        return read_pure() / static_cast<T>(operand);
    }

    /// @brief Read the element. This is what makes a proxy behave like a value.
    /// @note Goes through read_pure(), so it pays the read-side synchronisation.
    // NOLINTNEXTLINE(google-explicit-constructor): a proxy reads as its value
    [[nodiscard]] operator T() const noexcept
    {
        return read_pure();
    }

    /// @brief BitArray: read the element as a bool: `bool b = a[i]` cannot chain
    ///        proxy -> Bit -> bool.
    // NOLINTNEXTLINE(google-explicit-constructor): a proxy reads as its value
    [[nodiscard]] operator bool() const noexcept
        requires is_packed_bit_v<T>
    {
        return static_cast<bool>(read_pure());
    }

    /**
     * @brief Compound addition assignment -- clean types (e.g. float += float,
     *        float += int).
     * @tparam U Type of operand (implicit conversion to T)
     * @param operand Value to add
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.
     */
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementAddable<T>
    Derived operator+=(this auto&& self, const U& operand) noexcept
    {
        self.template arithmetic_assign<T>(static_cast<T>(operand), std::plus<T>{});
        return self;
    }

    /** @brief Compound addition — type mismatch (e.g. float += double). Precision warning. */
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementAddable<T>
    [[deprecated("HPC WARNING: Type mismatch in +=. Possible precision loss. Use 'f' suffix for floats.")]]
    Derived operator+=(this auto&& self, const U& operand) noexcept
    {
        self.template arithmetic_assign<T>(static_cast<T>(operand), std::plus<T>{});
        return self;
    }

    /**
     * @brief Compound subtraction operator -- clean types.
     *
     * @tparam U Type of the value to subtract (must be compatible with T)
     * @param operand Value to subtract
     * @return This proxy. Converting it to T reads the resulting value,
     *         synchronised (operator T() -> read_pure()); discarding it,
     *         as `a[i] += x;` does, keeps the operation fully deferrable.
     * @note noexcept guaranteed
     * @note Increments CHUNK_STATS if enabled
     */
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementSubtractable<T>
    Derived operator-=(this auto&& self, const U& operand) noexcept
    {
        self.template arithmetic_assign<T>(static_cast<T>(operand), std::minus<T>{});
        return self;
    }

    /** @brief Compound subtraction — type mismatch. */
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_constructible_v<T, U> && ElementSubtractable<T>
    [[deprecated("HPC WARNING: Precision mismatch.")]]
    Derived operator-=(this auto&& self, const U& operand) noexcept
    {
        self.template arithmetic_assign<T>(static_cast<T>(operand), std::minus<T>{});
        return self;
    }

    // *=, /= and %=: the variant's apply_compound_operation(op, operand) does the
    // write; the operand checks and the mixed-type paths are the same for all.
    /**
     * @brief Is @p operand 1, so that `*=` and `/=` by it change nothing?
     * @details Asked of the arithmetic types only. False for any class: its value
     *          made from 1 need not be the identity of its operators (an aggregate
     *          {x, y, z} gives {1, 0, 0}; a std::complex times 1 + 0i may change the
     *          sign of a zero, or make a NaN of an infinity). The operation then
     *          always runs.
     * @tparam U Type of the operand (a Proxy is compared as its BaseT).
     * @param operand Multiplier or divisor.
     * @return true if the operand equals 1.
     */
    template <typename U>
    [[nodiscard]] static bool is_compound_identity(const U& operand) noexcept;

    /**
     * @brief Multiply this element by @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Multiplier.
     * @return This proxy. Converting it to T is a synchronised read
     *         (operator T() -> read_pure()); discarding it, as `a[i] += x;`
     *         does, keeps the operation deferrable.*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementMultipliable<T>
    Derived operator*=(this auto&& self, const U& operand) noexcept
    {
        // Multiplying by 1 writes nothing, and reads nothing: the returned proxy
        // is read through read_pure() and its gate. BaseT<U> is the arithmetic
        // type even if U is a Proxy.
        if (is_compound_identity(operand))
        {
            return self;
        }

        self.template apply_compound_operation<U>(std::multiplies<>{}, operand);
        return self;
    }

    /**
     * @brief Multiply by an operand that is not clean (e.g. int *= double):
     *        converted to T first, as operator+= does.
     * @tparam U Type of the operand.
     * @param operand Multiplier, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementMultipliable<T>
    [[deprecated("HPC WARNING: Type mismatch in *=: the operand is converted to the element type first.")]]
    Derived operator*=(this auto&& self, const U& operand) noexcept
    {
        return self.operator*=(static_cast<T>(operand));
    }

    /**
     * @brief Divide this element by @p operand in place.
     * @tparam U Type of the operand.
     * @param operand Divisor. Integer element: check builds stop on operand == 0
     *        (internal::check_integer_divisor); a floating one gives inf/NaN.
     * @return This proxy (see operator*=).*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementDivisible<T>
    Derived operator/=(this auto&& self, const U& operand) noexcept
    {
        internal::check_integer_divisor<T>(operand, "/=");
        if constexpr (std::is_integral_v<T> && std::is_integral_v<BaseT<U>> && !std::is_same_v<T, BaseT<U>>)
        {
            if (const BaseT<U> divisor = operand; internal::divisor_outside_element<T>(divisor)) [[unlikely]]
            {
                self = static_cast<T>(static_cast<T>(self) / divisor);
                return self;
            }
        }

        // Dividing by 1 changes nothing: no write, no read (see operator*=).
        if (is_compound_identity(operand))
        {
            return self;
        }
        self.template apply_compound_operation<U>(std::divides<>{}, operand);
        return self;
    }

    /**
     * @brief Divide by an operand that is not clean (e.g. int /= double):
     *        converted to T first, as operator+= does. An integer element
     *        divided by 0.5 is divided by 0 (check builds stop).
     * @tparam U Type of the operand.
     * @param operand Divisor, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementDivisible<T>
    [[deprecated("HPC WARNING: Type mismatch in /=: the operand is converted to the element type first.")]]
    Derived operator/=(this auto&& self, const U& operand) noexcept
    {
        return self.operator/=(static_cast<T>(operand));
    }

    /**
     * @brief Compute this element modulo @p operand in place. Integral T only
     *        (ElementModulable).
     * @tparam U Type of the operand.
     * @param operand Modulus. Check builds stop on operand == 0
     *        (internal::check_integer_divisor).
     * @return This proxy (see operator*=).*/
    template <typename U>
        requires IsCleanCompoundOp<T, U> && ElementModulable<T>
    Derived operator%=(this auto&& self, const U& operand) noexcept
    {
        internal::check_integer_divisor<T>(operand, "%=");
        if constexpr (std::is_integral_v<BaseT<U>> && !std::is_same_v<T, BaseT<U>>)
        {
            if (const BaseT<U> divisor = operand; internal::divisor_outside_element<T>(divisor)) [[unlikely]]
            {
                self = static_cast<T>(static_cast<T>(self) % divisor);
                return self;
            }
        }
        // A non-zero slot can land on zero (4 % 2): apply_compound_operation
        // counts it, so the chunk can reach "full first value" and fold.
        self.template apply_compound_operation<U>(modulo{}, operand);
        return self;
    }

    /**
     * @brief Modulo by an operand that is not clean (e.g. int %= long):
     *        converted to T first, as operator+= does.
     * @tparam U Type of the operand.
     * @param operand Modulus, converted to T.
     * @return This proxy (see the clean overload).*/
    template <typename U>
        requires(!IsCleanCompoundOp<T, U>) && std::is_convertible_v<U, T> && ElementModulable<T>
    [[deprecated("HPC WARNING: Type mismatch in %=: the operand is converted to the element type first.")]]
    Derived operator%=(this auto&& self, const U& operand) noexcept
    {
        return self.operator%=(static_cast<T>(operand));
    }

    /**
     * @brief Compound bitwise AND operator
     *
     * @tparam U Type of the value (must be integral)
     * @param operand Value to use for the AND operation
     * @return This proxy (see operator+=).
     * @note Requires T and U to be integral types
     * @note noexcept guaranteed
     */

    template <typename U>
    Derived operator&=(this auto&& self, const U& operand) noexcept
        requires std::is_integral_v<T> && std::is_integral_v<BaseT<U>>
    {
        self.template bitwise_assign<BaseT<U>>(static_cast<BaseT<U>>(operand),
                                               [](auto lhs, auto rhs) { return lhs & rhs; });
        return self;
    }

    /**
     * @brief Compound bitwise OR operator
     *
     * @tparam U Type of the value (must be integral)
     * @param operand Value to use for the OR operation
     * @return This proxy (see operator+=).
     * @note Requires T and U to be integral types
     * @note noexcept guaranteed
     */

    template <typename U>
    Derived operator|=(this auto&& self, const U& operand) noexcept
        requires std::is_integral_v<T> && std::is_integral_v<BaseT<U>>
    {
        self.template bitwise_assign<BaseT<U>>(static_cast<BaseT<U>>(operand),
                                               [](auto lhs, auto rhs) { return lhs | rhs; });
        return self;
    }

    /**
     * @brief Compound bitwise XOR operator
     *
     * @tparam U Type of the value (must be integral)
     * @param operand Value to use for the XOR operation
     * @return This proxy (see operator+=).
     * @note Requires T and U to be integral types
     * @note noexcept guaranteed
     */

    template <typename U>
    Derived operator^=(this auto&& self, const U& operand) noexcept
        requires std::is_integral_v<T> && std::is_integral_v<BaseT<U>>
    {
        self.template bitwise_assign<BaseT<U>>(static_cast<BaseT<U>>(operand),
                                               [](auto lhs, auto rhs) { return lhs ^ rhs; });
        return self;
    }

    // ------------------------------------------------------------------------
    // BitArray (T = Bit, bit.h): |= &= ^= with a bool operand (Bit is not
    // integral). `|= true` is `= true` and `&= false` is `= false`, plain writes
    // with the whole operator= protocol; the other operand writes nothing. Only
    // `^= true` reads: two threads updating the SAME element race, different
    // elements of one word do not.
    // ------------------------------------------------------------------------

    /// @brief `a[i] |= b` for BitArray: sets the element when @p operand is true.
    template <typename U>
    Derived operator|=(this auto&& self, const U& operand) noexcept
        requires is_packed_bit_v<T> && bit_operand_v<U>
    {
        if (static_cast<bool>(operand))
        {
            self = true;
        }
        return self;
    }

    /// @brief `a[i] &= b` for BitArray: clears the element when @p operand is false.
    template <typename U>
    Derived operator&=(this auto&& self, const U& operand) noexcept
        requires is_packed_bit_v<T> && bit_operand_v<U>
    {
        if (!static_cast<bool>(operand))
        {
            self = false;
        }
        return self;
    }

    /// @brief `a[i] ^= b` for BitArray: flips the element when @p operand is true.
    template <typename U>
    Derived operator^=(this auto&& self, const U& operand) noexcept
        requires is_packed_bit_v<T> && bit_operand_v<U>;

    /**
     * @brief Bitwise shift left -- clean types (Integral <<= Integral).
     *
     * @tparam U Type of the shift amount (must be integral)
     * @param operand Number of positions to shift
     * @return This proxy (see operator+=).
     */
    template <typename U>
        requires IsCleanShiftOp<T, U> && ElementShiftable<T>
    Derived operator<<=(this auto&& self, const U& operand) noexcept
    {
        // The shift's type is the promoted LEFT operand, not the common type: the
        // amount as an int, common_type_t<T, int> is that promoted type.
        self.template bitwise_assign<int>(static_cast<int>(static_cast<BaseT<U>>(operand)),
                                          [](auto lhs, auto rhs) { return lhs << rhs; });
        return self;
    }

    /** @brief Bitwise shift left — trap for non-integral shift amount. */
    template <typename U>
        requires(!IsCleanShiftOp<T, U>) && ElementShiftable<T>
    [[deprecated("HPC WARNING: Shift amount must be an integer to avoid precision issues.")]]
    Derived operator<<=(this auto&& self, const U& operand) noexcept
    {
        self.template bitwise_assign<int>(static_cast<int>(operand), [](auto lhs, auto rhs) { return lhs << rhs; });
        return self;
    }

    /**
     * @brief Compound right shift operator
     *
     * @tparam U Type of the shift amount (must be integral)
     * @param operand Number of positions to shift
     * @return This proxy (see operator+=).
     * @note Requires T and U to be integral types
     * @note noexcept guaranteed
     * @note An arithmetic shift for signed types (C++20): divides by 2^operand, rounding
     *       towards minus infinity
     */
    template <typename U>
        requires IsCleanShiftOp<T, U> && ElementShiftable<T>
    Derived operator>>=(this auto&& self, const U& operand) noexcept
    {
        // The shift's type is the promoted LEFT operand, not the common type: the
        // amount as an int, common_type_t<T, int> is that promoted type.
        self.template bitwise_assign<int>(static_cast<int>(static_cast<BaseT<U>>(operand)),
                                          [](auto lhs, auto rhs) { return lhs >> rhs; });
        return self;
    }

    /** @brief Bitwise shift right — trap. */
    template <typename U>
        requires(!IsCleanShiftOp<T, U>) && ElementShiftable<T>
    [[deprecated("HPC WARNING: Shift amount must be an integer.")]]
    Derived operator>>=(this auto&& self, const U& operand) noexcept
    {
        self.template bitwise_assign<int>(static_cast<int>(operand), [](auto lhs, auto rhs) { return lhs >> rhs; });
        return self;
    }

    /// @brief Bitwise complement of the element's value (read through read_pure()).
    [[nodiscard]] T operator~() const noexcept
        requires std::is_integral_v<T>
    {
        return ~read_pure();
    }

    /**
     * @brief Pre-increment operator
     * @return This proxy (see operator+=).
     * @details Implements: ++proxy
     */
    Derived operator++(this auto&& self) noexcept
        requires ElementIncrementable<T>;

    /**
     * @brief Pre-decrement operator
     * @return This proxy (see operator+=).
     * @details Implements: --proxy
     */
    Derived operator--(this auto&& self) noexcept
        requires ElementIncrementable<T>;

    /**
     * @brief Post-increment operator
     * @return Value before increment
     *
     * @details Implements: proxy++
     */
    T operator++(this auto&& self, int) noexcept
        requires ElementIncrementable<T>;

    /**
     * @brief Post-decrement operator
     * @return Value before decrement
     *
     * @details Implements: proxy--
     */
    T operator--(this auto&& self, int) noexcept
        requires ElementIncrementable<T>;

    /**
     * @brief Set the candidate-list flag of chunk @p chunk_index of array @p array_id.
     * @param array_id Array (table) number.
     * @param chunk_index Chunk index within that array.
     * @param flag New flag value (0: not queued).
     */
    static void set_candidate_flag(int array_id, int chunk_index, char flag) noexcept
    {
        FastCompPolicy::candidate_flags[array_id][chunk_index] = flag;
    }

    /// @brief The whole candidate-flag row for array @p array_id.
    static ChunkFlagRowT& candidate_flag_row(int array_id) noexcept
    {
        return FastCompPolicy::candidate_flags[array_id];
    }

    /// @brief Clear one chunk's candidate flag, so it may be queued again.
    /// @note Release store: whatever made the chunk a candidate must be visible
    ///       to the thread that next reads the flag.
    static void clear_candidate_flag(int array_id, int chunk_index) noexcept
    {
        FastCompPolicy::candidate_flags[array_id][chunk_index].store(0, std::memory_order_release);
    }

  private:
    /**
     * @brief Executes a write operation without parameters.
     * @tparam WriteFn Callable to execute.
     * @param write_fn Function to execute.
     */
    template <typename WriteFn>
    [[nodiscard]] CHUNK_FORCE_INLINE bool write_with_optional_lock_info(this Derived& self, WriteFn write_fn);

    /**
     * @brief Deferred-path tail: a dangerous rank still drives its pass.
     *
     * A write deferred because a compressor is in flight just leaves, unless
     * this rank's candidate list is flagged dangerous: it then runs
     * perform_compression() as the fast path would have (flush of its own deferred
     * ops, which waits for the compressors that may steal, then start()).
     * The other ranks just leave: their pass would flush the single op just
     * enqueued.
     *
     * @param thr Calling thread's rank.
     */
    void drive_compression_if_dangerous(this Derived& self, int thr) noexcept
    {
        if (CompressionManagerType::is_dangerous_list(thr)) [[unlikely]]
        {
            compression_mgr.run_slow_path([&] { self.perform_compression(); });
        }
    }

    /// @brief Pin the chunk geometry a deferred write must be replayed with.
    /// @param sz Element count per chunk at enqueue time; 0 means "not armed",
    ///        and chunk_size() then reads the live geometry instead.
    /// @param key Allocator affinity key at enqueue time (0: shared pool).
    /// @details Without this, replay would read the geometry through
    ///          #ptr_on_array_ -- which a re-chunk may have freed by then.
    void set_chunk_size_frozen(unsigned int sz, unsigned int key = 0) const noexcept
    {
        chunk_size_frozen_ = sz;
        alloc_key_frozen_  = key;
    }

    /// @brief Record the chunk index alone. @see set_this_and_chunk_index
    void set_chunk_index(int chunk_index) const noexcept
    {
        chunk_index_ = chunk_index;
    }

    /// @brief enqueue_deferred_write() for a compound arithmetic operation,
    ///        carrying @p operand and @p operation into the context.
    template <typename U, typename Op, typename AsyncBody>
    void enqueue_async_arithmetic(this Derived& self, const U& operand, Op operation, AsyncBody&& async_body);

    /// @brief Run @p lambda as a simple write, through the derived proxy.
    template <typename Lambda>
    void execute_operation(this Derived& self, Lambda&& lambda)
    {
        self.execute_simple_operation(std::forward<Lambda>(lambda));
    }

    /// @brief execute_operation() on the replay path, against @p ctx.
    template <typename Lambda>
    void execute_operation_async(this Derived& self, auto* ctx, Lambda&& lambda)
    {
        self.execute_simple_operation_async(ctx, std::forward<Lambda>(lambda));
    }

    /**
     * @brief Engine of every bitwise compound operator (&= |= ^= <<= >>=).
     *
     * @tparam U Type of the value to apply (must be integral)
     * @tparam Op Operation type (callable: T(T, T))
     * @param operand Value to use in the operation
     * @param operation Function applying the operation
     * @note Returns nothing: the operators return the proxy, whose conversion
     *       to T reads the resulting value (synchronised).
     * @note Thread-safe via write_with_optional_lock_info()
     * @note Increments CHUNK_STATS statistics if enabled, for every operator
     * @note Requires T and U to be integral types
     */
    template <typename U, typename Op>
    void bitwise_assign(this Derived& self, InT<U> operand, Op operation) noexcept
        requires std::is_integral_v<T> && std::is_integral_v<U>;

    /**
     * @brief Helper to execute an increment/decrement operation with optional async handling
     *
     * @tparam SyncOp  Callable applying the operation in place, now.
     * @tparam AsyncOp Callable `(ctx, proxy)` applying it later, on replay.
     * @param sync_op  Body run on the fast path.
     * @param async_op Body enqueued when the fast path refuses the write.
     * @note Materialises any foreign deferred write on this offset first: an
     *       in-place operation reads the current value, so a stale read here
     *       would clobber that write.
     */
    template <typename SyncOp, typename AsyncOp>
    void apply_inplace_operation(this Derived& self, SyncOp sync_op, AsyncOp async_op) noexcept;
};

} // namespace shrink_array

#include "chunk/internal/proxy_base_inline.h" // the template bodies
