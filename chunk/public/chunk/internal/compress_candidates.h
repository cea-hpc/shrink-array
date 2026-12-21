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
 * @file compress_candidates.h
 * @brief CompressCandidates: the compression-candidate lists of one
 *        (variant, element type), a base of TypeState.
 *
 * Its bodies are in compress_candidates_inline.h, which type_state.h
 * includes once TypeState is complete.
 */

#include <atomic>  // std::atomic (the pass threshold)
#include <tuple>   // std::get (erase_candidates_of_array)
#include <utility> // std::pair (removal_ranks)

#include "chunk/bit.h"                   // is_bool_like_v: bool and Bit share the bool path
#include "chunk/config.h"                // build_config::threaded
#include "chunk/internal/chunk_tuples.h" // ZeroComp, ZeroOrValueCompMap, ZeroAnyComp
#include "chunk/internal/immortal.h"     // Immortal: statics safe for global arrays

namespace shrink_array
{

/**
 * @brief The compression-candidate lists of one (variant, element type),
 *        shared by all its arrays: a base of TypeState, static state only.
 *
 * @details Chunks a write left eligible for compression, queued per rank and
 *          processed in batches by the compression passes. Since the store is
 *          shared across arrays, a destroyed or re-chunked array must remove
 *          its own entries -- see the remove_from_compress_list_* helpers. The
 *          three variants keep them in different containers (see
 *          compress_candidates_inline.h).
 *
 *          The members reached through TypeState only are protected:
 *          TypeState's overrides of TypeStateInterface forward to the passes
 *          below.
 *
 * @tparam ChunkT chunk variant template (zero, zero_or_value or zero_any)
 * @tparam T      stored element type
 */
template <template <typename> class ChunkT, typename T>
class CompressCandidates
{
  protected:
    static constexpr bool is_bool     = is_bool_like_v<T>; // bool and Bit (bit.h)
    static constexpr bool is_not_bool = !is_bool;

    /// @brief Compress every compressible chunk of this type now, ignoring the
    ///        candidate lists (TypeState::force_compress_all).
    static void force_compress();
    /// @brief Size the per-rank candidate lists to the team
    ///        (TypeState::resize_candidate_lists).
    static void resize_lists();
    /// @brief Does any of the @p n_thr per-rank candidate lists hold a chunk?
    ///        (TypeState::has_candidates)
    [[nodiscard]] static bool have_candidates(int n_thr);
    /// @brief Chunks in the first @p n_thr per-rank candidate lists
    ///        (TypeState::queued_candidates).
    [[nodiscard]] static std::size_t count_candidates(int n_thr);
    /// @brief Without write_marking (config.h), the start of a pass: rank @p thr of @p n_thr lists
    ///        the chunks that have a buffer, in its share of every array of this type.
    static void list_materialised(int thr, int n_thr);
    /// @brief Drain this type's candidate backlog
    ///        (TypeState::run_compress_pass).
    static void compress_pass(bool apply);

    /// @brief Set the candidate-list length that triggers a compression pass.
    /// @details Decides when trigger_compression_if_needed() flags a rank's
    ///          candidate list, hence how often compression runs at all.
    static void set_size_max_number_of_chunk_to_check_compress(int max_chunks)
    {
        size_max_number_of_chunk_to_check_compress.store(max_chunks, std::memory_order_relaxed);
    }

    /**
     * @brief Drop from @p candidates every queued candidate that belongs to @p array_id.
     *
     * @details The one place that knows a candidate tuple names its owning array
     *          in field <2>; the remove_from_compress_list_*_by_array_id helpers
     *          differ only in their traversal.
     *
     * @tparam Vec any sequence of candidate tuples.
     * @param candidates       the sequence to filter, modified in place.
     * @param array_id array index whose candidates are removed.
     */
    template <typename Vec>
    static void erase_candidates_of_array(Vec& candidates, int array_id) noexcept
    {
        std::erase_if(candidates, [array_id](const auto& tup) { return std::get<2>(tup) == array_id; });
    }

    /**
     * @brief The ranks whose lists a teardown removal walks: [first, last).
     * @details Every rank, unless @p own_rank_only: then the calling thread's
     *          alone. That is the teardown, inside a region, of an array no
     *          other rank has queued (internal::ArrayUsers) -- the other ranks
     *          are appending to their lists, which hold nothing of it.
     * @param nthr number of per-rank lists.
     * @param own_rank_only walk the calling thread's list only.
     */
    [[nodiscard]] static std::pair<int, int> removal_ranks(int nthr, bool own_rank_only) noexcept;

    // Serial counterpart of zero_candidates_thr (likewise
    // zero_any_candidates). Declared in EVERY build, empty under
    // OpenMP, for the reason given at reuse_lists_by_size_.
    static inline constinit internal::Immortal<ZeroComp<ChunkT, T>> zero_candidates_storage_{};
    static ZeroComp<ChunkT, T>&                                     zero_candidates; // defined below the class (nvc++)

    // Atomic: set on the cold path (under its lock), read by every write.
    static inline constinit std::atomic<int> size_max_number_of_chunk_to_check_compress{0};

  public:
    /// @brief Candidate-list length that triggers a compression pass.
    [[nodiscard]] static int get_size_max_number_of_chunk_to_check_compress() noexcept
    {
        return size_max_number_of_chunk_to_check_compress.load(std::memory_order_relaxed);
    }
    // Serial-only on purpose: under OpenMP it would return the always-empty
    // serial store while the candidates sit per thread, so the constraint makes
    // a call fail to compile there.
    /// @brief The zero_any candidate list (serial builds: a single one).
    static auto& get_zero_any_candidates() noexcept
        requires(!build_config::threaded)
    {
        return zero_any_candidates;
    }
    /// @brief Rank @p thr's zero_any candidate list (the single one in a
    ///        serial build).
    static auto& get_zero_any_candidates([[maybe_unused]] int thr) noexcept;

    /// @brief Serial builds: is the single zero_any list empty? Threaded builds:
    ///        is the per-rank store still unsized (no rank list exists yet)? It
    ///        does not look inside the per-rank lists (has_queued() does).
    [[nodiscard]] static bool is_zero_any_candidates_empty() noexcept;

    /**
     * @brief Drop every queued zero_any candidate pointing into [@p lo, @p hi).
     *
     * @details Teardown removal by CHUNK-POINTER RANGE: candidates hold
     *          &chunk_list_[j], so filtering on the array's chunk_list_ span
     *          guarantees no pointer into it survives teardown. The by-array_id
     *          form can MISS entries whose array_id a rechunk identity swap
     *          shifted; the dangling zero_any::Chunk* would then be double-freed by a
     *          later compression pass.
     *
     * @param lo first address of the array's chunk_list_ span
     * @param hi one past its last address
     * @param own_rank_only walk the calling thread's list only (removal_ranks()).
     * @note In plain fast-block-compression builds (GNU, no OMPT) this cleanup is
     *       the ONLY one: the built-in vec_tup.clear() runs only under OMPT.
     */
    static void
    remove_from_zero_any_candidates_by_ptr_range(const void* lo, const void* hi, bool own_rank_only = false) noexcept;

    /**
     * @brief Drop every queued zero_any candidate of array @p array_id, in every
     *        rank's list (zero_any::Array::clear_core and rechunk_to).
     * @param array_id array index whose candidates are removed
     * @param own_rank_only walk the calling thread's list only (removal_ranks()).
     * @note Keeps other arrays' candidates. At teardown prefer
     *       remove_from_zero_any_candidates_by_ptr_range() (see why there).
     */
    static void remove_from_zero_any_candidates_by_array_id(int array_id, bool own_rank_only = false) noexcept;

    /**
     * @brief zero_or_value analogue: drop every queued zero_or_value candidate for @p array_id.
     *
     * @details Removes the matching tuples from every rank and second-value
     *          bucket, WITHOUT compressing. Called from zero_or_value::Array::clear_core()
     *          so no zero_or_value::Chunk* of a torn-down or re-chunked array dangles there.
     *
     * @param array_id array index whose candidates are removed
     * @param own_rank_only walk the calling thread's list only (removal_ranks()).
     * @note OpenMP builds only: a serial build queues no zero_or_value candidate (fast
     *       block compression is OpenMP-only), so there is nothing to drop.
     */
    static void remove_from_zero_or_value_candidates_by_array_id([[maybe_unused]] int array_id,
                                                                 bool                 own_rank_only = false) noexcept;

    /// @brief Drop every queued zero candidate of array @p array_id
    ///        (zero::Array::clear_core and rechunk_to).
    /// @details Removes this array's candidates without compressing, and keeps
    ///          other arrays' intact.
    static void remove_from_zero_candidates_by_array_id(int array_id, bool own_rank_only = false) noexcept;

    /// @brief zero_or_value's candidate lists: per rank, one list per second value.
    static inline constinit internal::Immortal<ZeroOrValueCompMap<ChunkT, T>>
                                          zero_or_value_candidates_map_thr_storage_{};
    static ZeroOrValueCompMap<ChunkT, T>& zero_or_value_candidates_map_thr; // defined below the class (nvc++)

    /**
     * @brief Rank @p thr's candidate list for second value @p key, or null
     *        when the key has none (OpenMP builds: the per-rank store).
     * @details A lookup, never operator[]: a miss would insert a null entry, from
     *          the write path, into a map other ranks read (has_queued,
     *          the rank-0 emptiness probe).
     */
    template <typename Key>
    [[nodiscard]] static auto* compress_candidates(int thr, const Key& key) noexcept
    {
        auto&      by_value = zero_or_value_candidates_map_thr[thr];
        const auto it       = by_value.find(key);
        return it != by_value.end() ? it->second.get() : nullptr;
    }
    /// @brief zero_or_value: per rank, one list per second-value index, copied by
    ///        zero_or_value::Array into zero_or_value_candidates_map_thr when it
    ///        registers a second value.
    static inline constinit internal::Immortal<ZeroOrValueCompThr<ChunkT, T>> zero_or_value_candidates_thr_storage_{};
    static ZeroOrValueCompThr<ChunkT, T>& zero_or_value_candidates_thr; // defined below the class (nvc++)
    /// @brief zero_any's per-rank candidate lists.
    static inline constinit internal::Immortal<ZeroAnyCompThr<ChunkT, T>> zero_any_candidates_thr_storage_{};
    static ZeroAnyCompThr<ChunkT, T>& zero_any_candidates_thr; // defined below the class (nvc++)
    /// @brief zero's per-rank candidate lists.
    static inline constinit internal::Immortal<ZeroCompThr<ChunkT, T>> zero_candidates_thr_storage_{};
    static ZeroCompThr<ChunkT, T>& zero_candidates_thr; // defined below the class (nvc++)
    /// @brief zero_any's single candidate list of a serial build.
    static inline constinit internal::Immortal<ZeroAnyComp<ChunkT, T>> zero_any_candidates_storage_{};
    static ZeroAnyComp<ChunkT, T>& zero_any_candidates; // defined below the class (nvc++)
};

// The references, out of the class for nvc++ (chunk/internal/immortal.h).
template <template <typename> class ChunkT, typename T>
ZeroComp<ChunkT, T>& CompressCandidates<ChunkT, T>::zero_candidates =
    CompressCandidates<ChunkT, T>::zero_candidates_storage_.value;
template <template <typename> class ChunkT, typename T>
ZeroOrValueCompMap<ChunkT, T>& CompressCandidates<ChunkT, T>::zero_or_value_candidates_map_thr =
    CompressCandidates<ChunkT, T>::zero_or_value_candidates_map_thr_storage_.value;
template <template <typename> class ChunkT, typename T>
ZeroOrValueCompThr<ChunkT, T>& CompressCandidates<ChunkT, T>::zero_or_value_candidates_thr =
    CompressCandidates<ChunkT, T>::zero_or_value_candidates_thr_storage_.value;
template <template <typename> class ChunkT, typename T>
ZeroAnyCompThr<ChunkT, T>& CompressCandidates<ChunkT, T>::zero_any_candidates_thr =
    CompressCandidates<ChunkT, T>::zero_any_candidates_thr_storage_.value;
template <template <typename> class ChunkT, typename T>
ZeroCompThr<ChunkT, T>& CompressCandidates<ChunkT, T>::zero_candidates_thr =
    CompressCandidates<ChunkT, T>::zero_candidates_thr_storage_.value;
template <template <typename> class ChunkT, typename T>
ZeroAnyComp<ChunkT, T>& CompressCandidates<ChunkT, T>::zero_any_candidates =
    CompressCandidates<ChunkT, T>::zero_any_candidates_storage_.value;

} // namespace shrink_array
