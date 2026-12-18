/*
 * Copyright 2024-2026 CEA (www.cea.fr)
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
 * @file static_const_array.h
 * @brief A ladder of fixed-size buckets, for allocations too small to deserve a
 *        slab allocator of their own.
 *
 * fast_alloc::SizeClassLadder holds fifteen fast_alloc::TCTypeAllocatorEBC buckets, 4 bytes to
 * 65536, and routes a request to the smallest one that fits. A larger request
 * is not an error: the lookup returns null and the caller falls back to malloc,
 * hence the free path's bool -- "the ladder took it" or "it was never mine".
 *
 * @par Who uses it
 * fast_alloc::TypeAllocator, hence InPayloadSlab's `operator new` (slab HEADER objects, not
 * payloads; serial builds only, tc_allocator.cpp), and fast_alloc::BlkAllocator, the entry
 * point for code outside the library.
 *
 * @par Threading
 * A bucket is not thread-safe: every ladder access inside a parallel region
 * holds ladder_mutex(). To keep frees from serialising, a freed block is
 * batched in a per-thread fast_alloc::FreeBatch, released at once when the batch fills.
 *
 * Allocation and free hold the same mutex, so they exclude each other. It is
 * the ladder's own (it replaced `omp critical(fast_alloc_ladder)`, threads
 * branch step 2): never shared with a lock of the caller's, and not reentrant
 * -- nothing that runs under it may allocate from or free to the ladder.
 *
 * @par Configuration
 * The macros are read in alloc_config.h; the bodies branch with `if constexpr`.
 * What still has to be a directive, and why, is written at each site.
 */

#include <array>   // std::array
#include <bit>     // std::bit_width (bucket_index)
#include <cassert> // TypeAllocator::alloc: the size its free will route by
#include <cstddef> // std::size_t, std::byte (the header offset)
#include <mutex>   // std::mutex (ladder_mutex)
#include <tuple>   // std::tuple, std::get, std::apply (the ladder)

#include "fast_allocators/internal/raw_memory.h" // load_from_bytes, store_to_bytes
#include "fast_allocators/internal/svalloc.h"    // fast_alloc::alignment
#include "fast_allocators/internal/pmp_alloc.h" // FAST_ALLOC_PMP_MAX_THREADS / FAST_ALLOC_PMP_THREAD_RANK / FAST_ALLOC_PMP_IN_PARALLEL_REGION

#include "fast_allocators/internal/int_alloc.h"    // int_alloc, int_free, int_alloc_align, int_free_align
#include "fast_allocators/internal/alloc_config.h" // alloc_config::use_std_alloc
#include "fast_allocators/tc_allocator.h"          // TCTypeAllocatorEBC

namespace fast_alloc
{

/**
 * @brief A per-thread batch of blocks freed but not yet returned to the ladder.
 *
 * @details A free inside a parallel region only records the block here; the
 *          batch is handed back when it fills -- one critical section instead
 *          of one per free.
 *
 * @note One instance exists, SizeClassLadder::free_batch().
 *
 * @warning A batch that is still filling holds blocks that are free but not
 *          reusable: they belong to no bucket's free list until the flush.
 *
 * @warning The per-rank arrays are sized ONCE (#n_thr = FAST_ALLOC_PMP_MAX_THREADS,
 *          before main) and indexed unchecked: callers must bound the rank
 *          (try_free_block() frees a rank >= #n_thr's blocks at once).
 */
class FreeBatch
{
  private:
    /// @brief Batch capacity, in blocks. The other bound is 4 MiB of payload.
    static constexpr int max_free_elem = 10000;

    int* batched_bytes_{nullptr}; ///< Per rank: bytes batched, bounded at 4 MiB.

  public:
    using IntMaxFreeElem  = std::array<int, max_free_elem>;   ///< One rank's batched sizes.
    using VoidMaxFreeElem = std::array<void*, max_free_elem>; ///< One rank's batched blocks.

    /// @brief Allocates the four per-thread arrays, sized by FAST_ALLOC_PMP_MAX_THREADS.
    ///        A serial build allocates nothing (pointers stay null, never reached).
    FreeBatch();

    /// @brief Frees them. Does NOT release blocks still held in a batch.
    ~FreeBatch();

    // Owns the four arrays: a copy would free them twice.
    FreeBatch(const FreeBatch&)            = delete;
    FreeBatch& operator=(const FreeBatch&) = delete;
    FreeBatch(FreeBatch&&)                 = delete;
    FreeBatch& operator=(FreeBatch&&)      = delete;

    /**
     * @brief Record one freed block, if the batch still has room.
     * @param ptr The block.
     * @param sz Its size, needed to route it to the right bucket at flush time.
     * @param thr_rank The calling thread's rank.
     * @return TRUE when the batch is FULL and @p ptr was NOT recorded -- the
     *         caller must then free @p ptr itself and flush the batch. False
     *         means it was taken.
     * @note The return reads "did this overflow", not "did this succeed".
     *
     * @note NOT const, like reset(): both mutate the batch, through member
     *       pointers, which is the only reason const would compile.
     */
    bool push_back(void* ptr, int sz, int thr_rank);

    /// @brief Forget the batch. Call only after its blocks have been released.
    void reset(int thr_rank) noexcept
    {
        batched_bytes_[thr_rank] = n_batched[thr_rank] = 0;
    }

    VoidMaxFreeElem* batched_blocks{nullptr}; ///< Per rank: the batched blocks.
    IntMaxFreeElem*  batched_sizes{nullptr};  ///< Per rank: their sizes.
    int*             n_batched{nullptr};      ///< Per rank: how many are batched.

    /// @brief Ranks the four arrays were sized for (FAST_ALLOC_PMP_MAX_THREADS at
    ///        construction); 0 in a serial build, which allocates nothing.
    int n_thr = 0;
};

/**
 * @brief The bucket ladder itself, and the entry points that walk it.
 *
 * @details All static: one ladder per process. The class scopes the buckets and
 *          is the base of the front ends (fast_alloc::BlkAllocator by size,
 *          fast_alloc::FixedSizeAllocator by type).
 *
 * @note The `*Int` methods are the bare lookup; the others add the size bound
 *       and, in a parallel region, the critical section. Call the outer ones.
 */
class SizeClassLadder
{
  public:
    // Per-thread batching of freed blocks: threaded free path only, declared in
    // every build so that body type-checks serially.

    /// @brief Return thread @p thr_rank's batched blocks to the ladder.
    /// @warning Does NOT reset the batch; the caller must call
    ///          FreeBatch::reset() or the same blocks are freed twice.
    static void clear_free_batch(int thr_rank);

    /// @brief Flush every thread's batch and reset it.
    /// @warning Quiescent point only: no rank may be freeing meanwhile (no
    ///          ladder_mutex() here). Called by the chunk library's OMPT
    ///          parallel_end callback, so a region's parked blocks do not
    ///          outlive it.
    static void clear_free_batch();

    /// @brief The ladder's buckets, smallest first: element sizes 4 << i bytes.
    using Ladder = std::tuple<TCTypeAllocatorEBC<4, size_block>,
                              TCTypeAllocatorEBC<8, size_block>,
                              TCTypeAllocatorEBC<16, size_block>,
                              TCTypeAllocatorEBC<32, size_block>,
                              TCTypeAllocatorEBC<64, size_block>,
                              TCTypeAllocatorEBC<128, size_block>,
                              TCTypeAllocatorEBC<256, size_block>,
                              TCTypeAllocatorEBC<512, size_block>,
                              TCTypeAllocatorEBC<1024, 2 * size_block>,
                              TCTypeAllocatorEBC<2048, 4 * size_block>,
                              TCTypeAllocatorEBC<4096, 8 * size_block>,
                              TCTypeAllocatorEBC<8192, 16 * size_block>,
                              TCTypeAllocatorEBC<16384, 16 * size_block>,
                              TCTypeAllocatorEBC<32768, 16 * size_block>,
                              TCTypeAllocatorEBC<65536, 32 * size_block>>;

    /// @brief How many buckets the ladder has.
    static constexpr std::size_t n_buckets = std::tuple_size_v<Ladder>;

    /// @brief Largest size the ladder serves, in bytes: its top bucket's.
    ///        Past it, get_block_alloc() returns null and the caller uses malloc.
    /// @note `int`: try_free_block() compares an `int` size with it, the front ends a
    ///       `size_t` one, and neither mixes signedness against a variable.
    static constexpr int max_const_block_size = 65536;

    /**
     * @brief The ladder: one bucket per size class, 4 bytes up to 65536.
     *
     * @details Block size grows with element size so a bucket always holds a
     *          useful number of elements -- 1 MiB up to the 512-byte class,
     *          then doubling to 16 MiB at 8192 bytes, 16 MiB up to 32768, and
     *          32 MiB for the 65536-byte one.
     *
     * @warning IMMORTAL, and the leak is deliberate: see the comment below.
     */
    // IMMORTAL: a never-deleted heap object, like the arenas in slab_arena.h
    // (rationale there). These buckets allocate InPayloadSlab HEADER objects
    // (TypeAllocator<InPayloadSlab>). Do not make it a plain static: its exit-time
    // destruction is unordered against other units' statics, e.g. a never-used
    // variant's ChunkBase::allocator_pool_serial_, whose destructor would then
    // walk already-unmapped memory.
    //
    // A function-local static, not a `static inline Ladder& = *new Ladder()`
    // member: that reference is DYNAMICALLY initialised only in the units that
    // include this header, so a global array built from another unit could see
    // a null ladder. The local static is built at first use, whatever the order.
    [[nodiscard]] static Ladder& buckets()
    {
        static auto* const ladder = new Ladder();
        return *ladder;
    }

    /// @brief The bucket get_block_alloc_int() / free_block_with_int() use for
    ///        @p sz bytes: the smallest that holds it, the top one past 32768.
    [[nodiscard]] static constexpr std::size_t bucket_index(unsigned int sz) noexcept
    {
        if (sz <= 4)
        {
            return 0;
        }
        // (2^(k-1), 2^k] -> bucket k - 2, the one of 2^k bytes.
        const auto bucket = static_cast<std::size_t>(std::bit_width(sz - 1));
        return bucket - 2 < n_buckets ? bucket - 2 : n_buckets - 1;
    }

  protected:
    /**
     * @brief Take a block of at least @p sz bytes from the ladder.
     * @param sz Requested size in bytes.
     * @return The block, or NULL when @p sz exceeds max_const_block_size --
     *         which is not a failure, it means "too big for the ladder" and the
     *         caller should fall back to malloc.
     * @note Takes the critical section when called inside a parallel region.
     */
    static void* get_block_alloc(unsigned int sz);

    /**
     * @brief Give a block back to the ladder.
     * @param sz The size it was requested with.
     * @param ptr The block.
     * @return TRUE if the ladder took it; FALSE if @p sz is past the top bucket,
     *         meaning the block came from malloc and the caller must free it.
     * @note Inside a parallel region the block is batched rather than returned
     *       immediately. @see FreeBatch
     */
    static bool try_free_block(int sz, void* ptr);

  private:
    /// @brief Bare ladder lookup: smallest bucket that fits @p sz.
    /// @return Null if @p sz is past the top bucket. Not locked, not bounded.
    static void* get_block_alloc_int(unsigned int sz);

    /// @brief Bare ladder release, the counterpart of get_block_alloc_int().
    /// @pre @p ptr came from the bucket that @p sz selects.
    static void free_block_with_int(int sz, void* ptr);

    /// @brief Run @p func on bucket @p bucket of the ladder; its result, if any.
    /// @pre @p bucket < n_buckets.
    template <typename F>
    static decltype(auto) with_bucket(std::size_t bucket, F&& func);

    /// @brief The per-thread batches. IMMORTAL and built at first use, like the
    ///        ladder: a global array frees through them before main and after
    ///        it returns.
    [[nodiscard]] static FreeBatch& free_batch()
    {
        static auto* const batches = new FreeBatch();
        return *batches;
    }

    /// @brief The lock of the ladder inside a parallel region (see Threading
    ///        at the top of this file). IMMORTAL and built at first use, like
    ///        the ladder it guards, for the same reason.
    [[nodiscard]] static std::mutex& ladder_mutex()
    {
        static auto* const mutex = new std::mutex();
        return *mutex;
    }
};

static_assert(SizeClassLadder::bucket_index(SizeClassLadder::max_const_block_size) == SizeClassLadder::n_buckets - 1 &&
                  SizeClassLadder::bucket_index(SizeClassLadder::max_const_block_size / 2) ==
                      SizeClassLadder::n_buckets - 2,
              "max_const_block_size must be the size of the ladder's top bucket");

/**
 * @brief Ladder front end that falls back to malloc, by size. PUBLIC API.
 * @details Try a bucket; past the top of the ladder, int_alloc()/int_free().
 *          free_block() works out which from the size again.
 *
 *          Two pairs, never mixed: alloc_block()/free_block(size) when the
 *          caller knows the size at free time, alloc_array()/free_array() when it
 *          does not (a `fast_alloc::alignment`-byte header keeps it as a
 *          size_t). Every size is compared with the ceiling in size_t, before
 *          any narrowing.
 *          Thread-safety: within ONE team of the backend only, no nesting, no
 *          other threads -- a thread is its pmp::thread_rank() (two teams share
 *          ranks, hence batches), and outside a region no lock is taken.
 *
 *          Not called by shrink-array: the entry point for outside code,
 *          exercised by blk_allocator_validation.
 */
struct BlkAllocator : public SizeClassLadder
{
    /// @brief A block of @p size bytes, from the ladder or from malloc.
    static void* alloc_block(size_t size);

    /// @brief Give back a block from alloc_block().
    /// @param ptr  The block; null is a no-op.
    /// @param size Must be the size it was allocated with -- that is what decides
    ///        whether it goes to the ladder or to int_free().
    static void free_block(void* ptr, size_t size);

    /**
     * @brief A block of @p size bytes that remembers its own size.
     * @return A pointer past a header of `fast_alloc::alignment` bytes holding @p size,
     *         so free_array() needs no size argument. The alignment padding is
     *         what makes the returned pointer suitably aligned.
     */
    static void* alloc_array(size_t size);

    /// @brief Give back an alloc_array() block, reading its size from its header.
    static void free_array(void* user_ptr);
};

/**
 * @brief Ladder front end for a fixed element TYPE.
 *
 * @tparam ElemT The type whose `sizeof` is the block size.
 *
 * @details Same fallback as fast_alloc::BlkAllocator. The size is a constant, so
 *          bucket_index() folds.
 *
 *          The library's one instantiation is TypeAllocator<InPayloadSlab> (slab
 *          headers, serial builds only); chunks and their buffers never come here.
 */
template <typename ElemT>
class FixedSizeAllocator : private SizeClassLadder
{
  public:
    /// @brief One block of `sizeof(ElemT)` bytes.
    static void* alloc_block();

    /// @brief Give back a block from alloc_block().
    static void free_block(void* ptr);
};

/**
 * @brief The name the rest of the library allocates small objects through.
 *
 * @tparam T The object type. It selects the fast_alloc::FixedSizeAllocator instantiation;
 *         the size actually comes from the argument.
 *
 * @details Lets InPayloadSlab::operator new (tc_allocator.cpp, serial builds) use
 *          the ladder without tc_allocator.h knowing it.
 */
template <typename T>
struct TypeAllocator
{
    /// @brief A block of @p size bytes for a T.
    /// @pre `size == sizeof(T)`: free() routes by sizeof(T), so any other size
    ///      (an operator new reached by a larger derived class) would go back
    ///      to the wrong bucket.
    static void* alloc([[maybe_unused]] size_t size)
    {
        assert(size == sizeof(T) && "TypeAllocator: free() routes by sizeof(T)");
        return FixedSizeAllocator<T>::alloc_block();
    }
    /// @brief Give it back.
    /// @warning Routes by `sizeof(T)`. @see FixedSizeAllocator::free_block
    static void free(void* ptr)
    {
        FixedSizeAllocator<T>::free_block(ptr);
    }
};

/**
 * @brief Total what every allocator in the process is holding.
 * @param sum_used_size Bytes ever carved out of a block.
 * @param sum_live_bytes Bytes currently handed out.
 * @param alloc_sz Bytes held in blocks, whether handed out or not.
 * @details Walks the ladder, then the registry of fast_alloc::TCTypeAllocator instances.
 * @note Only a serial build fills the registry, so a threaded build reports
 *       the ladder alone.
 */
void compute_sum_allocated_size_tc_alloc(size_t& sum_used_size, size_t& sum_live_bytes, size_t& alloc_sz);

} // namespace fast_alloc

#include "fast_allocators/internal/static_const_array_inline.h" // the template bodies
