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

// Out-of-line template method bodies for ArrayChunkBase<Derived>. Included at the
// end of array_chunk_base.h (after the class), so every TU that uses the class
// sees the definitions. Kept separate to keep array_chunk_base.h to declarations.
#include <algorithm>   // std::min, std::max (push_back)
#include <cstdint>     // std::int64_t
#include <iterator>    // std::forward_iterator, std::distance (assign)
#include <limits>      // std::numeric_limits (push_back)
#include <new>         // std::bad_alloc (resize_storage)
#include <stdexcept>   // std::out_of_range (at()), std::length_error (check_length)
#include <string>      // std::string (check_length's message)
#include <type_traits> // std::is_signed_v (check_length)
#include <array>       // std::array (the bulk-read buffer)
#include <atomic>      // std::atomic_thread_fence (sync_chunk_dirty)
#include <concepts>    // std::invocable (for_each_span's run overload)
#include <cstddef>     // std::size_t
#include <span>        // std::span
#include <utility>     // std::swap

#include "chunk/internal/array_chunk_base.h" // ArrayChunkBase, the class these bodies belong to
#include "chunk/internal/type_state_registry_decl.h" // TypeStateRegistry::ensure_manager, from create (bodies: type_state_registry.h)
#include "chunk/config.h"                            // build_config::chunk_dynamic, chunk_config::CheckNaN
#include "chunk/internal/chunk_size_policy.h" // chunk_size_error, register_runtime_chunk_size / set_thread_chunk_size
#include "chunk/internal/pmp_chunk.h"         // CHUNK_PMP_IN_PARALLEL_REGION, pmp::parallel_sum, pmp::current_team
#include "chunk/phases.h"                     // parallel_phase -- write_range_by_chunks
#include "chunk/internal/parallel_storage_init.h" // use_own_team -- write_range_by_chunks
#include "chunk/internal/cold_path_lock.h"        // ColdPathLock: construction, teardown, resize
#include "chunk/internal/array_ids.h"             // ArrayIds: the array_id taken and given back
#include "chunk/internal/array_users.h"           // ArrayUsers: a row per array
#include "chunk/log.h"                            // CHUNK_LOG (set_chunk_size refusal)
#include "chunk/internal/chunk_stats.h"           // inc_chunk_dirty_gate (sync_chunk, CHUNK_STATS)

namespace shrink_array
{

template <typename Derived>
void ArrayChunkBase<Derived>::check_length(IndexType count, const char* who)
{
    // Refused here: cast to size_type, a negative count is a huge one.
    if constexpr (std::is_signed_v<IndexType>)
    {
        if (count < 0) [[unlikely]]
        {
            throw std::length_error(std::string("shrink_array: ") + who + ": negative element count");
        }
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::create(this Derived& self, IndexType sz)
{
    check_length(sz, "constructor");
    const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
    // The first array of this element type registers its manager; every
    // later one pays a guard load. See TypeStateRegistry.
    TypeStateRegistry::ensure_manager<ManagerType>();

    self.create_common();
    try
    {
        self.rebuild_storage(sz);
    }
    catch (...)
    {
        self.undo_construction();
        throw;
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::create_common(this Derived& self)
{
    self.chunk_count_ = 0;

    chunk_config::CheckNaN<chunk_config::do_check>::update(true);

    const int array_id = internal::ArrayIds<ChunkType>::take();
    try
    {
        internal::ArrayUsers<ChunkType>::resize(internal::ArrayIds<ChunkType>::count());

        // In ALL modes, do not gate on use_fast_block_compression: zero_any::Proxy needs
        // its array_* containers (array_second_value, ...) in a serial build too; for
        // zero::Proxy / zero_or_value::Proxy it is a no-op stub there.
        ProxyType::resize_chunk_tables(internal::ArrayIds<ChunkType>::count());
        self.pre_create_hook(array_id);
    }
    catch (...)
    {
        internal::ArrayIds<ChunkType>::give_back(array_id);
        throw;
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::undo_construction(this Derived& self) noexcept
{
    self.clear();
    if constexpr (!is_zero_any_family_v<ChunkType>) // zero_any's clear() did it
    {
        ProxyType::release_chunk_tables(ProxyType::array_registry->get_array_id(self.registry_key()));
    }
    self.retire_identity();
}

template <typename Derived>
template <typename SizeTables>
int ArrayChunkBase<Derived>::resize_storage(this Derived& self, IndexType count, SizeTables&& size_tables)
{
    const int old_chunk_count = self.chunk_count_;
    const int new_chunk_count = self.chunks_for(count);

    if (new_chunk_count >= old_chunk_count)
    {
        self.await_chunk_readers();
        parallel_storage_init::resize_unfilled(self.chunk_list_, static_cast<std::size_t>(new_chunk_count));
        self.reallocate_dirty_bitset(old_chunk_count, new_chunk_count);
        // An array built empty (the default) only becomes worth its own slabs here.
        self.assign_alloc_key(new_chunk_count);
        size_tables(old_chunk_count, new_chunk_count);

        // Nothing throws from here on.
        self.chunk_count_ = new_chunk_count;
        self.set_element_count(count);
    }
    else
    {
        self.chunk_count_ = new_chunk_count;
        self.set_element_count(count);
        // Release the dropped chunks' buffers NOW (~Chunk() releases nothing, and the
        // teardown loops stop at self.chunk_count_). The caller's pass left none of them queued.
        self.release_chunk_range(new_chunk_count, old_chunk_count);
        self.await_chunk_readers();
        self.chunk_list_.resize(static_cast<std::size_t>(new_chunk_count));
        try
        {
            self.reallocate_dirty_bitset(old_chunk_count, new_chunk_count);
            size_tables(old_chunk_count, new_chunk_count);
        }
        catch (const std::bad_alloc&) // NOLINT(bugprone-empty-catch): the longer tables serve
        {
            // kept at their old length, which covers the shorter array
        }
    }
    // The compression threshold and the reuse budget follow the chunks alive.
    ManagerType::inc_total_chunk_create(new_chunk_count - old_chunk_count);
    ManagerType::compute_max_parked_buffers();
    ManagerType::compute_size_max_number_of_chunk_to_check_compress();
    return old_chunk_count;
}

template <typename Derived>
void ArrayChunkBase<Derived>::retire_identity() noexcept
{
    auto&     registry = *ProxyType::array_registry;
    const int array_id = registry.get_array_id(this->registry_key());
    registry.erase(this->registry_key());
    if (array_id < 0) [[unlikely]]
    {
        return; // not registered: no id to give back
    }
    internal::ArrayUsers<ChunkType>::forget(array_id);
    internal::ArrayIds<ChunkType>::give_back(array_id);
}

template <typename Derived>
bool ArrayChunkBase<Derived>::is_written_at(this const Derived& self, int chunk_index) noexcept
{
    if constexpr (has_chunk_written_v<Derived>)
    {
        // zero_or_value::Array: zero_or_value::Chunk::written() needs the second-value index.
        return self.chunk_written(chunk_index);
    }
    else
    {
        // zero::Array and zero_any::Array: the chunk knows by itself.
        return self.chunk_list_[chunk_index].written();
    }
}

template <typename Derived>
std::expected<void, ChunkSizeError>
ArrayChunkBase<Derived>::try_set_chunk_size([[maybe_unused]] unsigned int new_chunk_size) noexcept
{
    // Same rule as rechunk_to() (this is also its path on an empty array):
    // check_chunk_size, a power of two or a multiple of 64 and at most
    // const_buffer_size -- a wider chunk reads the shared constant buffers out
    // of bounds. Refused, geometry kept. A static build has its compiled size only.
    if constexpr (build_config::chunk_dynamic)
    {
        // As try_set_active_chunk_size(): the size set only when accepted.
        if (const auto valid = check_chunk_size(new_chunk_size); !valid) [[unlikely]]
        {
            return valid;
        }
        // An array that has chunks keeps its geometry: the new size would only
        // change how indices map onto chunks laid out at the old one (a[i]
        // reads another element).
        // rechunk_to() moves the elements. The same size stays accepted: it
        // changes no mapping.
        if (chunk_count_ != 0 && new_chunk_size != size_policy_.size()) [[unlikely]]
        {
            return std::unexpected(ChunkSizeError::has_chunks);
        }
        // The size's allocators and lists must exist. Registering them writes tables
        // the other threads of a region read without a lock: a size never used
        // before is refused there.
        if (!runtime_chunk_size_registered(new_chunk_size))
        {
            if (CHUNK_PMP_IN_PARALLEL_REGION) [[unlikely]]
            {
                return std::unexpected(ChunkSizeError::in_parallel_region);
            }
            register_runtime_chunk_size(new_chunk_size);
        }
        size_policy_.set_size(new_chunk_size);
        // This thread's active size, so that its allocations route there.
        set_thread_chunk_size(new_chunk_size);
        return {};
    }
    else
    {
        if (new_chunk_size != static_chunk_size)
        {
            return std::unexpected(ChunkSizeError::fixed_geometry);
        }
        return {}; // the compiled size, already the array's (StaticChunkSize)
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::set_chunk_size([[maybe_unused]] unsigned int new_chunk_size) noexcept
{
    // A static build ignores the call, as it always has (no message): the
    // geometry is the compiled one, whatever the caller asks.
    if (const auto set = try_set_chunk_size(new_chunk_size); !set && set.error() != ChunkSizeError::fixed_geometry)
        [[unlikely]]
    {
        warn_chunk_size_refused("set_chunk_size", new_chunk_size, set.error());
    }
}

template <typename Derived>
int ArrayChunkBase<Derived>::written_chunk_count(this const Derived& self)
{
    int        n_written;
    const int  chunk_count = self.chunk_count_;
    const auto lbd         = [&](int chunk_index) { return static_cast<int>(self.is_written_at(chunk_index)); };

    // Inside a region: the calling thread counts them all (an orphaned
    // `omp for` would give each caller a partial count).
    if (CHUNK_PMP_IN_PARALLEL_REGION)
    {
        n_written = 0;
        for (int j = 0; j < chunk_count; ++j)
        {
            n_written += lbd(j);
        }
    }
    else
    {
        n_written =
            pmp::parallel_sum<int, 1>(0, chunk_count, pmp::Options{}, [&](int j, auto& acc) { acc[0] += lbd(j); })[0];
    }
    return n_written;
}

template <typename Derived>
int ArrayChunkBase<Derived>::written_chunk_count_seq(this const Derived& self)
{
    int written_count = 0;
    for (int j = 0; j < self.chunk_count_; ++j)
    {
        written_count += static_cast<int>(self.is_written_at(j));
    }
    return written_count;
}

template <typename Derived>
double ArrayChunkBase<Derived>::stats_seq(this const Derived& self)
{
    if (self.chunk_count_ == 0)
    {
        return 0.0;
    }
    const int written_count = self.written_chunk_count_seq();
    return 100.0 * static_cast<double>(written_count) / self.chunk_count_;
}

template <typename Derived>
template <typename ValueAt>
void ArrayChunkBase<Derived>::write_range_by_chunks(this Derived& self,
                                                    IndexType     first,
                                                    IndexType     last,
                                                    ValueAt&&     value_at)
{
    if (first >= last)
    {
        return;
    }
    // In long long: (c + 1) * chunk_size() may pass IndexType's range near its top.
    const auto csz     = static_cast<long long>(self.chunk_size());
    const int  c_first = self.chunk_index_of(first);
    const int  c_last  = self.chunk_index_of(last - 1) + 1;
    const auto span    = [&](int chunk_index)
    {
        const long long lo_ll = static_cast<long long>(chunk_index) * csz;
        const long long hi_ll = lo_ll + csz;
        const IndexType lo    = lo_ll > static_cast<long long>(first) ? static_cast<IndexType>(lo_ll) : first;
        const IndexType hi    = hi_ll < static_cast<long long>(last) ? static_cast<IndexType>(hi_ll) : last;
        for (IndexType i = lo; i < hi; ++i)
        {
            self[i] = value_at(i);
        }
    };

    if constexpr (build_config::threaded)
    {
        if (parallel_storage_init::use_own_team(static_cast<std::int64_t>(c_last) - c_first))
        {
            // The team parallel_phase opens is the calling thread's current one.
            parallel_phase([&] { pmp::current_team().for_static<int>(c_first, c_last, [&](int c) { span(c); }); });
            return;
        }
    }
    for (int c = c_first; c < c_last; ++c)
    {
        span(c);
    }
}

template <typename Derived>
template <std::forward_iterator It>
void ArrayChunkBase<Derived>::assign(this Derived& self, It first, It last)
{
    const auto count = static_cast<IndexType>(std::distance(first, last));
    self.resize(count);
    if constexpr (std::random_access_iterator<It>)
    {
        self.write_range_by_chunks(0, count, [&first](IndexType i) { return static_cast<T>(first[i]); });
    }
    else
    {
        IndexType i = 0;
        for (; first != last; ++first)
        {
            self[i++] = static_cast<T>(*first);
        }
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::reserve(this Derived& self, IndexType new_capacity)
{
    self.check_length(new_capacity, "reserve");
    if (static_cast<size_type>(new_capacity) <= self.capacity())
    {
        return;
    }
    // resize() builds the storage; reserve() then restores the size.
    const IndexType keep = self.m_size_;
    self.resize(new_capacity);
    self.set_element_count(keep);
}

template <typename Derived>
void ArrayChunkBase<Derived>::copy_from(this Derived& self, const Derived& from)
{
    const IndexType from_size = from.m_size_;
    self.resize(from_size);
    // Const reads of @p from (through its gate) from every thread of the team:
    // nothing writes it meanwhile.
    self.write_range_by_chunks(0, from_size, [&from](IndexType i) { return std::as_const(from)[i]; });
}

template <typename Derived>
ArrayChunkBase<Derived>::const_reference ArrayChunkBase<Derived>::at(this const Derived& self, IndexType index)
{
    if (index < 0 || static_cast<size_type>(index) >= static_cast<size_type>(self.m_size_)) [[unlikely]]
    {
        throw std::out_of_range("zero::Array::at: index out of range");
    }
    return self[index]; // const operator[] -> T (value)
}

template <typename Derived>
ArrayChunkBase<Derived>::reference ArrayChunkBase<Derived>::at(this Derived& self, IndexType index)
{
    if (index < 0 || static_cast<size_type>(index) >= static_cast<size_type>(self.m_size_)) [[unlikely]]
    {
        throw std::out_of_range("zero::Array::at: index out of range");
    }
    return self[index]; // non-const operator[] -> ProxyType (write entry)
}

template <typename Derived>
ArrayChunkBase<Derived>::const_reference ArrayChunkBase<Derived>::front(this const Derived& self)
{
    if (self.empty()) [[unlikely]]
    {
        throw std::out_of_range("zero::Array::front: container is empty");
    }
    return self[0];
}

template <typename Derived>
ArrayChunkBase<Derived>::reference ArrayChunkBase<Derived>::front(this Derived& self)
{
    if (self.empty()) [[unlikely]]
    {
        throw std::out_of_range("zero::Array::front: container is empty");
    }
    return self[0];
}

template <typename Derived>
ArrayChunkBase<Derived>::const_reference ArrayChunkBase<Derived>::back(this const Derived& self)
{
    if (self.empty()) [[unlikely]]
    {
        throw std::out_of_range("zero::Array::back: container is empty");
    }
    return self[self.m_size_ - 1];
}

template <typename Derived>
ArrayChunkBase<Derived>::reference ArrayChunkBase<Derived>::back(this Derived& self)
{
    if (self.empty()) [[unlikely]]
    {
        throw std::out_of_range("zero::Array::back: container is empty");
    }
    return self[self.m_size_ - 1];
}

// ---------------------------------------------------------------------------
// shrink_array::ArrayChunkBase<Derived>::const_iterator
// ---------------------------------------------------------------------------

// `inline` is not needed for the ODR (a template), but it is GCC's and Clang's
// inlining hint: keep it for the iterator read.
template <typename Derived>
[[nodiscard]] inline ArrayChunkBase<Derived>::const_iterator::reference
ArrayChunkBase<Derived>::const_iterator::operator*() const noexcept
{
    // chunk_ already sync'd by enter_chunk(): raw read, as chunk_t[elem_offset].
    check_no_write_since_entry();
    if constexpr (has_motif_state_v<ChunkType>)
    {
        return chunk_->read_value(elem_offset_, owner_->motif_offset_slot(chunk_index_));
    }
    else
    {
        return (*chunk_)[elem_offset_];
    }
}

template <typename Derived>
ArrayChunkBase<Derived>::const_iterator& ArrayChunkBase<Derived>::const_iterator::operator++() noexcept
{
    // lin_ is the ONLY thing operator==/!= compare: it must track the
    // cursor, or range-for runs past the logical end.
    ++lin_;
    ++elem_offset_;
    if (elem_offset_ > modulo_) [[unlikely]] // crossed a chunk boundary
    {
        elem_offset_ = 0;
        ++chunk_index_;
        enter_chunk(); // sync + repoint (skipped past the end)
    }
    return *this;
}

template <typename Derived>
ArrayChunkBase<Derived>::const_iterator& ArrayChunkBase<Derived>::const_iterator::operator--() noexcept
{
    --lin_;                             // see operator++: lin_ is what == and != read
    if (elem_offset_ == 0) [[unlikely]] // crossed a chunk boundary backwards
    {
        --chunk_index_;
        elem_offset_ = modulo_;
        enter_chunk();
    }
    else
    {
        --elem_offset_;
    }
    return *this;
}

template <typename Derived>
void ArrayChunkBase<Derived>::const_iterator::check_no_write_since_entry() const noexcept
{
    if constexpr (build_config::any_check && ChunkType::precise)
    {
        if (chunk_->read_gate_should_wait(elem_offset_)) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("ArrayChunkBase::const_iterator: a write was deferred onto chunk {} of array {} "
                                   "during the iteration (offset {}); the iterator would not see it -- no other "
                                   "thread may write an array that is being iterated",
                                   chunk_index_, owner_, elem_offset_);
        }
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::const_iterator::enter_chunk() noexcept
{
    if (chunk_index_ >= 0 && static_cast<std::size_t>(chunk_index_) < owner_->chunk_list_.size()) [[likely]]
    {
        chunk_ = &owner_->chunk_list_[chunk_index_];
        owner_->sync_chunk(*chunk_, chunk_index_, elem_offset_); // once per chunk
    }
    else
    {
        chunk_ = nullptr; // end / rend sentinel: never dereferenced
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::const_iterator::check_same_owner([[maybe_unused]] const const_iterator& lhs,
                                                               [[maybe_unused]] const const_iterator& rhs) noexcept
{
    if constexpr (build_config::any_check)
    {
        if (lhs.owner_ != rhs.owner_) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("ArrayChunkBase::const_iterator: iterators of two different arrays compared "
                                   "or subtracted ({} vs {})",
                                   lhs.owner_, rhs.owner_);
        }
    }
}

// ---------------------------------------------------------------------------
// shrink_array::ArrayChunkBase<Derived>
// ---------------------------------------------------------------------------

template <typename Derived>
void ArrayChunkBase<Derived>::resize(this Derived& self, IndexType newsz, InT<T> val)
{
    const IndexType old_size = self.m_size_;
    const T         value    = val; // before resize(): val may be a(i) (see push_back)
    self.resize(newsz);

    // A team of its own outside a region (the library's threshold, the
    // phase bracketed), the calling thread inside one.
    self.write_range_by_chunks(old_size, newsz, [&value](IndexType) { return value; });
}

template <typename Derived>
void ArrayChunkBase<Derived>::push_back(this Derived& self, InT<T> val)
{
    if (static_cast<size_type>(self.m_size_) < self.capacity()) [[likely]]
    {
        self.set_element_count(self.m_size_ + 1);
        self[self.m_size_ - 1] = val;
        return;
    }
    // Copied before resize(), as assign() takes its T by value: past 16 bytes
    // val is a reference, and push_back(a(i)) points it into a chunk buffer
    // that resize()'s compression pass can release -- and the write below
    // re-use, filled with the constant, before val is read.
    const T value = val;
    // The capacity doubles: a resize() to one more chunk each time drains the
    // candidate lists and recopies the dirty bitset once per chunk appended. The
    // spare chunks hold no buffer, only their descriptor and table slots.
    // Bounded by the index type and by the int chunk numbers (chunks_for()).
    constexpr auto  max_index = static_cast<size_type>(std::numeric_limits<IndexType>::max());
    const size_type max_count = std::min(max_index, static_cast<size_type>(std::numeric_limits<int>::max() - 1) *
                                                        static_cast<size_type>(self.chunk_size()));
    const size_type needed    = static_cast<size_type>(self.m_size_) + 1;
    self.reserve(static_cast<IndexType>(std::max(needed, std::min(2 * self.capacity(), max_count))));
    self.set_element_count(self.m_size_ + 1);
    self[self.m_size_ - 1] = value;
}

template <typename Derived>
template <typename F>
void ArrayChunkBase<Derived>::for_each_value(IndexType first, IndexType last, F&& func) const
{
    if constexpr (bulk_fast)
    {
        std::array<T, bulk_block> buf;
        for_each_chunk_span(first, last,
                            [&](const ChunkType& ch, int chunk_index, int lo, int hi)
                            {
                                for (int j = lo; j < hi; j += bulk_block)
                                {
                                    const int len = (hi - j) < bulk_block ? (hi - j) : bulk_block;
                                    read_chunk_block(ch, chunk_index, j, len, buf.data());
                                    check_no_write_during_bulk_read(ch, chunk_index, j);
                                    for (int k = 0; k < len; ++k)
                                    {
                                        func(buf[k]);
                                    }
                                }
                            });
    }
    else
    {
        if (first < 0)
        {
            first = 0;
        }
        if (last > m_size_)
        {
            last = m_size_;
        }
        if (first >= last)
        {
            return;
        }
        // begin() takes `this const Derived&` (deducing this): not callable on the base.
        const Derived&       d      = static_cast<const Derived&>(*this);
        const const_iterator end_it = d.begin() + last;
        for (const_iterator it = d.begin() + first; it != end_it; ++it)
        {
            func(*it);
        }
    }
}

template <typename Derived>
template <typename F>
void ArrayChunkBase<Derived>::for_each_span(IndexType first, IndexType last, F&& func) const
{
    std::array<T, bulk_block> buf;
    if constexpr (bulk_fast)
    {
        for_each_chunk_span(first, last,
                            [&](const ChunkType& ch, int chunk_index, int lo, int hi)
                            {
                                for (int j = lo; j < hi; j += bulk_block)
                                {
                                    const int len = (hi - j) < bulk_block ? (hi - j) : bulk_block;
                                    if constexpr (std::invocable<F&, const T&, std::size_t>)
                                    {
                                        // A compressed chunk stays so for the rest of the
                                        // call (no writer): the constant covers [j, hi).
                                        if (T constant{};
                                            read_chunk_block_or_constant(ch, chunk_index, j, len, buf.data(), constant))
                                        {
                                            check_no_write_during_bulk_read(ch, chunk_index, j);
                                            func(std::as_const(constant), static_cast<std::size_t>(hi - j));
                                            return;
                                        }
                                    }
                                    else
                                    {
                                        read_chunk_block(ch, chunk_index, j, len, buf.data());
                                    }
                                    check_no_write_during_bulk_read(ch, chunk_index, j);
                                    func(std::span<const T>(buf.data(), static_cast<std::size_t>(len)));
                                }
                            });
    }
    else
    {
        int filled = 0;
        for_each_value(first, last,
                       [&](const T& value)
                       {
                           buf[filled++] = value;
                           if (filled == bulk_block)
                           {
                               func(std::span<const T>(buf.data(), static_cast<std::size_t>(filled)));
                               filled = 0;
                           }
                       });
        if (filled > 0)
        {
            func(std::span<const T>(buf.data(), static_cast<std::size_t>(filled)));
        }
    }
}

template <typename Derived>
template <typename OutIt>
OutIt ArrayChunkBase<Derived>::read_range(IndexType first, IndexType last, OutIt out) const
{
    if constexpr (bulk_fast && std::is_same_v<OutIt, T*>)
    {
        for_each_chunk_span(first, last,
                            [&](const ChunkType& ch, int chunk_index, int lo, int hi)
                            {
                                for (int j = lo; j < hi; j += bulk_block)
                                {
                                    const int len = (hi - j) < bulk_block ? (hi - j) : bulk_block;
                                    read_chunk_block(ch, chunk_index, j, len, out);
                                    check_no_write_during_bulk_read(ch, chunk_index, j);
                                    out += len;
                                }
                            });
        return out;
    }
    else
    {
        for_each_value(first, last,
                       [&out](const T& value)
                       {
                           *out = value;
                           ++out;
                       });
        return out;
    }
}

template <typename Derived>
bool ArrayChunkBase<Derived>::read_range_or_constant(IndexType first, IndexType last, T* out, T& constant) const
{
    if constexpr (bulk_fast)
    {
        // One chunk: its state decides for the whole range (no writer during
        // the call, so a compressed chunk stays so).
        const bool one_chunk   = chunk_index_of(first) == chunk_index_of(last - 1);
        bool       is_constant = false;
        for_each_chunk_span(first, last,
                            [&](const ChunkType& ch, int chunk_index, int lo, int hi)
                            {
                                for (int j = lo; j < hi; j += bulk_block)
                                {
                                    const int len = (hi - j) < bulk_block ? (hi - j) : bulk_block;
                                    if (one_chunk && j == lo)
                                    {
                                        if (read_chunk_block_or_constant(ch, chunk_index, j, len, out, constant))
                                        {
                                            check_no_write_during_bulk_read(ch, chunk_index, j);
                                            is_constant = true;
                                            return;
                                        }
                                    }
                                    else
                                    {
                                        read_chunk_block(ch, chunk_index, j, len, out);
                                    }
                                    check_no_write_during_bulk_read(ch, chunk_index, j);
                                    out += len;
                                }
                            });
        return is_constant;
    }
    else
    {
        read_range(first, last, out);
        return false;
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::swap(this Derived& self, Derived& other) noexcept
{
    const internal::ColdPathLock cold_path_lock(internal::cold_path_mutex());
    self.swap_storage_and_identity(other);
}

template <typename Derived>
CHUNK_FORCE_INLINE ArrayChunkBase<Derived>::T ArrayChunkBase<Derived>::operator()(this const Derived& self,
                                                                                  IndexType           index) noexcept
{
    const int   chunk_index = self.chunk_index_of(index);
    const int   elem_offset = self.offset_in_chunk(index);
    const auto& chunk_t     = self.chunk_list_[chunk_index];

    self.sync_chunk(chunk_t, chunk_index, elem_offset);

    if constexpr (has_motif_state_v<ChunkType>)
    {
        return chunk_t.read_value(elem_offset, self.motif_offset_slot(chunk_index));
    }
    else
    {
        return chunk_t.read_value(elem_offset);
    }
}

template <typename Derived>
CHUNK_FORCE_INLINE ArrayChunkBase<Derived>::T& ArrayChunkBase<Derived>::operator()(this Derived& self,
                                                                                   IndexType     index) noexcept
{
    const int chunk_index = self.chunk_index_of(index);
    const int elem_offset = self.offset_in_chunk(index);
    // As operator[] const: 0 <= chunk_index, 0 <= elem_offset <= modulo by construction.
    [[maybe_unused]] const int chunk_mod = static_cast<int>(self.size_policy_.modulo());
    CHUNK_ASSUME(chunk_index >= 0);
    CHUNK_ASSUME(elem_offset >= 0 && elem_offset <= chunk_mod);
    const auto& chunk_t = self.chunk_list_[chunk_index];

    self.sync_chunk(chunk_t, chunk_index, elem_offset);

    // The chunk's own check (ChunkBase::operator()) cannot tell for
    // zero_or_value: its chunk needs the array's second-value index to know
    // whether it is materialised.
    if constexpr (build_config::any_check && has_chunk_written_v<Derived>)
    {
        if (!self.is_written_at(chunk_index)) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("operator()(i), the raw reference, on a chunk that is not materialised");
        }
    }

    return chunk_t(elem_offset);
}

template <typename Derived>
CHUNK_FORCE_INLINE ArrayChunkBase<Derived>::T ArrayChunkBase<Derived>::operator[](this const Derived& self,
                                                                                  IndexType           index) noexcept
{
    const int chunk_index = self.chunk_index_of(index);
    const int elem_offset = self.offset_in_chunk(index);
    // Lets the compiler drop bounds/sign checks (0 <= elem_offset <= modulo by construction).
    // modulo() is read into a local first: clang ignores an assumption that
    // calls a function it cannot prove side-effect free (-Wassume).
    [[maybe_unused]] const auto chunk_mod = static_cast<int>(self.size_policy_.modulo());
    CHUNK_ASSUME(chunk_index >= 0);
    CHUNK_ASSUME(elem_offset >= 0 && elem_offset <= chunk_mod);
    const auto& chunk_t = self.chunk_list_[chunk_index];

    self.sync_chunk(chunk_t, chunk_index, elem_offset);

    if constexpr (has_motif_state_v<ChunkType>)
    {
        return chunk_t.read_value(elem_offset, self.motif_offset_slot(chunk_index));
    }
    else
    {
        return chunk_t[elem_offset];
    }
}

template <typename Derived>
CHUNK_FORCE_INLINE ArrayChunkBase<Derived>::reference ArrayChunkBase<Derived>::operator[](this Derived& self,
                                                                                          IndexType     index) noexcept
{
    if constexpr (build_config::strict_element_ref)
    {
        return reference(internal::from_array, self, index);
    }
    else
    {
        return self.element_proxy(index);
    }
}

template <typename Derived>
CHUNK_FORCE_INLINE ArrayChunkBase<Derived>::ProxyType ArrayChunkBase<Derived>::element_proxy(this Derived& self,
                                                                                             IndexType index) noexcept
{
    const int chunk_index = self.chunk_index_of(index);
    const int elem_offset = self.offset_in_chunk(index);
    // As operator[] const: 0 <= chunk_index, 0 <= elem_offset <= modulo by construction.
    [[maybe_unused]] const int chunk_mod = static_cast<int>(self.size_policy_.modulo());
    CHUNK_ASSUME(chunk_index >= 0);
    CHUNK_ASSUME(elem_offset >= 0 && elem_offset <= chunk_mod);
    auto& chunk_t = self.chunk_list_[chunk_index];
    // Built here, returned by NRVO, so that a read through a[i] copies no proxy:
    // not every compiler folds the copies away, and on the stack they cost
    // (an unaligned store across a page, on the threads whose stack puts it there).
    ProxyType val = chunk_t[elem_offset];

    // Arm ptr_on_array / chunk_index in ALL modes, not only under fast block
    // compression: in serial builds too, set_array_id() and
    // get_info_second_value() look ptr_on_array up in array_registry.
    val.set_this_and_chunk_index(self.registry_key(), chunk_index, self.array_id_);
    val.arm_storage_generation(&self.storage_generation_); // check builds only

    // zero_or_value only: arm the proxy with this array's registry mirror, so the
    // write path copies (second_value, second_index, array_id) instead of looking
    // it up in array_registry. Tested on the DECLARED proxy type, not a `requires`:
    // a renamed member must fail to compile, not fall back silently.
    if constexpr (std::is_same_v<ProxyType, zero_or_value::Proxy<T>>)
    {
        val.arm_array_info(self.registry_mirror());
    }

    // No sync on the write entry: the read entries pull visibility
    // (ChunkBase::reader_sync), and a same-offset WAW is handled on the
    // direct write path. The const accessors and T& operator() keep sync_chunk.
    // No NaN check here: the written values are checked where they are stored
    // (ProxyBase::check_nan_written). A check of `val` -- the proxy -- would
    // pick global_check_nan's do-nothing template and never fire.

    return val;
}

template <typename Derived>
void ArrayChunkBase<Derived>::flush_deferred_ops_of_array(this Derived& self)
{
    if constexpr (chunk_config::use_fast_block_compression) // else nothing is deferred
    {
        const int array_id = ProxyType::array_registry->get_array_id(self.registry_key());
        self.flush_pending_deferred_ops(/*force=*/true, self.teardown_on_own_rank(array_id));
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::swap_storage_and_identity(this Derived& self, Derived& other)
{
    if (&self == &other)
    {
        return;
    }
    self.flush_deferred_ops_of_array();
    other.flush_deferred_ops_of_array();
    self.invalidate_proxies();
    other.invalidate_proxies();

    using std::swap;
    swap(self.chunk_list_, other.chunk_list_);
    swap(self.alloc_key_, other.alloc_key_);
    self.swap_dirty_bitset(other);
    swap(self.m_size_, other.m_size_);
    swap(self.elem_count_, other.elem_count_);
    swap(self.chunk_count_, other.chunk_count_);
    swap(self.size_policy_, other.size_policy_);
    self.swap_identity(other);
}

template <typename Derived>
template <typename Fn>
void ArrayChunkBase<Derived>::for_each_chunk_span(IndexType first, IndexType last, Fn&& fn) const
{
    if (first < 0)
    {
        first = 0;
    }
    if (last > m_size_)
    {
        last = m_size_;
    }
    if (first >= last)
    {
        return;
    }
    const int  c_first = chunk_index_of(first);
    const int  c_last  = chunk_index_of(last - 1);
    const auto full    = static_cast<int>(size_policy_.size());
    for (int c = c_first; c <= c_last; ++c)
    {
        const int        lo = c == c_first ? offset_in_chunk(first) : 0;
        const int        hi = c == c_last ? offset_in_chunk(last - 1) + 1 : full;
        const ChunkType& ch = chunk_list_[static_cast<std::size_t>(c)];
        // sync_chunk takes the derived array (deducing this).
        static_cast<const Derived&>(*this).sync_chunk(ch, c, lo);
        fn(ch, c, lo, hi);
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::read_chunk_block(const ChunkType& ch, int chunk_index, int first, int count, T* out)
    const noexcept
{
    if constexpr (has_motif_state_v<ChunkType>)
    {
        ch.read_block(first, count, out, motif_offset_slot(chunk_index));
    }
    else
    {
        ch.read_block(first, count, out);
    }
}

template <typename Derived>
bool ArrayChunkBase<Derived>::read_chunk_block_or_constant(const ChunkType& ch,
                                                           int              chunk_index,
                                                           int              first,
                                                           int              count,
                                                           T*               out,
                                                           T&               constant) const noexcept
{
    if constexpr (has_motif_state_v<ChunkType>)
    {
        return ch.read_block_or_constant(first, count, out, constant, motif_offset_slot(chunk_index));
    }
    else
    {
        return ch.read_block_or_constant(first, count, out, constant);
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::check_no_write_during_bulk_read([[maybe_unused]] const ChunkType& ch,
                                                              [[maybe_unused]] int              chunk_index,
                                                              [[maybe_unused]] int              offset) const noexcept
{
    if constexpr (build_config::any_check && ChunkType::precise)
    {
        if (ch.read_gate_should_wait(offset)) [[unlikely]]
        {
            CHUNK_INVARIANT_FAILED("ArrayChunkBase bulk read: a write was deferred onto chunk {} of array {} "
                                   "during the read (offset {}); it would not be seen -- no other thread may "
                                   "write an array that is being read in bulk",
                                   chunk_index, this, offset);
        }
    }
}

template <typename Derived>
CHUNK_FORCE_INLINE void ArrayChunkBase<Derived>::sync_chunk(this const Derived& self,
                                                            const ChunkType&    chunk_t,
                                                            int                 chunk_index,
                                                            int                 offset) noexcept
{
    if constexpr (chunk_config::concurrent_passes)
    {
        // Coarse pre-filter: the deferred-enqueue path marks this bit with
        // the CHUNK index (proxy_base_inline.h), so a clear bit means no
        // deferred op was queued for this chunk since the last
        // clear_dirty_bitset(): skip the gate. This keeps the hot read
        // path cheap. The authoritative gate is the chunk's own
        // pending counter, in sync_chunk_dirty(). The test is the relaxed
        // hint: no ordered operation in the caller's loop.
        if (self.is_chunk_dirty_hint(chunk_index)) [[unlikely]]
        {
            self.sync_chunk_dirty(chunk_t, offset);
        }
    }
}

template <typename Derived>
void ArrayChunkBase<Derived>::sync_chunk_dirty(const ChunkType& chunk_t, int offset) const noexcept
{
    // Pairs with the acq_rel fetch_or of mark_chunk_dirty(), as an acquire load of
    // the bit would (is_chunk_dirty()).
    std::atomic_thread_fence(std::memory_order_acquire);
    // precise per-chunk gate (DeferredReadGate, chunk_base.h).
    const bool should_wait = chunk_t.read_gate_should_wait(offset);
    // CHUNK_STATS: dirty_open / dirty_gate is the share the sticky bit costs for nothing.
    if constexpr (chunk_config::stats)
    {
        inc_chunk_dirty_gate<ChunkType>(!should_wait);
    }
    if (should_wait) [[unlikely]]
    {
        chunk_t.wait_for_availability(offset);
    }
}


template <typename Derived>
void ArrayChunkBase<Derived>::reset_regrown_tail(this Derived& self,
                                                 IndexType     old_size,
                                                 IndexType     new_size,
                                                 int           old_chunk_count)
{
    if (new_size <= old_size)
    {
        return;
    }
    const auto csz = static_cast<IndexType>(self.chunk_size());
    // In long long: old_chunk_count * csz may pass IndexType's range near its top.
    const long long cover_ll = static_cast<long long>(old_chunk_count) * static_cast<long long>(csz);
    const IndexType old_cover =
        cover_ll < static_cast<long long>(new_size) ? static_cast<IndexType>(cover_ll) : new_size;
    const IndexType stale_end = new_size < old_cover ? new_size : old_cover;
    for (IndexType i = old_size; i < stale_end; ++i)
    {
        self[i] = T{};
    }
}

// ---------------------------------------------------------------------------
// shrink_array::ArrayChunkBase<Derived>
// ---------------------------------------------------------------------------

template <typename Derived>
[[nodiscard]] int ArrayChunkBase<Derived>::chunks_for(IndexType count) const noexcept
{
    if (const auto chunks = size_policy_.chunk_of(count);
        std::cmp_greater_equal(chunks, std::numeric_limits<int>::max())) [[unlikely]]
    {
        CHUNK_INVARIANT_FAILED("{} elements need {} chunks of {}: past INT_MAX chunks (use larger chunks)", count,
                               chunks, size_policy_.size());
    }
    return chunk_index_of(count) + 1;
}

} // namespace shrink_array
