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

/*
 * formal/rank_bound.c -- which writer flags the compressor's window scans, when a
 * thread takes a rank above every rank seen (writer_compressor.c has a fixed
 * number of writers, and cannot see it).
 *
 * Z takes rank 2 and raises the bound; X takes rank 1, announces its write and
 * looks at the chunk's mark; C marks the chunk, announces itself, reads the bound
 * and scans the flags below it.
 *
 *   model            source (chunk/public/chunk/internal/)
 *   --------------   ------------------------------------------------------------
 *   bound            pmp_chunk.h                    g_rank_high_water
 *   take_rank()      pmp_chunk.h                    chunk_pmp_checked_rank()
 *   flag[r]          write_compress_sync_policy.h   WritingFlag::v
 *   mark             chunk_base.h                   steal_mark_
 *   compressor()     compression_manager_inline.h   start()
 *
 * PROPERTY: never both a writer on the direct path and a pass that stole the chunk.
 *
 * MUTATIONS (the checker must refuse them):
 *   -DMUT_BOUND_BEFORE_BARRIER   the bound is read before the heavy barrier, as the
 *                                library did: X's rank can be past it, and its flag
 *                                is never scanned.
 *   -DMUT_NO_FENCE_COMPRESSOR    the compressor announces without its barrier.
 */
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>

#define N_RANKS 3

static atomic_int bound = 1;
static atomic_int hard_inflight;
static atomic_int mark;
static atomic_int flag[N_RANKS];
static int        wrote_directly;
static int        stole;

static void take_rank(int rank)
{
    int seen = atomic_load_explicit(&bound, memory_order_relaxed);
    while (rank >= seen && !atomic_compare_exchange_strong_explicit(&bound, &seen, rank + 1, memory_order_seq_cst,
                                                                    memory_order_seq_cst))
    {
    }
}

static void* higher_rank(void* arg)
{
    take_rank(2);
    return arg;
}

static void* writer(void* arg)
{
    take_rank(1);
    atomic_store_explicit(&flag[1], 1, memory_order_seq_cst);
    atomic_thread_fence(memory_order_seq_cst);
    if (atomic_load_explicit(&mark, memory_order_acquire) == 0)
    {
        wrote_directly = 1; /* the flag still up */
    }
    return arg;
}

static void* compressor(void* arg)
{
    int busy = 0;
    atomic_store_explicit(&mark, 1, memory_order_release);
    atomic_fetch_add_explicit(&hard_inflight, 1, memory_order_seq_cst);
#ifdef MUT_BOUND_BEFORE_BARRIER
    const int max_thr = atomic_load_explicit(&bound, memory_order_seq_cst);
#endif
#ifndef MUT_NO_FENCE_COMPRESSOR
    atomic_thread_fence(memory_order_seq_cst); /* dekker::heavy_barrier() */
#endif
#ifndef MUT_BOUND_BEFORE_BARRIER
    const int max_thr = atomic_load_explicit(&bound, memory_order_seq_cst);
#endif
    for (int r = 0; r < max_thr && r < N_RANKS; ++r)
    {
        busy |= atomic_load_explicit(&flag[r], memory_order_acquire);
    }
    if (!busy)
    {
        stole = 1;
    }
    return arg;
}

int main(void)
{
    pthread_t z;
    pthread_t x;
    pthread_t c;
    pthread_create(&z, 0, higher_rank, 0);
    pthread_create(&x, 0, writer, 0);
    pthread_create(&c, 0, compressor, 0);
    pthread_join(z, 0);
    pthread_join(x, 0);
    pthread_join(c, 0);
    assert(!(wrote_directly && stole));
    return 0;
}
