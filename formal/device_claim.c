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

/*
 * formal/device_claim.c -- the device's write phase (docs/gpu_design.md 6.2 to 6.4,
 * docs/gpu_assign.md 3.3 to 3.5): the claim of a compressed chunk by Writer::assign, its
 * relaxed publication, the chunk-aligned Writer::write of part of the same chunk, and the
 * fallbacks (a wait given up, the arena exhausted, the append-buffer full), then the
 * host's Array::finish(). With TWO_KERNELS, a phase of two kernels: an element written in each
 * (Array::keep_late, Writer::write after an append).
 *
 * A REDUCED MODEL, not the library: one chunk, NASSIGN threads each calling assign() on its
 * own element, and (unless NO_SPAN) one block, reduced to its thread 0, writing one other
 * element by Writer::write. The writers touch distinct elements: two writes of one element
 * in a kernel are the caller's data race (block_write.h), outside the model. Every atomic is
 * relaxed, as in the source (atomics.h: relaxed, device scope); a plain access stands for a
 * plain one, and GenMC reports a race on it.
 *
 * WHAT IT DOES NOT COVER (the C11 model is not PTX nor HSA): a lane is a thread here, so
 * neither SIMT lockstep (the reason the waits are bounded: a claim held by a lane of the
 * waiter's own wavefront) nor the HIP aggregation per wavefront (materialise_grouped,
 * mark_written) is modelled -- the CUDA per-lane path is. Neither are scopes (all device
 * scope here) nor the non-coherent L1 (a plain load that could be stale shows as a race). The
 * arena is reduced to a counter of numbered buffers of zero bytes; the fresh list
 * (note_fresh) is left out, the host settles the one chunk. The append-buffer's on-device
 * deduplication (dedup_appends) is the rule it implements: the last entry of each element.
 *
 * TWO_KERNELS: after the first kernel's joins, a second kernel of the same phase, with no
 * finish() between: one thread assign()s the span's element (written after its span failed,
 * if it did), a block writes element 0 by Writer::write with f(0) = the constant (after the
 * first kernel's assign() of it, appended if the arena was short). finish(f) has one f for the
 * phase: f(i) = value_of(i), f(0) = the constant.
 *
 *   model                       source (chunk/public/chunk/device/)
 *   -------------------------   --------------------------------------------------------
 *   desc                        chunk_desc.h      ChunkDesc::buf (nullptr, busy_mark, tags)
 *   CONST                       chunk_desc.h      ChunkDesc::constant (read-only in a phase)
 *   elems[b][e], bits[b]        packed.h          the buffer, its `written` bitmap
 *   arena_take()                arena.h           DeviceArena take()
 *   spare, park()               block_write.h     spare_slot(), park(), the lost list
 *   take_buffer()               block_write.h     take_buffer()
 *   append()                    block_write.h     append()
 *   publish(), wait_claim()     block_write.h     publish(), wait_claim()
 *   materialise()               block_write.h     materialise_grouped(), CUDA branch
 *   assign()                    block_write.h     assign_device()
 *   span_write()                block_write.h     Writer::write, thread 0 of the block
 *   fail()                      block_write.h     fail()
 *   notes, NOTE_*               block_write.h     appended, note(), chunk_notes(): note_append,
 *                                                 note_failed
 *   append_before[]             block_write.h     append(): the failed spans above the index
 *   keep_late()                 array.h           keep_late(): kernels::late_appends, late_writes
 *   replay_late()               array.h           replay_late()
 *   finish()                    array.h           finish_from(): replay_appends(),
 *                                                 settle(), the failed spans, reclaim_lost()
 *   replay()                    block_write.h     kernels::replay_appends
 *   settle()                    block_write.h     settle_chunk()
 *
 * PROPERTIES (asserted after finish()):
 *   P1  no write lost: every element reads the last value written to it, except as many as
 *       the append-buffer overflow counted (finish()'s exception), which read their value
 *       from before the phase;
 *   P2  every buffer taken from the arena is in exactly one place: the chunk, the spare
 *       slot, the lost list, or given back by finish();
 *   P3  no data race on the plain accesses (GenMC);
 *   P4  (with --check-liveness and no SPIN_MAX) every wait terminates.
 *
 * CONFIGURATIONS:
 *   -DNASSIGN=n        assign() threads (default 2)
 *   -DNO_SPAN          no Writer::write block
 *   -DARENA=n          buffers of the arena when the phase starts (default 1)
 *   -DSPIN_MAX=n       polls of a claimed descriptor before a wait is given up (the source:
 *                      claim_spin_max, 2^16); default: unbounded
 *   -DAPPCAP=n         entries of the append-buffer (default NASSIGN + 1: never full)
 *   -DZEROED           a constant of zero bytes: publish() tags the buffer zeroed, and an
 *                      assign() into it sets no bit unless the chunk appended
 *   -DTWO_WRITES       assign thread 0 writes its element twice: a value, then the constant
 *                      (kokkos_shrink_bench's `a2 = .5; a2 = 1.0`)
 *   -DTWO_KERNELS      a second kernel of the phase (above); needs the span
 *
 * MUTATIONS -- each one a line the source needs; the checker must refuse every one:
 *   -DMUT_CLAIM_LOSS_AS_WIN    a lost claim publishes all the same (two buffers, one dropped)
 *   -DMUT_SPAN_IGNORES_BUSY    Writer::write finds a claim after its CAS and writes nowhere,
 *                              no fail() (block_write.h: "an assign() claimed it meanwhile")
 *   -DMUT_NO_PARK              the CAS loser of Writer::write drops its buffer
 *   -DMUT_NO_WRITTEN_BIT       assign() into a fresh buffer sets no bit (settle overwrites it)
 *   -DMUT_REPLAY_IGNORES_BITS  the replay writes over an element written directly after it
 *                              was appended
 *   -DMUT_NO_APP_CHECK         the constant onto a compressed chunk is dropped even when the
 *                              chunk appended: an earlier append wins at the replay
 *   -DMUT_OVERFLOW_THROWS_EARLY
 *                              finish() throws at the overflow before it replays and
 *                              settles anything, as replay_appends() did before the fix
 *                              (every later finish() threw again, the array unusable)
 *   -DMUT_SPAN_VOTE_IGNORES_APP
 *                              Writer::write of the constant onto a compressed chunk votes it
 *                              away though the chunk appended in an earlier kernel: the replay
 *                              puts the older value back (95975e2f5)
 *   -DMUT_NO_KEEP_LATE         finish(f) writes the failed spans last, over an assign() of a
 *                              later kernel to their elements (0287b63ec)
 *
 * Build for GenMC:   genmc [--check-liveness] -- [-D...] device_claim.c
 * Build natively:    cc -O2 -pthread -DNATIVE device_claim.c && ./a.out   (stress, weak oracle)
 */

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>

#ifndef NASSIGN
    #define NASSIGN 2
#endif
#ifdef NO_SPAN
    #define NSPAN 0
#else
    #define NSPAN 1
#endif
#define NELEMS (NASSIGN + NSPAN) /* assign thread r: element r; the span: element NASSIGN */
#ifndef ARENA
    #define ARENA 1
#endif
#ifndef APPCAP
    #define APPCAP (NASSIGN + 1)
#endif
#define NBUF    (ARENA + 12) /* the first arena, the numbers wasted, finish()'s growth */
#define LOSTCAP 4
#ifdef TWO_KERNELS
    #ifdef NO_SPAN
        #error "TWO_KERNELS: the second kernel writes the span's element"
    #endif
    #define FAILCAP 2
#else
    #define FAILCAP 1
#endif
#define LATECAP 2

#ifdef ZEROED
    #define CONST 0
#else
    #define CONST 7
#endif

/* The descriptor's word: 0 (compressed), BUSY (claimed), or a buffer number with its tags. */
#define BUSY   0x400
#define FRESH  0x100
#define ZERO_T 0x200
#define ID(d)  ((d) & 0xff)

static int value_of(int r)
{
    return 10 + r; /* never the constant */
}

/* The phase's f (Writer::write, finish(f)): the span writes f(i). */
static int span_value(int i)
{
#ifdef TWO_KERNELS
    if (i == 0)
    {
        return CONST;
    }
#endif
    return value_of(i);
}

#ifdef TWO_KERNELS
/* The second kernel's assign() of the span's element: neither f(i) nor the constant. */
static int late_value(int i)
{
    return 20 + i;
}
#endif

/* ───────────────────────── the shared state ───────────────────────── */

static atomic_int desc;                       /* ChunkDesc::buf */
static int        elems[NBUF + 1][NELEMS];    /* the buffers (0: unused), zero bytes */
static atomic_uint bits[NBUF + 1];            /* their `written` bitmaps */

static atomic_int arena_next;                 /* the next buffer number the arena gives */
static int        arena_limit;                /* the last one; grown by the host only */
static int        given[NBUF + 1];            /* the numbers the arena gave (a number per take) */

static atomic_int  spare;                     /* the warp's spare slot (one warp here) */
static atomic_int  n_lost;
static int         lost[LOSTCAP];

#define NOTE_APPEND 1U /* note_append: an element appended in this phase */
#define NOTE_FAILED 2U /* note_failed: a span failed */
static atomic_uint notes;                     /* the chunk's two bits of `appended` */
static atomic_int  n_append;
static int         append_index[APPCAP];
static int         append_value[APPCAP];
static int         append_before[APPCAP];     /* the spans failed before the entry */

static atomic_int  n_failed;
static int         failed_span[FAILCAP];

static atomic_int  cas_lost;
static atomic_int  claim_spin;

/* host bookkeeping (main only, after the joins) */
static int  returned[NBUF + 1];               /* given back to the arena by finish() */
static int  appends_lost;                     /* what finish() would throw */
static bool threw_early;
static int  n_late;                           /* Array::keep_late()'s list */
static int  late_index[LATECAP];
static int  late_val[LATECAP];

/* ───────────────────────── device primitives ───────────────────────── */

static bool is_fresh(int d)
{
    return d != BUSY && (d & FRESH) != 0;
}

static bool is_zeroed(int d)
{
    return d != BUSY && (d & ZERO_T) != 0;
}

/* arena.h take(): a buffer, or 0 once the arena is exhausted. A fetch_add, not a CAS loop:
   GenMC takes a CAS retry loop for a wait and reports a failed CAS before the exhausted
   arena's exit as a liveness violation. A number past the limit is wasted, never given. */
static int arena_take(void)
{
    const int k = atomic_fetch_add_explicit(&arena_next, 1, memory_order_relaxed);
    if (k > arena_limit)
    {
        return 0;
    }
    given[k] = 1; /* one taker per number: no race */
    return k;
}

static void append(int i, int v)                    /* block_write.h append() */
{
    atomic_fetch_or_explicit(&notes, NOTE_APPEND, memory_order_relaxed);
    const int k = atomic_fetch_add_explicit(&n_append, 1, memory_order_relaxed);
    if (k < APPCAP)
    {
        append_index[k]  = i;
        append_value[k]  = v;
        append_before[k] = atomic_load_explicit(&n_failed, memory_order_relaxed);
    }
}

static void fail(int lo)                            /* block_write.h fail() */
{
    atomic_fetch_or_explicit(&notes, NOTE_FAILED, memory_order_relaxed);
    const int k = atomic_fetch_add_explicit(&n_failed, 1, memory_order_relaxed);
    if (k < FAILCAP)
    {
        failed_span[k] = lo;
    }
}

static void park(int b)                             /* block_write.h park() */
{
#ifdef MUT_NO_PARK
    (void)b;
#else
    const int evicted = atomic_exchange_explicit(&spare, b, memory_order_relaxed);
    if (evicted != 0)
    {
        const int k = atomic_fetch_add_explicit(&n_lost, 1, memory_order_relaxed);
        assert(k < LOSTCAP); /* the model's capacity, not a property */
        lost[k] = evicted;
    }
#endif
}

static int take_buffer(void)                        /* block_write.h take_buffer() */
{
    const int b = arena_take();
    return b != 0 ? b : atomic_exchange_explicit(&spare, 0, memory_order_relaxed);
}

/* publish(): a buffer from the arena (not the spare slot), published empty and tagged by a
   relaxed exchange -- or 0, which releases the claim. */
static int publish(void)
{
    const int b    = arena_take();
    int       publ = 0;
    if (b != 0)
    {
#ifdef ZEROED
        publ = b | FRESH | ZERO_T;
#else
        publ = b | FRESH;
#endif
    }
    atomic_exchange_explicit(&desc, publ, memory_order_relaxed);
    return publ;
}

/* wait_claim(): poll while claimed; 0 if the claim was released or the wait given up. */
static int wait_claim(int found)
{
    if (found != BUSY)
    {
        return found;
    }
#ifdef SPIN_MAX
    for (int spins = 0; found == BUSY; ++spins)
    {
        if (spins == SPIN_MAX)
        {
            atomic_fetch_add_explicit(&claim_spin, 1, memory_order_relaxed);
            return 0;
        }
        found = atomic_load_explicit(&desc, memory_order_relaxed);
    }
#else
    /* The load in the condition: the form GenMC recognises as a wait (spin-assume). */
    while ((found = atomic_load_explicit(&desc, memory_order_relaxed)) == BUSY)
    {
    }
#endif
    return found == BUSY ? 0 : found;
}

/* materialise_grouped(), CUDA branch, per lane: a CAS from 0 to BUSY elects the publisher;
   the others wait for its publication. */
static int materialise(int seen)
{
    int  found = seen;
    bool won   = false;
    if (seen == 0)
    {
        found = 0;
        won   = atomic_compare_exchange_strong_explicit(&desc, &found, BUSY, memory_order_relaxed,
                                                        memory_order_relaxed);
#ifdef MUT_CLAIM_LOSS_AS_WIN
        won = true;
#endif
    }
    return won ? publish() : wait_claim(found);
}

/* assign_device(): element i = v, from one thread. */
static void assign(int i, int v)
{
    /* chunk_notes() != 0: a failed span counts as an append (Array::keep_late) */
    const bool app = atomic_load_explicit(&notes, memory_order_relaxed) != 0U;
    int        buf = atomic_load_explicit(&desc, memory_order_relaxed);
    if (buf == 0 || buf == BUSY)
    {
        if (v == CONST) /* 1. the constant onto its chunk: nothing, unless the chunk appended */
        {
#ifndef MUT_NO_APP_CHECK
            if (app)
            {
                append(i, v);
            }
#endif
            return;
        }
        buf = materialise(buf); /* 2. */
        if (buf == 0)
        {
            append(i, v);
            return;
        }
    }
    if (is_fresh(buf)) /* 3. the element, then its bit */
    {
        elems[ID(buf)][i] = v;
#ifndef MUT_NO_WRITTEN_BIT
        if (!is_zeroed(buf) || app)
        {
            atomic_fetch_or_explicit(&bits[ID(buf)], 1U << i, memory_order_relaxed);
        }
#endif
        return;
    }
    elems[ID(buf)][i] = v; /* 4. a buffer of an earlier phase */
}

/* write_marked() / write_plain(): the block's element (one here), its bit if fresh. */
static void span_store(int d, int i, int v)
{
    elems[ID(d)][i] = v;
    if (is_fresh(d))
    {
        atomic_fetch_or_explicit(&bits[ID(d)], 1U << i, memory_order_relaxed);
    }
}

/* Writer::write over [i, i + 1), a part of the chunk, by thread 0 of its block. */
static void span_write(int i, int v)
{
    const unsigned nt   = atomic_load_explicit(&notes, memory_order_relaxed); /* s_notes */
    int            seen = atomic_load_explicit(&desc, memory_order_relaxed);
#ifdef SPIN_MAX
    for (int spins = 0; seen == BUSY && spins < SPIN_MAX; ++spins)
    {
        seen = atomic_load_explicit(&desc, memory_order_relaxed);
    }
#else
    while (seen == BUSY && (seen = atomic_load_explicit(&desc, memory_order_relaxed)) == BUSY)
    {
    }
#endif
    if (seen == BUSY)
    {
        fail(i);
        return;
    }
    if (seen != 0)
    {
        span_store(seen, i, v);
        return;
    }
    /* compressed: the vote -- the constant onto its chunk costs nothing, unless an element of
       the chunk was appended by an earlier kernel: then a fresh buffer, this element marked, or
       the span fails. A part of the chunk: no fold. */
#ifdef MUT_SPAN_VOTE_IGNORES_APP
    (void)nt;
    const bool differs = v != CONST;
#else
    const bool differs = v != CONST || (nt & NOTE_APPEND) != 0U;
#endif
    if (!differs)
    {
        return;
    }
    const int mine = take_buffer();
    if (mine == 0)
    {
        fail(i);
        return;
    }
    int       found     = 0;
    const int published = mine | FRESH;
    int       winner    = published;
    if (!atomic_compare_exchange_strong_explicit(&desc, &found, published, memory_order_relaxed,
                                                 memory_order_relaxed))
    {
        atomic_fetch_add_explicit(&cas_lost, 1, memory_order_relaxed);
        park(mine);
        winner = found;
    }
    if (winner == BUSY)
    {
#ifndef MUT_SPAN_IGNORES_BUSY
        fail(i); /* an assign() claimed it meanwhile: written again by finish(f) */
#endif
        return;
    }
    span_store(winner, i, v);
}

/* ───────────────────────── the kernel's threads ───────────────────────── */

static void* assign_thread(void* arg)
{
    const int r = (int)(long)arg;
    assign(r, value_of(r));
#ifdef TWO_WRITES
    if (r == 0)
    {
        assign(r, CONST);
    }
#endif
    return NULL;
}

static void* span_thread(void* arg)
{
    (void)arg;
    span_write(NASSIGN, span_value(NASSIGN));
    return NULL;
}

#ifdef TWO_KERNELS
static void* late_assign_thread(void* arg)          /* kernel 2: the span's element again */
{
    (void)arg;
    assign(NASSIGN, late_value(NASSIGN));
    return NULL;
}

static void* late_span_thread(void* arg)            /* kernel 2: Writer::write of element 0 */
{
    (void)arg;
    span_write(0, span_value(0));
    return NULL;
}
#endif

/* ───────────────────────── the host: finish() ───────────────────────── */

static void grow_arena(void)                        /* Array::grow_arena(): room for three more */
{
    arena_limit = atomic_load_explicit(&arena_next, memory_order_relaxed) - 1 + 3;
    assert(arena_limit <= NBUF); /* the model's capacity, not a property */
}

static void reclaim_lost(void)                      /* Array::reclaim_lost(): spare slot and lost list back */
{
    const int s = atomic_exchange_explicit(&spare, 0, memory_order_relaxed);
    if (s != 0)
    {
        returned[s] = 1;
    }
    const int n = atomic_load_explicit(&n_lost, memory_order_relaxed);
    for (int k = 0; k < n; ++k)
    {
        returned[lost[k]] = 1;
    }
    atomic_store_explicit(&n_lost, 0, memory_order_relaxed);
}

static void settle(void)                            /* settle_chunk() */
{
    const int d = atomic_load_explicit(&desc, memory_order_relaxed);
    if (!is_fresh(d))
    {
        return;
    }
    const unsigned w = atomic_load_explicit(&bits[ID(d)], memory_order_relaxed);
    if (!is_zeroed(d))
    {
        for (int e = 0; e < NELEMS; ++e)
        {
            if (((w >> e) & 1U) == 0)
            {
                elems[ID(d)][e] = CONST;
            }
        }
    }
    atomic_store_explicit(&bits[ID(d)], 0U, memory_order_relaxed);
    atomic_store_explicit(&desc, ID(d), memory_order_relaxed);
}

/* replay_appends() and kernels::replay_appends: the last append of each element, skipped if a
   direct write marked it after; the arena grown first. Returns false where the source throws
   before settling (MUT_OVERFLOW_THROWS_EARLY). */
static bool replay(void)
{
    for (;;)
    {
        int m = atomic_load_explicit(&n_append, memory_order_relaxed);
        if (m > APPCAP)
        {
#ifdef MUT_OVERFLOW_THROWS_EARLY
            return false;
#else
            appends_lost += m - APPCAP;
            m = APPCAP;
#endif
        }
        if (m == 0)
        {
            return true;
        }
        int idx[APPCAP];
        int val[APPCAP];
        for (int k = 0; k < m; ++k)
        {
            idx[k] = append_index[k];
            val[k] = append_value[k];
        }
        grow_arena(); /* room for every chunk still compressed */
        atomic_store_explicit(&n_append, 0, memory_order_relaxed);
        atomic_store_explicit(&notes, 0U, memory_order_relaxed);
        for (int k = 0; k < m; ++k)
        {
            bool later = false; /* the last append of the element wins */
            for (int j = k + 1; j < m; ++j)
            {
                later = later || idx[j] == idx[k];
            }
            if (later)
            {
                continue;
            }
            const int d = atomic_load_explicit(&desc, memory_order_relaxed);
#ifndef MUT_REPLAY_IGNORES_BITS
            if (is_fresh(d) && ((atomic_load_explicit(&bits[ID(d)], memory_order_relaxed) >> idx[k]) & 1U) != 0)
            {
                continue; /* a direct write came after the append */
            }
#endif
            assign(idx[k], val[k]);
        }
    }
}

/* Array::keep_late(), before the replay (which sets bits of its own): the elements of a failed
   span written after it -- the last append of the element, if every span covering it failed
   before that append and no direct write marked it since (kernels::late_appends), or a direct
   write that marked it (kernels::late_writes). finish(f) writes them again after the spans. */
static void keep_late(void)
{
    n_late = 0;
#ifndef MUT_NO_KEEP_LATE
    const int nf = atomic_load_explicit(&n_failed, memory_order_relaxed);
    const int ns = nf < FAILCAP ? nf : FAILCAP;
    if (ns == 0)
    {
        return;
    }
    const int d  = atomic_load_explicit(&desc, memory_order_relaxed);
    unsigned  w  = is_fresh(d) ? atomic_load_explicit(&bits[ID(d)], memory_order_relaxed) : 0U;
    int       m  = atomic_load_explicit(&n_append, memory_order_relaxed);
    m            = m < APPCAP ? m : APPCAP;
    for (int k = 0; k < m; ++k)
    {
        const int i     = append_index[k];
        bool      later = false;
        for (int j = k + 1; j < m; ++j)
        {
            later = later || append_index[j] == i;
        }
        bool covered = false;
        bool after   = true;
        for (int s = 0; s < ns; ++s)
        {
            if (failed_span[s] == i)
            {
                covered = true;
                after   = after && s < append_before[k];
            }
        }
        if (later || !covered || !after || ((w >> i) & 1U) != 0U)
        {
            continue;
        }
        assert(n_late < LATECAP); /* the model's capacity, not a property */
        late_index[n_late] = i;
        late_val[n_late]   = append_value[k];
        ++n_late;
    }
    for (int s = 0; s < ns && is_fresh(d); ++s)
    {
        const int i = failed_span[s];
        if (((w >> i) & 1U) != 0U)
        {
            w &= ~(1U << i); /* once per element */
            assert(n_late < LATECAP);
            late_index[n_late] = i;
            late_val[n_late]   = elems[ID(d)][i];
            ++n_late;
        }
    }
#endif
}

static void replay_late(void)                       /* Array::replay_late() */
{
    for (int k = 0; k < n_late; ++k)
    {
        assign(late_index[k], late_val[k]);
    }
    n_late = 0;
    (void)replay();
    settle();
}

static void finish(void)                            /* Array::finish_from() */
{
    keep_late();
    if (!replay())
    {
        threw_early = true; /* the exception, nothing settled nor given back */
        return;
    }
    settle();
    while (atomic_load_explicit(&n_failed, memory_order_relaxed) != 0)
    {
        const int n = atomic_load_explicit(&n_failed, memory_order_relaxed);
        assert(n <= FAILCAP); /* the source throws past the list's capacity */
        int spans[FAILCAP];
        for (int k = 0; k < n; ++k)
        {
            spans[k] = failed_span[k];
        }
        reclaim_lost();
        grow_arena();
        atomic_store_explicit(&n_failed, 0, memory_order_relaxed);
        atomic_store_explicit(&notes, 0U, memory_order_relaxed); /* note_failed */
        for (int k = 0; k < n; ++k)
        {
            span_write(spans[k], span_value(spans[k])); /* kernels::rewrite_spans, the same f */
        }
        settle();
    }
    if (n_late != 0)
    {
        replay_late();
    }
    reclaim_lost();
}

/* ───────────────────────── main: the check ───────────────────────── */

int main(void)
{
    atomic_init(&desc, 0);
    for (int b = 0; b <= NBUF; ++b)
    {
        atomic_init(&bits[b], 0U);
    }
    atomic_init(&arena_next, 1);
    arena_limit = ARENA;
    atomic_init(&spare, 0);
    atomic_init(&n_lost, 0);
    atomic_init(&notes, 0U);
    atomic_init(&n_append, 0);
    atomic_init(&n_failed, 0);
    atomic_init(&cas_lost, 0);
    atomic_init(&claim_spin, 0);

    pthread_t ta[NASSIGN];
    for (long r = 0; r < NASSIGN; ++r)
    {
        pthread_create(&ta[r], NULL, assign_thread, (void*)r);
    }
#ifndef NO_SPAN
    pthread_t ts;
    pthread_create(&ts, NULL, span_thread, NULL);
#endif
    for (int r = 0; r < NASSIGN; ++r)
    {
        pthread_join(ta[r], NULL);
    }
#ifndef NO_SPAN
    pthread_join(ts, NULL);
#endif
#ifdef TWO_KERNELS
    /* the kernel boundary (the joins), no finish(): the second kernel of the phase */
    pthread_t tl;
    pthread_t tw;
    pthread_create(&tl, NULL, late_assign_thread, NULL);
    pthread_create(&tw, NULL, late_span_thread, NULL);
    pthread_join(tl, NULL);
    pthread_join(tw, NULL);
#endif

    finish(); /* the end of the phase */

    /* P1: every element reads its last write, but for the writes finish() counted lost */
    const int d     = atomic_load_explicit(&desc, memory_order_relaxed);
    int       wrong = 0;
    for (int e = 0; e < NELEMS; ++e)
    {
        int expected = value_of(e);
#ifdef TWO_WRITES
        if (e == 0)
        {
            expected = CONST;
        }
#endif
#ifdef TWO_KERNELS
        if (e == 0)
        {
            expected = span_value(0); /* the second kernel's Writer::write */
        }
        if (e == NASSIGN)
        {
            expected = late_value(NASSIGN); /* the second kernel's assign() */
        }
#endif
        const int got = d == 0 ? CONST : elems[ID(d)][e];
        wrong += got != expected ? 1 : 0;
    }
    /* After the exception too (threw_early: the source before the fix): the array whole. */
    (void)threw_early;
    assert(!is_fresh(d) && d != BUSY); /* settled */
    assert(wrong <= appends_lost);
    assert(appends_lost != 0 || wrong == 0);

    /* P2: every buffer the arena gave is in exactly one place */
    const int s  = atomic_load_explicit(&spare, memory_order_relaxed);
    const int nl = atomic_load_explicit(&n_lost, memory_order_relaxed);
    for (int b = 1; b <= NBUF; ++b)
    {
        if (!given[b])
        {
            continue;
        }
        int places = (ID(d) == b ? 1 : 0) + (s == b ? 1 : 0) + returned[b];
        for (int k = 0; k < nl; ++k)
        {
            places += lost[k] == b ? 1 : 0;
        }
        assert(places == 1);
    }
    return 0;
}
