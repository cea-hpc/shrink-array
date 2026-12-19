# GPU port: first design document

> Version française : [conception_gpu_fr.md](conception_gpu_fr.md).

> Status: written in October 2026 before any prototype; revised in November 2026 after the
> stage-0 prototype ([gpu/proto](../gpu/proto/README.md): a laptop RTX A1000, then a GH200).
> This document sets out what a GPU backend of shrink-array should be, what it takes from the
> CPU version and what it leaves behind, and the plan for deciding by measurement. Section 13
> gives the stages and where they stand; the measurements, stage by stage with their commits,
> are in [gpu_journal.md](gpu_journal.md). The decisions marked **(decided by the prototype)**
> were open in the first version.

***

## 1. Goal and scope

**Goal.** Offer on GPU (NVIDIA and AMD) an array that is read and written in a kernel like a
flat array, `a(i)` / `a(i) = v`, and that does not store its uniform chunks -- the same data
format and the same guarantees (lossless, in-place writes, any repeated value compressed by
`zero_any`) as the CPU version. The gain sought is first **memory**: 80 to 192 GB of HBM is
where "20 times less" changes what a code can handle.

**In the scope of this first design:**

- the three variants `zero`, `zero_or_value`, `zero_any`, and `pattern` (section 8), and the
  bit-packed `bool` (`BitArray`, 8.5);
- fixed geometry (S a compile-time constant) first, dynamic geometry next (section 9.3);
- an execution model **by phases**, aligned on the kernels (section 3);
- interoperability with the CPU version: same chunk format, transfers both ways, hybrid mode
  on coherent-memory machines (section 11).

**Out of scope:**

- running the existing CPU code on GPU: the execution machinery (section 2) is not portable
  and does not need to be;
- writes concurrent with a compression **inside** a kernel;
- a SYCL/Intel backend (possible through the portability layer, not targeted).

## 2. What ports, what does not

The CPU library has two layers of very different kinds:

| layer | contents | on GPU |
|---|---|---|
| **format** | table of chunks; a chunk = private buffer or constant; S a power of 2 or a multiple of 64; index `i >> shift`, `i & mask`; per-chunk metadata | **ports as is**, and is even better suited there than on CPU (section 4) |
| **access semantics** | reading a compressed chunk = the constant; writing a compressed chunk's constant does nothing; writing anything else materialises, pre-filled with the constant left; compression of chunks that became uniform again; rechunk by `copy_range` | **ports**: it is the definition of the container |
| **execution machinery** | asymmetric Dekker and `membarrier`, per-thread deferred writes, read barrier and dirty bitset, hazard pointers, OMPT, `thread_local`, `fast_allocators` (per-rank slabs, `mmap` arenas), per-thread reuse lists, TBB adaptor, lock-free second-value registry | **does not port**, and is replaced by the model of section 3 |

The precise reasons why the third layer does not port:

- **no forward-progress guarantee between blocks**: a GPU thread waiting for another warp may
  wait for a warp that will never be scheduled while it holds the slot. Any bounded
  inter-thread wait (`wait_out_compressor`, the compressor waiting on the flags) is forbidden
  in a kernel;
- **no equivalent of `membarrier`** (no inter-processor interrupt on the device side); the
  symmetric `seq_cst` shape would exist, but without a progress guarantee it is of no use;
- `std::atomic`, `thread_local`, `mmap` and system calls do not exist in device code (nvcc);
  device atomics have **scopes** (block, device, system) and, under Kokkos, are *relaxed* by
  definition;
- the GenMC models of `formal/` check the C11 model; the scoped memory models (PTX, HSA) have
  no practical checker. A fine-grained acquire/release protocol in a kernel could not be
  "checked, not only tested", which goes against the library's rule. A protocol of relaxed
  atomics, all at device scope, can be: `formal/device_claim.c` models the write phase that
  way (section 10).

## 3. Execution model: one role per kernel

The three handshakes of the CPU version exist because an OpenMP region runs writers, a
compression pass and flushes **at the same time**, plus pure readers against buffer reuse. On
GPU the exclusion is provided by the **kernel boundary**: a kernel ends, `fence`, the next one
starts. The design rests on a single invariant:

> **Invariant.** During a kernel, the chunks of an array are touched by **one role** only:
> readers, or writers, or the compression pass, or the rechunk rebuild. No buffer is reclaimed
> during a write or read kernel.

| phase | role | possible conflict | resolution |
|---|---|---|---|
| user kernel, reading | readers | none | -- |
| user kernel, writing | writers | several warps materialise the same chunk | a claim on the descriptor (CAS to a busy mark), one pre-fill, publication; the others wait for it (6.2) |
| `compress()` (end of phase) | the pass | none: no writer, no reader | per-block vote + compaction (7) |
| `rechunk_to()` | host + kernels | none | sequence of phases (9.3) |

Consequences:

- **nobody waits while holding a claim**: the first version said "nobody ever waits", with a
  CAS race where every warp pre-fills its own buffer and the loser reads the winner's. The
  prototype measured that race at 5.5x to 25x a flat write on a first write (6.2), and replaced
  it by a claim: the warps that find a chunk being claimed wait for its publication. The wait
  ends because the holder is resident and waits for nothing between its claim and its
  publication; a warp publishes its own claims before any of its lanes waits (6.2);
- compression is no longer "in flight" but **at the end of the phase**: the memory peak of a
  phase is bounded by what that phase materialises (section 7.3 for the mitigations);
- the phase API already exists on the CPU side (`parallel_phase`, `begin_parallel_phase`,
  `finalize_parallel_phase`); on the GPU side, the phase is the kernel, and `finalize` is
  `compress()` after the `fence` (section 12).

The word "phase" covers one kernel or a sequence of kernels with the same role: several read
kernels, or several write kernels, can follow one another with no compression in between.

## 4. The device format

### 4.1 The chunk descriptor

On the CPU side, a chunk is an atomic `values` pointer (plus the read/write gates under
OpenMP), which points to a private buffer or to a shared constant buffer. On GPU the
**constant is stored in the descriptor**: there is no constant buffer any more, and no
second-value registry on the hot path.

```cpp
template <typename T>
struct ChunkDesc                 // 16 bytes for a T of 8 bytes or less
{
    T*       buf;                // nullptr: compressed; otherwise a buffer of S elements
    T        constant;                // the constant of the compressed chunk (or the one left: 6.2)
    // zero: constant is always T{}; zero_or_value: T{} or the array's second value;
    // zero_any: any value.  pattern: see 8.4.
};
```

For a 16-byte `T` (`std::complex<double>`) the descriptor is 24 bytes, aligned to 32
**(to be decided: 32 aligned bytes, or a tagged pointer + side table; measure)**. The
materialisation CAS is on `buf` alone (8 bytes): `constant` is written only by the compression pass
(section 7), never by a writer, so never concurrently with a reader.

The descriptor is a **trivially copyable** object, with no atomic in its type: atomic accesses
are made through a device-scope `atomic_ref` on `buf`, at the only places that change it. It
can therefore be shared with the host (section 11).

### 4.2 Geometry and alignment

S is a power of 2, a **multiple of 64** (the size of an AMD wavefront; 32 at NVIDIA).
Consecutive threads of a warp read consecutive indices: with S ≥ 64 and aligned buffers, a
warp always falls **within a single chunk**. Three properties follow, which make the format
better suited to the GPU than to the CPU:

- the descriptor is read **once per warp** (same address for every lane: L1 broadcast), not
  once per thread;
- the `buf == nullptr` test is **uniform per warp**: no divergence;
- the buffer accesses are **coalesced**, as on a flat array.

Starting size: 256 or 1024 **(to be decided)**. The GPU would want larger chunks to amortise
the descriptor and the atomics (one materialisation per chunk), fine-grained compression would
want them small; it is the same trade-off as the CPU dynamic geometry (9.3).

### 4.3 Per-array metadata

| data | size | where |
|---|---|---|
| `ChunkDesc[n_chunks]` | 16 or 24 B per chunk | device (or coherent memory, 11) |
| the arena's bump counter, top of the free-buffer stack | 2 words | device |
| append-buffer of the writes not applied (6.4) | bounded, set at creation | device |
| statistics (`stats()`, materialised chunks, arena failures) | a few words | device, read back by the host at the end of the phase |

There is **no** dirty bitset, no candidate list, no "already listed" line: the compression
pass looks at every materialised chunk (7.1), which on GPU costs less than maintaining lists.

## 5. Reading

```cpp
__device__ T operator()(IndexT i) const noexcept
{
    const auto& d = desc_[i >> shift_];
    return d.buf ? d.buf[i & mask_] : d.constant;     // branch uniform per warp
}
```

No read barrier: there is no deferred write to see, since a read phase has no writer, and
`compress()` and the application of the append-buffer (6.4) are finished before the phase.

Expected: 1.1 to 1.5 times the time of a flat array on a bandwidth-bound kernel (one
descriptor read per warp, latency hidden by occupancy), against 1.9 measured on the CPU side
(`examples/access_cost`). **To be measured first** ([gpu_journal.md](gpu_journal.md)): it is the figure that
decides everything.

## 6. Writing

### 6.1 The device proxy

As on CPU, `a(i) = v` goes through a proxy that knows the array, the chunk and the position,
and that **sees the value before deciding**. The device proxy comes down to three cases:

```cpp
__device__ void assign(T v)
{
    ChunkDesc<T>& d = desc_[nc];
    T* buf = atomic_load_acquire(d.buf);          // device scope; busy mark: see 6.2
    if (buf == nullptr)
    {
        if (v == d.constant) return;                   // 1. the constant onto its constant: nothing
        buf = materialise(d);                     // 2. materialise (6.2), then write
    }
    buf[pos] = v;                                 // 3. materialised chunk: direct write
}
```

Cases 1 and 3 are the hot path, uniform per warp, with no atomic read-modify-write. The load
of `buf` is an **acquire** (the first sketch had a relaxed load): without it a writer may write
before the pre-fill of the buffer it sees has landed, and be overwritten by it. Its cost is not
measurable (write into a materialised chunk: 0.82x and 1.08x a flat write). The rules of
`zero_or_value` ("the second value onto an element that already holds it") and of `zero_any`
("discover", "leave", `may_become_uniform`) fed the candidate lists: they **disappear**, the
end-of-phase pass needs no candidates. What remains to handle is `+=` and the other compound
operators, which read before writing: same cases, with `v` computed from `d.constant` or
`buf[pos]`.

> **As built:** 6.1 and 6.2 describe the prototype's first protocol. The library's write has no
> acquire or release left (section 10): a buffer is published empty and tagged fresh, each
> writer marks what it writes, and the constant goes where nothing was written after the kernel
> (gpu_assign.md; gpu_journal.md, "Relaxed publication on the MI300A").

### 6.2 Materialisation

1. **Warp aggregation.** The lanes of the warp whose chunk is the same (in practice all of
   them: 4.2) elect one lane (`__match_any_sync` / `__ballot`, `__activemask`); the others
   wait for the elected lane's result through a shuffle. One materialisation per warp and per
   chunk, not per thread.
2. **Allocation**: the elected lane takes a buffer from the **free-buffer stack** (returned
   by the previous compressions, 7.2), otherwise by **bump** on the array's arena
   (`atomicAdd` on the counter, one per buffer). If the arena is exhausted: 6.4.
3. **Pre-filling** of the buffer with `d.constant`: by **the whole warp** (S/32 elements per lane,
   coalesced), not by the elected lane alone.
4. **Publication by CAS** of `nullptr` → `buf` on `d.buf`, device scope, `release` after the
   pre-fill (a `__threadfence()` before the CAS, or `atomic_ref::compare_exchange` with
   `memory_order_release`). The loser **does not retry**: it reads the winning `buf`
   (`acquire`) and keeps its buffer for later (6.3). With the claim described below, the
   publication is a release store, because the claim's CAS has already elected the writer.
5. Every lane writes its value into `buf`.

Why pre-filling before the CAS is safe: as long as the CAS has not happened, the buffer is
visible to nobody; after it, any writer that sees it has read `buf` with `acquire` and sees the
complete pre-fill. Two warps that materialise the same chunk each pre-fill their own buffer;
only one is published. No reader exists during this phase.

These are exactly the mechanisms of GPU hash tables (bump allocation, insertion by CAS, warp
aggregation): they are well known and portable to CUDA and HIP.

**What the prototype found: a chunk spans S/32 warps** (S/64 wavefronts). Warp aggregation gives
one materialisation per warp, not per chunk: on a grid-stride first write, 5.5 (S = 256) and
22.8 (S = 1024) warps per chunk lose the CAS, each after pre-filling a whole buffer for nothing
(first write 5.5x and 25x a flat write), and their buffers exhausted an arena sized at one per
chunk. Hence a coordination per chunk, between warps **(decided by the prototype)**:

- **Claim** (the default of the proxy): the elected lane installs a **busy mark** in `d.buf` (a
  misaligned address, never a buffer) by CAS from `nullptr`; the winner takes a buffer, its
  group pre-fills it, it publishes it (a release store). A lane that finds the mark waits for
  the publication with a backoff. One pre-fill per chunk, no lost buffer, an arena of one
  buffer per materialised chunk. First write: 2.2x (S = 256) and 3.4x (S = 1024). Case 1 of 6.1
  still holds under the mark: the constant does not change before the publication, and the
  pre-fill writes it.
- **Publish before waiting.** A warp over two chunks (an unaligned range) has two groups; in
  the first version one group held a claim while the other waited, and with SIMT reconvergence
  the holder could be held back behind its waiting sibling: two warps in that state wait for
  each other (measured: waits that only the bound ended, a range rewrite 80x slower). The warp
  now goes through three phases: every group makes one attempt without waiting; the groups that
  claimed pre-fill and publish; only then do the others wait, and they never claim (a released
  claim, arena exhausted, sends the write to the append-buffer).
- **A bounded wait.** Past a number of backoff rounds the write goes to the append-buffer
  (6.4). What the bound covers: two `assign()` calls on divergent paths of one AMD wavefront,
  which has no independent thread scheduling. It costs a replay, not a deadlock. On the MI300A
  no wait was given up in `proto_test` or the bench; a test of that exact case is still to
  write.
- **Race** (the scheme of steps 1 to 4) stays in the prototype as the reference. Its losers keep
  their buffer in a per-warp **spare slot** (an atomic exchange) for their next
  materialisation; `compress()` takes the spares back.
- **Chunk-aligned writes** (7.3, mitigation 2) avoid the question for the library's loops: one
  block per chunk.

### 6.3 Free-buffer stack

A LIFO stack of pointers, atomic top, **with no ABA** because no pop happens while a push is
possible: pushes only happen in `compress()` (7.2). **(Decided by the prototype)**: no push
during a write kernel. With the claim (6.2) no buffer is lost; the bump or pop that a claim
makes is always used. A buffer taken for nothing still happens on the race reference and when
two chunk-aligned blocks share a chunk (7.3). It waits in a per-warp spare slot, which the next
materialisation of that warp reuses. A spare slot that is already occupied sends its buffer to a
lost list. Both the slots and the list are given back by `compress()`.

### 6.4 Arena exhaustion: the append-buffer

When the bump goes past the arena, the write is not lost: the lane writes `(i, v)` into a
per-array **append-buffer** (`atomicAdd` on its counter, size set at creation) and raises a
failure flag. It is the GPU counterpart of the CPU version's deferred writes, with one
difference: **nothing** applies them during the kernel. At the end of the phase, the host reads
the flag, runs `compress()`, **grows the arena** (9.1), then launches the kernel that applies
the append-buffer: one write per entry, through the same proxy, with an arena that is now
large enough.

If the append-buffer itself overflows, the write is lost and the array knows it: it is an
**error** reported by `finalize()`, not a silent behaviour. The size of the append-buffer is a
setting of the array (proposed default: 1% of the arena's size). The error comes once the
phase is finished: the entries the buffer held are replayed and the buffers settled, so the
array stays usable and only the writes past the buffer are missing.

Two writes of the same element by two threads in a kernel are a data race in the user
program, on GPU as on a `std::vector`: the library does not order them, including between a
direct write and an append-buffer entry.

## 7. End-of-phase compression

### 7.1 The pass

`compress()` is launched by the host after the write phase (after the `fence`). One **block
per materialised chunk** (or one warp per chunk for S ≤ 1024, **to be decided by
measurement**; the prototype's block per chunk reaches 73% (S = 256) and 99% (S = 1024) of the
stream read bandwidth when every chunk folds back):

1. each lane reads its S/32 elements and compares them with `buf[0]`;
2. `__all_sync` vote (`&&` reduction within the block);
3. if uniform at a value the variant can compress (`zero`: `T{}`; `zero_or_value`: `T{}` or
   the second value; `zero_any`: any value): `d.constant = buf[0]`, `d.buf = nullptr`, and the
   buffer is returned (7.2).

The pass is bandwidth-bound: re-reading every materialised buffer of a 10 GB array takes a few
milliseconds at 3 TB/s. It **replaces** at once in-flight compression, the candidate lists,
the per-chunk counters of the serial builds and `shrink_to_fit()`.

To avoid re-reading what has not changed, a **"touched" bit per chunk** (set `relaxed` by the
first writer of the chunk in the phase, cleared by the pass) can restrict the pass to the
chunks written during the phase. This bit is not a dirty bitset in the CPU sense (it gates no
read); **to be decided** by measurement on a benchmark where few chunks change per phase.

### 7.2 Returning the buffers

The buffers of the compressed chunks are pushed onto the free stack by one `atomicExch` of the
top per buffer, or better, **compacted** first (`cub::DeviceSelect` / `hipcub`) then added in
one block. A returned buffer is reused by the next materialisation (6.2, step 2); the arena
therefore only grows if the number of chunks materialised **at the same time** grows.

### 7.3 The memory peak of a phase, and its mitigations

Without in-flight compression, a phase that writes `second_value` over a whole array at `T{}`
materialises **everything** before `compress()` folds everything back. Three mitigations, in
order of preference:

1. **Kernels are short.** A GPU code already splits its work into kernels; the phase
   granularity is the kernel, not a 2,000-iteration OpenMP region. It is up to the user to put
   `compress()` where they would put a `fence` anyway.
2. **Vote before materialising.** When a block covers a whole chunk (the case of regular
   loops: S = 256, blocks of 256 threads aligned on the chunks, which the `parallel_for` of
   section 12 guarantees when it can), the block votes "all my values are equal to `v`"
   **before** materialising: if so, it writes `d.constant = v` and nothing else. This is in-flight
   compression, with no concurrency, because the block is the chunk's only writer. This
   optimisation only holds for the kernels whose split is made by the library; a user kernel
   with arbitrary indices does not have it.

   The prototype (`block_write`, `parallel_for_chunks`) does more than the vote. The block
   computes its values once, votes with `__syncthreads_or` whether one of them differs from the
   constant, and takes one buffer. It then writes the values and the constant around them in one
   pass, so the elements written are never pre-filled. The CAS stays, for two ranges that share
   a chunk. A first write costs 1.9x (S = 256) and 1.2x (S = 1024) a flat write, and a random
   range rewrite with `finalize()` costs 1.9x at S = 1024. At S = 256 a 256-thread block per
   2 KiB chunk pays its barriers, and the claim is as good. **For the facade**: the Kokkos or
   Arcane `parallel_for` over an array takes this path, and arbitrary kernels go through the
   proxy with the claim.
3. **Memory pressure forces the phase.** When the arena is exhausted, the append-buffer (6.4)
   ends the phase in effect: the host compresses, grows, replays. The arena is therefore also
   a **budget**: setting it small forces frequent compressions, at the price of replays.
4. **The loop in steps.** A loop `a[i] = v` over the whole array through the proxy
   materialises every chunk it reaches before any compression: in one kernel, the arena holds
   the whole array during the phase. Folding in that kernel would not lower the peak: a buffer
   folded there could be reused only once no warp still holds its address, which takes a wait
   between warps (section 3) or an announcement per write. Split into K phases instead, a
   phase's buffers come back before the next one takes its own.
   `kokkos::Array::parallel_for_in_steps(lo, hi, K, f)` runs f(w, i) as K Kokkos kernels over
   slices of whole chunks, each followed by `end_write()` and `compress_range()` of its slice
   (`device::Array::compress_range`: the pass over the slice's chunks only, not over the
   array). Before the first step it announces a slice's chunks
   (`device::Array::expect_phase_demand`): from a small arena, the first slice would otherwise
   go to the append-buffer (2^26 doubles from 64 buffers: 281 ms for 16 steps, 4.3 s for one).
   `arcane::Array::parallel_for_in_steps(queue, lo, hi, K, f)` does the same, one
   `RUNCOMMAND_LOOP1` per step on the code's queue (f: `[=] ARCCORE_HOST_DEVICE (const
   WriteAccess&, i)`; a slice of at most 2^31 - 1 elements, the loop's Int32 index, more steps
   otherwise), with `compress_range(queue, lo, hi)`; arcane_validation checks them on the GH200
   and the MI300A (arena 7.8 % of the flat bytes for 16 steps, no transient chunk).
   The arena's headroom (the largest phase's demand and a quarter more) is grown by the
   next `writer()` and no longer by `finish()`, so it counts the buffers a `compress()` between
   the two phases gave back. Grown at the end of the phase, it kept the phase's buffers and as
   many again free: a peak of 2.25/K of the array, 1.25/K now. `kokkos_steps_bench`
   (a(i) = 2.5, S = 1024; T1000 2^26 doubles, GH200 and MI300A 2^30 doubles = 8 GiB),
   zero_any (zero_or_value the same), the array's allocation included (one kernel: its arena
   reserved at construction; in steps: grown inside the call), compressions included:

   | | T1000 | GH200 | MI300A | arena peak |
   |---|---|---|---|---|
   | flat View: allocation + zero-init, write | 4.2 + 4.1 ms | 16.1 + 5.1 ms | 443 + 2.1 ms | 100 % |
   | `parallel_for_chunks` (as `fill_range`) | 3.2 ms | 2.2 ms | 1.9 ms | 0 % |
   | one kernel + `compress()` | 46.9 ms | 55.7 ms | 602.7 ms | 100 % |
   | `parallel_for_in_steps`, K = 16 | 47.1 ms | 47.4 ms | 212.1 ms | 7.8 % |
   | `parallel_for_in_steps`, K = 64 | 51.9 ms | 51.9 ms | 194.8 ms | 2.0 % |

   In steps is no slower than one kernel once the allocation counts: the MI300A pays
   447 ms of `hipMalloc` for an 8 GiB arena (the flat View as much), 12 ms for the steps'
   640 MiB. Without the allocation, one kernel costs 41.4 ms on the GH200 and 155.6 ms on
   the MI300A. The same K phases written by hand with `compress()` of the whole array: GH200
   53.4 ms at K = 16, MI300A 213.6 ms; T1000 65.9 ms. With the headroom grown later their
   writes are about 1 ms slower per phase on the T1000 than before (K = 16: 38 -> 54 ms for
   14.1 -> 7.8 % of the array), probably because the takes find more shards empty in a tighter
   arena (not measured). `kokkos_shrink_bench` is unchanged (T1000, 24 200: loop 1.24x ->
   1.25x zero_any, 1.16x zero, same memory and checksums); the device and Kokkos validations
   pass on the T1000, the GH200 and the MI300A. A uniform write of a whole range still belongs
   in `fill_range` or `parallel_for_chunks`, which take no buffer at all.
5. **The trap made visible.** Folding in the kernel would be slow (above), so the library
   cannot spare a plain loop its peak; it says so instead. Settle marks every chunk whose
   fresh buffer it publishes (`Writer::born`, a bit per chunk); the pass reads and clears the
   bit of each materialised chunk it sees and counts the marked ones it folds
   (`kernels::FoldCounts`, copied with the folded count, so `compress_all()` adds no wait).
   When a compression folds back more than a quarter of the array that way, the chunks are
   added to `transient_chunks()` (`device::Array` and both facades), and the first time per
   array of 64 MiB or more, a line goes to stderr (four lines per program at most):

   ```
   shrink_array::device warning: compress() folded back 65536 chunks (512 MiB, 100 % of the
   array) that the phases since the previous compress() had materialised: their arena held a
   buffer for each only to give it back. A uniform write over a range takes no buffer by
   fill_range / parallel_for_chunks; a loop through the proxy holds 1.25/K of it by
   parallel_for_in_steps(lo, hi, K, f) of the kokkos:: or arcane::Array facade
   (docs/gpu_design.md 7.3). CHUNK_LOG=compress=error silences this.
   ```

   `CHUNK_LOG` is read as the host log reads it (a default level below warn, or `compress=`
   below warn, silences it), without the host log itself: the device headers keep off
   `<format>`, which the GH200's system g++ and some ROCm clang lack. A loop in 4 steps or more
   stays at or below the quarter, and a phase that rewrites chunks already materialised counts
   nothing (they are not fresh): only the chunks born and folded between two compressions.

## 8. The variants

### 8.1 `zero`

`constant` is always `T{}`; the pass only folds to `T{}`. Nothing else.

Implemented (stage 1) as `device::Array<T, S, Variant::zero>`: the descriptor is the pointer
alone (8 bytes, the size of the host zero variant's chunk; 16 for a `zero_any` double), so a
compressed chunk reads `T{}` without loading a constant. A host state converted into it
(`assign()`) gives a buffer to a chunk compressed to another value.

### 8.2 `zero_or_value`

`constant` is `T{}` or the array's second value (a field of the array, copied into the descriptor
by the pass). `set_second_value()` is a host operation between two phases. On GPU,
`zero_or_value` has no interest of its own over `zero_any` any more (the registry that
justified it no longer exists): it is kept for interoperability and for its semantics (compress
only to a declared value), **(to be decided)** whether it deserves separate code or an
`if constexpr` in `zero_any`.

Decided: an `if constexpr`, `Variant::zero_or_value`. Its descriptor is `zero_any`'s, `{buf,
constant}`; the second value is a field of `Array` (`set_second_value()`, `second_value()`,
host operations between phases; T{} while none is declared; a constructor constant other than
T{} is also the second value), copied into the `Writer` (`Writer::second`) and passed to the
pass. `folds_to<V>(value, second)` (`chunk_desc.h`) is the only difference: the pass and the
whole-chunk write (`Writer::fold_whole`) fold to T{} or the second value, never to another
value. A write of a compressed chunk's own constant still costs nothing, whatever that
constant is. A chunk compressed to an earlier second value keeps reading it, as on the host
(its registry block never moves). `assign(state)` takes `state`'s second value when it
declares one and materialises a chunk compressed to a value neither T{} nor the second, as
`import_array()` fills it on a host `zero_or_value` array; `image()` declares the second value
unless it is T{}. `device_write_validation` runs the `zero` rounds in `zero_or_value` (second
value 2.5, then 1.5 from round 4; round 3's chunks of 3.5 must not fold), and
`device_convert_validation` its round trip (2.5 declared after `assign()`).
`kokkos_shrink_bench ... zero_or_value` declares the CPU bench's second values (1, 1, 1, 2,
100).

### 8.3 `zero_any`

The descriptor carries the constant: it is the natural shape of `zero_any`, and the variant to
prototype first. What disappears: the second-value registry (`second_value_registry.h`), its
segments, its hash index, `reclaim_second_values()`, the `const_slots` and
`array_second_value` lines, `CHUNK_SECOND_VALUE_INDEXED`. The cost per chunk becomes uniform
again: the descriptor.

`Array(n, CompressOnly{v1, v2, ...})`, as the host `zero_any::Array`: a chunk folds only to
`T{}` and the values of the list, which `folds_to()` (`chunk_desc.h`) reads through a
`FoldOnly` -- a device copy of the list, scanned once per uniform chunk, never per element -- on
the four paths that fold: the pass (`compress_chunks`), a whole-chunk write
(`Writer::fold_whole`), the re-chunk analysis (`advise_chunks`) and `assign(state)` (on the
host, an unlisted constant gets a buffer). `set_compress_only()` between phases, kept by
`resize()`, `assign()` and a re-chunk; `image()` does not carry it, as `export_array()` does
not. Validated by `device_compress_only_validation`.

### 8.4 `pattern`

A motif chunk = a shared motif (S integers) + an offset. The descriptor gains a shape: `buf`
points to the motif, the **low bit of `buf`** (or a `kind` field) says "motif", and `constant`
serves as the offset:

```cpp
return is_motif(d) ? motif(d)[i & mask_] + d.offset : (d.buf ? d.buf[i & mask_] : d.constant);
```

The read stays uniform per warp. **Writing** into a motif chunk materialises it, pre-filled
with `motif[j] + offset` (the pre-fill of 6.2 with a computation instead of a copy). The
**detection** of a motif is done in `compress()`: a materialised non-uniform chunk is compared
with each known motif up to an offset (`buf[j] - motif[j]` constant); the motif registry is
maintained by the **host** between phases (a motif is admitted at its second occurrence, as on
CPU), with a device search over a small table of candidate motifs. **(To be decided)** after
the `zero_any` prototype: the cost of detection against the gain on a connectivity.

**As built (prototype, 5cc8dc3e6, `chunk/device/motif.h`):** no tagged pointer -- the
descriptor is `{buf, constant, motif}`, so `buf == nullptr` keeps meaning "no buffer" on the
whole write path (claims, settle, fold) and only the value of an unwritten element changes,
`motif[e] + constant` instead of `constant` (`unwritten_of`); 8 more bytes per chunk of 1024.
A motif is normalised (`motif[0] = 0`, wrapping arithmetic on the unsigned type). The pass
folds uniform chunks as `zero_any`, hashes every other whole materialised chunk, compares it
with the table entries of its hash, and records the others as candidates; the host groups the
candidates by hash and admits a hash two chunks share (the CPU's rule), then the matching
chunks become motif chunks. A connectivity written once is compressed by the next pass. The
other variants compile to the same SASS as before. Measured in [gpu_journal.md](gpu_journal.md).

### 8.5 `BitArray`: the packed bools

`shrink_array::DeviceBitArray<S>` (`chunk/device/bit_array.h`) is, as `BitArray` on the host,
the `zero_or_value` machinery over the element type `Bit`: `device::Array<Bit, S,
Variant::zero_or_value>`, its second value always `true`, so that a chunk folds to all false or
all true. A materialised chunk holds S / 8 bytes, a sixty-fourth of a `double` chunk.

What changes is only what a buffer is made of (`chunk/device/packed.h`): S / 32 words of 32
bits, element `e` at bit `e % 32` of word `e / 32`. The descriptor, the arena, the claims, the
fresh buffers and their `written` bitmap, the append-buffer, the pass, the conversion: unchanged
code, every element access going through `elem_load` / `elem_store` / `warp_store`, which are the
plain load and store they were for every other type. Writing an element of `Bit` is a
read-modify-write of a word that other threads' elements share:

- `Writer::write` and `parallel_for_chunks` (a block per chunk): a warp writes 32 consecutive
  elements, a word; the lane of each word's first element composes it from two ballots (the
  elements written, their values) and stores it plainly when the warp writes the whole word,
  else clears and sets only its bits (an atomic and, an atomic or). On HIP each half of the
  64-lane wavefront is a word.
- `Writer::assign` (any thread, any element): an atomic or (true) or and (false) of the
  element's bit, so that two threads writing two elements of one word lose neither -- as the
  host `BitArray` does, unlike `std::vector<bool>`.
- the settle of a fresh buffer is a word at a time: `(buf & written) | (constant & ~written)`,
  the `written` bitmap having exactly the buffer's layout; the pass compares a word with the
  head's (all ones or all zeros), the bits past the size masked.
- the hybrid mode's `HostWriter`: the same atomics through `std::atomic_ref` on the host.

32-bit words and not the host's 64-bit ones: device atomics on 32 bits exist everywhere, and a
warp's ballot of 32 lanes is one word. On a little-endian machine (every target) a host chunk's
64-bit words are the same bytes: `assign(state)` and `image()` move a chunk as its S / 8 bytes,
and `export_array` / `import_array` (`chunk/chunk_exchange.h`) now take a host `BitArray`, a
materialised chunk's `data` being its words. S is a multiple of 64 (a whole number of host
words). `device_bit_validation` checks every path against a host mirror -- whole and unaligned
`parallel_for_chunks`, `Writer::write` kernels of two blocks per chunk, `assign()` of shuffled
and of consecutive elements (32 threads on one word), `load()`, a two-buffer arena (failed
spans, the append-buffer replayed), `compress()`, the range operations, `image()` / `assign()`,
four host threads on interleaved elements in the hybrid mode -- at S = 256 and 1024 with a size
ending inside a word; four mutations (a plain read-modify-write in `elem_store`, a plain store
of a partial word, a settle without the constant, a pass without the tail mask) each make it
fail. `device_bit_convert_validation` is the round trip with a host `BitArray`. Both pass, with
the other device validations, on an NVIDIA T1000, the MI300A (be8c6d3bc: the HIP path, each half
of a wavefront a word) and the GH200 (400df444c), December 2026.

The facades have it too: `shrink_array::KokkosBitArray<S>` and `KokkosBitDynArray`
(`kokkos_adaptor.h`), `ArcaneBitArray<S>` and `ArcaneBitDynArray` (`arcane_adaptor.h`); the
element of a write phase takes `w(i) |= b`, `&=` and `^=` as the host `BitArray`'s does.
`rechunk_copy` does not carry a second value for `Bit` (it is `true` in every array).
`kokkos_validation` and `arcane_validation` check them (scattered writes by consecutive threads,
`^=`, folds to false and true, the conversion, `rechunk_to()` every size). Both pass on the
T1000 (Kokkos only: no Arcane there), the MI300A (9f16917a6) and the GH200 (a0f24f98c), December
2026.

## 9. Memory

### 9.1 Arenas

An array has **one arena** of S-element buffers (device allocation in one block, `cudaMalloc`
/ `hipMalloc`, or through Kokkos's `MemorySpace`), a bump counter and a free stack. Growth is
done by the host between two phases: a new arena is added to a **list of arenas** (the
existing buffers do not move, the descriptors' pointers stay valid), never by
reallocate-and-copy. The initial size is a setting of the array (proposed default: the number
of chunks the CPU variant materialises on the same benchmark, otherwise 10% of the chunks).

No `fast_allocators`: no per-rank slab, no per-type arena. A device allocator inside the
kernel (device `malloc`) is ruled out: too slow, unbounded.

### 9.2 Release

An array returns its arenas at its destruction, on the host. There is no global buffer pool
shared between arrays in this first design **(to be decided later)**: the arenas of a
destroyed array do not serve another one, unless a host pool layer is added, which is trivial
since it is outside any kernel.

### 9.3 Dynamic geometry and rechunk

The CPU rechunk (advisor, decider, rebuild by sliced `copy_range`, slab affinity) translates
into a sequence of host phases: `compress()`; per-chunk statistics (count of materialised
chunks and of sub-blocks uniform at the target size: a reduction kernel, the same as the
pass); decision on the host; rebuild by a `copy_range` kernel into a new array (one block per
target chunk, which votes on the uniformity of its sources and allocates only otherwise: the
"direct installation of the constants" of `zero_any`); swap; release of the old arenas.
Nothing concurrent: it is the part of the CPU version that ports best, because it was already
made of phases.

It comes **after** fixed geometry in the plan (section 13).

**As built (stage 5, November 2026):** S stays a compile-time constant in the kernels (the
index's shift and mask, the write path's blocks and shared memory); the run-time chunk size is
`device::DynArray<T, V, Sizes...>` (`chunk/device/dyn_array.h`), which holds one
`device::Array<T, S, V>` for S among `Sizes` (256 to 2048 under the per-variant names
`zero::DeviceDynArray`, ...; `KokkosDynArray`, `ArcaneDynArray` for the facades) and re-chunks
by `rechunk_copy` (`chunk/device/rechunk.h`): a `copy_range` from the old array's view into a
new one, whose whole windows that read one foldable value fold as they are written, then the
swap. The caller's kernels take the array of the moment through `visit()`, instantiated for
each size. `ChunkSizeAdvisor::analyze` counts, in one pass, the windows that stay materialised at
S/2^l (sub-windows of every materialised chunk, a block per chunk) and at S*2^k (runs of chunks
that read one foldable value), exact where the host samples; `adapt()` re-chunks to the least
memory when it clears the host RechunkPolicy's two deadbands, without its hysteresis across
ticks (since December 2026: `RechunkDecider`, below). Not done: freeing the old array's chunks as
the copy goes, which would not lower the peak while an arena is freed whole (the peak is both
arrays).

**The hysteresis, and the rechunk in `kokkos_shrink_bench` (December 2026, at 22f423f70,
0f16fc94a, e8064c4e8):** `RechunkDecider` (`chunk/device/rechunk_decider.h`) keeps per array what
the host decider keeps across the advisor's ticks: the best size stable over 3 reports; the
deadbands (8 MiB and 15 % of the current model memory, three times that for a coarsening); 5
ticks between two moves; no move back within 30 ticks to a size left; a coarsening capped at 4x;
the analyses of a settled array spaced out to 2, 4, 8 ticks. `consider()` analyses one
`DynArray`, decides and re-chunks; under `dry_run` it decides as if it had applied (0f16fc94a).
The state is the array object's, not its address's: an array built where a destroyed one lived
starts afresh (`instance_serial()`), and `forget()` drops an array's state.
Not taken from the host: its cost model (it counts CPU threads), the trust ratio, the forced
re-chunks. `kokkos_shrink_bench` calls it every `max(10, iters/20)` iterations, as shrink_bench's
`advisor_tick` (`--advisor_period`, `--rechunk_dry_run`), on struct (`array_point`,
`array_cell`), mask and conn, which have their own kernels. The fifteen main arrays stay at S:
one fused kernel writes them, which would have to be instantiated for every combination of
sizes (4^15).

GH200, 2^27, 2000 iterations, zero_any, against the same run under `--rechunk_dry_run`;
checksums equal to the flat run's in both:

| | dry run | re-chunk |
|---|---|---|
| struct, mask, conn held at the end | 0.155 GB | **0.069 GB** (-55 %) |
| all nineteen arrays (flat 16.8 GB) | 1.018 GB (6.1 %) | **0.932 GB** (5.5 %) |
| advisor and re-chunks | 7.5 ms | 10.0 ms, of which 2 re-chunks 2.1 and 2.3 ms |
| loop of struct, mask, conn | 666 ms | 664 ms |

`array_point` and `array_cell` go from 1024 to 256 (ticks 8 and 16; model memory 52.6 -> 29.8 MB
and 31.9 -> 16.5 MB); mask and conn stay at 1024. In zero nothing moves: 1024 is the least memory
for the four. `--advisor_period 20` reaches the same sizes with five times the analyses (20 ms,
the loop 691 ms): the default period is enough.

MI300A, same run (at 22f423f70, before e8064c4e8): the same decisions at the same ticks, and the
same memory, 0.155 -> 0.069 GB (the bench is deterministic). A re-chunk costs 5.3 and 6.6 ms,
nearly 3x the GH200's (2.1 and 2.3 ms), likely the new array's `hipMalloc` (slow in the earlier
profiles, [gpu_journal.md](gpu_journal.md)); advisor and re-chunks 19.6 ms against 9.0 under dry run, the loop of
struct, mask, conn 1304 ms against 1334. In zero and zero_or_value nothing moves on either
machine: 16 analyses over 19 ticks (the back-off), 3.7 to 6.5 ms over 2000 iterations.

That first run left 53 MB of free arena in struct, mask and conn after the re-chunks, 23 MB
without: `rechunk_to()` gave the new array a first arena of `materialised() x old/new + 1`
buffers, every new chunk inside a materialised one, whereas a move to a finer size is chosen
because many of them fold back; and `release_free()` never gives back an arena in use. Since
e8064c4e8 the first arena comes from the report, `rechunk_buffers()`: the chunks materialised at
the new size (`ChunkSizeEstimate::mat`) and an eighth, as `grow_arena`; a copy that needs more
grows it. T1000, 2^25, zero_any: 6 MB free after the re-chunks, 13 MB without. GH200, the run
above at 0b6c59de6 (two runs each): 15 MB free after the re-chunks, 53 MB before e8064c4e8 and
23 MB under dry run; the same decisions, the re-chunks 1.9 and 2.1 ms (the copy did not grow the
arena), the loop of struct, mask, conn 694 and 672 ms against 687 and 683 under dry run (noise).

## 10. Memory model and device code rules

- **Relaxed atomics only, at device scope.** Every atomic of the device code goes through
  `chunk/device/atomics.h`: `fetch_add` (bump, append-buffer, counters; 32 and 64 bits),
  `fetch_max` (the end of an arena's used part), `fetch_and` / `fetch_or` (the arena's bitmaps,
  a buffer's `written` bitmap), `cas_ptr` / `cas` (the claim and the publication on `d.buf`),
  `exchange_ptr`, and the loads `load_ptr` / `load`. On CUDA these are `atomicAdd` and the
  others, relaxed, and `ld.relaxed.gpu`; on HIP `__hip_atomic_*` with `__ATOMIC_RELAXED` and
  `__HIP_MEMORY_SCOPE_AGENT`.
- **No acquire, release or fence in a kernel.** On the MI300A an agent-scope acquire
  invalidates the L2 of an XCD and a release writes it back: with them a materialisation cost
  15x to 600x a flat write; without them, as much on the GH200 as before (gpu_journal.md,
  "Relaxed publication on the MI300A"). Relaxed suffices because no thread reads what another
  writes in the same kernel: a buffer is published empty, tagged fresh; each writer writes its
  own elements and sets their bits in the buffer's `written` bitmap; after the kernel the
  constant goes where no bit is set (`settle_fresh`, gpu_assign.md). The phases are ordered by
  the host: kernel boundaries and waits (`cudaDeviceSynchronize`, `hipDeviceSynchronize`).
- **One bounded wait.** `Writer::assign` claims a compressed chunk by a CAS of a busy mark into
  `d.buf`; a lane that finds the mark polls it with a backoff (`__nanosleep`,
  `__builtin_amdgcn_s_sleep`), up to `claim_spin_max` (2^16) polls, then gives up and sends its
  write to the append-buffer, which `finish()` replays (counter `claim_spin`). What the bound
  covers: two `assign()` on divergent paths of one AMD wavefront, which has no independent
  thread scheduling (6.2). It costs a replay, never a deadlock. Nothing else in a kernel waits
  for another thread.
- **The facades add host ordering only.** `kokkos::Array` and `arcane::Array` launch the same
  kernels as the native `device::Array`: `Kokkos::fence()` before the library's kernels on one
  side, the queue's barrier before and a device synchronisation after on the other (12.3).
  Kokkos's atomics are not used.
- **The host side.** In the hybrid mode (`Memory::shared`, section 11) the host writer and
  `DeviceArena::take_host` order with `std::atomic_ref` (acquire, acq_rel): host threads,
  between kernels.
- No `std::atomic`, no `thread_local`, no exception, no allocation in device code. The device
  code is header-only (`CHUNK_HD`, that is `__host__ __device__`), C++20, with no module.
- The write phase is modelled for GenMC (`formal/device_claim.c`, formal_models.md section
  11): the claim of `Writer::assign`, its relaxed publication, a `Writer::write` of part of
  the same chunk, the waits given up, the arena exhausted, the append-buffer full, then
  `finish()`. The protocol is no longer "one role per kernel plus a publication CAS": the
  fallbacks grew around that CAS, and the model checks them under the C11 model with every
  atomic at device scope. What it does not see -- SIMT lockstep, the HIP aggregation per
  wavefront, scopes, the non-coherent L1 -- is listed there.

## 11. Interoperability with the CPU version

- **Common format**: the device descriptor `{buf, constant}` is also a valid CPU format, with two
  differences: the CPU version points to a shared constant buffer where the device puts
  `nullptr`, and carries the OpenMP gates in the chunk object. A **converter** both ways is
  simple: per chunk, `nullptr` ↔ `first_value_buffer_` / registry buffer, and the materialised buffers
  are copied as they are (same S, same layout). It fits in one kernel plus a host loop, and
  makes the host ↔ device transfer **without decompressing**: only the materialised buffers
  and the descriptor table are transferred.
- **Coherent-memory machines** (Grace-Hopper through NVLink-C2C, MI300A): the descriptor table
  and the arenas can live in **shared** memory (`cudaMallocManaged`, system memory with ATS,
  or the MI300A's unified HBM). The host then does the orchestration (end-of-phase compression
  on the CPU, if the GPU is busy; rechunk; `pattern` registries), and the GPU the bulk reads
  and writes. The CPU version, in **phase mode** (no in-flight compression: the serial
  variant, or a region in which no pass triggers), can read and write the same array between
  two kernels. It is a second-stage goal, but it already justifies a descriptor that is
  trivially copyable and has no atomic in its type.
- **As built (stage 6, November 2026):** `device::Array(n, Memory::shared)` (and the facades',
  `DynArray`'s) puts its descriptors, its arenas (buffers, shard counters, free stack) and the
  motif table in managed memory (`cudaMallocManaged`, `hipMallocManaged`). Between phases the host
  reads it in place through `host_view()` (the kernels' `View`, its `operator()` host-callable)
  and writes it through `host_writer()`: a store into a buffered chunk; a first write into a
  compressed chunk takes a buffer from the arena on the host (`DeviceArena::take_host`, under the
  array's lock, the arena grown when exhausted), pre-fills it with what the chunk reads (the
  motif in `pattern`), publishes it by a CAS -- a thread that loses gives its buffer back and
  stores into the winner's. `end_host_write()` ends the host phase. The contract is the phases':
  never the host and a kernel on one array at once. Not done: the CPU library's own containers
  (`zero_any::Array` and the others) over the same memory -- their chunk objects, pools and
  in-flight compression are not the device format; the host side is the device array's.
  `device_hybrid_validation` (four host threads entering each compressed chunk together),
  `device_hybrid_bench` (GPU and host phases in turn, shared against device memory and copies).
- **Discrete GPUs:** `Memory::shared` works there, its pages migrating. Without concurrent managed
  access (`concurrent_managed_access()` false: WSL, Windows), a device memset or copy of one
  managed block makes every managed page fault on the host: an arena that grows in a host phase is
  zeroed and copied by the host there, and no kernel of any array runs during a host phase. On a discrete NVIDIA GPU
  that costs little (RTX A1000: a hybrid pass 0.41x the copies'). On a discrete AMD GPU (MI250)
  it does not scale: the driver serves the host threads' faults one at a time, and 1 GiB under
  64 host threads did not finish in 10 minutes. `Memory::device` is the mode there, and
  `device_hybrid_bench` skips the shared mode on such a GPU. Keeping the pages in host memory
  failed `device_hybrid_validation` (journal, "The MI250's device check").
- The current Grace cluster (with no GPU) is used for the CPU measurements and the converter;
  the device measurements need an H100 or GH200 on the NVIDIA side, an MI250X or MI300A on the
  AMD side.

## 12. Portability layer and API

### 12.1 Languages

- **CUDA**: NVIDIA. **HIP**: AMD. **Kokkos**: a C++ portability library (not a language), with
  CUDA, HIP, SYCL, OpenMP and Serial backends; it does not expose the warp intrinsics
  portably.
- **As built:** the core (sections 5 to 7) is written once in common device C++, CUDA and HIP
  behind a few headers, the way `fast_allocators` covers the CPU platforms: `backend.h` (the
  runtime: allocate, copy, set, wait; `CHUNK_DEVICE_HIP` under HIP), `atomics.h` (section 10),
  `warp.h` (lane, active lanes, ballot, shuffle, grouping by key; 32 lanes on CUDA, 64 on HIP).
  The prototype (`gpu/proto`) was CUDA first, then HIP. Two **facades** come on top, for the
  codes that use them: `kokkos_adaptor.h` (`KokkosArray`) and `arcane_adaptor.h`
  (`ArcaneArray`), sharing `facade.h` (12.3); native CUDA/HIP codes use `device::Array`
  (`DeviceArray`) directly.
- Compilers: nvcc >= 12 (C++20; no C++23, no modules) is the CUDA compiler; clang `-x cuda` is
  supported as well (`backend.h`) and built by the CI with clang 18 (`device.yml`), the way out
  of nvcc if needed. HIP: ROCm's clang (hipcc). The `cpp26` branch is not a GPU base; the
  applications' C++20 is the target.
- CMake: the CMake target `chunk_device` (alias `shrink_array::device`), an interface target
  with the include path. The device validations: `CHUNK_DEVICE_CORE_CHECK=ON`, in the language
  `CHUNK_DEVICE_LANGUAGE=CUDA|HIP`; the facades' examples: `CHUNK_DEVICE_KOKKOS=ON` (Kokkos
  fetched, `CHUNK_KOKKOS_ARCH`), `CHUNK_DEVICE_ARCANE=ON` (an installed Arcane). Spack: no
  device variant yet.

### 12.2 The API

The native array, in a CUDA or HIP translation unit (`examples/validation/device_api_validation.cu`):

```cpp
namespace sa = shrink_array;

sa::zero_any::DeviceArray<double> a(n);   // n elements at 0.0; S = 1024 (DeviceArray<T, S>)

// A write phase: the chunk-aligned loop, a(i) = f(i), one block per chunk (7.3), finish included.
a.parallel_for_chunks(0, n, f);

// Or the caller's kernels through a Writer, then finish().
write_kernel<<<blocks, threads>>>(a.writer(), ...);   // w.assign(i, v): any index
a.finish();                       // the append-buffer replayed, the fresh buffers settled

a.compress();                     // between phases: uniform chunks give their buffer back

read_kernel<<<blocks, threads>>>(a.view(), out);       // v(i): any kernel, until the next writer()

a.materialised();  a.stats();     // chunks with a buffer; their percentage
std::vector<double> h = a.to_host();                   // the elements, decompressed

// Host <-> device without decompressing (same S): the materialised buffers and the constants.
sa::zero_any::DeviceArray<double> b(sa::export_array(host_array));   // ArrayState
sa::import_array(host_array, b.image().state);
```

`a.view()` is trivially copyable (descriptors, shift, mask) and passed by value to the kernels;
so is `a.writer()`, taken again for each phase. Between `writer()` and `finish()` no kernel
reads the array: a read kernel launched before `finish()` breaks the invariant of section 3, the
only usage trap, documented as the thread rule is on the CPU side (`docs/getting_started.md`
§5). The Kokkos facade names the phases `write()` / `end_write()` and `read()`
(`examples/kokkos/kokkos_getting_started.cu`); `DynArray` (`DeviceDynArray`) chooses S at run
time (`rechunk_to()`).

### 12.3 What the two facades share

**What the two facades share (December 2026):** `chunk/device/facade.h` holds the element of a
write phase (`facade::Ref`), the write access (`facade::WriteAccess`), the slicing of a loop in
steps (`facade::for_each_step`) and the calls that order nothing (`facade::ArrayCore`,
`facade::DynArrayCore`: construction, sizes, counters, `visit`, the re-chunk copy). `kokkos::Array`
and `arcane::Array` derive from them and add only the ordering: `Kokkos::fence` before the
library's kernels on one side, the queue's barrier before and a device synchronisation after on
the other. A fix to the shared part reaches both facades.

**A phase over several DynArrays (December 2026):** `end_write(a, b, c)` and `compress(a, b, c)`
(each facade's, the queue first for Arcane) take DynArrays too, through `facade::finish_all` and
`facade::compress_all`. With static Arrays only they are `device::finish_all` and
`device::compress_all` as before: one kernel gathers the counters, one wait, and the fresh
buffers of every array settled by one batched kernel. A DynArray's chunk size is known at run
time only, and a kernel over every combination of sizes is out of reach (4^15 for
kokkos_shrink_bench's fifteen): the counters are gathered and waited for once all the same
(`device::wait_counters`, over the arrays of the moment), then each array finishes from its copy
and launches its own settle, with no wait. That wait was the cost: a phase of
`kokkos_shrink_bench --split_kernels` ended its arrays one by one, a fence and a counter copy
each, about 2 ms an iteration for the fifteen. Ended together, the loop goes from 4.1-4.4x to
2.4-2.8x the flat views on the GH200 (2^27, 2000 iterations; the Array run is 1.5-1.7x), and
from 2.7-2.8x to 1.9-2.0x the Array run on the MI300A; one `compress()` for the fifteen
takes the Array run's time (GH200: 245 -> 170 ms over the loop). What is left between the
two runs is the launches: 15 to 30 kernels a phase instead of one.

## 13. Stages and current state

| stage | contents | criterion to move on |
|---|---|---|
| **0. Prototype** (1 to 2 weeks) | out of tree, HIP or CUDA, `zero_any` alone, S = 256 and 1024 fixed, three kernels (read; write with bump + warp aggregation + CAS; `compress()` by vote + CUB/hipCUB compaction); benchmark: streaming read, rewrite by random ranges as in `shrink_bench`, against a flat array | read ≤ 1.5× the flat array; write into a materialised chunk ≤ 2×; `compress()` of 10 GB materialised ≤ 10 ms. **If the read goes past 2×, the design is to be reviewed before going further** |
| 1. Core in the tree | `chunk/public/chunk/device/`: descriptor, view, proxy, arena, append-buffer, `compress()`, `intrinsics.h` CUDA + HIP; `zero_any` and `zero`; host ↔ device converter; validation tests against the CPU version on the same write sequences; CI on a GPU runner if available, otherwise compilation only | the validations pass identically on CPU and GPU; same final memory as the CPU variant at equal geometry |
| 2. Phases and benchmark | aligned `parallel_for` and vote before materialising; device `shrink_bench` (the benchmark's phases against `DeviceArray`); measurements on H100 / MI250X or MI300A; documentation (this document updated with the figures) | figures published in `variants.md` |
| 3. Kokkos facade | `kokkos_adaptor.h`, Kokkos `parallel_for` marking the phases, `memory_fence` instead of release/acquire | a Kokkos example; same validations |
| 4. `zero_or_value`, `pattern` | 8.2, 8.4 | validations; measured gain of `pattern` on a connectivity |
| 5. Dynamic geometry | 9.3 | device `rechunk_validation` |
| 6. Hybrid | coherent memory (GH200, MI300A), phase mode of the CPU version | an array read and written alternately by CPU and GPU with no copy |

**Where it stands (December 2026): every stage's criterion is met.** The measurements behind each
line, with their commits, are in [gpu_journal.md](gpu_journal.md).

- **0. Prototype** ([gpu/proto](../gpu/proto/README.md)): on the GH200, the read at 1.04x the
  flat array, the write into a materialised chunk under 2x, `compress()` of 10 GB in 4.4 to
  4.8 ms; on the MI300A too, the read at 1.45x (barely), the write only with a relaxed load,
  which led to a write path with no device-scope acquire or release
  ([gpu_assign.md](gpu_assign.md)). S = 1024 is the GPU geometry.
- **1. Core in the tree** (`chunk/public/chunk/device/`): the device validations pass on the
  T1000, the GH200 and the MI300A; `device_memory_validation_zero_any` / `_zero` find the
  host's layout chunk for chunk after every compression. CI compiles for sm_75, sm_90 and
  gfx942 (`.github/workflows/device.yml`); the hosted runners have no GPU.
- **2. Phases and benchmark**: `kokkos_shrink_bench`'s figures for the three variants on the
  GH200 and the MI300A are in [variants.md](variants.md) section 5, the reference for the
  GPU's current cost and memory.
- **3. Facades**: Kokkos (`chunk/device/kokkos_adaptor.h`) and Arcane
  (`chunk/device/arcane_adaptor.h`), on one shared base (12.3);
  [kokkos_getting_started](../examples/kokkos/kokkos_getting_started.cu) and
  [arcane_getting_started](../examples/arcane/arcane_getting_started.cc) run on the GH200
  and the MI300A.
- **4. `zero_or_value`, `pattern`**: both validated; a hex mesh's connectivity in `pattern`
  holds 0.59 % of its flat memory (`zero_any`: 100.4 %). The packed bools (`BitArray`, 8.5)
  came after.
- **5. Dynamic geometry**: `device::DynArray` and both facades' `DynArray`, the advisor and
  the re-chunk decider (9.3), which shares its hysteresis with the host's
  (`chunk/internal/rechunk_hysteresis.h`).
- **6. Hybrid**: an array in shared memory read and written by the GPU and the host with no
  copy (`device_hybrid_validation`, `device_hybrid_bench`), on the GH200 and the MI300A.

The machines: the GH200 and the MI300A judge the performance; the MI250 (gfx90a, discrete) was
measured once (journal); a laptop T1000 / RTX A1000 serves for building and testing only.

**Open**: the write kernels themselves (a window's write kernel costs several times flat's,
most of it the write path an element); the MI300A's rewrites on large windows; the reads,
launch-bound at small sizes; a CI runner with a GPU. Section 14 keeps the risks.

New measurements go to [gpu_journal.md](gpu_journal.md); this section keeps only what stands.

## 14. Risks and open questions

- **Reads beyond 1.5×**: if the latency of the indirection is not hidden on a kernel that is
  already bandwidth-bound, the format has no GPU future as it stands; that is why stage 0
  measures the read first.
- **Kernels with arbitrary indices** (irregular gather/scatter): a warp then touches several
  chunks, warp aggregation degrades into several allocations, and the accesses are no longer
  coalesced -- but they would not be on a flat array either. To be measured separately.
- **Lost CAS**: not rare, as it turned out: S/32 warps per chunk on a regular loop (6.2). The
  claim removes them; what is left is the claim's wait (no wait given up on the MI300A).
- **Agent-scope acquire and release on AMD** ([gpu_journal.md](gpu_journal.md), MI300A): an L2 invalidation or write-back
  each, which makes every materialisation 15x to 600x a flat write there. Stage 1 has to
  remove them from the write path, not tune them.
- **nvcc** on the library's template code: compile time and front-end bugs on concepts;
  clang-CUDA is the way out.
- **The motif registry** of `pattern` maintained by the host: detection is costly if the
  number of candidate motifs is large; to be bounded as on CPU (one motif per shape).
- **Which users**: Kokkos, Arcane, native CUDA/HIP codes? The answer decides whether the
  Kokkos facade is stage 3 or stage 1, and whether Arcane's accelerator layer should be a
  second facade.
- **The measurement machines**: a GH200 and an MI300A are available on the cluster for the
  absolute figures; the laptop's RTX A1000 gave the ratios of stage 0.
