# GPU port: first design document

> Version française : [conception_gpu_fr.md](conception_gpu_fr.md).

> Status: written in October 2026 before any prototype; revised in November 2026 after the
> stage-0 prototype ([gpu/proto](../gpu/proto/README.md): a laptop RTX A1000, then a GH200).
> This document sets out what a GPU backend of shrink-array should be, what it takes from the
> CPU version and what it leaves behind, and the plan for deciding by measurement. Section 13
> gives the stage-0 figures, laptop, GH200 and MI300A. The
> decisions marked **(decided by the prototype)** were open in the first version. Stage 1 has
> started (end of section 13).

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
  "checked, not only tested", which goes against the library's rule.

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
(`examples/access_cost`). **To be measured first** (section 13): it is the figure that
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
setting of the array (proposed default: 1% of the arena's size).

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
segments, its hash index, `reclaim_second_values()`, the `array_type_const_val` and
`array_second_value` lines, `CHUNK_SECOND_VALUE_INDEXED`. The cost per chunk becomes uniform
again: the descriptor.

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
other variants compile to the same SASS as before. Measured in section 13.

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
profiles, section 13); advisor and re-chunks 19.6 ms against 9.0 under dry run, the loop of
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

- **No inter-thread wait** in a kernel: no spin, no bounded wait. A lost CAS is resolved by
  reading the winner, never by retrying.
- The only atomics: `atomicAdd` (bump, append-buffer, counters), `atomicCAS` on `d.buf`,
  `atomicExch` of the stack top, one `atomicOr` of the "touched" bit. All with **device
  scope** (`cuda::atomic_ref<…, cuda::thread_scope_device>`; `__hip_atomic_*` with
  `__HIP_MEMORY_SCOPE_AGENT`).
- A single non-relaxed ordering: `release` on the publication of the pre-filled buffer,
  `acquire` on its read by the loser. Everything else is `relaxed`, and the phase boundaries
  are host `fence`s (`cudaDeviceSynchronize` / stream sync / `Kokkos::fence()`).
- Under Kokkos, where atomics are *relaxed*, the release/acquire pair is replaced by
  `Kokkos::memory_fence()` before the CAS and after reading the winner; it is the only place
  where the Kokkos backend and the native backend differ.
- No `std::atomic`, no `thread_local`, no exception, no allocation in device code. The device
  code is header-only (`__host__ __device__` / `KOKKOS_INLINE_FUNCTION`), C++20, with no
  module.
- No GenMC model for the device: the protocols come down to "one role per kernel" plus a
  publication CAS, whose argument fits in one paragraph (6.2). If a finer protocol seems
  necessary, it is the sign that the design has drifted.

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
- The current Grace cluster (with no GPU) is used for the CPU measurements and the converter;
  the device measurements need an H100 or GH200 on the NVIDIA side, an MI250X or MI300A on the
  AMD side.

## 12. Portability layer and API

### 12.1 Languages

- **CUDA**: NVIDIA only. **HIP**: AMD, and NVIDIA by delegation to nvcc; an API almost 1:1
  with CUDA. **Kokkos**: a C++ portability library (not a language), backends CUDA, HIP, SYCL,
  OpenMP, Serial; *relaxed* atomics; does not expose the warp intrinsics (`__match_any_sync`,
  `__ballot`) portably, but leaves them reachable in `#if defined(KOKKOS_ENABLE_CUDA)` /
  `KOKKOS_ENABLE_HIP` islands.
- **Proposed decision**: the core (sections 5 to 7) is written once in **common device C++**
  -- a small abstraction header `chunk/device/intrinsics.h` that maps about ten primitives
  (scoped atomics, ballot/match/shuffle, fence, `all_sync`) onto CUDA and onto HIP, the way
  `fast_allocators` does for the CPU platforms. The **prototype is in HIP** (compiles for AMD
  and NVIDIA) or in CUDA, depending on the machine available. **Kokkos is a facade** shipped
  on top (`chunk/device/kokkos_adaptor.h`, like `tbb_adaptor.h`): an equivalent of
  `Kokkos::View` whose `operator()` is the proxy of section 6, and a `parallel_for` that marks
  the phases. This facade is what Kokkos codes use; native CUDA/HIP codes use the native
  headers.
- Compilers: nvcc ≥ 12 (C++20; not C++23, no modules; slow on heavy CRTP); hipcc/clang (C++20
  and 23). The `cpp26` branch is not a GPU base; the applications' C++20 target is the right
  one. **(To be decided)**: clang as the single CUDA compiler, which avoids nvcc and its
  limits, at the price of CUDA support one version behind.
- CMake: a `CHUNK_DEVICE=none|cuda|hip` option (and `CHUNK_DEVICE_KOKKOS=ON` for the facade),
  targets `shrink_array::zero_any_device_256`, …; Spack: a `device` variant.

### 12.2 API sketch

```cpp
namespace sa = shrink_array;

sa::zero_any::DeviceArray<double> a(n, {.chunk = 256, .arena_chunks = n / 256 / 10});

// write phase: a user kernel, or the library's parallel_for (which aligns its blocks on
// the chunks and gets the vote before materialising, 7.3)
sa::device::parallel_for(0, n, [=] __device__ (long i) { a(i) = field(i); });

a.finalize();        // fence; arena failure flag? → compress, grow, replay the append-buffer
                     // then compress(): per-block vote, compaction, buffers returned

// read phase: any kernel, no barrier
reduce_kernel<<<…>>>(a.view(), out);

a.stats();           // % of materialised chunks, arena, failures
auto h = a.to_host();                 // CPU zero_any::Array<double>, no decompression
sa::zero_any::DeviceArray<double> b = sa::device::from_host(h);
```

`a.view()` is a trivially copyable object (descriptors, shift, mask, counters) passed by value
to the kernels; the write proxy holds only `view`, `nc`, `pos`. `finalize()` is the
equivalent of `finalize_parallel_phase()` and `shrink_to_fit()` together. A write kernel
launched without `finalize()` before a read kernel violates the invariant of section 3: it is
the only usage trap, and it is documented the way the thread rule is on the CPU side
(`docs/getting_started.md` §5).

## 13. Staged plan and criteria

| stage | contents | criterion to move on |
|---|---|---|
| **0. Prototype** (1 to 2 weeks) | out of tree, HIP or CUDA, `zero_any` alone, S = 256 and 1024 fixed, three kernels (read; write with bump + warp aggregation + CAS; `compress()` by vote + CUB/hipCUB compaction); benchmark: streaming read, rewrite by random ranges as in `shrink_bench`, against a flat array | read ≤ 1.5× the flat array; write into a materialised chunk ≤ 2×; `compress()` of 10 GB materialised ≤ 10 ms. **If the read goes past 2×, the design is to be reviewed before going further** |
| 1. Core in the tree | `chunk/public/chunk/device/`: descriptor, view, proxy, arena, append-buffer, `compress()`, `intrinsics.h` CUDA + HIP; `zero_any` and `zero`; host ↔ device converter; validation tests against the CPU version on the same write sequences; CI on a GPU runner if available, otherwise compilation only | the validations pass identically on CPU and GPU; same final memory as the CPU variant at equal geometry |
| 2. Phases and benchmark | aligned `parallel_for` and vote before materialising; device `shrink_bench` (the benchmark's phases against `DeviceArray`); measurements on H100 / MI250X or MI300A; documentation (this document updated with the figures) | figures published in `variants.md` |
| 3. Kokkos facade | `kokkos_adaptor.h`, Kokkos `parallel_for` marking the phases, `memory_fence` instead of release/acquire | a Kokkos example; same validations |
| 4. `zero_or_value`, `pattern` | 8.2, 8.4 | validations; measured gain of `pattern` on a connectivity |
| 5. Dynamic geometry | 9.3 | device `rechunk_validation` |
| 6. Hybrid | coherent memory (GH200, MI300A), phase mode of the CPU version | an array read and written alternately by CPU and GPU with no copy |

**Stage 2's criterion met (November 2026):** the figures of the three variants on the GH200 and
the MI300A (`kokkos_shrink_bench`, small and large windows, at 675d0d701) are in
[variants.md](variants.md) section 5.

**Stage 3's criterion met (November 2026):** the example
[examples/kokkos/kokkos_getting_started.cu](../examples/kokkos/kokkos_getting_started.cu) (the
facade from creation to reads, linked to `shrink_array::device` and Kokkos only) and
`kokkos_validation` (the phases, the variants' aliases, the conversion to and from the host)
pass on the GH200, the MI300A and an RTX A1000, at a464e0949 (Kokkos 5.3.0).

**The host arrays' interface on the GPU (November 2026, at 90f9aa408):** the range operations
(`chunk/device/range_ops.h`: `fill_range`, `copy_range`, `transform_range(s)`, `read_range`) and
the sizing (`resize(n, v)`, `reserve`, `clear`, `shrink_to_fit`, `capacity`, `empty`), on
`device::Array` and both facades. `device_range_validation`, `device_resize_validation`,
`kokkos_validation` and `arcane_validation` pass on the GH200 and the MI300A (the other device
validations unchanged). What the host arrays have that the GPU ones lack: the dynamic chunk
size and rechunk (stage 5), `push_back` (a phase per element), iterators, `BitArray` (out of
scope then; since December 2026, 8.5).

**Stages 5 and 6 validated (November 2026, at 57b107372):** `device_rechunk_validation`,
`device_hybrid_validation`, `kokkos_validation` and `arcane_validation` (`ArcaneDynArray`, the
hybrid case) pass on the GH200 and the MI300A with the other validations. `device_hybrid_bench 27
10` (2^27 doubles, zero_any, half the chunks a ramp; a pass = a GPU read, a GPU write and
`compress()`, a host read of every element, a host write of one element in 61 on 64 host
threads), an array in shared memory against one in device memory whose host phases go through
copies, medians per pass:

| | GH200 shared / device | MI300A shared / device |
|---|---|---|
| GPU read (a sum over `view()`) | 0.56 / 0.35 ms (1.60x) | 0.65 / 0.58 ms (1.12x) |
| GPU write, `compress()` | 0.65 / 0.63 ms (1.03x) | 1.05 / 1.09 ms (0.96x) |
| host read (in place / `to_host()`) | 4.4 / 71.6 ms (0.06x) | 110 / 714 ms (0.15x) |
| host write 1/61 (in place / copies) | 45.8 / 86.5 ms (0.53x) | 51.9 / 777 ms (0.07x) |
| a whole pass | 51.8 / 159 ms (0.33x) | 164 / 1487 ms (0.11x) |

Both report the host's direct access to managed memory, so the pages stay in GPU memory, mapped
by the host. Without that (bdcb281b3, the driver's migration) the GH200's GPU read of the shared
array was 640x the device one's: each host phase moved the pages, the next kernel faulted them
back.

The host write then took a buffer under one lock per compressed chunk. Taken as the device
takes it (0167ebb57: a pop or a bump of the chunk's shard through `std::atomic_ref`, no lock; the
lost publications' buffers given back at `end_host_write()`), the GH200's 64 threads write in
21.8 ms instead of 45.8 (the device path 85.7 ms), a whole pass in 39.3 ms instead of 51.8
(0.25x the device path's 156.8).

What is left of the shared array's GPU read (1.6x on the GH200, 1.1x on the MI300A) is the GPU's
first passes after a host phase, not managed memory: `device_hybrid_bench`'s diagnosis
(58e4c0288) gives 1.01x and 1.00x for GPU reads alone, 1.61x and 1.20x for the second read after
a host phase -- the GPU's address translation and caches warming up again after the host wrote
the pages through NVLink-C2C or the unified HBM; 0.1 to 0.2 ms a phase on 1 GiB. A
`cudaMemPrefetchAsync` before the GPU phase made it worse (7.8x on the GH200: it remaps the pages
the host maps; 2.0x on the MI300A): the arrays do not prefetch.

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

**The Arcane facade (November 2026):** `chunk/device/arcane_adaptor.h` (`ArcaneArray`, the same
phases on Arcane's `RunQueue` and `RUNCOMMAND_LOOP1`) and
[examples/arcane/arcane_getting_started.cc](../examples/arcane/arcane_getting_started.cc) pass on
the GH200 at a78a47b28 against Arcane 4.2.4.0 built for it (aarch64, CUDA 13.3, `sm_90`, without
MPI: the standalone accelerator mode does not need it), with kokkos_getting_started's figures.
Building that Arcane: the modules `flavor/buildcuda/cuda/13 cuda/13.3 gcc/15.2.0` in that order
(an `mpi/openmpi` module brings CUDA 12.4 and gcc 12 back), a .NET 8 SDK for arm64 (Arcane's
code generator needs it), the sources cloned with their submodules, and
`-DARCANEFRAMEWORK_BUILD_COMPONENTS=Arcane -DARCANE_ACCELERATOR_MODE=CUDA -DCMAKE_CUDA_ARCHITECTURES=90
-DARCCORE_ENABLE_MPI=OFF -DARCANE_WANT_NOMPI=TRUE -DARCANE_ENABLE_DOTNET_WRAPPER=OFF
-DARCANE_ENABLE_ALEPH=OFF -DARCCORE_ENABLE_TBB=OFF -DARCANE_ENABLE_TESTS=OFF -DARCCORE_ENABLE_TESTS=OFF`.
`examples/arcane/arcane_validation.cc` checks the facade against a host mirror as
kokkos_validation does, and passes on the GH200 at df70c763d and on the MI300A (below).

**What the facade costs an Arcane code** (`examples/arcane/arcane_shrink_bench.cc`, GH200 at
53c9f9c55): kokkos_shrink_bench's loop as `RUNCOMMAND_LOOP1` commands on the default queue,
the reductions by `ReducerSum2`, against five `NumArray<double>` in device memory. Memory held is
the Kokkos run's to the byte, checksums equal to the flat run's bit for bit. Every facade
phase waits for the queue then for the device, against one queue barrier flat; the absolute
times stay those of the Kokkos facade (zero_or_value, a890cb3ea above):

| zero_or_value | Kokkos, interval 10^7 | Arcane | Kokkos, interval 107374 | Arcane |
|---|---|---|---|---|
| loop total | 708 ms (1.33x) | 748 ms (1.38x) | 1254 ms (1.58x) | 1149 ms (1.70x) |
| window rewritten | 111 ms | 122 ms | 106 ms | 123 ms |
| 20 read passes | 474 ms | 491 ms | 663 ms | 573 ms |
| 2 read-modify-write passes | 72 ms | 90 ms | 120 ms | 131 ms |
| `compress()` in the loop | 24 ms | 16 ms | 192 ms | 131 ms |

The higher ratios come from the baseline: flat, Arcane's loop takes 676 ms against Kokkos's 794
(its reductions are faster: the flat reads 551 ms against 670). Loop / flat on the small and
large windows: zero_any 1.74x / 1.45x, zero_or_value 1.70x / 1.38x, zero 1.55x / 1.27x. A sync
queue (every command waits for its end) costs zero 1.7 % (1065 against 1047 ms): the waits are
cheap, so the library's kernels stay on the default stream (launching them on the queue's,
`toCudaNativeStream()`, would remove a wait the measurements do not see).

**The Arcane facade on the MI300A (November 2026, at 2b30285f0):** Arcane 4.2.4.0 built with HIP
(`-DARCANE_ACCELERATOR_MODE=ROCMHIP -DCMAKE_HIP_ARCHITECTURES=gfx942`, ROCm 10.2, gcc 15.2, without
MPI; on the x86-64 login node, where NuGet is reached; the compiler and `CMAKE_HIP_COMPILER_ROCM_ROOT`
as `scripts/device_check.sh` gives them, and `--rocm-path`; rocprim's headers are needed; a few of
Arcane's sources need several GB to compile: `-j 3 -k 0` then `-j 1` on the login node).
`arcane_getting_started` and `arcane_validation` pass; arcane_shrink_bench holds the same memory
to the byte, checksums equal bit for bit. Against the Kokkos facade on the same MI300A
(zero_or_value, a890cb3ea):

| zero_or_value, MI300A | Kokkos, interval 107374 | Arcane | Kokkos, interval 10^7 | Arcane |
|---|---|---|---|---|
| loop total | 2153 ms (1.57x) | 1541 ms (1.60x) | 1540 ms (1.55x) | 3330 ms (1.00x) |
| window rewritten | 225 ms | 186 ms | 522 ms | 472 ms |
| 20 read passes | 1205 ms | 805 ms | 820 ms | 2512 ms |
| 2 read-modify-write passes | 216 ms | 138 ms | 108 ms | 270 ms |
| `compress()` in the loop | 214 ms | 123 ms | 36 ms | 26 ms |

Small windows: every phase is faster through Arcane. Large windows: Arcane's `ReducerSum2` on
HIP is slow on long ranges (about 5 x 10^6 elements a command), flat as well as compressed --
the flat reads take about 2990 ms against Kokkos's 880 -- so the 1.00x is a slow baseline, not
a gain; the writes and `compress()` stay at Kokkos's level or better. Loop / flat, small and
large windows: zero_any 1.64x / 1.03x, zero_or_value 1.60x / 1.00x, zero 1.45x / 0.93x.

**`ReducerSum2` against `GenericReducer` on the MI300A** (148f1f040, `arcane_shrink_bench`'s
eighth argument `sum2|generic`; `GenericReducer::applySumWithIndex`, one instance per
reduction, since an instance applies once). The 20 read passes on the flat `NumArray`s,
zero_or_value run, sums equal:

| one reduction over | `ReducerSum2` | `GenericReducer` | Kokkos `parallel_reduce` |
|---|---|---|---|
| about 5 x 10^6 elements (4000 reductions) | 3640 ms (0.91 ms each) | 694 ms (0.17 ms) | 880 ms |
| about 10^5 elements (about 40000) | 847 ms (21 us each) | 2037 ms (51 us) | -- |

The whole loop, flat: 4054 against 779 ms (large windows), 981 against 2288 ms (small). On
HIP, `ReducerSum2` is 5x slower than rocprim's reduction over long ranges, and
`GenericReducer` has a fixed cost of about 30 us more a call (its temporary storage
allocated per instance). With `GenericReducer`, the facade on large windows is 1.76x the flat
loop instead of the 1.03x a slow flat reference gave; the library's own phases do not change.
Reported to the Arcane developers.

**Stage 4: `pattern`, prototype (November 2026, at 5cc8dc3e6;
`examples/device_bench/device_pattern_bench.cu`, `scripts/device_check.sh cuda|hip --pattern`).**
The connectivity of a structured hex mesh, 256 x 256 x 2048 cells (2^27), 8 ints per cell
(4 GiB flat), S = 1024, 20 passes, against a flat `int` array; `device_pattern_validation`
passes on both machines, sums equal to the flat array's:

| | GH200 zero_any | GH200 pattern | MI300A zero_any | MI300A pattern |
|---|---|---|---|---|
| memory / flat | 100.4% | **0.59%** (1 motif) | 100.4% | **0.59%** |
| connectivity written | 2.93x | 2.99x | 1.22x | 1.26x |
| first `compress()` | 0.25 ms | 5.8 ms | 0.40 ms | 76 ms |
| cell loop, in order | 1.28x | 1.46x | 2.79x | 3.49x |
| cell loop, random order | 2.23x | 2.81x | 6.00x | 7.95x |
| 16 band renumberings: writes | 1.71x | 9.12x | 2.00x | 31.8x |
| 16 band renumberings: `compress()` | 3.6 ms | 4.4 ms | 4.7 ms | 11.1 ms |
| `compress()` of random ints (no motif) | 0.23 ms | 5.7 ms | 0.38 ms | 15.2 ms |

The gain on a connectivity is the one expected: 0.59% of the flat memory against 100.4% for
`zero_any`. Reads cost 15 to 30% more than `zero_any`'s materialised chunks (the motif's load
and the add). The costs are elsewhere: a write into a motif chunk materialises it (the band
renumberings, 5x to 16x `zero_any`), and every pass hashes every whole materialised chunk,
already seen or not: `compress()` on data without motifs costs 25x (GH200) to 40x (MI300A)
`zero_any`'s, which stops its scan at the first different element. The first `compress()` adds
the host sort of 64K candidates and a second pass (the candidates overflow). On the RTX A1000
(2^24 cells): 0.59%, in order 0.83x, random 3.9x (zero_any 4.4x), renumberings 6.1x
(1.2x), random ints 8 ms (0.36 ms).

**Then, the repeats found on the device.** A profile on the RTX A1000 split the 7.1 ms of
`compress()` on random ints: 3.2 ms of pass (the device's bandwidth: every chunk read once
for its hash), the rest on the host (64K candidates copied and sorted). The pass now puts
each hash into a set on the device and records a hash once, by the second chunk that has it
(motif.h, `MotifRepeats`); the host copies one counter, and a few repeats when there are some,
then runs the pass again after an admission. RTX A1000: random ints 7.1 -> 3.4 ms, the first
`compress()` of the connectivity 9.4 -> 8.8 ms (two passes). On the cluster (ab9c71698),
before -> after:

| | GH200 | MI300A |
|---|---|---|
| `compress()` of random ints | 5.7 -> 2.14 ms (zero_any 0.23) | 15.2 -> 2.63 ms (zero_any 0.41) |
| first `compress()` of the connectivity | 5.8 -> 4.86 ms | 76 -> 18.4 ms |
| 16 band renumberings: `compress()` | 4.4 -> 3.63 ms (zero_any 3.65) | 11.1 -> 7.8 ms (zero_any 4.7) |

Reads and writes unchanged. On data without motifs the pass now costs one read of every
chunk (GH200: 4 GiB in 2.1 ms). The MI300A's first `compress()` of the connectivity was still
18 ms for two passes of about 2.6: its 2^20 chunks of one shape each made a CAS on the same
slot of the set, across the XCDs; a load of the slot now comes first, and a shape already
recorded costs no atomic (173ed5081: 18.4 -> 11.6 ms). The 2^20 buffers given back then each
made a `fetch_or` on the arena's mask of shards, 4 words: a load of the word first, the bit
being almost always set already (the pass only pushes). 76ca584f7: 11.6 -> 6.6 ms, two
passes of about 2.6 ms and the admission; the first `compress()` went 76 -> 6.6 ms in all. The
other variants' pass did not move (device_bench, MI300A, 8 GiB: `compress()` of 10 GB where
every chunk folds back 4.7 / 3.7 ms at S = 256 / 1024, as in the table above; the `assign()`
lines within the noise of the earlier runs).

**The band renumberings** (9.2x the flat array on the GH200, 35x on the MI300A, against 1.7x and
2x for `zero_any`): an Nsight Systems profile on the RTX A1000 puts 2.97 ms of a renumbering in
`array_band` -- `Writer::assign` one thread per entry, into motif chunks -- and 0.06 ms in the
settle that fills them from their motif. The cost is `assign()`'s first write into a chunk
without a buffer (the claim, the fresh buffer, the `written` bitmap: `device_bench`'s "first
write, grid-stride", 44x to 72x on the MI300A), not the motif: `zero_any`'s chunks are all
materialised in this bench, so its writes are plain stores. The same renumberings by
`parallel_for_chunks` (a block per chunk, the vote before materialising), at ff3b39e44, against
the flat array:

| | `assign()` writes | `parallel_for_chunks` writes | its `compress()` |
|---|---|---|---|
| RTX A1000, zero_any / pattern | 1.52x / 8.06x | 1.46x / 1.65x | |
| GH200, zero_any / pattern | 1.71x / 9.35x | 1.55x / 2.00x | 3.6 / 3.4 ms |
| MI300A, zero_any / pattern | 2.03x / 39.6x | 1.72x / 2.34x | 4.7 / 7.1 ms |

A code that rewrites whole chunks of a pattern array
writes them by `parallel_for_chunks`; `assign()` is for scattered writes.

**Stage 0, done on a laptop GPU (RTX A1000, sm_86, November 2026)**, 1 GiB of doubles, ratios
against a flat array (details and the bench in [gpu/proto](../gpu/proto/README.md)):

| | S = 256 | S = 1024 | criterion |
|---|---|---|---|
| read, every chunk materialised | 1.04x | 1.23x | <= 1.5x: met |
| write into materialised chunks | 0.82x | 1.08x | <= 2x: met |
| `compress()` of 10 GB, scaled to 3.35 TB/s | 4.1 ms | 3.0 ms | <= 10 ms: met |
| first write, claim / chunk-aligned (race) | 2.2x / 1.9x (5.5x) | 3.4x / 1.2x (25x) | -- |
| range rewrites + `finalize()`, claim / chunk-aligned (race) | 3.7x / 4.2x (4.4x) | 2.1x / 1.9x (4.1x) | -- |

The criteria hold on the laptop, on the GH200 and on the MI300A (below; on the MI300A the
write with the relaxed load only). The prototype uses neither
CUB nor hipCUB: `compress()` is one block per chunk with a `__syncthreads_and` vote, and the
buffers go back to the free stack with no compaction pass.

**GH200 (H100, 132 SMs, HBM3 at 3.7 TB/s measured), 8 GiB of doubles**, first run (the
prototype at 91d7af328):

| | S = 256 | S = 1024 | criterion |
|---|---|---|---|
| read, every chunk materialised | 1.04x | 1.04x | <= 1.5x: met |
| write into materialised chunks (acquire load) | 1.46x | 1.75x | <= 2x: met, but close |
| `compress()`, every chunk folds back: 10 GB extrapolated from 8 GiB | 7.7 ms | 4.6 ms | <= 10 ms: met |
| first write, race / claim / chunk-aligned | 15.6x / 17.7x / 5.1x | 21.8x / 14.4x / 1.8x | -- |
| range rewrites + `finalize()`, race / claim / chunk-aligned | 7.5x / 6.9x / 6.1x | 5.4x / 3.4x / 2.7x | -- |

What the large GPU shows, and the laptop hid behind its 170 GB/s:

- **The write path is bound by one descriptor load in flight per warp.** A store into a
  buffer may alias the descriptors, so the compiler cannot issue the next write's descriptor
  load before the current store: each warp waits ~1 us per write. A second run measured the
  acquire, relaxed and plain loads (`WriteLoad`) equal (1.48x to 1.52x): the barrier was not
  the cause. The chunk-aligned path, one descriptor load per block, costs 1.12x at S = 1024;
  the bench now also measures four descriptors loaded ahead per thread (what a facade loop
  can do).
- **A materialisation is a chain of round trips, on two global counters** (the free stack's
  top and the bump), paid once per grid-stride step: claim is no better than race at
  S = 256. Two shortcuts tried in between made it worse and were reverted: a look at the free
  stack before its atomic (the bench's first write follows a fold, so the stack is full and
  the look is one more round trip) and one device fence by the leader after the warp barrier
  instead of one per lane (the fences then run one after the other); first write 5.1x ->
  9.0x (S = 256), 1.8x -> 2.5x (S = 1024). The counters are now **sharded**: each arena is
  split into 128 shards, each with its own bump and free-stack segment; a chunk allocates in
  its home shard (its index modulo 128), then the next ones, and a buffer goes back to the
  shard of its address.
- **`compress()`**: one warp per chunk is now the default (GH200: 83% of the stream bandwidth
  at S = 1024, against 66% per block). At S = 256 both reach only 36-39% when every chunk
  folds back: the cost is the free-stack push of each fold on one counter (a scan without
  folds runs in 0.96 ms against 6.4 ms), which the shards spread.
- **S = 1024 is the GPU geometry**: equal or better on every line but two (the race's first
  write, and `assign()` into materialised chunks).
- **A race-path bug found on the way**: the race grouping loop, which each lane left once its
  own group was done, ran later shuffles with changing masks while other lanes were inside
  their group's work. With clang-CUDA and the slower sharded allocation, some lanes then
  pre-filled the wrong buffer, and published buffers kept never-written elements (one test
  run in two). The grouping is now warp-uniform, as the claim path's already was
  (`group_by_chunk`), and 16 runs out of 16 pass.

**Third GH200 run** (eb29b07df: 128 shards, home shard = chunk index modulo 128), 8 GiB:

| | S = 256 | S = 1024 |
|---|---|---|
| write into materialised chunks, acquire / 4 loads ahead | 1.85x / 1.24x | 1.79x / 1.21x |
| write into materialised chunks, chunk-aligned | 1.71x | 1.43x |
| first write, race / claim / chunk-aligned | 15.1x / 14.8x / 5.0x | 22.1x / 14.3x / 2.3x |
| range rewrites + `finalize()`, race / claim / chunk-aligned | 5.9x / 4.5x / 4.5x | 5.1x / 2.7x / 2.4x |
| `compress()` by warp, every chunk folds back | 62% | 67% |

- Four descriptor loads ahead bring the write down to 1.2x: the one-load-in-flight
  explanation holds, and the facade's loop will batch its descriptor loads.
- The shards helped where the counters were contended (folds at S = 256: 36% -> 62%; claim
  range rewrites), but writes into materialised chunks (1.48x -> 1.85x), the chunk-aligned
  paths and the folds at S = 1024 (83% -> 67%) got slower. Not the buffers' placement: a home
  shard per run of 1, 64 or 1024 chunks measured the same (and runs of 64 concentrated the
  allocations on one 16-buffer shard: 9x more lost CAS, a roomy arena exhausted; dropped).
  Nor the register count: the inlined slow path took the write kernel from 32 to 38
  registers (48 resident warps per SM instead of 64), but forcing 32 registers with
  `__launch_bounds__(256, 8)` gave 1.92x, and the 4-loads-ahead kernel, which then spilled
  its pointers, went from 1.24x to 2.46x; reverted. The 1.5x to 1.9x of `assign()` into a
  materialised chunk moves with unrelated code changes (1.75x at S = 1024 on the first run);
  an Nsight Compute profile of the write kernel (occupancy, stall reasons) is the next step
  instead of more guesses. What is robust: four descriptor loads ahead per thread give 1.2x,
  and the facade's loops will be written that way.
- The first write by `assign()` stays at 15x to 22x: its cost is the latency chain of a
  materialisation more than the counters; the chunk-aligned path stays the facade's answer.

**Nsight Compute profile on the GH200** (S = 256, 1 GiB, nvcc 12.4):

| kernel | registers, occupancy (theoretical / achieved) | DRAM throughput | main stall |
|---|---|---|---|
| `write_ramp<Flat>` | 32, 100% / 82% | 90% | LG queue full (bandwidth-bound) |
| `write_ramp<View>`, materialised chunks | 38, 75% / 66% | 46% | long scoreboard 69% (waits for the descriptor load) |
| `write_ramp<View>`, first write (materialises) | 38, 75% / 74% | 7% | memory barrier 46%, then long scoreboard 31%; 26 active threads per warp |

- The write into a materialised chunk is latency-bound on its descriptor load (one in flight
  per warp), with the register-limited occupancy second: four loads ahead (1.2x) address the
  first; the facade's loops will batch their descriptor loads, and `assign()` itself is not
  tuned further.
- The first write waits on the pre-fill's fences (one `__threadfence` per lane). The
  publication now uses one release CAS (exchange) by the publishing lane after the warp or
  block barrier (`PROTO_PUBLISH=1`, the default; `0` keeps the fence per lane, to compare).
  The earlier leader-fence attempt was measured together with the free-stack look and
  reverted with it, so this is its first measurement alone.

**Publication, same session** (8 GiB): one release CAS instead of a fence per lane gives the
chunk-aligned first write 4.95x -> 4.59x (S = 256) and 2.32x -> 2.17x (S = 1024), its range
rewrites 4.51x -> 4.28x and 2.40x -> 2.35x; neutral on `assign()` (race and claim within
2%). Kept as the default.

**Stage 0 on NVIDIA: done.** The three criteria hold on the GH200 (read 1.04x, write into a
materialised chunk under 2x, `compress()` of 10 GB in 4.4 to 4.8 ms). The conclusions that
carry into stage 1:

- S = 1024 is the GPU geometry.
- The facade's loops take the chunk-aligned path (first write 2.2x, range rewrites with
  `finalize()` 2.4x at S = 1024) and batch their descriptor loads (1.2x for writes into
  materialised chunks).
- `assign()` in arbitrary kernels uses the claim, with a warp-uniform grouping, and is a
  correct fallback (first write 14x, range rewrites 2.7x at S = 1024), not a fast path.
- Arena counters sharded per arena (folds at S = 256: 36% -> 62%); `compress()` one warp
  per chunk.

**MI300A** (2026-11-24, gfx942, 228 CUs in six XCDs, HBM3, 8 GiB of doubles, 57b489d70).
`proto_test` passes every case: wavefronts of 64, the claim (no wait given up), the relaxed
and plain loads, the chunk-aligned path, the replays.

| | S = 256 | S = 1024 | criterion |
|---|---|---|---|
| read, every chunk materialised | 1.47x | 1.45x | <= 1.5x: met, barely |
| write into materialised chunks, acquire / relaxed load | 66x / 1.40x | 64x / 1.34x | <= 2x: met with the relaxed load only |
| write into materialised chunks, 4 relaxed loads ahead / chunk-aligned | 1.11x / 16.7x | 1.09x / 4.2x | -- |
| `compress()` by warp, every chunk folds back: 10 GB at 3.35 TB/s | 3.9 ms | 2.8 ms | <= 10 ms: met |
| first write, race / claim, acquire load | 366x / 504x | 393x / 603x | -- |
| first write, race / claim, relaxed load | 306x / 436x | 323x / 538x | -- |
| first write, chunk-aligned | 48x | 15x | -- |
| range rewrites + `finalize()`, race / claim, acquire load | 113x / 136x | 103x / 136x | -- |
| range rewrites + `finalize()`, race / claim, relaxed load | 64x / 84x | 39x / 64x | -- |
| range rewrites + `finalize()`, chunk-aligned | 37x | 14x | -- |

- **An agent-scope acquire or release is a cache operation, not an ordering of one
  address.** The L2 of gfx942 belongs to one XCD and is not coherent with the five others:
  an acquire invalidates it (`buffer_inv sc1`), a release writes its dirty lines back
  (`buffer_wbl2 sc1`). The assembly of both programs holds them (88 and 196 occurrences,
  `-save-temps`). Their cost is per operation, whatever the address: one acquire per block and
  chunk, and no release, already makes the chunk-aligned write into materialised chunks 16.7x
  (S = 256, four times the chunks) and 4.2x (S = 1024); the first write adds the release of
  each publication (48x and 15x, against 5.0x and 2.3x on the GH200).
- **The relaxed load is the write path on AMD** (1.34x to 1.40x, 1.1x four loads ahead), and
  `proto_test` validates it there. It does not save the first write by `assign()` (-15%):
  that cost is in the materialisation, its acquires, its spins and its release.
- **Race on AMD**: ~12 lost CAS per chunk at S = 1024 (5 on the GH200) exhausted a roomy
  arena; the first run lost writes to a full append-buffer (the test, which stopped at the
  first error, now runs every case and gives the roomy cases n entries).

Stage 0 on the MI300A: the three criteria hold, the write with the relaxed load; the
materialisation does not, 15x at best. Open for stage 1, to measure before writing the
device arena: no agent-scope acquire on the write path (a kernel boundary already orders what
earlier kernels published; only the chunks published in the running kernel need more), and
no release per materialisation -- for instance a chunk-aligned path that publishes with a
relaxed CAS and appends, instead of writing into it, to a buffer that another block of the
same kernel published (rare on aligned ranges), or publications batched per block.

**Relaxed publication on the MI300A** (e1b224191, `set_relaxed_publish(true)`: see
[gpu/proto](../gpu/proto/README.md), "Coordination per chunk"). `proto_test` passes, its three
relaxed cases included. The chunk-aligned path, before -> after:

| | S = 256 | S = 1024 | GH200, acquire/release (S = 256 / 1024) |
|---|---|---|---|
| first write | 47x -> 13.9x | 15x -> 3.4x | 5.0x / 2.3x |
| write into materialised chunks | 16.6x -> 1.53x | 4.2x -> 0.79x | 1.71x / 1.43x |
| range rewrites + `finalize()` | 36x -> 7.6x | 13.6x -> 3.0x | 4.5x / 2.4x |

Without acquire or release in the kernel, the MI300A at S = 1024 comes within 1.5x of the
GH200 with them.

**And on the GH200** (same commit; `proto_test` passes), before -> after: first write 4.72x ->
4.20x (S = 256) and 2.17x -> 1.83x (S = 1024); writes into materialised chunks 1.83x -> 1.81x
and 1.12x -> 1.16x; range rewrites + `finalize()` 5.23x -> 5.05x and 2.09x -> 2.21x. It costs
nothing on NVIDIA and gains on the first write: **the relaxed publication is the chunk-aligned
path of stage 1, on both vendors (decided by the prototype).**

**Stage 1, started (November 2026).** The functions the host and device versions share are in
the library, compiled for both:

- `CHUNK_HD` (`chunk/internal/host_device.h`) is `__host__ __device__` in a CUDA or HIP
  translation unit and nothing otherwise. It marks the geometry (`StaticChunkSize`,
  `ChunkElems`, `log2int`), the value identity (`same_value`, `identity_less`,
  `ValueIdentity::same`, the parts of `std::complex` and `std::array` included) and the
  uniformity test of a chunk, `internal::walk_constant` (`chunk/internal/constant_walk.h`),
  which the CPU's compression scans and `device::View::uniform()` call (the device's
  `compress()` pass has its own warp-strided loop), and the pattern variant's motif
  arithmetic, `internal::wrapping_add` / `wrapping_sub` (`chunk/internal/wrapping.h`).
- `device_core_validation` (`-DCHUNK_DEVICE_CORE_CHECK=ON`) runs them in a CUDA kernel and
  compares them with the host, signed zeros and NaN payloads included. It builds with
  `-Werror=all-warnings` under nvcc, which only warns when such a function calls a host one.
  It passes with nvcc 13.1 (T1000, sm_75), on the GH200 (sm_90) and with clang 23.

In `chunk/public/chunk/device/`, from the prototype (`gpu/proto/zero_any_device.h`):

- `chunk_desc.h`, `view.h`: the chunk descriptor and the read path (`device_core_validation`).
- `backend.h`, `atomics.h`: CUDA or HIP, chosen by the compiler; the host calls (allocate,
  copy, synchronize, throwing on failure) and the device atomics, all relaxed (13, MI300A).
- `arena.h`: `DeviceArena`, the arenas of buffers with 128 shards each (a bump and a
  free-stack segment per shard), taken by the write kernels, given back by the compression
  pass, grown between phases. `device_arena_validation` checks concurrent takes (each buffer
  once, exhaustion, no overlap), give-backs, growth and home shards; it builds for CUDA or HIP
  (`-DCHUNK_DEVICE_LANGUAGE=HIP`) and passes on the T1000, the GH200 and the MI300A.

- `warp.h`, `block_write.h`, `array.h`: the chunk-aligned write with the relaxed publication
  (13). `Writer::write` (one block per call, a part of one chunk): descriptor loaded relaxed,
  vote, a buffer from the arena published by a relaxed CAS, tagged fresh when the block
  writes only part of the chunk (`is_fresh`, `chunk_desc.h`); every block marks its elements
  in the chunk's `written` bitmap, and `settle_fresh` fills the others with the constant
  after the kernel. `device::Array` owns the descriptors, the arena and the lists:
  `parallel_for_chunks(lo, hi, f)`, or `writer()` in a kernel of the caller's and
  `finish(f)` after it. When the arena runs out, a block writes nothing in that chunk and
  records its span; `finish` grows the arena and writes the span again with the same f (no
  append-buffer: f must be a function of i). A lost CAS parks its buffer in a list given back
  at `finish`. `device_write_validation` checks it against a host mirror (ranges shared by
  two blocks, two kernels before one `finish`, writes of the constant only, small arenas,
  tail chunks, a non-zero constant), and fails when the settle or the rewrite of the failed
  spans is broken. It passes on the T1000, the GH200 and the MI300A.

- `compress.h`: the compression pass, `Array::compress()`. One warp per chunk, grid-stride;
  a materialised chunk whose elements below n are one value (`same_value`) takes it as its
  constant and gives its buffer back to the arena (after `normalise()`, no take meanwhile);
  the tail of the last chunk is not compared. `device_write_validation` runs it after every
  round against a host model (folds counted, elements, materialised chunks and buffers in use
  checked again), and fails when the tail is compared or a buffer is not given back. It
  passes on the T1000, the GH200 and the MI300A.

- The host <-> device conversion: `Array::assign(state)` loads an `ArrayState` (the
  `export_array()` of a host array, `chunk_exchange.h`), `Array::image()` gives one back for
  `import_array()`. Only the materialised chunks move (a motif expanded), in batches of 64 MiB;
  a compressed chunk is its descriptor. nvcc cannot compile the host arrays' headers (it
  rejects their inline static data members of templates, section 14), so a program converts
  in two translation units: `export_array()` / `import_array()` in a C++ one, `assign()` /
  `image()` in the device one, the state passed between. The state's types moved to
  `chunk/internal/chunk_state.h`, which both include (`chunk_exchange.h`'s interface is
  unchanged). `device_convert_validation` is built that way: a host `zero_any::Array` with
  first-value, second-value and materialised chunks goes to the device, is written and
  compressed there (ten chunks fold to 2.5, a second value again on the host), and comes back
  equal to a host mirror. It passes on the T1000, the GH200 and the MI300A. With HIP, both translation
  units must use one libstdc++: ROCm's clang picks a GCC of its own (gcc-toolset-12 on the
  MI300A node, against GCC 14.1 for the C++ one, and the link failed), so the build passes
  `-DCMAKE_HIP_FLAGS=--gcc-install-dir=<the C++ compiler's>`; the configure skips the test
  with that hint otherwise.

- `examples/device_bench`: the measurements of the prototype's bench on `device::Array`
  (read, chunk-aligned write, range rewrites, `compress()`, conversion), against a flat
  array, to check the port. T1000 (0.5 GiB, S = 256 / 1024): read 1.02x / 0.96x, first write
  1.59x / 0.86x, write into materialised chunks 0.92x / 0.80x, range rewrites + `compress()`
  4.8x / 2.0x, `compress()` of 10 GB 2.5 / 2.4 ms when everything folds; `assign()` and
  `image()` 3 GB/s (pageable host memory, a per-element staging loop: not tuned).
  On the big GPUs (8 GiB of doubles), library against prototype (relaxed publication):

  | S = 1024 | GH200 | GH200 proto | MI300A | MI300A proto |
  |---|---|---|---|---|
  | read, every chunk materialised | 1.04x | 1.03x | 1.32x | 1.45x |
  | first write, chunk-aligned (+ `finish()`) | 1.56x | 1.83x | 1.60x | 3.4x |
  | write into materialised chunks | 1.17x | 1.16x | 1.21x | 0.79x |
  | range rewrites + `compress()` | 2.41x | 2.21x | 3.31x | 2.99x |
  | `compress()` of 10 GB, every chunk folds | 3.5 ms | 3.5 ms | 3.7 ms | 2.9 ms |

  At S = 256: read 1.04x / 1.33x, first write 3.50x / 4.33x, write into materialised chunks
  1.67x / 2.02x, `compress()` 4.0 / 4.7 ms (GH200 / MI300A). The port lost nothing on the
  GH200; on the MI300A the first write is twice as fast as the prototype's (which counted
  every materialisation on one global counter) and the write into materialised chunks
  slower (1.21x against 0.79x at S = 1024, 2.02x at S = 256: at the criterion), to be looked
  at. The conversion: 12 to 18 GB/s on the GH200 (not tuned).

- `Writer::assign` / `load`, `Array::finish()`: the writes at arbitrary indices without
  device-scope acquire or release, designed and measured in [gpu_assign.md](gpu_assign.md);
  `device_assign_validation` passes on the T1000 and the MI300A. The warp aggregation of the
  claims followed (gpu_assign.md, section 5: on the MI300A no wait given up, scattered writes
  1.05x to 1.69x the flat scattered write, the grid-stride first write 57x / 42x at S = 256 /
  1024).

  MI300A rerun of the whole bench (491a05a87, 8 GiB): against the 2026-11-24 table, the
  chunk-aligned first write 5.07x / 1.75x (was 4.33x / 1.60x) and the write into materialised
  chunks 2.15x / 1.27x (was 2.02x / 1.21x; past the criterion at S = 256), read 1.33x / 1.31x,
  `compress()` of 10 GB 4.7 / 3.6 ms. Measured against 407674ad5 (before `assign()`) in one
  slot, part of that gap is the node's day to day (407674ad5 itself: 4.46x / 1.64x, and 2.08x
  for the write into materialised chunks at S = 256, already past the criterion); the rest was
  real on the materialising writes, +13% / +7% on the first write, from one more device-scope
  atomic per take (the spare slot tried before the arena). With the arena first (fb14a408d):
  9.64 / 3.47 ms against 9.41 / 3.44 ms before `assign()`, the range rewrites equal; the write
  into materialised chunks keeps +2% to +3.5% (the check for an `assign()` claim). The
  conversion: 3.5 GB/s for `assign()`, 1.5 GB/s for `image()` (0.25 GiB; at 1 GiB the job ran
  out of host memory), not tuned.

- The `zero` variant (8.1): `Variant` (`chunk_desc.h`), a template parameter of `ChunkDesc`,
  `View`, `Writer` and `Array`, `zero_any` by default. `ChunkDesc<T, Variant::zero>` holds the
  pointer alone and `constant_of(d)` reads `T{}` for it (`zero_value<T>()`: from zero bytes for
  `std::complex` and `std::array` in device code, whose constructors are host functions to
  nvcc); the pass folds only to `T{}`; the constructor refuses another constant; `assign(state)`
  materialises a chunk compressed to another value than `T{}`. The validations run both variants:
  `device_core_validation` (the view, the descriptor's size), `device_write_validation` and
  `device_assign_validation` (folds to +0.0 only, -0.0 is another value), and
  `device_convert_validation` (a host `zero_any` array into a device `zero` one: its ten
  second-value chunks get a buffer and come back materialised). They pass on the T1000 and the
  MI300A (no claim wait given up there either). `device_bench` measures both variants (a fourth
  argument picks one). T1000, 0.5 GiB: the same within the noise everywhere but the scattered
  `assign()` into materialised chunks, 1.67x against 1.97x at S = 1024 (2.14x against 2.22x at
  S = 256): a random access loads its descriptor, half the size. The read of a compressed array
  does not change there (0.45x): the descriptors stay in the cache at that size.
  MI300A, 8 GiB (bb4207da2), zero against zero_any at S = 256 / 1024: the read of a compressed
  array 0.38x / 0.35x the flat read against 0.65x / 0.62x (-42% / -44%: the read is a descriptor
  load, 32 MB of them against 64 MB at S = 256), `compress()`'s scan -24% / -16%, the
  chunk-aligned write into materialised chunks 2.09x / 1.09x against 2.15x / 1.27x, its first
  write 4.70x / 1.65x against 5.07x / 1.75x, the range rewrites with `compress()` -8%; the read
  of a materialised array, `+=` and the scattered writes into materialised chunks do not move
  (their buffers dominate). At S = 256 the write into materialised chunks stays past the 2x
  criterion in both variants.

- The criterion "same final memory as the CPU variant at equal geometry":
  `device_memory_validation_zero_any` and `_zero` run the same six rounds of writes on a host
  array and on a device array of the same variant (by `Writer::write` per span and by
  `Writer::assign` per element: 0.0 and -0.0, a constant per chunk, NaN with a payload, the
  partial last chunk, zeros everywhere), and compare the layouts chunk by chunk after every
  `shrink_to_fit()` / `compress()`: kinds, constants bit for bit, elements. They must be
  equal, the partial last chunk included: since develop d71a48bd7 the host's compression scan
  stops at `size()` too, so a last chunk uniform over its valid elements folds on both sides
  (the former `known_tail_fold` tolerance is gone). Without it, both pass on the T1000, the
  GH200 and the MI300A (gpu 9f18ad299, 2026-12-01): identical layouts in all six rounds.

- CI (`.github/workflows/device.yml`, on the `gpu` branch): compilation only, the hosted runners
  have no GPU. nvcc 13.1 for sm_75 and sm_90, and ROCm 7.2.4 for gfx942, build every device
  validation and `device_bench` (first run green, 2026-11-25).

**Stage 3, started (November 2026): the Kokkos facade.** The benchmarks target Kokkos and Arcane
codes, Kokkos first. `chunk/device/kokkos_adaptor.h`: `device::kokkos::Array<T, S, V>` owns a
`device::Array`; `write()` gives a write access (`w(i) = v`, `w(i) += v`, `-=`, `*=`, `/=`,
`T x = w(i)`: `Writer::assign` / `load` from a `KOKKOS_LAMBDA`), `end_write()` ends the phase
(fence, `finish()`), `read()` gives the `View` of a read phase, `parallel_for_chunks(lo, hi, f)` is
the library's chunk-aligned loop (its own kernels: Kokkos's CUDA teams sit on `threadIdx.y`),
`compress()`, `bytes()` / `arena_bytes()`. `-DCHUNK_DEVICE_KOKKOS=ON -DCHUNK_KOKKOS_ARCH=TURING75 |
HOPPER90 | AMD_GFX942_APU` fetches Kokkos 5.3.0 (SHA-256 pinned; `CHUNK_KOKKOS_URL` takes a local
tarball where CMake's curl cannot reach GitHub), built for CUDA or HIP as a CMake language, without
rocThrust. On the MI300A the HIP compiler must not be pointed at GCC 14.1, whose `<format>` it
rejects (`++this` in `bits/unicode.h`; Kokkos includes `<chrono>`): GCC 15 or 16.
`kokkos_validation` passes on the T1000 and the MI300A. It passes on the GH200 (nvcc 13.3, `HOPPER90`) and on the MI300A with
ROCm 10.2 too (`e926f8f4b`), with the per-variant names (`zero::KokkosArray`, ...). ROCm 10.2's
clang compiles Kokkos 5.3.0; in a step that does not hold the whole node its compilations were
killed for memory at 48 at once and went through at 4 (`scripts/device_check.sh --kokkos <tarball>
--jobs N`: 8 by default; the tarball because the compute nodes do not reach GitHub).

Plugging Kokkos in found four faults of the library, now fixed: `Writer::assign` / `load` were
`__device__` only (now `CHUNK_HD`, a host call aborts; a `KOKKOS_IF_ON_DEVICE` branch in the
caller's lambda failed to launch); `lane_id()` was `threadIdx.x % warp_size`, 0 for every lane of a
Kokkos `RangePolicy` block (its threads on y), and the warp aggregation never ended (now the
hardware lane); the arena grew by small steps until `max_arenas` (now by an eighth at least); and
a write of the chunk's constant after an append of the same element by the same thread was
dropped, the replay then applied the older value (MI300A, wrong checksums from run to run;
`device_assign_validation` step 0 reproduces it on the T1000).

`examples/kokkos/kokkos_shrink_bench`: shrink_bench's access pattern on five
`Kokkos::View<double*>` and on five facade arrays, the same kernels: the init bands
(`bench_phase_fill.cpp`, by `parallel_for_chunks`), then per iteration a random window
(`bench_phase_compute.cpp`: the writes before and after it, the window rewritten, 20 read passes,
2 read-modify-write passes), a reset every iters/10, `compress()` every N. MI300A, 5 x 2^30
doubles, 2000 iterations, windows of 10^5 (871d5a370 -> a777dfc35, the listed settle below):

| | zero_any | zero |
|---|---|---|
| memory held at the end / the views' 42.95 GB | 1.51 GB (3.5%) | 19.2 GB (44.6%) |
| with the arenas' free buffers | 1.98 GB (4.6%) | 22.3 GB (52%) |
| init (chunk-aligned) | 0.55x -> 0.54x | 47.5x -> 46.6x |
| allocation + init (c4dad808f) | -- | 0.64x |
| loop | 2.84x -> 2.09x | 2.26x -> 1.86x |
| 20 read passes / 2 read-modify-write passes | 1.00x / 4.44x -> 1.01x / 4.15x | 1.01x / 4.14x -> 1.01x / 4.04x |
| writes around the window / window rewritten | 36x / 39x -> 15.2x / 21.7x | 24x / 19x -> 11.6x / 10.6x |
| claim waits (a777dfc35) | 3.6 million | 2.0 million |

Checksums equal to the views' in both runs, no wait given up. The init had been 23x and the arenas 20 GB until a compressed chunk
written whole with one value took it as its constant (`Writer::fold_whole`, 7.3). The small phases
(a window is about 100 chunks an array, 15 us flat) pay `end_write()`: a counter read, the settle,
fences. Since that run, `finish()` decides every step from one counter read, the settle visits
the chunks a phase published fresh only (a fresh list) without a synchronisation, and `write()`
no longer fences: T1000, 5 x 2^24, the loop from about 2.0x to 1.24x-1.46x (zero_any) and
1.07x-1.26x (zero), checksums equal; the MI300A from 2.84x to 2.09x and 2.26x to 1.86x (the
table). What the loop pays now, zero_any: the reads (1.21 s of 2.88, at the views' speed), the
writes around and in the window (about 1 s against 55 ms flat, 3.6 million claim waits: threads
waiting for another to materialise their chunk), the read-modify-write passes (0.5 s), compress()
(0.17 s). zero's init (47x) is its allocation: the views' (zero-initialised, 1.84 s) was not
timed, the arenas' growth falls in the fill (c4dad808f times both). Allocation and init together:
1.29 s, 0.64x the views'. An arena sized from the start (1/2 of the chunks) moves it: 0.92 s of
allocation, a fill of 0.24 s (the first touch of 18 GB of buffers), 1.16 s in all; the failed
first pass and the second cost about 50 ms. Nothing to change in the library.

Since December 2026 it carries shrink_bench's other arrays too, with the CPU bench's types, sizes
and values (`bench_phase_struct.cpp`, `bench_phase_mask.cpp`, `bench_phase_conn.cpp`):
`array_point` (`Point3`, three doubles) and `array_cell` (`Cell`: int32, float) of sz elements,
their window written every iteration and reset with the five; `array_mask`, sz/32 bools in
segments of 4096 all false, all true, random or scattered (a `KokkosBitArray` in `zero_or_value`,
the variant's `Array<bool>` otherwise, 32 bools per word against the flat run, as
`std::vector<bool>`); `array_conn`, the 8 node numbers of about sz/32 / 8 hexahedra, a band in 16
renumbered every iteration (a `pattern` array in `zero_or_value` and `zero_any`, `zero`
otherwise). One thread per element; timed, measured and checked apart from the main arrays
(below), then a total of all the arrays. `--no_struct`, `--no_mask`,
`--no_conn`, `--mask_scale x` and `--conn_scale x` as on the CPU. The indices are 64-bit, as in
shrink_bench's int64 declination. And the ten other arrays of `bench_phase_fill.cpp` /
`bench_phase_compute.cpp` (`array_int`, `_complex` as `Kokkos::complex`, `_float`, `_short`,
`_char`, `_long`, `_ulong`, `_quant`, `_bool`, `_bool_bits`, a `BitArray` in `zero_or_value`): the
phases then run the CPU's loop bodies over the fifteen arrays, one fused kernel per CPU loop -- the
parts of the five the bench had left out included (the read-modify-write's updates of arr2 to
arr5, the band [4/10, 5/10) of the window, the read passes' flag from `array_bool`) -- with the
chains of operators on one element in registers. `--no_others` gives the five-array bench back,
the one the tables of this section measure. Not ported: the teams, the stress phases, the reset
sweep's range operations, deferred writes, the rechunk of the fifteen main arrays (struct, mask
and conn re-chunk, 9.3).

The nineteen arrays at 2^27 (2000 iterations, windows of up to 13421, `compress()` every 10,
`all`), GH200 (nvcc 13.3) and MI300A (ROCm 10.2), December 2026 (93e128bf0); checksums equal to
the flat run's everywhere:

| | `zero_any` | `zero_or_value` | `zero` |
|---|---|---|---|
| memory at the end, all arrays (flat: 16.80 GB) | **1.02 GB (6.1 %)** | 2.32 GB (13.8 %) | 5.58 GB (33.2 %) |
| loop / flat, all arrays, GH200 / MI300A | 2.34x / 1.96x | 2.29x / 1.87x | **1.60x / 1.46x** |
| the fifteen main arrays (flat 12.48 GB): memory | 0.86 GB (6.9 %) | 1.77 GB (14.2 %) | 4.32 GB (34.6 %) |
| loop / flat, GH200 / MI300A | 1.96x / 1.66x | 1.83x / 1.57x | 1.59x / 1.44x |
| the same with `--no_others` (five arrays), GH200 | 1.49x | 1.43x | 1.28x |
| window rewritten, GH200 / MI300A | 13.4x / 19.3x | 10.4x / 15.5x | 6.8x / 10.7x |
| writes around the window | 8.5x / 13.7x | 7.9x / 12.7x | 6.2x / 10.9x |
| 20 read passes | 0.92x / 0.83x | 0.93x / 0.83x | 0.92x / 0.86x |
| claim waits | 99.5 M / 1.5 M | 91.6 M / 1.4 M | 72.5 M / 1.1 M |
| `array_conn` renumbering (pattern; `zero`: zero) | 7.3x / 6.4x | 8.1x / 5.4x | 1.31x / 1.35x |

The reads stay at or under the views' cost; what the ten other arrays add is the writes of the
window, a kernel touching fifteen arrays and so fifteen chunks to materialise at once. The
MI300A's ratios are lower because its reads, faster than the views', are half of its loop; its
writes cost more against the flat than the GH200's, with seventy times fewer claim waits. In the
struct / mask / conn block the cost is `array_conn` in a `pattern` array: its renumbering and its
pass (2 to 3 times `zero`'s `compress()`).

The claim waits were not the cost of those writes: what the waiters waited for was. A take past
an empty home shard looked at the shards one by one, two dependent loads each, 29 on average
(T1000, small arenas); each arena now has a mask of its shards worth a try (`ArenaDesc::avail`,
cleared by a take that finds a shard empty, set by a give back), the next one found by ffs. And
the five arrays of a phase waited once each in `end_write()`, a synchronisation and a blocking
copy of the counters: `kokkos::end_write(a1, ..., a5)` (`device::finish_all`) enqueues the five
copies and waits once. T1000, 5 x 2^24, 400 iterations, interleaved runs: zero_any writes around
the window 76 -> 52 -> 43 ms, window rewritten 58 -> 49 -> 39 ms, loop 1.50x -> 1.39x -> 1.20x;
zero 38 -> 27 ms and 27 -> 17 ms, loop 1.21x -> 1.13x (the mask leaves zero as it was). MI300A,
5 x 2^30, 2000 iterations (7ee357b5e against a707bbcf3), checksums equal, no wait given up, the
memory unchanged:

| | zero_any | zero |
|---|---|---|
| loop | 2.08x -> 1.77x | 1.87x -> 1.54x |
| writes around the window | 440 -> 354 ms (12.6x) | 338 -> 255 ms (9.1x) |
| window rewritten | 529 -> 450 ms (18.2x) | 271 -> 171 ms (6.9x) |
| 2 read-modify-write passes | 499 -> 256 ms (2.1x) | 486 -> 240 ms (2.0x) |

The profile (rocprofv3, 5 x 2^26): a window's write phase took about 260 us, of which five
`hipMemset` of the fresh count after each settle (13 us of host time each), five asynchronous
copies of the counters (5.5 us and a blit kernel each), and the two bench kernels at 27 us each
against 3.4 us flat. `settle_listed` now empties the list itself and `finish_all` gathers the
counters of up to 16 arrays with one kernel (7381cc5ba): loop 1.77x -> 1.64x (zero_any) and
1.54x -> 1.45x (zero); writes around the window 354 -> 258 ms and 255 -> 193 ms, window rewritten
450 -> 380 ms and 171 -> 135 ms, read-modify-write 256 -> 220 ms and 240 -> 204 ms; checksums
equal.

With fifteen arrays (the bench's ten others, December 2026) a phase still launched a
`settle_listed` per array, each about 2.5 us of host time and 3 us of device time, one after the
other (nsys, GH200: a window rewritten in about 130 us, its kernel 45 of them). `finish_all` now
settles in one `settle_listed_all` launch every array whose phase only published fresh buffers
(the others run `finish_end()` as before), and the bench ends a phase over the fifteen arrays
with one `end_write()` and compresses them with one `compress()`. GH200, 2^27, two runs each:
writes around the window 260 -> 193 ms (zero_any), 186 -> 140 (zero), 242 -> 179 (zero_or_value);
window rewritten 349 -> 281, 167 -> 117, 268 -> 205; read-modify-write 246 -> 209, 200 -> 160,
231 -> 186; the loop of the fifteen arrays 1.95x -> 1.73x, 1.61x -> 1.41x, 1.81x -> 1.57x;
checksums equal. On the MI300A, one run each at 6c5fc9b37 and at f092f8292 -- so with the take
and the zero-byte buffers (d278503fb, f3cacd996, measured apart above: about -10 to -18 % on these
writes there) besides the batched settle: writes around the window 493 -> 332, 391 -> 250, 457 -> 306 ms; window
rewritten 539 -> 394, 299 -> 179, 434 -> 295; read-modify-write 409 -> 346, 350 -> 292,
401 -> 351; the loop of the fifteen arrays 1.66x -> 1.41x, 1.44x -> 1.24x, 1.57x -> 1.35x, all
the arrays 1.96x -> 1.74x, 1.46x -> 1.30x, 1.87x -> 1.68x; `compress()` unchanged. Not
measured apart there.

`array_conn` in a `pattern` array (zero_any and zero_or_value) cost 7.8x to 8.6x the flat run
against 1.3x in zero: each iteration renumbers a band, 256 chunks materialised from their motifs,
which the pass every tenth iteration folds back to motifs. `compress()` kept free 1.25 times the
largest phase and gave the emptied arenas back, so the nine phases after each pass grew the arena
again, one after the other: a count of the arena (a kernel, a wait, a copy per arena), an
allocation, its memset, the lost list refitted -- about 90 us of host time per phase on the GH200
against a 34 us kernel. The pass now keeps what the phases between two passes took
(`peak_cycle_`), which they held just before it: the peak does not change. GH200, 2^27, two runs
each against d5218acd1: `array_conn` renumbered 439 -> 246 ms (zero_any) and 480 -> 246 ms
(zero_or_value), the struct / mask / conn block's `compress()` 118 -> 54 and 135 -> 56 ms, its
mask update 211 -> 192 and 214 -> 194 ms; the loop of all the arrays 2.19x -> 1.93x and 2.14x ->
1.82x; zero and the fifteen main arrays unchanged; 10 MB more of free arena buffers at the end in
the struct / mask / conn block (0.013 -> 0.023 GB, 0.014 -> 0.024 GB); checksums equal.

What is left of those 27 us, taken apart on the T1000 (nsys per kernel, 5 x 2^24, interval
10737, each part switched off in turn; the largest kernels, writes around the window and the
window's constants rewritten, 26.2 and 26.3 us against 4.4 and 1.9 us flat): the `written` bitmap
6.5 and 10 us; a tight arena's takes 2 to 4 us (a full arena); the claim's wait counter, the
waiters' pause and the descriptor's atomic loads, 1 or 2 us together; once the chunks are
materialised (a fixed window) 9.1 and 7.9 us. The rest is the chain of the first write into a
compressed chunk: claim, take, publication, each device-scope atomic waiting for the one before,
and five arrays one after the other in a thread. The window of the bench moves at random, every
phase materialises chunks: its worst case.

A take now loads the arena's two masks at once, `avail` and `stacked()` (shards whose free-stack
segment may hold a buffer, set by a give back, cleared by a failed pop; a grown arena's is
empty), on one line, and chooses its shards from these copies: no failed pop before a bump, no
load of the mask after each empty shard. T1000, the same runs twice each: window rewritten
19.2 -> 16.5 us and 26.4 -> 24.0 us per kernel (-10 to -14 %), writes around the window -2 to
-3 %; kokkos_steps_bench, K kernels by hand, writes 57.9 -> 51.4 ms (K = 64) and 70.1 -> 61.7 ms
(K = 256).

After it, the bitmap weighs less: switched off altogether, 1 to 3 us per kernel. Those writes of
`Writer::assign` into a chunk whose constant is zero bytes now set no bit: the arena's free
buffers are kept of zero bytes (`zero_filled_v`: integers, float, double; not pattern, not Bit),
by a memset when an arena is added and by every giver back (`compress()` clears a buffer that
folds to a nonzero constant, and the tail of the last chunk; `release_all`, `reclaim_lost` and
the host phase's lost buffers clear theirs), so a buffer published over such a chunk
(`zeroed_tag`) reads the constant wherever nothing was written, and its settle fills nothing. A
chunk that appended in the phase keeps the bit (the replay must see a write after an append);
its `appended` word is loaded with the descriptor, one round trip for both: loaded after it, the
check cost what the bit costs. In kokkos_shrink_bench half of those writes take the new path in
zero_any, all of them in zero. T1000, against the take above, two runs each: window rewritten
-6 to -13 % per kernel (zero_any 3.45 -> 3.23 ms in all, zero 2.10 -> 1.90 ms), writes around the
window -2 to -5 % per kernel, `compress()` +1 % (zero_any) and +6 % (zero). The case of a wait
given up (an append, then the claim's zero-byte publication, then a direct write of the same
element by the same thread) has no test: it needs claim_spin_max polls.

GH200 and MI300A, the nineteen arrays at 2^27 (2000 iterations, windows of up to 13421, `all`),
6c5fc9b37, the take (d278503fb) and the zero-byte buffers (f3cacd996) built with the same flags,
run in turn twice each; checksums equal everywhere, memory unchanged:

| zero_any / zero_or_value / zero | GH200 | MI300A |
|---|---|---|
| writes around the window, take | +2.0 / +2.9 / +2.4 % | -2.5 / -2.0 / -2.1 % |
| the same, zero-byte buffers on top | -8.6 / -9.3 / -11.2 % | -11.0 / -12.9 / -18.5 % |
| window rewritten, take | +0.8 / +1.0 / +2.1 % | -2.2 / -3.0 / -2.4 % |
| the same, zero-byte buffers on top | -7.2 / -8.3 / -14.3 % | -9.2 / -10.9 / -17.9 % |
| `compress()` of the main arrays, zero-byte buffers | -0.8 / -0.8 / **+25 %** | +1.2 / +0.7 / +1.3 % |
| loop, all arrays: both against 6c5fc9b37 | -1.7 / -1.4 / -0.9 % | -3.9 / -3.5 / -3.9 % |

The take alone loses 1 to 3 % on the GH200, whose atomics are cheap: its two masks, eight
loads, cost more there than the failed pop they spare. The zero-byte buffers pay on both,
most on the MI300A, whose device-scope atomics cross the XCDs. The GH200's `compress()` in zero
(134 -> 168 ms over the loop) is work moved, not added (nsys, zero, 2^27, 400 iterations, kernels
of the loop): `settle_listed` 22.6 -> 11.4 ms, `compress_chunks` 23.7 -> 30.2 ms, every kernel
185.0 -> 181.2 ms. The settle no longer writes the constant into the elements nobody wrote, and
the pass that reads them after it now finds them in memory, not in the L2 the settle had just
filled (the likely reason, not measured by counters). The arenas' memsets are not it: three in
the loop, 7 us.

The free arena buffers at the end are not whole free arenas: the old arenas are full, the free
buffers are the newest arena's never-used tail, the growth step (T1000, per arena, in use of its
buffers: `320/320 4734/4734 101/1263` for an array of the zero variant). `release_free` gives
back the arenas left with no buffer in use after a compression pass (none in this benchmark);
the growth step went from a quarter to an eighth of the arena (`max_arenas` 32 -> 64), and the
padding of the failed spans and of the replay's needs likewise. T1000, 5 x 2^24: free buffers at
the end 0.009 -> 0.006 GB (zero_any) and 0.055 -> 0.021 GB (zero), the times unchanged. Mapping
physical pages on demand (virtual memory) would take the tail's cost to nothing: not done.

MI300A, 5 x 2^30, 2000 iterations (d48588038): free buffers at the end 0.465 -> 0.318 GB
(zero_any) and 3.087 -> 1.233 GB (zero), the chunks held unchanged (1.514 and 19.166 GB, 3.5 %
and 44.6 % of flat), so the device footprint at the end 1.98 -> 1.83 GB and 22.25 -> 20.40 GB.
Checksums equal, 7 tests out of 7. The loop went 1.64x -> 1.73x (zero_any) and 1.45x -> 1.47x
(zero): writes around the window 258 -> 257 ms and 193 -> 195 ms, read-modify-write 220 -> 213 ms
and 204 -> 203 ms, but window rewritten 380 -> 494 ms (19.8x) and 135 -> 147 ms (5.9x). Whether
the more frequent growth costs this or the node's day to day does is not settled: 7381cc5ba and
d48588038 are to be run in the same slot. Run so (section 13): the growth did, and the arena's
headroom (a890cb3ea) takes it back and more.

GH200, the same run (d48588038, nvcc 13.3, 8 tests out of 8, checksums equal), against the
MI300A's:

| | GH200 zero_any | MI300A zero_any | GH200 zero | MI300A zero |
|---|---|---|---|---|
| loop | 1.68x | 1.73x | 1.47x | 1.47x |
| writes around the window | 148 ms (6.1x) | 257 ms (9.1x) | 106 ms (4.4x) | 195 ms (6.9x) |
| window rewritten | 223 ms (11.2x) | 494 ms (19.8x) | 79 ms (4.0x) | 147 ms (5.9x) |
| 20 read passes | 0.98x | 1.01x | 0.98x | 1.01x |
| 2 read-modify-write passes | 1.56x | 1.79x | 1.54x | 1.71x |
| `compress()`, 200 passes | 176 ms | 197 ms | 204 ms | 249 ms |
| allocation + fill | 0.66x | 0.05x | 1.07x | 0.52x |

The memory is the same to the byte (1.514 + 0.318 GB and 19.166 + 1.233 GB): it depends on the
benchmark's writes, not on the device. The GH200 counts twice the claim waits (8.0 M and 4.2 M
against 3.7 M and 2.0 M) and still writes faster. The loop's ratio is the same on both devices;
`compress()` is 13 % (zero_any) and 18 % (zero) of the GH200's loop, about 0.9 ms a pass, the
next cost after the writes.

The CPU against the GPU on the same work: `examples/host_twin_bench` is `kokkos_shrink_bench`
written as OpenMP loops on the host arrays (`host_twin_bench_<variant>_1024`: the same bands,
windows and seed, kernels, phases and report lines, against five flat double arrays), with
deterministic reductions so that a run's flat and shrink sums are the same bits. Its
`loop: total` divided by the GPU's is the speed-up of the port on this workload; the sums agree
with the GPU's to rounding only (another libm). Built with `-DCHUNK_OPENMP=ON`.

Grace (72 cores, `OMP_PROC_BIND=close OMP_PLACES=cores`) against the GH200's H100, zero_or_value,
5 x 2^30, 2000 iterations, interval 107374, `compress()` every 10 (4e7bdf811 and 7acfea509);
the sums are the same on both to the digits printed, the CPU's equal to its flat run's:

| phase | Grace | GH200 | GPU speed-up |
|---|---|---|---|
| **loop total** | **3894 ms** | **1248 ms** | **3.1x** |
| writes around the window | 129 ms | 142 ms | 0.9x |
| window rewritten | 369 ms | 143 ms | 2.6x |
| 20 read passes | 2226 ms | 653 ms | 3.4x |
| 2 read-modify-write passes | 267 ms | 118 ms | 2.3x |
| `compress()`, 200 passes | 902 ms | 191 ms | 4.7x |
| init: allocation + fill | 2042 ms | 301 ms | 6.8x |
| loop / flat | 2.08x | 1.58x | |
| memory at the end | 4.888 GB | 4.972 GB (+ 0.460 free) | |

The flat runs (from their ratios): loop about 1872 ms on Grace against 790 ms on the GPU (2.4x):
writes around the window 2.1x, window rewritten 4.9x, reads 2.3x, read-modify-write 2.3x. The
port gains more than the hardware (3.1x against 2.4x) because it costs less over flat: the reads
are flat's on the GPU (0.98x) and 1.44x on the CPU, and the CPU's `compress()` is 23 % of its
loop. The windows are small (at most 107374 elements, 0.01 % of an array): the GPU is bound by
the kernel launches, not by the bandwidth, which is why the writes around the window (768
elements) are faster on Grace; a larger interval should move the speed-up towards the bandwidth
ratio. Grace's flat fill (about 298 ms) is faster than the GPU's (about 336 ms, 128 GB/s):
`fill_value`'s `band[6][5]`, indexed at run time, likely sits in local memory there (not
checked).

Large windows, interval 10^7, 200 iterations (the append-buffers hold two windows since
4fed30231: with 2^20 entries the GPU run lost 911360 writes given up to them). The GH200 before
(4fed30231) and after (a890cb3ea) the arena's headroom:

| phase | Grace | GH200 before | GH200 after | GPU speed-up (after) |
|---|---|---|---|---|
| **loop total** | **17685 ms** | **8063 ms** | **708 ms** | **25x** |
| writes around the window | 13 ms | 16 ms | 20 ms | 0.65x |
| **window rewritten** | **1762 ms** | **7468 ms** | **111 ms** | **16x** |
| 20 read passes | 13945 ms | 477 ms | 474 ms | 29x |
| 2 read-modify-write passes | 1732 ms | 74 ms | 72 ms | 24x |
| resets | 63 ms | 4.3 ms | 6.5 ms | 9.7x |
| `compress()`, 20 passes | 171 ms | 24 ms | 24 ms | 7.3x |
| init: allocation + fill | 2055 ms | 306 ms | 308 ms | 6.7x |
| loop / flat | 1.59x | 15.1x | 1.33x | |
| memory at the end | 11.262 GB | 11.346 GB (+ 1.106 free) | 11.346 GB (+ 2.080 free) | |

Flat against flat, the loop is 21x (about 11120 against 534 ms; reads 20x, read-modify-write 20x,
rewrite 56x): the GPU is bandwidth-bound now, and shrink-array follows flat there (reads 1.02x,
read-modify-write 1.51x). Before, the rewrite was 591x flat, 93 % of the GPU's loop. Making the
append and the append-buffer's lookup per chunk (7377e494d, gpu_assign.md 3.4) changed nothing
(545x): the 1.2 x 10^8 appends were not the 6453 waits given up but the arena found empty. It
grew only after such a phase, by what that phase needed, and the windows pile up between two
`compress()`: the next window found it empty again. Every write left to a chunk without a
buffer then claimed, scanned every shard, released and appended, and finish() sorted the
appends on the host (nsys, 20 iterations: 141 ms in the rewrite kernels, a few launches up to
56 ms against a median of 0.33 ms, the rest on the host). finish() now keeps free buffers for
the largest phase seen and a quarter more, capped at the chunks without a buffer (d238a4ae1,
a890cb3ea), and compress() keeps them through `release_free(keep)`: no append left, the rewrite
8.8x flat, the loop 1.33x flat and 25x Grace's, for 1 GB more of free buffers (the memory held
is unchanged). The small windows do not move (loop 1254 ms, no append either).

MI300A, the A/B in one job (5 x 2^30, 2000 iterations, interval 107374):

| | 7381cc5ba | d48588038 | a890cb3ea |
|---|---|---|---|
| zero_any, window rewritten | 409 ms (16.4x) | 506 ms (20.1x) | **237 ms (9.5x)** |
| zero_any, loop | 2272 ms (1.60x) | 2399 ms (1.68x) | 2173 ms (1.59x) |
| zero_any, free buffers at the end | 0.465 GB | 0.318 GB | 0.318 GB |
| zero, window rewritten | 136 ms | 148 ms | 148 ms |
| zero, loop | 2002 ms (1.41x) | 2029 ms (1.42x) | 2009 ms (1.47x) |

The growth of 1/8 instead of 1/4 (d48588038) cost zero_any's rewrite 24 %: the arena found
empty more often, as on the GH200's large windows. The headroom takes it to 42 % below
7381cc5ba's with d48588038's smaller arena; zero moves within the noise. No append, no wait
given up, checksums equal.

MI300A, zero_or_value at a890cb3ea (7 tests out of 7, checksums equal, no append), against the
GH200:

| | MI300A, interval 10^7 | GH200 | MI300A, interval 107374 | GH200 |
|---|---|---|---|---|
| loop total | 1540 ms (1.55x) | 708 ms (1.33x) | 2153 ms (1.57x) | 1254 ms (1.58x) |
| window rewritten | 522 ms (43.9x) | 111 ms (8.8x) | 225 ms (9.0x) | 106 ms (4.9x) |
| 20 read passes | 820 ms (0.93x) | 474 ms (1.02x) | 1205 ms (1.01x) | 663 ms (0.99x) |
| 2 read-modify-write passes | 108 ms (1.14x) | 72 ms (1.48x) | 216 ms (1.81x) | 120 ms (1.57x) |
| `compress()` in the loop | 36 ms | 24 ms | 214 ms | 192 ms |
| memory at the end | 11.346 GB (+ 2.080 free) | the same | 4.972 GB (+ 0.460 free) | the same |

The large windows' rewrite is the MI300A's gap: 43.9x flat against 8.8x, with 2.3 x 10^7 claim
waits (the GH200: 4.9 x 10^7). Not the claims, mostly (rocprofv3, the same run: rewrite 540 ms):
42 growths of the arenas, one `hipMalloc` of about 5 to 8 ms each, 325 ms -- the 9.4 GB the
arenas grow by in the loop, mapped at about 29 GB/s, as the flat views' 43 GB are at their
allocation (1.9 s, 0.08x on the shrink side). The rewrite kernels are 181 ms (14x the flat
rewrite: the claims and the device-scope atomics), the rest about 35 ms. The pages are paid in
the loop instead of up front: a first arena sized for the run (the bench's sixth argument)
should move them to the allocation (to be run).

Run (3cebffdf9, the same node, zero_or_value, interval 10^7, 200 iterations), the first arena
from 1/N of the chunks:

| | MI300A 1/64 | 1/8 | 1/4 | 1/2 | GH200 1/64 | 1/2 |
|---|---|---|---|---|---|---|
| init: allocation | 153 ms | 360 ms | 601 ms | 1072 ms | 8 ms | 40 ms |
| window rewritten | 524 ms (43.5x) | 481 ms | 332 ms | 197 ms (16.3x) | 120 ms (9.2x) | 75 ms (5.8x) |
| loop total | 1529 ms | 1470 ms | 1320 ms | 1201 ms | 734 ms | 675 ms |
| allocation + fill + loop | 1880 ms | 1845 ms | 1935 ms | 2287 ms | 1057 ms | 999 ms |

The MI300A's rewrite gap is two things. Its `hipMalloc` maps the pages (about 29 GB/s; the
GH200 allocates 1/2 of the chunks in 40 ms): a larger first arena moves that cost from the loop
to the allocation, init and loop together stay about the same up to 1/4 (and the flat views pay
theirs at their allocation, outside the loop). `HSA_XNACK=1` changes nothing there (the arenas
are `hipMalloc`'s). And, with no growth (1/2), the rewrite kernels: 197 ms (16.3x) against the
GH200's 75 ms (5.8x), the flat rewrite the same on both. rocprofv3 (20 iterations, 1/2):
`rewrite<ShrinkStore>` 634 us a call against 50 us flat (12.7x), `reset` 538 against 58 us, the
reads and read-modify-writes at flat's speed: each write into a fresh chunk ORed its bit into the
chunk's `written` bitmap with a device-scope atomic of its own, 10^7 a window, across the XCDs.
On HIP the lanes of a wavefront that set bits of one word now OR them in one atomic
(`Writer::mark_written`, 4410eeeeb; CUDA unchanged, see gpu_assign.md 3.3): the rewrite 524 ->
469 ms at 1/64 and 197 -> 133 ms (11.0x) at 1/2, the loop 1529 -> 1465 ms and 1201 -> 1114 ms
(1.13x), validations green, no wait given up. Left: the growth's page mapping, and the kernels
at twice the GH200's ratio.

Kernel by kernel (20 iterations, 1/2; rocprofv3 on the MI300A, Nsight Systems on the GH200), a
call in us, shrink / flat: `rewrite` 454 / 49 (9.2x) on the MI300A against 259 / 51 (5.1x) on the
GH200, `reset` 438 / 58 against 256 / 79, `rmw` 212 / 212 against 148 / 103, `reads` 184 / 189
against 102 / 98: the MI300A's rewrite kernel at 1.75x the GH200's (2.5x before the wavefront's
fetch_or). A plain load of the descriptor on HIP's fast path instead of the agent-scope one
(07622485e, reverted): 469 -> 465 ms and 133 -> 129 ms, the kernel 454 -> 490 us, within the
noise. The growth cost is the arenas' page mapping, moved rather than lost; `DeviceArray(n)`
now starts with a buffer per chunk (e926f8f4b), so only an array given a smaller first arena
pays it in its phases. What is left in the rewrite kernel needs the hardware counters.

`compress()` in the loop (small windows: 5 x 2^30, 2000 iterations, interval 107374, a pass
every 10, zero_or_value; checksums equal to flat's, memory unchanged). Each pass began with
`settle()`, a scan of every descriptor for a fresh buffer that a kernel without `finish()`
might have left (none after a `finish()`: 70 us an array on the GH200, as much as the pass);
it now settles the fresh list's entries the counters announce (0f1012603). And the five arrays
were compressed one by one, two synchronisations and blocking copies each: `compress_all(a...)`
(`kokkos::compress(a...)`) gathers their counters, launches every pass and gathers their folds
with two waits in all (5fde6ac7f). 200 passes:

| | fbeae2a98 | 0f1012603 | 5fde6ac7f |
|---|---|---|---|
| GH200 `compress()` | 213 ms | 153 ms | 130 ms |
| GH200 loop | 1462 ms (1.55x) | 1340 ms (1.49x) | 1310 ms (1.46x) |
| MI300A `compress()` | 215 ms | 151 ms | 123 ms |
| MI300A loop | 2117 ms (1.55x) | 2053 ms (1.50x) | 2018 ms (1.47x) |

Left in a pass (about 0.6 ms for the five arrays): `compress_chunks`, which still looks at
every chunk, materialised or not, written since the last pass or not (7.1's "touched" bit would
restrict it), and `release_free` when chunks fold.

7.1's "touched" bit, measured (5b7026175, reverted): a byte per chunk stored by every writer,
the pass skipping the untouched chunks, the bytes cleared by a memset after it. 200 passes,
compress() 130 -> 118 ms on the GH200 but 122 -> 147 ms on the MI300A (large windows: 16.3 ->
15.6 and 25.6 -> 28.7 ms), the loop unchanged. The pass still read every descriptor (a touched
chunk then waits for one load, not two in a row), so it saved only the buffer heads of the
untouched materialised chunks (about a tenth of the chunks), and the MI300A's memset cost about
25 us an array; the store per write cost scattered writes 5-8 % at S = 256 (RTX A1000). Settled:
no touched bit.

**The MI250 (December 2026, at 768a391dd).** gfx90a, a discrete GPU: one MI250 shows as two
GCDs of 64 GB of HBM2e, the bench uses one. Build: as the MI300A's, with
`-DCMAKE_HIP_ARCHITECTURES=gfx90a -DCHUNK_KOKKOS_ARCH=AMD_GFX90A`, and, configured from the RHEL 8
login node, `-DCMAKE_PREFIX_PATH=/ccc/products2/rocm-10.2.0/Rhel_9__x86_64/system/default` (that
node does not see `/ccc/products/rocm-10.2.0`, where the MI300A's build found `hip`); built and
run on the `mi250` partition, `HSA_XNACK=1`. The 17 `device_|kokkos_` tests pass, the checksums
equal flat's in every run below. 2^30 elements do not fit a GCD (the flat views alone ask for
more than 64 GB): 2^29 at most.

zero_or_value, 2^26, 200 iterations, interval 6710, the first arena from 1/64 and 1/2 of the
chunks (rocprofv3 runs):

| | 1/64 | 1/2 |
|---|---|---|
| init: allocation | 8.5 ms | 11.0 ms |
| writes around the window | 84.8 ms (6.7x) | 83.7 ms (6.2x) |
| window rewritten | 54.8 ms (7.1x) | 49.4 ms (6.2x) |
| 20 read passes | 240 ms (0.76x) | 242 ms (0.79x) |
| 2 read-modify-write passes | 77.3 ms (2.42x) | 76.2 ms (2.39x) |
| `compress()` in the loop | 24.8 ms | 13.9 ms |
| loop total, the fifteen arrays | 485 ms (1.31x) | 467 ms (1.29x) |
| conn renumbering | 76 ms (5.2x), 32768 appended | 44 ms (3.0x), none appended |
| loop total, all arrays | 662 ms (1.56x) | 606 ms (1.46x) |
| memory at the end, all arrays | 8.8 % of flat | the same |

The MI300A's arena-growth cost is not there: `hipMalloc` is not in rocprofv3's top nine HIP
calls, a first arena 32 times larger costs 2.5 ms more, and the rewrite is at the GH200's ratio
(7.1x at 1/64). That cost is the MI300A's page mapping of its memory shared with the CPU, not
ROCm's. The small arena costs conn's appends and about 840 more synchronous `hipMemcpy` (85.6
against 26.8 ms). The reads are launch-bound: 63 us a reduction in the bench for a 26.6 us
kernel (flat 18.2 us), the rest the launch and the result's copy back (`hipMemcpyAsync`, 49 us
a call); about 16500 small copies (`__amd_rocclr_copyBuffer`, 5.4 us each, flat and shrink
alike) take 90 ms of GPU time.

Kernel by kernel (rocprofv3, a call in us, shrink / flat): `rmw` 80.9 / 20.9 (3.9x) at interval
6710 and 187 / 65.2 (2.9x) at interval 10^6, `rewrite` 310 / 55.3 (5.6x) at 10^6, `around`
169 and 111 whatever the interval, `reads` 26.6 / 18.2. Shrink's `rmw` adds about 2.3x flat's
cost an element plus about 35 us a launch. Kokkos HIP compiles a kernel without
`LaunchBounds` for blocks of up to 1024 threads (`HIPTraits::MaxThreadsPerBlock`), which caps
it at 128 VGPRs on gfx90a; `-Rpass-analysis=kernel-resource-usage`, S = 1024: `rmw` spills 38
VGPRs in zero_or_value (160 bytes of scratch a lane; zero_any 34, zero 26; flat 4, 20 bytes),
`around` 26 (108 bytes), occupancy 4 waves a SIMD. `Kokkos::LaunchBounds<256, 1>` on every
policy of the bench (tested, not kept): `rmw` 187 -> 205 us, `rewrite` 310 -> 457 us, `around`
167 -> 158 us, flat `rmw` 65 -> 62 us. The spills are not what `rmw` pays: the write path an
element is.

The same run on the MI300A (2^26, 200 iterations, interval 10^6, 1/2, the same commit;
checksums equal), a call in us:

| | MI300A, shrink / flat | MI250, shrink / flat | MI250 / MI300A, shrink |
|---|---|---|---|
| `rmw` | 95.3 / 47.6 (2.0x) | 187 / 65.2 (2.9x) | 2.0x |
| `rewrite` | 166 | 310 | 1.9x |
| `around` | 61 and 45 | 167 and 113 | 2.5 to 2.7x |
| `reads` | 52.1 / 49.4 (1.05x) | | |

Flat, the MI250 is 1.37x the MI300A (`rmw` 65 against 48 us: bandwidth and FP64); shrink's
write path, 1.9 to 2.7x, in every writing phase: part of the gap is the MI250's own (`rmw` 2.9x
flat against 2.0x). The MI300A's `rmw` is not at flat's speed at this interval either (the 1x
above was at interval 10^7, 20 iterations). The MI300A spills almost as much
(`-Rpass-analysis`, gfx942, S = 1024, VGPRs spilled / scratch bytes a lane, MI300A against
MI250): `rmw` 34 / 144 against 38 / 160 in zero_or_value, 22 / 96 against 34 / 128 in
zero_any, 20 / 96 against 26 / 112 in zero, flat 4 / 20 on both; `around` 22 / 92 against
26 / 108; 128 VGPRs and 4 waves a SIMD on both. The same code, then: the gap is most likely
the memory hierarchy (the write path's scattered loads, atomics and scratch, which the
MI300A's 256 MB Infinity Cache absorbs and the MI250 sends to HBM; not measured with the
hardware counters).

Next: the MI300A's rewrite kernels on large windows; the write kernels themselves (27 us against 3.4);
`compress()` in the loop; then Arcane.

## 14. Risks and open questions

- **Reads beyond 1.5×**: if the latency of the indirection is not hidden on a kernel that is
  already bandwidth-bound, the format has no GPU future as it stands; that is why stage 0
  measures the read first.
- **Kernels with arbitrary indices** (irregular gather/scatter): a warp then touches several
  chunks, warp aggregation degrades into several allocations, and the accesses are no longer
  coalesced -- but they would not be on a flat array either. To be measured separately.
- **Lost CAS**: not rare, as it turned out: S/32 warps per chunk on a regular loop (6.2). The
  claim removes them; what is left is the claim's wait (no wait given up on the MI300A).
- **Agent-scope acquire and release on AMD** (13, MI300A): an L2 invalidation or write-back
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
