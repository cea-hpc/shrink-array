# GPU port: measurement journal

> The measurements of the GPU port, stage by stage, with the commit each one was made at: what
> was tried, what it gave, what was kept. Moved out of [gpu_design.md](gpu_design.md) section 13
> in December 2026, as it stood; new entries go here. The current state and the stages are in
> [gpu_design.md](gpu_design.md) section 13 ([conception_gpu_fr.md](conception_gpu_fr.md) in
> French); the reference figures in [variants.md](variants.md) section 5. English only.
>
> An entry's figures are those of its commit: a later entry may supersede them.


## Stage 2's criterion met (November 2026)

**Stage 2's criterion met (November 2026):** the figures of the three variants on the GH200 and
the MI300A (`kokkos_shrink_bench`, small and large windows, at 675d0d701) are in
[variants.md](variants.md) section 5.

## Stage 3's criterion met (November 2026)

**Stage 3's criterion met (November 2026):** the example
[examples/kokkos/kokkos_getting_started.cu](../examples/kokkos/kokkos_getting_started.cu) (the
facade from creation to reads, linked to `shrink_array::device` and Kokkos only) and
`kokkos_validation` (the phases, the variants' aliases, the conversion to and from the host)
pass on the GH200, the MI300A and an RTX A1000, at a464e0949 (Kokkos 5.3.0).

## The host arrays' interface on the GPU (November 2026, at 90f9aa408)

**The host arrays' interface on the GPU (November 2026, at 90f9aa408):** the range operations
(`chunk/device/range_ops.h`: `fill_range`, `copy_range`, `transform_range(s)`, `read_range`) and
the sizing (`resize(n, v)`, `reserve`, `clear`, `shrink_to_fit`, `capacity`, `empty`), on
`device::Array` and both facades. `device_range_validation`, `device_resize_validation`,
`kokkos_validation` and `arcane_validation` pass on the GH200 and the MI300A (the other device
validations unchanged). What the host arrays have that the GPU ones lack: the dynamic chunk
size and rechunk (stage 5), `push_back` (a phase per element), iterators, `BitArray` (out of
scope then; since December 2026, 8.5).

## Stages 5 and 6 validated (November 2026, at 57b107372)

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

## The Arcane facade (November 2026)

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

## What the facade costs an Arcane code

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

## The Arcane facade on the MI300A (November 2026, at 2b30285f0)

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

## `ReducerSum2` against `GenericReducer` on the MI300A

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

## `ReducerSum2`'s grid sized by the range (December 2026)

**`ReducerSum2`'s grid sized by the range** (`arcane_shrink_bench`'s reducer
`sum2:T:auto:B`, on 81747aa84). Arcane launches ceil(n / T) blocks of T threads (T = 256
by default), or ceil(ceil(n / P) / T) with P grid-stride parts (`RunCommand::addNbStride`).
A fixed P = 16 fixes the long ranges on the MI300A but leaves too few blocks on the short
ones. `sum2:T:auto:B` picks P per reduction: P = max(1, ceil(n / (T x B))), so a range of at
most T x B elements keeps Arcane's grid and a longer one gets B blocks. The 20 read passes of
the zero_or_value facade, 2^30 elements, one run each, sums equal:

| reducer | MI300A, small windows | MI300A, large | GH200, small | GH200, large |
|---|---|---|---|---|
| `sum2` (Arcane's grid) | 872 ms | 3164 ms | 504 ms | 524 ms |
| `sum2:256:16` (P = 16) | 2244 ms | 813 ms | 1265 ms | 466 ms |
| auto, B = 1 x CUs (228 / 264) | 819 ms | 1124 ms | 519 ms | 599 ms |
| auto, B = 2 x CUs (456 / 528) | 866 ms | 761 ms | 502 ms | 487 ms |
| auto, B = 4 x CUs (912 / 1056) | 867 ms | **670 ms** | 502 ms | 463 ms |
| auto, B = 8 x CUs (1824 / 2112) | 857 ms | 795 ms | 502 ms | 452 ms |

Small windows: 2000 iterations, interval 107374 (reductions over about 10^5 elements); large:
200 iterations, interval 10^7 (about 5 x 10^6). On the MI300A, B = 4 x the 228 compute units
takes the long reductions from 3164 to 670 ms (-79 %; the loop 4385 to 1687 ms) and leaves
the short ones where Arcane's grid has them, against 2.6x slower with P = 16: below
rocprim's 694 ms and Kokkos's 880 ms of the entry above. The GH200 has no such problem
(`sum2` is already close to P = 16 on long ranges); there B = 4 to 8 x its 132 SMs gains
12-14 % on long ranges and nothing changes on short ones. B = 4 x the compute units is the
setting for both. The "x flat" ratios rise because the flat loop uses the same reducer: the
library's own phases do not change. To report to the Arcane developers with the
`ReducerSum2` entry above: a grid capped at a few blocks a compute unit.

## Stage 4: `pattern`, prototype (November 2026, at 5cc8dc3e6)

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

## Then, the repeats found on the device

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

## The band renumberings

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

## Stage 0, done on a laptop GPU (RTX A1000, sm_86, November 2026)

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

## GH200 (H100, 132 SMs, HBM3 at 3.7 TB/s measured), 8 GiB of doubles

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

## Third GH200 run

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

## Nsight Compute profile on the GH200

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

## Publication, same session

**Publication, same session** (8 GiB): one release CAS instead of a fence per lane gives the
chunk-aligned first write 4.95x -> 4.59x (S = 256) and 2.32x -> 2.17x (S = 1024), its range
rewrites 4.51x -> 4.28x and 2.40x -> 2.35x; neutral on `assign()` (race and claim within
2%). Kept as the default.

## Stage 0 on NVIDIA: done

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

## MI300A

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

## Relaxed publication on the MI300A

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

## And on the GH200

**And on the GH200** (same commit; `proto_test` passes), before -> after: first write 4.72x ->
4.20x (S = 256) and 2.17x -> 1.83x (S = 1024); writes into materialised chunks 1.83x -> 1.81x
and 1.12x -> 1.16x; range rewrites + `finalize()` 5.23x -> 5.05x and 2.09x -> 2.21x. It costs
nothing on NVIDIA and gains on the first write: **the relaxed publication is the chunk-aligned
path of stage 1, on both vendors (decided by the prototype).**

## Stage 1, started (November 2026)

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

## Stage 3, started (November 2026): the Kokkos facade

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

## The MI250 (December 2026, at 768a391dd)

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

## The device arrays' tables (December 2026, at 03e4ab4e4)

**The device arrays' tables (December 2026, at 7b4bde853, 126f208ee, ad6134977 and
03e4ab4e4).** Besides its buffers and its chunk descriptors, a device array holds tables sized
by its length whatever its chunks hold: the `written` bitmap (a bit an element), the
append-buffer and the failed-span list. The memory the bench reported counted none of them.
`kokkos_shrink_bench 27 2000 13421 10 all` on the MI300A, the memory at the end:

| | zero_any: tables | zero_any: all arrays | zero | zero_or_value |
|---|---|---|---|---|
| reported before 7b4bde853 | not counted | 0.932 GB (5.5 % of flat) | | |
| 7b4bde853: `table_bytes()` counted | 0.687 GB | 1.619 GB (9.6 %) | | |
| 126f208ee and ad6134977 | 0.359 GB | 1.292 GB (7.7 %) | 5.942 GB, tables 0.361 | 2.673 GB, tables 0.351 |
| 03e4ab4e4 | 0.074 GB | 1.021 GB (6.1 %) | 5.750 GB, tables 0.074 | 2.445 GB, tables 0.083 |

- **7b4bde853**: `table_bytes()` of `Array` and `DeviceArena`, counted by the facade's
  `bytes()`; the bench prints the tables' share of what it holds. A double array of 2^27 at
  S = 1024 had 16 MB of `written` bits, a 16 MB append-buffer (the bench's 2^20 entries at
  least) and 6.3 MB of failed spans.
- **126f208ee**: the bench's append-buffers are `phase_append()`, two windows and 1024 entries
  (a phase assigns an array 2 x interval + 768 times at most), without the 2^20 floor.
- **ad6134977**: a failed span is one 64-bit word, not three (`span_of()`, `span_bounds()`:
  log2(S) bits for the offset and as many for the length, S at most 2^20). The list keeps its
  two spans a chunk: a caller's kernel writes spans the library does not know, so it cannot
  start small and grow.
- **03e4ab4e4**: the `written` bits sit behind the buffer, in its arena slot
  (`mark_units_v`, `slot_units_v`: S / 8 bytes at least, padded to keep the next buffer 32-byte
  aligned), not in a table of S / 32 words a chunk. Only chunks with a buffer pay for them.
  Packed `Bit` keeps its table: behind a buffer of S bits they would double it.

03e4ab4e4 against ad6134977 in one job (MI300A, two runs each, the loop total of all arrays):
zero_any 4034 and 3983 ms against 3970 and 3981, zero 3093 and 3081 against 3082 and 3086,
zero_or_value 3799 and 3788 against 3765 and 3790; the checksums equal. The same binary ran
zero_any in 4.40 s the day before: compare within one job only. Tests at 03e4ab4e4: the 16
`device_` tests and `kokkos_validation` on the MI300A and the GH200, the CUDA and Kokkos tests
on a T1000 (S = 256).

The GH200 at 03e4ab4e4, the same run: the same bytes held, tables included; the loop total of
all arrays 2157 ms (1.95x flat) in zero_any, 1662 ms (1.50x) in zero, 2033 ms (1.84x) in
zero_or_value. No GH200 run before the change to compare with.

## Five machines, one workload (December 2026, at 8e417a8b8)

**The same work on two whole CPU nodes and three GPUs.** `host_twin_bench` (the host arrays,
OpenMP) on a whole Turin node (2 x EPYC 9845, 320 cores, gcc 15) and a whole Grace node (2 x
Neoverse-V2, 144 cores, gcc 14), one thread a core, `OMP_PROC_BIND=spread`, `OMP_PLACES=cores`;
`kokkos_shrink_bench ... all 64 --no_others --no_struct --no_mask --no_conn` on the GH200's H100
(nvcc 13.3), the MI300A and one GCD of the MI250 (ROCm 10.2). Five `double` arrays of 2^29 (21.5 GB
flat: the MI250's GCD holds it), small windows `2000 53687 10` and large `200 10000000 10`, two
runs each. The checksums equal the flat run's everywhere. Scripts and logs:
`/ccc/work/contXXX/project/$USER/cmp5` on inti.

The loop total of the five arrays, shrink and its ratio to flat on the same machine, and its
speed against Turin's shrink loop:

| | Turin | Grace | H100 | MI300A | MI250 GCD |
|---|---|---|---|---|---|
| small, `zero` | 3412 ms, 1.15x | 3057, 1.20x, **1.12x Turin** | 1081, 1.42x, **3.16x** | 1732, 1.38x, **1.97x** | 2699, 1.54x, **1.26x** |
| small, `zero_or_value` | 3393, 1.16x | 3398, 1.34x, 1.00x | 1081, 1.43x, 3.14x | 1816, 1.46x, 1.87x | 2849, 1.62x, 1.19x |
| small, `zero_any` | 3345, 1.14x | 3077, 1.17x, 1.09x | 1091, 1.44x, 3.07x | 1809, 1.44x, 1.85x | 2831, 1.61x, 1.18x |
| large, `zero` | 3570, 1.46x | 9118, 1.48x, **0.39x** | 649, 1.23x, **5.50x** | 1283, 1.29x, **2.78x** | 1817, 1.25x, **1.96x** |
| large, `zero_or_value` | 3514, 1.46x | 11953, 1.88x, 0.29x | 1127, 2.13x, 3.12x | 2761, 2.80x, 1.27x | 4315, 2.97x, **0.81x** |
| large, `zero_any` | 4070, 1.70x | 10304, 1.67x, 0.40x | 731, 1.38x, 5.57x | 1484, 1.50x, 2.74x | 1942, 1.34x, 2.10x |

Memory at the end, % of flat: small 44.7 / 11.8 / 3.9 on the host, 45.5 / 12.2 / 4.1 on the
GPUs (`zero` / `zero_or_value` / `zero_any`); large 65.7 / 31.0 / 29.6 and 66.9 / 31.7 / 27.6.
The two codes hold nearly the same bytes; the GPUs' exclude the tables.

- **What the comparison measures.** One workload, each machine at its best usual setting: a
  whole CPU node against one GPU (one GCD for the MI250). The ratio shrink / flat is the
  library's cost on that machine; the ratio to Turin compares machines, not codes.
- **Small windows** (about 27,000 elements a pass): the GPUs are launch-bound and the CPUs
  synchronisation-bound; the H100 does 3.1x Turin, the MI300A 1.9x, the MI250 GCD 1.2x, Grace
  matches Turin (its 144 threads meet sooner than 320). The GPUs pay more for shrink than the
  CPUs (1.4 to 1.6x flat against 1.15 to 1.34x): their writes around and into the window cost
  3.3 to 9.6x flat's, the CPUs' 1.2 to 2.2x.
- **Large windows, `zero` and `zero_any`**: the GPUs read at flat's speed (0.93 to 1.12x) and
  pull ahead, the H100 5.5x Turin, the MI300A 2.8x, the MI250 GCD 2.0x.
- **Large windows, `zero_or_value`**: the GPUs' "window rewritten" phase costs 40x flat on the
  H100, 130x on the MI300A, 84x on the MI250 (503, 1514 and 2631 ms), against 2.4 to 2.8x on the
  CPUs. That one phase puts the MI250 GCD below Turin (0.81x). Fixed by 4511ca81b, below.
- **Grace is 2.5x slower than Turin on the large windows: not NUMA, compute.** The 20 read
  passes, 7.2 s against 2.5 s, compute about 8 transcendental functions an element (no
  `-ffast-math`). A probe run on each node (large windows, `zero`, the reads in ms):

  | | Turin | Grace |
  |---|---|---|
  | all cores, `spread` | 2534 | 7179 |
  | the same, `numactl --interleave=all` | 2581 | 7191 |
  | half the cores, `close` | 4933 | 13083 |
  | half the cores, `spread` | 3776 | 13078 |
  | half the cores, `--cpunodebind=0 --membind=0` | 30485 (160 threads on 16 cores) | 12981 |

  Memory placement changes nothing (1 %); halving the cores costs 1.8 to 1.95x. 320 cores
  against 144 is 2.2x, and a Grace core is about 1.28x slower on this libm-bound code: 2.8x. On
  the large windows the CPUs measure the throughput of their maths library, not their memory;
  the shrink / flat ratio, measured in the same conditions, still holds.
- On Turin, half the cores `spread` beats half the cores `close` by 1.3x (more cache and
  bandwidth a core); on Grace they tie.

**The zero_or_value large windows, fixed (4511ca81b).** All 3.5 million appends of that run
came from one phase, the first window. zero_or_value's chunk-aligned fill materialised about
53000 chunks an array, past the arena of 8256 (1/64 of the chunks): finish(f) grew the arena
for the failed spans, which did not count in the phase's demand, so the headroom stayed at 0
and the first window (about 10^4 chunks) found the arena nearly full; its writes went to the
append-buffer, sorted and replayed on the host. zero_any's fill fit in the arena (a peak of
7620 from the start), zero's left enough free. finish() now counts the failed spans in the
demand, up to the arena given to the constructor (an Array(n) has a buffer per chunk and
never fails a span). The same runs at 4511ca81b, zero_or_value, the loop total of the five
arrays:

| | H100 | MI300A | MI250 GCD |
|---|---|---|---|
| large windows, window rewritten, before / after | 493 / 74 ms | 1594 / 131 ms | 2690 / 184 ms |
| large windows, loop / flat, before / after | 2.12x / **1.29x** | 2.80x / **1.39x** | 2.97x / **1.29x** |
| large windows, against Turin's shrink loop, after | 5.2x | 2.5x | **1.9x** (0.81x before) |
| small windows, loop / flat, after | 1.39x | 1.39x | 1.60x |

No append left, the memory at the end unchanged (+2 MB of 9.86 GB on the small windows), the
checksums equal to flat's; the device_ validations and kokkos_validation pass on all three.
zero_or_value now sits between zero and zero_any on the large windows too, as on the small.

## mdspan on the GPU (December 2026, e194e267d to fdb8a4cbb)

**The cpp23 branch's mdspan views, ported to the device in C++20.** chunk/mdspan.h (cpp23) needs
C++23 (deducing this in layout_tiled, `f[i, j]`), which nvcc 13 does not compile, and its accessor
calls the host array's `operator[]`. On the gpu branch, `chunk/device/kokkos_mdspan.h` builds the
views on `Kokkos::mdspan` (the reference implementation Kokkos 5.3 ships, its members
`__host__ __device__`), over a device array's accesses: `a.read()` (a `device::View`, the element
a value) or `a.write()` (a `facade::WriteAccess`, the element a `Ref`, `=` and `+=` through the
write path). The view holds the access by value and is captured by value in a `KOKKOS_LAMBDA`;
`f(i, j)`, not `f[i, j]`.

- **e194e267d, views**: `md::view` (row-major) and `md::tiled_view<T0, T1, ...>`;
  `md::layout_tiled` is cpp23's without deducing this, with the same storage (an array written
  through one reads alike through the other). With T0 x T1 x ... = S, tile k is chunk k.
- **f065217d2, tile operations** (`kokkos_mdspan_tile_ops.h`): `fill_box`, `update_tiles` (with
  an `on_uniform` shortcut that maps a compressed tile's constant once) and `reduce_tiles`. The
  writes go a tile per block through `Writer::write`, as `parallel_for_chunks`: a tile that comes
  out uniform folds with no buffer, and `finish(f)` recovers an exhausted arena. `reduce_tiles` is
  one Kokkos team a tile, a compressed tile one `on_uniform` call.
- **f5c5528a1, sub-views**: `md::submdspan` is `Kokkos::submdspan`. A row-major view takes any
  slices; a tiled view takes rank-preserving slices aligned on its tiles, and its sub-view stays
  tiled in its parent's grid (the mapping keeps the parent's tile strides). Kokkos 5.3 hands a pair
  slice over as an `extent_slice`, not a pair. The tile operations take a tiled sub-view.
- **fdb8a4cbb, DynArray**: in `visit()`, S is a constant again. `md::chunk_tiled_view` tiles the
  array of the moment with one chunk a tile, shape `md::tile_shape<Rank>(S)` (cpp23's rule);
  `md::chunk_tiled_size(s, ...)` sizes it at run time. No `layout_tiled_dyn` is needed.

`kokkos_mdspan_validation`, 1000 x 1500 doubles (not multiples of the tile), the same figures on
the GH200 and the MI300A. The chunks left materialised after `compress()`:

| | row-major | tiled 32 x 32 |
|---|---|---|
| `zero` | 858 of 1464 | 332 of 1504 |
| `zero_or_value` (second value 4.5) | 858 of 1464 | 170 of 1504 |
| `zero_any` | 800 of 1464 | 170 of 1504 |

The tile operations on zero_any:
- `fill_box` over [100, 300) x [200, 900) materialises the 56 tiles the box crosses without
  covering them, and no others.
- `update_tiles` with the uniform shortcut keeps them at 56.
- `reduce_tiles` counts 1500000 cells.

DynArray at 256 / 512 / 1024 / 2048, its tiles 16 x 16, 16 x 32, 32 x 32 and 32 x 64:

| chunk size | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| chunks materialised | 354 of 5922 | 211 of 2961 | 170 of 1504 | 105 of 768 |

Two nvcc constraints shaped the code:
- nvcc takes no local lambda type as a template argument of a function that holds extended
  lambdas. The functions given to the tile operations, and the view factories of the test, are
  therefore named functors.
- Kokkos's `MDRangePolicy` needs `IndexType<std::int64_t>` to match the views' index type.

One open point. On the MI300A, the first run at f5c5528a1 found 6 wrong cells after the write
through a tiled write sub-view (`Writer::assign` through `Ref`, zero_any). It was not seen again:
- about 1250 later runs of `kokkos_mdspan_validation` on the same node passed;
- a stress that repeats the sequence in one process passed 1000 iterations;
- 200 runs each of the `device_assign`, `device_write`, `device_api` and `device_range`
  validations and `kokkos_validation` passed;
- the GH200 passed 41 of 41.

The test now prints the wrong cells (index, chunk, value) so that a recurrence says whether they
fell back to the chunk's old constant (a lost `written` bit: mark_written's HIP lane-grouping path,
03e4ab4e4, first to look at).

## Five machines again (December 2026, at 5c4194c1b)

The comparison of 8e417a8b8 run again at 5c4194c1b, with the same workload and the same jobs
(cmp5: 2^29 doubles an array, 2 reps). Since 8e417a8b8 the gpu branch has gained:
- 595cfafc7, the host bookkeeping of a tight arena;
- 4511ca81b, zero_or_value's first fill counted in the headroom;
- the mdspan headers, which the bench does not use.

The loop's shrink / flat, now (at 8e417a8b8):

| machine | small, zero | small, zero_or_value | small, zero_any | large, zero | large, zero_or_value | large, zero_any |
|---|---|---|---|---|---|---|
| Turin (320 c.) | 1.15x (1.15x) | 1.15x (1.16x) | 1.15x (1.14x) | 1.47x (1.46x) | 1.45x (1.46x) | 1.67x (1.70x) |
| Grace (144 c.) | 1.20x (1.20x) | 1.34x (1.34x) | 1.17x (1.17x) | 1.48x (1.48x) | 1.57x (1.88x) | 1.62x (1.68x) |
| H100 (GH200) | 1.42x (1.42x) | 1.38x (1.43x) | 1.39x (1.44x) | 1.22x (1.22x) | **1.30x (2.13x)** | 1.34x (1.38x) |
| MI300A | 1.40x (1.39x) | 1.43x (1.45x) | 1.40x (1.45x) | 1.29x (1.30x) | **1.39x (2.80x)** | 1.48x (1.51x) |
| MI250 (1 GCD) | 1.53x (1.53x) | 1.58x (1.62x) | 1.58x (1.61x) | 1.25x (1.25x) | **1.28x (2.98x)** | 1.31x (1.34x) |

The shrink loop against Turin's, now (at 8e417a8b8):

| machine | small, zero | small, zero_or_value | small, zero_any | large, zero | large, zero_or_value | large, zero_any |
|---|---|---|---|---|---|---|
| Grace (144 c.) | 1.07x (1.12x) | 0.96x (1.00x) | 1.07x (1.09x) | 0.39x (0.39x) | 0.36x (0.29x) | 0.40x (0.40x) |
| H100 (GH200) | 3.12x (3.16x) | 3.18x (3.14x) | 3.16x (3.07x) | 5.58x (5.50x) | **5.17x (3.12x)** | 5.70x (5.57x) |
| MI300A | 1.95x (1.97x) | 1.91x (1.87x) | 1.93x (1.85x) | 2.77x (2.78x) | **2.53x (1.27x)** | 2.71x (2.74x) |
| MI250 (1 GCD) | 1.25x (1.26x) | 1.21x (1.19x) | 1.20x (1.18x) | 1.97x (1.96x) | **1.89x (0.81x)** | 2.11x (2.10x) |

- **zero_or_value on the large windows** (4511ca81b) is the one change. It now sits between zero
  and zero_any on all three GPUs, and the MI250 goes from slower than Turin to 1.9x it. Memory is
  unchanged and the checksums equal flat's on all five machines.
- **The small windows on the GPUs** lose 3 % to 5 % of the loop with zero_or_value and zero_any
  (GH200 1.43x to 1.38x, MI250 1.62x to 1.58x), which fits 595cfafc7. Everything else is within
  the reps' spread.
- **Grace, large, zero_or_value**: the 1.88x of 8e417a8b8 had a spread of ±24 % between its two
  reps; it is 1.57x ±0 % now. That is noise resolved, not a change: no host code changed.
- **MI300A, a first run thrown away**: the first run at 5c4194c1b found the MI300A 3 % to 14 %
  slower, flat included, whose code has not changed. A second run on the same node an hour later
  gave 8e417a8b8's figures back (flat 1241 ms against 1251), and those are the ones above. The
  node is shared by four APUs, which other jobs use.

**Writes lost after a re-chunk, fixed (552d79172).** `kokkos_shrink_bench 27 2000 300000 10
zero_any 1` stopped on the GH200 and the MI300A with "Array::finish: 20739 writes lost
(append-buffer full)". The cause was not the window size itself but the advisor re-chunking two
of the extras.

- **What went wrong:** `rechunk_to()` makes the new array with an arena of the chunks the copy
  materialises, often one buffer because the windows had folded back. Its append-buffer is sized
  from that arena (4096 entries), and it inherited no record of the earlier phases. The next
  window's `Writer::assign` calls found no buffers, appended, and overflowed.
- **How it was confirmed:** with `--rechunk_dry_run`, or 200 iterations (no re-chunk), the same
  run appends nothing.
- **The fix:** `rechunk_copy` hands the source's `phase_demand()` (its peak, in the new chunk size)
  to `expect_phase_demand()`, so the new array's first `writer()` keeps that many buffers free.
- **Results:** windows of 3 x 10^5 and 10^6 now pass with 0 appends and checksums equal to flat's.
  `device_rechunk_validation` gained a regression check, which fails without the fix ("395648
  writes lost").

## Large windows on the MI250 (December 2026, at 74d13e5a7)

The question was whether the 5x to 9x of the GPU write phases is a small-kernel effect. The test
was `kokkos_shrink_bench 27 2000 <interval> 10 all <arena>`, with the fifteen arrays and the
extras, at intervals of 13421, 10^6, 3 x 10^6 and 10^7, two reps. It ran on one GCD of an MI250,
because the GH200 and MI300A partitions had no node. Every run kept every write and matched flat's
checksums.

**"Writes around the window" is no measure of it.** That phase writes 512 elements before the
window and 256 after it, whatever the interval, so its 6x to 8x stays latency-bound at every size.
The phases that grow with the window are the rewrite and the read-modify-writes.

From a full arena (1/1), x flat:

| phase | 13421 | 10^6 | 3 x 10^6 | 10^7 |
|---|---|---|---|---|
| rewrite, zero | 6.25x | 3.81x | 3.29x | 2.97x |
| rewrite, zero_or_value | 7.23x | 4.76x | 4.17x | 3.75x |
| rewrite, zero_any | 7.02x | 5.62x | 5.42x | 5.11x |
| 2 read-modify-writes, zero_any | 3.04x | 2.67x | 2.48x | 2.10x |
| loop, all arrays, zero_any | 1.77x | 1.63x | 1.54x | 1.53x |

- **Part of the overhead is the small kernels:** about half of it for zero, a little less for
  zero_or_value.
- **zero_any keeps 5x at 10^7 elements,** where the kernel is bandwidth-bound. That cost is per
  element, so only an API that resolves a chunk's descriptor once for many elements could lower it.
- **`compress()` grows with the window,** from 281 to 832 ms of the zero_any loop.

**Arenas from 1/64: appends at the start, sorted on the host.** From 1/64, the large windows
appended: 10.9 x 10^6 entries at 3 x 10^6 and 6.4 x 10^7 at 10^7 (zero_any, five doubles). The
rewrite then cost 40x flat, with no write lost. The same counts appear on an A100.

- **When they happen:** traces of `finish_from` and `ensure_headroom` placed every append at
  iterations 1, 4 and 6 of the 2000, and none after.
- **Why:** each array's first large phase overruns its first arena of 2112 buffers (the first
  window needs about 5900 chunks). For `a2` to `a5`, the first large phase is the first
  constant rewrite, at iteration 4.
- **Why it costs so much:** `replay_appends()` deduplicates on the host, with a `stable_sort` of
  up to 8 x 10^6 entries an array per phase.
- **Rejected:** counting a short phase's demand twice in `keep_headroom` (63 x 10^6 appends left,
  rewrite 50x). It does nothing for each array's first overrun, which is nearly all of them, and
  made the run slower.
- **`--expect_demand`, new bench option:** before each window, each of the fifteen main arrays is
  given its chunks plus the 768 around them through `expect_phase_demand()`, as a code that knows
  its phases would. With it, the main arrays append nothing at any interval.

| zero_any, arenas 1/64 | 13421 | 10^6 | 3 x 10^6 | 10^7 |
|---|---|---|---|---|
| rewrite, without the option | 7.30x | 9.09x | 10.89x | 50.0x |
| rewrite, `--expect_demand` | 7.31x | 9.04x | 7.64x | 6.37x |
| loop, all arrays, `--expect_demand` | 1.80x | 1.84x | 1.70x | 1.74x |

**Still open:**
- **A smaller arena costs even without appends:** at 10^6 the rewrite is 9.0x from 1/64 against
  5.7x from 1/1. A suspect, not checked: `take()` walks more arenas.
- **The append replay:** a code that does not announce its demand still pays the host sort once
  an array. Deduplicating on the device would make that first overrun cheap.
- **The bench's append-buffers:** they hold 2 x interval + 1024 entries each, to keep every
  write even when claims are given up. That is 4.3 GB of the tables at 10^7.

## The MI250's device check (December 2026, at 15a3e8d7b)

**The MI250's device check (December 2026, at 15a3e8d7b):** `scripts/device_check.sh hip` on one
node of the `mi250` partition (gfx90a, `HIP_ARCH=gfx90a`, `KOKKOS_ARCH=AMD_GFX90A`,
`HSA_XNACK=1`; ROCm 10.2, gcc 15.2). The node has no `gnu` module: gcc comes from
`/ccc/products/gcc-15.2.0`, and ROCm 10.2's `clang++` needs `lib/rocm_sysdeps/lib` in
`LD_LIBRARY_PATH`. The twelve device validations, `device_assign_validation`'s ten repeats and
`kokkos_validation` pass.

`device_bench`, 2^30 doubles (8 GiB), x flat:

| | zero_any S=256 | zero S=256 | zero_any S=1024 | zero S=1024 |
|---|---|---|---|---|
| `assign()`, first write, grid-stride | 6.29x | 5.29x | 4.36x | 4.08x |
| `assign()` into materialised chunks | 1.99x | 1.73x | 1.61x | 1.62x |
| `assign()`, scattered, first write | 1.56x | 1.43x | 1.47x | 1.31x |
| `assign()`, scattered, materialised | 1.52x | 1.39x | 1.46x | 1.30x |

No claim given up. The host -> device `assign()` reaches 4.0 to 4.4 GB/s.

`device_pattern_bench`, 2^27 cells, x flat (zero_any / pattern): cell loop in order 3.29x /
2.82x, in random order 5.00x / 5.39x, band renumberings' writes 1.98x / 5.88x (1.58x / 1.99x
through `parallel_for_chunks`); pattern holds 0.59 % of flat's memory. Sums equal flat's.

**`device_hybrid_bench` does not finish on the MI250.** At 2^27 doubles and 64 host threads it
ran an hour without a line, its threads in `svm_migrate_to_ram` (60 of 65 in state D): the
host's page faults migrate managed pages back from the GPU, and KFD serves them one at a time.
It is not a matter of size alone: forced at 2^20 doubles and 4 host threads, it did not finish in
120 s either, where 2^24 with 64 threads took 14 s.
Placements of the shared array tried (an environment switch in `allocate()`, not kept),
a hybrid pass against the device array's copies:

| | 2^24, 1 thread | 2^24, 64 threads | 2^27, 1 thread | 2^27, 64 threads |
|---|---|---|---|---|
| no hint (the library's) | 1.31x | 2.49x | 1.48x | killed at 600 s |
| coarse grain | 1.32x | 2.86x | | |
| the GH200's hints (preferred GPU, accessed by the host) | 1.31x | 2.78x | | |
| preferred host, accessed by the GPU | 0.25x | 0.18x | 0.34x | 0.22x |

- **The GH200's hints change nothing:** on PCIe the host cannot map GPU memory, and the pages
  migrate all the same.
- **Pages kept in host memory are fast but wrong.** The GPU reads them at 23x to 63x and writes
  at 87x to 137x the device array's, across PCIe; the host phases become nearly free. But
  `device_hybrid_validation` then fails 58 checks (the GPU phase read on the host, the four host
  threads' writes read on the GPU, the same counts in every run), with or without
  `hipMemAdviseUnsetCoarseGrain`. The bench did not see it: it only checks a sum.
- **Not the memory itself:** a microtest on the same node (managed memory with and without
  these hints, `hipHostMalloc` coarse and fine) finds GPU `atomicAdd` and `atomicCAS`, agent
  and system scope, exact, and plain stores visible in both directions, a stale GPU read
  included. The cause is in the library's use of that memory; not found.
- **CUDA does not have the problem:** on the RTX A1000 (PCIe, 2^24, 16 host threads) the
  driver's migration gives 0.41x, and pages kept on the host 0.43x.

Kept: the library's placement unchanged; on a discrete AMD GPU `Memory::device` is the mode
(gpu_design.md 11), and `device_hybrid_bench` stops there unless `CHUNK_HYBRID_BENCH_FORCE=1`.


## Seven machines, one workload (December 2026, at 971ee91c1)

cmp5's comparison ("Five machines", above) on seven machines at one commit: Turin, Grace and,
new, a whole Milan-BXI node (2 x EPYC 7763, 128 cores, gcc 15.2) with `host_twin_bench`; the
GH200's H100, the MI300A, one GCD of the MI250 and, new, one A100-SXM4-40GB of an `a100` node
(nvcc 13.0, `sm_80`, `AMPERE80`, `-c 32`) with `kokkos_shrink_bench ... all 64 --no_others
--no_struct --no_mask --no_conn`. Same workload: 2^29 doubles an array, small `2000 53687 10`
and large `200 10000000 10`. The CPUs are whole nodes, one thread a core,
`OMP_PROC_BIND=spread OMP_PLACES=cores`; the x86 nodes link Intel's libm (the build finds it,
`SHRINK_INTEL_LIBM`), Grace glibc's. Scripts and logs: `/ccc/work/contXXX/project/$USER/cmp7`
on inti. The tables of [variants.md](variants.md) section 5 come from these.

- **Checksums**: equal to the flat run's on all seven machines; 0 appends, 0 writes lost. The A100's
  40 GB hold the workload.
- **Milan-BXI's large windows spread**: its two runs differed by up to 37 % (`zero_any` 19.8 against
  13.6 s, the ratio to flat 1.77x against 1.51x), so four more ran on another node (r3 to r6);
  the spread stayed (64 % on `zero_any`). The figures are medians of the runs (`summary.py` took
  the mean before). The other machines spread at most 3 %. Not investigated.
- **Milan-BXI's small windows**: its 128 cores beat Turin's 320 (1.08x to 1.43x): the flat loop
  already does (1.6x to 1.8x), the synchronisations of 320 threads costing more. Its
  `zero_or_value` loop pays a `compress()` of 1264 ms (Turin 232, `zero_any` 54): not investigated.
- **The A100** sits between the H100 and the MI300A: 0.67x the H100's loop on the small windows
  and 0.50x to 0.54x on the large ones, 1 % to 13 % ahead of the MI300A on both.

The loop of the five arrays per variant and regime (median ms of the reps, their spread), and
the phases (shrink ms, x flat; the flat `compress()` is a no-op, hence its ratios):

#### small windows, zero

| machine | flat loop | shrink loop | shrink / flat | memory, % of flat | flat vs Turin | shrink vs Turin | runs |
|---|---|---|---|---|---|---|---|
| Turin (320 c.) | 3099 ms | 3564 ms (±0 %) | 1.15x | 44.7 % | 1.00x | 1.00x | 2 |
| Grace (144 c.) | 2655 ms | 3213 ms (±0 %) | 1.21x | 44.7 % | 1.17x | 1.11x | 2 |
| Milan-BXI (128 c.) | 1713 ms | 2706 ms (±2 %) | 1.58x | 44.7 % | 1.81x | 1.32x | 2 |
| H100 (GH200) | 755 ms | 1079 ms (±0 %) | 1.43x | 45.6 % | 4.11x | 3.30x | 2 |
| A100 (40 GB) | 1130 ms | 1604 ms (±0 %) | 1.42x | 45.6 % | 2.74x | 2.22x | 2 |
| MI300A | 1244 ms | 1722 ms (±0 %) | 1.38x | 45.6 % | 2.49x | 2.07x | 2 |
| MI250 (1 GCD) | 1752 ms | 2715 ms (±0 %) | 1.55x | 45.6 % | 1.77x | 1.31x | 2 |

Phases, shrink ms (x flat):

| phase | Turin (320 c.) | Grace (144 c.) | Milan-BXI (128 c.) | H100 (GH200) | A100 (40 GB) | MI300A | MI250 (1 GCD) |
|---|---|---|---|---|---|---|---|
| writes around the window | 254.2 (1.68x) | 217.2 (1.65x) | 133.5 (1.89x) | 88.7 (3.72x) | 126.3 (3.40x) | 155.7 (5.55x) | 336.7 (7.01x) |
| window rewritten | 163.8 (1.23x) | 163.3 (1.42x) | 143.2 (1.74x) | 64.0 (3.33x) | 94.9 (3.26x) | 96.1 (4.01x) | 172.0 (4.54x) |
| 20 read passes | 2618.2 (1.02x) | 2321.2 (1.06x) | 1577.2 (1.12x) | 631.1 (0.99x) | 931.0 (0.97x) | 1082.4 (0.99x) | 1606.4 (1.06x) |
| 2 read-modify-write passes | 278.0 (1.10x) | 244.7 (1.15x) | 183.1 (1.27x) | 117.3 (1.62x) | 175.9 (1.64x) | 214.2 (2.01x) | 313.3 (2.08x) |
| resets | 0.9 (1.56x) | 1.0 (2.66x) | 0.5 (1.29x) | 0.3 (2.54x) | 0.5 (2.17x) | 0.5 (3.81x) | 0.8 (4.42x) |
| compress() | 248.9 (49731.85x) | 265.5 (47141.83x) | 668.7 (124564.27x) | 177.8 (1690.82x) | 275.6 (1501.27x) | 173.0 (4295.70x) | 286.3 (5941.28x) |
| total | 3563.9 (1.15x) | 3212.9 (1.21x) | 2706.2 (1.58x) | 1079.2 (1.43x) | 1604.2 (1.42x) | 1721.9 (1.39x) | 2715.4 (1.55x) |

#### small windows, zero_or_value

| machine | flat loop | shrink loop | shrink / flat | memory, % of flat | flat vs Turin | shrink vs Turin | runs |
|---|---|---|---|---|---|---|---|
| Turin (320 c.) | 3002 ms | 3512 ms (±3 %) | 1.17x | 11.8 % | 1.00x | 1.00x | 2 |
| Grace (144 c.) | 2535 ms | 3169 ms (±1 %) | 1.25x | 11.8 % | 1.18x | 1.11x | 2 |
| Milan-BXI (128 c.) | 1709 ms | 3264 ms (±0 %) | 1.91x | 11.8 % | 1.76x | 1.08x | 2 |
| H100 (GH200) | 754 ms | 1047 ms (±0 %) | 1.39x | 12.2 % | 3.98x | 3.35x | 2 |
| A100 (40 GB) | 1130 ms | 1549 ms (±0 %) | 1.37x | 12.2 % | 2.66x | 2.27x | 2 |
| MI300A | 1245 ms | 1755 ms (±0 %) | 1.41x | 12.2 % | 2.41x | 2.00x | 2 |
| MI250 (1 GCD) | 1752 ms | 2785 ms (±1 %) | 1.59x | 12.2 % | 1.71x | 1.26x | 2 |

Phases, shrink ms (x flat):

| phase | Turin (320 c.) | Grace (144 c.) | Milan-BXI (128 c.) | H100 (GH200) | A100 (40 GB) | MI300A | MI250 (1 GCD) |
|---|---|---|---|---|---|---|---|
| writes around the window | 270.2 (1.85x) | 259.4 (2.12x) | 147.6 (2.07x) | 113.3 (4.75x) | 158.1 (4.26x) | 196.6 (7.01x) | 458.0 (9.54x) |
| window rewritten | 200.5 (1.60x) | 205.1 (1.93x) | 160.6 (1.96x) | 78.6 (4.08x) | 119.8 (4.11x) | 121.9 (5.09x) | 198.8 (5.25x) |
| 20 read passes | 2530.0 (1.02x) | 2223.7 (1.06x) | 1506.3 (1.07x) | 630.7 (0.99x) | 929.7 (0.97x) | 1073.7 (0.99x) | 1576.5 (1.04x) |
| 2 read-modify-write passes | 278.4 (1.13x) | 236.0 (1.14x) | 185.4 (1.27x) | 119.9 (1.65x) | 180.8 (1.68x) | 228.0 (2.14x) | 337.4 (2.23x) |
| resets | 1.0 (1.75x) | 1.4 (4.08x) | 0.7 (1.69x) | 1.7 (13.84x) | 2.0 (9.52x) | 14.1 (106.42x) | 1.8 (10.41x) |
| compress() | 232.1 (46244.24x) | 243.2 (38577.22x) | 1263.7 (232213.07x) | 103.3 (982.23x) | 158.1 (861.11x) | 121.0 (3004.51x) | 212.8 (4415.91x) |
| total | 3512.3 (1.17x) | 3168.7 (1.25x) | 3264.2 (1.91x) | 1047.5 (1.39x) | 1548.5 (1.37x) | 1755.2 (1.41x) | 2785.4 (1.59x) |

#### small windows, zero_any

| machine | flat loop | shrink loop | shrink / flat | memory, % of flat | flat vs Turin | shrink vs Turin | runs |
|---|---|---|---|---|---|---|---|
| Turin (320 c.) | 2468 ms | 2962 ms (±2 %) | 1.20x | 3.9 % | 1.00x | 1.00x | 2 |
| Grace (144 c.) | 2622 ms | 3080 ms (±0 %) | 1.17x | 3.9 % | 0.94x | 0.96x | 2 |
| Milan-BXI (128 c.) | 1570 ms | 2065 ms (±6 %) | 1.32x | 3.9 % | 1.57x | 1.43x | 2 |
| H100 (GH200) | 756 ms | 1051 ms (±0 %) | 1.39x | 4.1 % | 3.27x | 2.82x | 2 |
| A100 (40 GB) | 1132 ms | 1562 ms (±1 %) | 1.38x | 4.1 % | 2.18x | 1.90x | 2 |
| MI300A | 1242 ms | 1732 ms (±0 %) | 1.39x | 4.1 % | 1.99x | 1.71x | 2 |
| MI250 (1 GCD) | 1752 ms | 2786 ms (±0 %) | 1.59x | 4.1 % | 1.41x | 1.06x | 2 |

Phases, shrink ms (x flat):

| phase | Turin (320 c.) | Grace (144 c.) | Milan-BXI (128 c.) | H100 (GH200) | A100 (40 GB) | MI300A | MI250 (1 GCD) |
|---|---|---|---|---|---|---|---|
| writes around the window | 219.5 (1.77x) | 214.7 (1.69x) | 127.5 (1.92x) | 119.2 (5.00x) | 166.9 (4.50x) | 207.7 (7.41x) | 480.8 (10.00x) |
| window rewritten | 281.8 (2.71x) | 230.7 (2.18x) | 189.0 (2.45x) | 84.4 (4.38x) | 128.4 (4.41x) | 126.5 (5.29x) | 208.5 (5.51x) |
| 20 read passes | 2192.2 (1.08x) | 2343.5 (1.08x) | 1505.7 (1.17x) | 630.1 (0.99x) | 930.8 (0.97x) | 1080.8 (0.99x) | 1563.3 (1.03x) |
| 2 read-modify-write passes | 252.1 (1.25x) | 262.2 (1.21x) | 188.7 (1.40x) | 122.7 (1.69x) | 192.6 (1.79x) | 224.7 (2.11x) | 333.5 (2.21x) |
| resets | 0.8 (1.79x) | 0.7 (2.13x) | 0.5 (1.42x) | 0.3 (2.65x) | 0.5 (2.50x) | 0.6 (4.15x) | 0.9 (5.04x) |
| compress() | 15.2 (2999.16x) | 28.4 (4779.85x) | 53.6 (7138.28x) | 94.0 (894.03x) | 142.4 (775.73x) | 92.2 (2290.94x) | 198.8 (4124.77x) |
| total | 2961.6 (1.20x) | 3080.3 (1.17x) | 2065.0 (1.31x) | 1050.7 (1.39x) | 1561.6 (1.38x) | 1732.4 (1.40x) | 2785.7 (1.59x) |

#### large windows, zero

| machine | flat loop | shrink loop | shrink / flat | memory, % of flat | flat vs Turin | shrink vs Turin | runs |
|---|---|---|---|---|---|---|---|
| Turin (320 c.) | 2420 ms | 3557 ms (±0 %) | 1.47x | 65.7 % | 1.00x | 1.00x | 2 |
| Grace (144 c.) | 6172 ms | 9227 ms (±0 %) | 1.49x | 65.7 % | 0.39x | 0.39x | 2 |
| Milan-BXI (128 c.) | 8987 ms | 13108 ms (±21 %) | 1.46x | 65.7 % | 0.27x | 0.27x | 6 |
| H100 (GH200) | 534 ms | 646 ms (±1 %) | 1.21x | 66.9 % | 4.53x | 5.50x | 2 |
| A100 (40 GB) | 1006 ms | 1197 ms (±0 %) | 1.19x | 66.9 % | 2.41x | 2.97x | 2 |
| MI300A | 999 ms | 1288 ms (±1 %) | 1.29x | 66.9 % | 2.42x | 2.76x | 2 |
| MI250 (1 GCD) | 1453 ms | 1816 ms (±0 %) | 1.25x | 66.9 % | 1.67x | 1.96x | 2 |

Phases, shrink ms (x flat):

| phase | Turin (320 c.) | Grace (144 c.) | Milan-BXI (128 c.) | H100 (GH200) | A100 (40 GB) | MI300A | MI250 (1 GCD) |
|---|---|---|---|---|---|---|---|
| writes around the window | 35.2 (1.89x) | 25.8 (1.68x) | 16.6 (2.05x) | 8.7 (3.41x) | 12.1 (3.20x) | 16.1 (5.73x) | 29.9 (5.85x) |
| window rewritten | 411.7 (2.46x) | 780.1 (1.77x) | 992.5 (1.76x) | 40.9 (3.29x) | 93.6 (3.79x) | 75.0 (6.48x) | 105.1 (3.48x) |
| 20 read passes | 2615.5 (1.31x) | 7226.2 (1.42x) | 10613.8 (1.41x) | 481.4 (1.02x) | 898.8 (1.01x) | 876.5 (0.98x) | 1452.1 (1.12x) |
| 2 read-modify-write passes | 436.0 (1.86x) | 1097.7 (1.85x) | 1267.9 (1.60x) | 93.0 (1.87x) | 156.8 (1.78x) | 295.6 (3.13x) | 189.0 (1.63x) |
| resets | 17.4 (1.31x) | 25.1 (4.70x) | 43.6 (1.03x) | 1.3 (1.62x) | 2.6 (1.42x) | 1.4 (2.04x) | 3.6 (2.06x) |
| compress() | 41.0 (60682.78x) | 72.3 (115855.39x) | 156.1 (285790.53x) | 21.1 (2000.95x) | 33.1 (1855.71x) | 23.8 (5942.62x) | 36.0 (7317.26x) |
| total | 3556.8 (1.47x) | 9227.2 (1.50x) | 13108.2 (1.46x) | 646.3 (1.21x) | 1197.0 (1.19x) | 1288.3 (1.29x) | 1815.6 (1.25x) |

#### large windows, zero_or_value

| machine | flat loop | shrink loop | shrink / flat | memory, % of flat | flat vs Turin | shrink vs Turin | runs |
|---|---|---|---|---|---|---|---|
| Turin (320 c.) | 2443 ms | 3615 ms (±3 %) | 1.48x | 31.0 % | 1.00x | 1.00x | 2 |
| Grace (144 c.) | 6184 ms | 9308 ms (±0 %) | 1.50x | 31.0 % | 0.39x | 0.39x | 2 |
| Milan-BXI (128 c.) | 8194 ms | 11058 ms (±21 %) | 1.35x | 31.0 % | 0.30x | 0.33x | 6 |
| H100 (GH200) | 533 ms | 685 ms (±0 %) | 1.28x | 31.7 % | 4.58x | 5.28x | 2 |
| A100 (40 GB) | 1007 ms | 1359 ms (±0 %) | 1.35x | 31.7 % | 2.43x | 2.66x | 2 |
| MI300A | 999 ms | 1378 ms (±1 %) | 1.38x | 31.7 % | 2.45x | 2.62x | 2 |
| MI250 (1 GCD) | 1450 ms | 1864 ms (±0 %) | 1.28x | 31.7 % | 1.68x | 1.94x | 2 |

Phases, shrink ms (x flat):

| phase | Turin (320 c.) | Grace (144 c.) | Milan-BXI (128 c.) | H100 (GH200) | A100 (40 GB) | MI300A | MI250 (1 GCD) |
|---|---|---|---|---|---|---|---|
| writes around the window | 32.6 (1.73x) | 29.0 (1.67x) | 16.3 (2.09x) | 12.8 (5.05x) | 18.4 (4.86x) | 21.8 (7.78x) | 42.5 (8.30x) |
| window rewritten | 493.4 (2.95x) | 1071.0 (2.49x) | 1165.9 (2.08x) | 73.9 (5.94x) | 227.6 (9.22x) | 128.3 (11.10x) | 183.1 (6.06x) |
| 20 read passes | 2609.1 (1.30x) | 7099.4 (1.38x) | 8318.2 (1.33x) | 475.0 (1.01x) | 893.3 (1.00x) | 820.4 (0.93x) | 1388.6 (1.07x) |
| 2 read-modify-write passes | 404.4 (1.71x) | 989.1 (1.69x) | 1315.1 (1.61x) | 100.0 (2.02x) | 175.1 (1.99x) | 349.1 (3.71x) | 195.3 (1.69x) |
| resets | 30.8 (2.29x) | 37.9 (6.96x) | 67.8 (1.61x) | 6.1 (7.65x) | 14.6 (7.86x) | 23.6 (34.01x) | 12.3 (7.16x) |
| compress() | 45.1 (69867.02x) | 81.1 (45289.23x) | 170.9 (316302.46x) | 16.9 (1608.50x) | 30.5 (1711.51x) | 35.1 (8771.38x) | 41.9 (8508.79x) |
| total | 3615.3 (1.48x) | 9307.6 (1.50x) | 11058.2 (1.44x) | 684.9 (1.29x) | 1359.5 (1.35x) | 1378.2 (1.38x) | 1863.7 (1.29x) |

#### large windows, zero_any

| machine | flat loop | shrink loop | shrink / flat | memory, % of flat | flat vs Turin | shrink vs Turin | runs |
|---|---|---|---|---|---|---|---|
| Turin (320 c.) | 2421 ms | 4055 ms (±1 %) | 1.67x | 29.6 % | 1.00x | 1.00x | 2 |
| Grace (144 c.) | 6161 ms | 10105 ms (±0 %) | 1.64x | 29.6 % | 0.39x | 0.40x | 2 |
| Milan-BXI (128 c.) | 8241 ms | 12529 ms (±64 %) | 1.52x | 29.6 % | 0.29x | 0.32x | 6 |
| H100 (GH200) | 535 ms | 717 ms (±2 %) | 1.34x | 27.6 % | 4.53x | 5.66x | 2 |
| A100 (40 GB) | 1009 ms | 1423 ms (±0 %) | 1.41x | 27.6 % | 2.40x | 2.85x | 2 |
| MI300A | 999 ms | 1473 ms (±1 %) | 1.47x | 27.6 % | 2.42x | 2.75x | 2 |
| MI250 (1 GCD) | 1450 ms | 1907 ms (±0 %) | 1.31x | 27.6 % | 1.67x | 2.13x | 2 |

Phases, shrink ms (x flat):

| phase | Turin (320 c.) | Grace (144 c.) | Milan-BXI (128 c.) | H100 (GH200) | A100 (40 GB) | MI300A | MI250 (1 GCD) |
|---|---|---|---|---|---|---|---|
| writes around the window | 30.4 (1.65x) | 27.8 (1.75x) | 16.0 (2.00x) | 16.8 (6.61x) | 25.3 (6.69x) | 60.9 (21.73x) | 47.0 (9.19x) |
| window rewritten | 497.8 (3.00x) | 916.7 (2.09x) | 1224.8 (2.19x) | 90.1 (7.24x) | 270.5 (10.96x) | 176.4 (15.26x) | 209.4 (6.93x) |
| 20 read passes | 3043.1 (1.54x) | 8061.5 (1.57x) | 9792.0 (1.44x) | 481.8 (1.03x) | 893.0 (1.00x) | 815.6 (0.92x) | 1388.4 (1.07x) |
| 2 read-modify-write passes | 412.7 (1.75x) | 1002.9 (1.74x) | 1275.5 (1.56x) | 103.2 (2.08x) | 184.4 (2.10x) | 367.4 (3.90x) | 199.4 (1.72x) |
| resets | 26.6 (1.98x) | 28.7 (5.55x) | 57.5 (1.36x) | 5.6 (7.02x) | 15.0 (8.05x) | 10.6 (15.28x) | 12.9 (7.52x) |
| compress() | 44.0 (63794.68x) | 67.2 (117081.35x) | 120.7 (221552.84x) | 19.0 (1804.92x) | 34.6 (1940.08x) | 42.2 (10540.05x) | 49.9 (10140.69x) |
| total | 4054.6 (1.67x) | 10104.8 (1.64x) | 12528.9 (1.52x) | 716.5 (1.34x) | 1422.8 (1.41x) | 1473.1 (1.48x) | 1907.0 (1.31x) |

## A near-scope descriptor load (December 2026, at 971ee91c1): no gain

Tried and dropped: in `Writer::load` and `Writer::assign`, read the descriptor first at block
scope (`ld.relaxed.cta` in CUDA, workgroup scope in HIP), a load the L1 can serve, and redo the
GPU-scope load only when it returns empty or taken. Safe because during a write kernel `d.buf`
only goes empty -> taken -> pointer and a published pointer is never replaced (only `settle` and
`compress`, separate kernels, assign it): a stale read that returns a pointer is the right one.
The `appended` word was still read as before.

All device validations, `kokkos_validation` and `kokkos_mdspan_validation` pass with it (RTX
A1000). `kokkos_shrink_bench` zero_any 2^27, 200 iterations, small (13421) and large (1000000)
windows, base and near alternated over 3 rounds, one binary each:

| | base | near |
|---|---|---|
| GH200, small, 1st column | 17.24 to 17.32 | 17.67 to 18.55 |
| GH200, large, 1st column | 24.21 to 26.51 | 24.82 to 28.94 |
| MI300A, small, 1st column | 32.26 to 32.87 | 32.58 to 34.16 |
| MI300A, large, 1st column | 40.52 to 40.80 | 40.77 to 41.18 |

The other columns agree: within the noise, near sometimes slower (one GH200 large round 119
against 83, one MI300A small round 252 against 229). The descriptor load is not where the write
kernels spend their time. The patch is kept out of the tree.

## GPU-scope loads in `atomics.h` (December 2026, at 971ee91c1): slower on the GH200

Tried and dropped: on CUDA, `load(const unsigned*)` and `load(const C*)` read through a
`volatile` pointer, which compiles to system-scope loads (`LD.E.STRONG.SYS`, `LDG...STRONG.SYS`;
198 and 66 of them in `rmw_all` for zero_any on sm_86). They serve every element: the
`appended` bit, the `written` bitmap, the counters. HIP already reads at agent scope. The trial
read at GPU scope instead (`ld.relaxed.gpu.u32` / `.u64`); no `.SYS` load was left in the
machine code.

All device validations, `kokkos_validation` and `kokkos_mdspan_validation` pass with it (RTX
A1000), checksums equal to the flat array. On the A1000 (2^24) no gain: rmw 1.16x either way,
writes around a little slower (14.7 to 15.0 ms against 13.0). The GH200, whose memory is
coherent with the CPU over NVLink-C2C, was the one machine where system scope could cost.
`kokkos_shrink_bench` zero_any 2^27, 200 iterations, base and scope alternated over 3 rounds,
ms (x flat):

| GH200 | base | scope |
|---|---|---|
| small, writes around | 17.18 to 17.33 (5.98x) | 18.67 to 18.77 (6.51x) |
| small, window rewritten | 12.30 to 12.41 (5.19x) | 13.85 to 13.89 (5.85x) |
| large, writes around | 24.11 to 24.39 (8.08x) | 27.83 to 28.18 (9.36x) |
| large, window rewritten | 57.07 to 57.20 (11.92x) | 68.31 to 68.38 (14.33x) |
| large, 2 rmw passes | 83.0 to 83.2 (one round 111.3) | 82.7 to 84.4 |
| large, total | 325.5 to 326.9 (one round 355.1) | 340.6 to 342.7 |

GPU scope is 8 to 20 % slower on the write kernels and no faster on rmw. The system-scope loads
are not what makes the write kernels cost 5 to 14x the flat array. The patch is kept out of the
tree.

## `take()` without local memory (December 2026, at 867fc7fd5)

`ArenaRef::take()` copies the arena's two masks into `av[mask_words]` and `st[mask_words]` and
indexed them by `s / 32`, a value known at run time only: nvcc put both arrays in local memory,
a stack round trip on the path of the thread that wins a claim, the one every writer of the
chunk waits for. They are now read and cleared through unrolled selects over the four words
(`word_at`, `clear_bit`). On sm_75, `around_all` zero_any goes from 353 `LDL` and 152 `STL` to
3 and 2 (the whole `kokkos_shrink_bench` from 6024 to 447 `LDL`); the write kernels take 4
more registers (56 -> 60, 88 -> 92) and 40 bytes of stack instead of 80. All 18 device and
Kokkos validations pass (T1000), checksums equal to the flat array.

`kokkos_shrink_bench` zero_any 2^27, 200 iterations, base and take alternated over 3 rounds,
ms (x flat), large windows (1000000):

| | GH200 base | GH200 take | MI300A base | MI300A take |
|---|---|---|---|---|
| writes around | 25.3 to 25.9 | 24.6 to 25.4 | 40.8 to 42.1 | 40.9 to 41.1 |
| window rewritten | 58.4 to 58.7 (11.2-11.5x) | 52.7 to 54.1 (10.2-10.6x) | 88.2 to 90.8 | 90.0 to 91.2 |
| 2 rmw passes | 87.7 to 96.3 (one round 128.8) | 81.4 to 83.7 | 215.6 to 217.2 (one round 284.1) | 218.5 to 224.3 |
| total | 349.8 to 352.2 (one round 388.4) | 335.6 to 337.2 | 636.6 to 640.1 (one round 720.8) | 644.6 to 651.3 |

Small windows (13421): equal on both, the GH200's rewrite 1 to 2 % lower. The GH200 gains 8 %
on the rewrite and 4 % in all; the MI300A is within the noise, about 1.5 % slower in total
(its compiler was not the one spilling these arrays, presumably). Kept, one code path for
both. The write kernels stay 5 to 14x the flat array: this was not the main cost.

## Eight machines: the GH200's CPU side, and the OpenMP wait policy (December 2026, at 971ee91c1)

"Seven machines" above lacked the GH200 node's own CPU: four Grace, 288 cores (cmp7/gh200cpu.sh,
gcc 14.1, the same `host_twin_bench` binaries as the Grace node's build). Run first like the other
CPUs, with libgomp's default wait policy (passive), it was absurd: the small windows' flat loop
took 55 s against 2.6 s on the two-Grace node, about 1.1 ms a parallel region, the compressed
arrays as slow as the flat ones. The threads sleep between regions, and waking 288 of them across
four sockets costs more than the region's work. `OMP_WAIT_POLICY=active` (cmp7/gh200cpu-active.sh)
removes it; the other three CPUs were then rerun with it too (`cmp7/run.sh <machine> active`,
`logs/<machine>_active`), so that variants.md section 5 compares them under one setting.

GH200 CPU, `zero_any`, `OMP_PROC_BIND=spread`, ms (x flat), passive -> active:

| phase | small, passive | small, active | large, passive | large, active |
|---|---|---|---|---|
| writes around the window | 4155.6 (1.27x) | 423.4 (1.58x) | 488.9 (1.52x) | 44.7 (1.83x) |
| window rewritten | 2772.5 (1.23x) | 378.6 (1.81x) | 822.7 (1.55x) | 615.3 (2.13x) |
| 20 read passes | 44961.4 (1.00x) | 4468.0 (1.04x) | 8736.2 (1.17x) | 4311.7 (1.40x) |
| 2 read-modify-write passes | 5015.8 (1.11x) | 510.7 (1.26x) | 980.4 (1.22x) | 812.3 (2.01x) |
| total | 57049.9 (1.04x) | 5819.0 (1.12x) | 11126.9 (1.22x) | 5858.5 (1.54x) |

- **Every variant, every regime**: the loop goes from 57.0 to 58.7 s to 5.6 to 6.2 s on the small
  windows, from 10.2 to 17.4 s to 5.0 to 5.9 s on the large ones. The passive loop/flat ratios
  (1.01x to 1.22x) only looked good because the wake-ups swamped both sides.
- **`spread` or `close`** makes 0 to 3 % with `active` (one large `zero_or_value` spread run apart,
  29 % above its twin); `spread` is kept, as on the other CPUs.
- **Turin, Grace and Milan-BXI** move by 0 to 5 % with `active` (loops: Turin 2933 to 4022 ms
  against 2962 to 4055 passive, Grace 3108 to 10177 against 3080 to 10105, Milan-BXI within its
  usual spread). Their wake-ups stay within one or two sockets.
- **Against the other CPUs**, active: the GH200's 288 cores do 0.50x to 0.63x Turin on the small
  windows (more threads to synchronise across four sockets, like Turin against Milan-BXI) and
  0.60x to 0.70x on the large ones, 1.5 to 1.7 times the Grace node: the same Neoverse V2 cores,
  twice as many, and glibc's libm on both.
- **Checksums** equal to the flat run's in every run. The library's own scripts (thread_speedup.py,
  the pinned environments) already set `OMP_WAIT_POLICY=active` since 01cc8f355; cmp5 and cmp7's
  first campaign did not.

## One arena per array, grown in place (December 2026, at fe689827d)

A device array whose arena starts small (1/64 of the chunks, kokkos_shrink_bench's default) grows
by steps of 1/8 and ended with 9 to 32 arenas: each `take()` visited 2.9 of them and tried 4 to 5
shards, about 12 atomics instead of one. Two commits change that:

- **Interleaved shards** (35b0939bf): buffer i of an arena is shard i % 128's, entry j of shard
  s's free-stack segment is the arena's s + 128 j-th. A longer arena only lengthens every shard;
  nothing moves.
- **A virtual range** (fe689827d): `VmRange` (backend.h) reserves addresses once and maps pieces
  at their end (`cuMem*`, `hipMem*`; under CUDA through `cudaGetDriverEntryPoint`, no libcuda to
  link). A large device array's first arena is such a range: `grow()` maps the next piece, `take()`
  sees one arena of thick shards, as in an arena made whole at once. `release_free()` unmaps the
  newest pieces none of whose buffers is in use. Small arrays (under 64 granules of 2 MiB) keep the
  arenas: the granule a mapping rounds up to was a quarter of kokkos_validation's 8 MiB array.
  `CHUNK_VM_ARENA=0` keeps the arenas everywhere, `=1` takes a range for every array.

kokkos_shrink_bench zero_any 2^27, 200 iterations, large windows, ms (il: interleaved arenas,
v3: the range; GH200 3 rounds, MI300A 6):

| | around | rewrite | rmw | total | free at the end |
|---|---|---|---|---|---|
| GH200 il 1/64 | 24.2 | 53.0 | 81.6 | 330.1 | 0.391 GB |
| GH200 v3 1/64 | 19.7 | 29.7 | 72.3 | 290.6 (-12 %) | 0.335 GB |
| GH200 v3 1/1 | 19.3 | 29.1 | 32.0 | 243.4 | 10.5 GB |
| MI300A il 1/64 | 40.1 | 92.7 | 207.6 | 633.3 | 0.391 GB |
| MI300A v3 1/64 | 34.1 | 45.8 | 200.6 | 615.0 (-3 %) | 0.335 GB |
| MI300A v3 1/1 | 33.7 | 45.3 | 52.9 | 408.4 | 10.5 GB |

- **The writes around the window and its rewrite** reach the whole arena's on both machines: the
  fragmentation is gone.
- **The read-modify-write passes** keep the gap: that is where the arena grows, and the memory
  costs the same mapped or allocated (52 ms/GiB on the MI300A, 2 on the GH200; micro-bench
  `vmbench.cu`). On the MI300A it dominates, so the total moves by 3 % only (a first -13 %
  compared against the slow mode of the MI300A's run-to-run bimodality).
- **Small windows**: unchanged times; 0.144 GB free at the end against 0.122 (the granule).
- **Validations**: the 14 device ones and kokkos_validation pass on the GH200, the MI300A (13:
  no device_core_validation under HIP) and an RTX A1000, by default and with `CHUNK_VM_ARENA=0`.

`CHUNK_EXP_ARENA_STATS` (c01745960), same bench, one run each (the counters' atomics make the
times not comparable), GH200 and MI300A alike:

| take() of the window rewrite | arenas visited | shards tried | pops failed | bumps failed |
|---|---|---|---|---|
| arenas, 1/64 (`CHUNK_VM_ARENA=0`) | 2.90 | 4.36 | 82 % | 89 % |
| range, 1/64 | 1.00 | 1.00 | 3.4 % | 0.9 % |
| range, 1/1 | 1.00 | 1.00 | 3.3 % | 0 |

- 1/64 with arenas: 283 arenas grown, 264 alive at once over the 15 arrays. With the range: 238
  growths in place, 45 pieces given back by `release_free()`, and 8 arenas for the small arrays
  (struct, mask, conn: under 64 granules), whose phase ("other") visits 1.05 arenas per take.

## A cache of buffers for the publication's `take()` (December 2026, at fee8526d0): dropped

**Where the publication spends its time.** The claim's winner takes a buffer (`ArenaRef::take()`)
and publishes it by an exchange on the descriptor; every other writer of the chunk polls the
descriptor until then. `clock64()` around both, one chunk in 64 (counting every one, the
counters' atomics made the rewrite 3.5x slower), `kokkos_shrink_bench` zero_any 2^27, 200 iterations,
cycles per publication:

| | `take()` | exchange | waits per publication | cycles a wait |
|---|---|---|---|---|
| GH200, large windows, rewrite | 3200 | 1290 | ~990 (per lane) | 3700 |
| GH200, large windows, around | 5800 to 6100 | 780 | ~140 | 6300 to 6400 |
| MI300A, large windows, rewrite | 8300 to 9000 | 1750 | 15 (per wavefront) | 9300 to 9800 |
| MI300A, large windows, around | 3600 | 1100 | 1.7 | 4100 |
| MI300A, small windows, rewrite | 3400 | 1200 | 14 | 4100 |

`take()` is three dependent round trips (the masks, the shard's `fetch_add`, the free-stack
entry) against the exchange's one, 71 to 88 % of the publication, and the waiters wait for both.
Arenas from 1/64 and 1/1 alike. The phase of the small arrays (struct, mask, conn: classic
arenas) took 24000 to 49000 cycles a `take()` on the MI300A, not looked into.

**The cache** (local branch, not kept): `ArenaRef::take_cached()` takes the buffer of the warp's
slot by one exchange (256 slots at most, a 64th of the chunks), `refill()` fills the slot after the
publication, off the waiters' path: it reserves the slot before its `take()`, a buffer displaced by
two refills on one slot goes to an overflow, and the arena exhausted, `take_cached()` looks
through every entry (else an exact arena appended: the buffers in the cache or in flight were
missing). `normalise()` gives the cache back, so `in_use()` and `release_free()` do not count
it. The 14 device validations pass on the RTX A1000 (3 runs each of no cache, 1, 4, 16, 256 slots
and the default), the GH200 and the MI300A, checksums equal to the flat run's.

Same binary, `CHUNK_TAKE_CACHE=0` and the default interleaved (GH200 3 rounds, MI300A 4), medians:

| | rewrite, no cache -> cache | loop total |
|---|---|---|
| GH200, large, 1/64 | 32.4 -> 31.4 ms (-3 %) | 298.7 -> 298.7 ms |
| GH200, large, 1/1 | 31.6 -> 30.3 ms (-4 %) | 249.2 -> 249.5 ms |
| GH200, small, 1/64 | 13.4 -> 14.3 ms (+7 %) | 140.0 -> 144.8 ms (+3 %) |
| GH200, small, 1/1 | 13.4 -> 18.4 ms (14.4 to 20.9) | 139.8 -> 153.0 ms (+9 %) |
| MI300A, large, 1/64 | 55.6 -> 49.1 ms (-12 %) | 635.1 -> 632.6 ms |
| MI300A, large, 1/1 | 54.1 -> 46.3 ms (-14 %) | 422.2 -> 417.5 ms (-1 %) |
| MI300A, small | +5 to +6 % | +1 to +2 % |

The writes around the window moved by -3 to +7 %. With 32 slots (MI300A, 4 rounds) the large
windows' rewrite kept -2 to -3 % only, the small windows -7 to +11 % (that node's noise: its
read-modify-write baseline was 239 ms against 208 in the run above).

Dropped: the latency it removes is not what bounds the write kernels. Only the MI300A's
large-window rewrite gains; on small windows a kernel publishes too few buffers for a slot to
be full when its warp comes, and the miss costs one exchange more and a refill.

## A virtual range's give-back on the device (December 2026, at b131c7c6e)

At 1/64 the read-modify-write passes are where the range grows: 0.2 s on the MI300A against
0.05 s from 1/1. Is that a churn of pieces given back and mapped again? `CHUNK_EXP_ARENA_STATS`
gains host counters of the range (fb5f2c4aa), per phase of kokkos_shrink_bench (zero_any 2^27,
200 iterations, large windows, MI300A, two runs alike):

| phase | growths | ms | MB mapped | of which mapped again | `release_free()` calls | ms | gave back |
|---|---|---|---|---|---|---|---|
| rmw | 197 | 141 to 147 | 2404 | 32 growths, 108 MB | | | |
| compress | | | | | 252 | 86 to 102 | 36 calls, 128 MB |
| other | 20 | 12 | 178 | 3, 26 MB | 18 | 1.3 | 4, 52 MB |

- **The growths** cost what the memory costs (about 60 ms/GB, the 52 ms/GiB of `vmbench.cu`): the
  array takes 2.4 GB as it runs, where 1/1 had it before the loop. Larger steps map the same bytes;
  mapping ahead during `compress()` moves the cost, it does not remove it.
- **The churn is real** (the 128 MB given back come back, 108 in rmw and 26 in other), but what it
  costs is the give-back: 36 calls, 90 ms of `compress()`'s 104. Small windows give nothing back
  (229 calls, 5 ms).

Keeping the pieces K calls in a row before giving them back (an experiment, not kept):

| K | rmw | compress() | loop | gave back | mapped again | free at the end |
|---|---|---|---|---|---|---|
| 1 (today) | 194 | 104 | 631 | 36 | 108 MB | 0.335 GB |
| 4 | 191 | 100 | 623 | 12 | 30 MB | 0.344 GB |
| 16 | 194 | 96 | 623 | 2 | 8 MB | 0.356 GB |
| never | 190 | 25 | 548 | 0 | 0 | 0.356 GB |

Two give-backs cost as much as 36: the stages timed, 96 of the 126 ms went to copying the free
stack (one pointer per buffer, about a million) and the shards to the host, the unmapping 21.
`release_in_place()` now does it on the device (b131c7c6e): `mark_stacked` marks the stacked
buffers (a byte each), `used_end` finds the last one in use (`fetch_max`), `cut_stack` compacts
each shard's segment in place (one block per shard, a block-wide scan) and clamps its bump; one
word comes back. Same give-backs, same memory:

| MI300A, 4 rounds interleaved | `release_free()` | compress() | loop |
|---|---|---|---|
| origin/gpu (81747aa84) | 126 ms | 76 to 111 | 595 to 728 (two slow rounds) |
| on the device | 15 ms (copies 2, unmapping 4) | 32 | 568 to 571 |

The 14 device validations (device_arena_validation included) and kokkos_validation pass on the
MI300A, checksums equal to the flat run's for zero, zero_or_value and zero_any. Small windows:
unchanged. The GH200 (same validations, 15 with device_core_validation) gains nothing and loses
nothing: its copies were cheap (`release_free()` 11 ms with the counters, copies 1.3, unmapping
4.7), `compress()` 20.4-21.0 -> 19.8-21.7 ms, the loop 277-282 -> 273-288 (4 rounds, large
windows), small windows 126-132 -> 123-128.

## `shrink_to_fit()` compacts the range (December 2026, at 47318441a)

An `Array(n)` starts with a first arena of a buffer per chunk, the flat array's memory, and kept
it: `release_free()` gives back only the pieces of the range past the last buffer in use, so one
chunk in use at the end held them all (`footprint()`, b87c14df0, made it visible:
kokkos_getting_started held 104 % of the flat array where `bytes()` said 41 %).
`DeviceArena::compact_in_place()` moves the buffers in use past a cut into free ones before it,
on the device: `list_free_below` lists the free buffers before the cut (never bumped, or marked
stacked), `relocate_descs` repoints each descriptor whose buffer lies past it (one
`fetch_add` a move), `copy_moves` copies the buffers (a block a move), `restack_free` puts the
free ones left back on their shards' segments, `set_shards_compacted` sets the shards. The cut
is where the buffers in use and a reserve of an eighth of them end; the range unmaps the pieces
past it. Counts that disagree (a buffer in use no descriptor names) cut nothing. The range is
mapped in pieces of a 32nd of its reservation (it was one piece per growth: the first one, the
flat array, could not go back in part). `shrink_to_fit()` calls it after `compress()`.

Measured against 47318441a: kokkos_getting_started (zero_any 2^26), a timed `Array(n)` with one
chunk in four written (`CT_TIME`, 6 runs a side), kokkos_shrink_bench 2^27 all arrays (4 runs a
side, interleaved), `compact_20261210/` on inti:

| | T1000 | GH200 | MI300A |
|---|---|---|---|
| kokkos_getting_started, after `shrink_to_fit()` | 104 -> 49.1 % | 104 -> 49.1 % | 104 -> 49.1 % |
| one chunk in four, after `shrink_to_fit()` | 104 -> 34.4 % | 104 -> 34.4 % | 104 -> 34.4 % |
| `shrink_to_fit()`, 2^30 doubles (8.6 GB) | | 0.3 -> 7.1 to 9.6 ms | 0.3 -> 12 to 13 ms |
| `shrink_to_fit()`, 2^32 doubles (34 GB) | | 0.7 -> 25 to 27 ms | 0.9 -> 55 to 61 ms |
| `Array(2^32)` | | 66 to 69 -> 66 to 72 ms | 1448 to 1474 -> 1362 to 1409 ms |
| a second `Array(2^32)` while the first lives | | 66 to 68 -> 66 to 71 ms | 1165 to 1194 -> 1571 to 1639 ms |
| kokkos_shrink_bench loop, zero_any / zero / zero_or_value | | 1793 / 1607 / 1753 -> 1796 / 1595 / 1739 ms | 3361 / 3060 / 3423 -> 3366 / 3060 / 3429 ms |

- **The memory**: the arena down to the buffers in use and an eighth, on the three devices.
- **The cost**: about 0.8 ms per GB of array on the GH200, 1.7 on the MI300A; `shrink_to_fit()` is
  called between phases, by the program.
- **Mapping in pieces** costs nothing at construction (the GH200 within its noise, the MI300A
  4 % faster) nor in kokkos_shrink_bench, where only two arrays have a range.
- **On the MI300A an array built right after a `shrink_to_fit()`** is 22 % (2^30) to 38 % (2^32)
  slower to build: the driver hands out the physical memory just given back more slowly (not
  measured apart yet; the GH200 shows nothing of it). A reason to keep the compaction in
  `shrink_to_fit()` rather than in every `compress()` until it is.

The 15 device validations (16 on the GH200, with device_core_validation) and kokkos_validation
pass on the three devices; device_resize_validation checks the compaction for the four
variants (every element, the arena's size after, a later growth).

## The write kernels profiled, and their chunks materialised ahead (December 2026, at 21539e031): not kept

The writes around the window (6-10x flat) and the window's rewrite (6-9x) had three attempts
dropped without a profile (descriptor loads ahead, device-scope loads, the buffer cache).
kokkos_shrink_bench zero_any 2^27, 1/64, Nsight Compute 2025.2 on an A100 (Nsight Compute has
no SBSA build on inti: the A100 stands for the H100) and rocprofv3 on the MI300A; `wpg.sh` in
`wprof`, results in `prof-a100` and `prof-mi300a`.

| kernel (a call) | flat | shrink | what the shrink kernel does |
|---|---|---|---|
| rewrite, large windows, A100 | 32 us | 226 to 416 us | DRAM 1.6 %, L2 hit 94 %, 3.4x the instructions, long scoreboard 78 % |
| rewrite, large windows, MI300A | 24 us | 126 to 340 us | waves 81 % waiting, 33x the vector loads, 17x the scalar instructions |
| around, A100 and MI300A | 6 to 7 us | 40 to 90 us | 2 to 4 blocks (6 wavefronts), ~135 dependent loads a wavefront |

- **The rewrite waits on materialisations, not on memory.** A100, by source line: about 45 % of
  the samples in the claim (`wait_claim`'s loop, block_write.h:815-828, and the CAS, :904), 30 %
  in the descriptor's load and the constant's test (:1060-1062); 87 x 10^6 claim waits in 40
  iterations. The window's chunks were folded by the last `compress()`: each array's first
  write into a chunk claims it, takes a buffer and publishes it while the chunk's other warps
  wait, and a thread does it array after array, fourteen in program order.
- **The writes around the window are one chain per array.** 512 elements before the window and
  256 after, one or two chunks an array: a thread materialises them one array after the other,
  the kernel lasts about fourteen materialisations; flat, it is a launch.

**The chunks materialised ahead** (branch `exp-prepare`, 23077eb80): `Writer::prepare(c)` does
what a claim's winner does (an empty buffer published fresh) without writing an element, and
`KSB_PREPARE` calls it from one kernel, one thread per (array, chunk), before the write kernel.
Same binary, 4 interleaved rounds, checksums equal everywhere:

| KSB_PREPARE | rewrite, large (MI300A / A100) | the loop, large (MI300A / A100) | why |
|---|---|---|---|
| 0 | 46 / 72.6 ms | 558-566 / 473 ms | |
| 1: around and rewrite, every array over the range | 29.6 / 37 ms | 591-593 / 477 ms | around +40 % (two launches for 2 to 4 chunks); chunks that only get constants materialised: rmw +10 %, compress() +35 %, 0.52 GB of free buffers at the end against 0.335 |
| 2: rewrite's non-constant iterations, every array | 34 / 46.6 ms | 583-587 / 475 ms | the same, smaller |
| 3: rewrite's non-constant iterations, each array over the range it writes with other values (not a4 nor a5) | 36 / 50.5 ms | 546-549 / 456 ms | memory unchanged (0.341 GB free), compress() +3 ms, claim waits / 2.8 |

Small windows: A100 unchanged, MI300A's rewrite 18 -> 22 ms with 3 (a launch for a dozen
chunks).

Not kept: the gain is 2 to 4 % of the loop, on large windows only, and only when the caller
names each array's non-constant range; a range too wide gives it back to rmw and `compress()`.
As an API it would be a hint (`prepare_write(lo, hi)` per array, nothing under some tens of
chunks), worth adding if a real code shows the pattern at scale. What the profile settles: the
write path's cost is the materialisations' latency chained array after array, and its waits;
the take()'s own latency, which the earlier attempts went after, is a part of it.

## The append-buffer deduplicated on the device (December 2026, at d2807524a)

An array's first phase past its first arena appends up to 8 x 10^6 entries (kokkos_shrink_bench,
windows of 10^7, arenas from 1/64), and `replay_appends()` deduplicated them on the host: a copy
of the buffer back, a `stable_sort`, the replay's entries copied out again. It now stays on the
device: `count_appends` counts the entries per chunk, `exclusive_scan` gives each chunk its
bucket, `bucket_appends` scatters the entries' positions, and `dedup_appends`, a block per chunk
with appends, keeps each element's highest entry in shared memory (`atomicMax` of entry + 1) and
sets the others' index to -1; `compact_appends` packs what is left for the replay kernel. No sort
and no copy to the host. Chunks past 8192 elements (32 KiB of shared memory) and buffers of
2^32 - 1 entries or more keep the host's sort.

Measured against 21539e031 (base and patch alternated, kokkos_shrink_bench 2^27 200 iterations,
zero_any, arenas 1/64; 57.9 x 10^6 entries appended a run, the same with and without),
`wprof/dd-gh200` and `wprof/dd-mi300a` on inti:

| loop: window rewritten | GH200 | MI300A |
|---|---|---|
| windows of 10^7 | 2267 / 2094 -> 1020 / 1140 ms | 20407 -> 13127 ms (1 run) |
| windows of 3 x 10^6 | 332 / 317 -> 299 / 163 ms | |
| loop: total, all arrays, windows of 10^7 | 3671 / 3502 -> 2361 / 2486 ms | 25441 -> 19101 ms |

- **Windows of 10^7**: the rewrite halved on the GH200, a third less on the MI300A.
- **Windows of 3 x 10^6**: fewer appends, the two runs disagree; no conclusion.
- **Memory**: 4 bytes an entry and 8 a chunk while deduplicating, released before the replay;
  then 8 + sizeof(T) a kept entry, as the host round (which also held the whole buffer on the
  host).
- GH200: the 16 device validations and kokkos_validation pass, kokkos_shrink_bench's checksums
  match the flat arrays for the three variants (windows 13421, 10^6, 10^7). MI300A (short run):
  device_assign, device_write, device_bit, device_memory (zero_any) and kokkos_validation pass,
  checksums match for zero and zero_or_value at 10^7. T1000: the 11 device validations pass on
  the rebased patch.

