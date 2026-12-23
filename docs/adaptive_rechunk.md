# Dynamic geometry and adaptive rechunk

> French version: [rechunk_adaptatif_fr.md](rechunk_adaptatif_fr.md).

> Status: end of September 2026, for the three variants (`zero`, `zero_or_value`, `zero_any`). The figures
> come from `shrink_bench` on Grace (64 threads, `OMP_PROC_BIND=close`,
> `OMP_PLACES=cores`), with memory measured exactly and times compared on the same
> binary: see [performance_measurement.md](performance_measurement.md). When in doubt,
> the code is the reference.

***

## 1. The principle

In **static geometry** (`-DCHUNK_SIZE=…`, or the `_64`, `_256`, `_1024` targets of the benchmark),
the chunk size is a compile-time constant. In **dynamic geometry**
(`-DCHUNK_DYNAMIC`, `_dyn` targets), each array has its own size, which it can change
during the run through a **rechunk**: the complete rebuild of its storage at another
size.

The point: start from **small chunks** (64 elements in the benchmark, `SHRINK_BENCH_DYN_SIZE`),
which compress finely, then **grow** when the metadata outweighs what the
fine granularity gains. The goals, reached for `zero_or_value` and `zero_any`:

- **at the start**, use as much memory as the static build at the same size;
- **at the end**, use less than the best static build.

Three actors: the **advisor** estimates the array's memory at each size, the **decider**
chooses whether to change and to which size, and `rechunk_to()` does the rebuild.

## 2. The advisor: estimating memory at each size

<tt>ChunkSizeAdvisor\<T\>\::analyze(arr)</tt> (`chunk_size_advisor.h`) produces a table: for each
candidate size, the number of chunks, the number of materialised chunks, and the estimated
memory (metadata + materialised data).

The candidates: the powers-of-two ratios (S×2 to S×16, S÷2 and S÷4), and between those
bounds every multiple of 64 whose C / 64 has at most `Options::grid_bits` significant bits
(`RechunkPolicy::advisor_grid_bits`, `--rechunk_grid_bits` in the benchmark; 2 by default: 192, 384, 768, 1536...: steps of 50% at most; 3 adds
320, 448, 640, 896...: steps of 25%). None but the current size is ever below 64
(`Options::min_size`), and none is above `const_buffer_size`, the largest size `rechunk_to()` accepts.
Each row cuts the array into windows of C elements, read from the current chunks:

- a window **inside a run of chunks compressed to the same constant** is compressed: counted
  exactly, from the chunk states alone;
- a window that **covers a whole materialised chunk** is materialised;
- a window that **overlaps a materialised chunk in part** (a finer or a misaligned size) is
  settled by reading the data, on a **sample** of the materialised chunks (65,536 at most):
  it is compressed if it holds a single value, and that value is representable. For `zero` and `zero_or_value` that
  is the first or the second value; for **`zero_any`** any value, since each chunk records its
  own second value.

When S divides C (S×2, S×3, S×4...) the last case never occurs: the row is an **exact
folding** of the actual state of the chunks. `advisor_demo` checks every row against arrays
built at those sizes, from S = 256 and S = 1024.

Why 2 and not 3 (shrink_bench zero_any_dyn, `--divisor 4`, 16 threads, memory at the end of the
run): 1 bit (powers of two only) 2320 MB, 2 bits 2317 MB, 3 bits 2396 MB. The predictions are as
accurate at 3 bits, but the cheapest size is then often a small step (256 -> 384) whose
metadata gain the decider's rate gate (`coarsen_min_meta_rate`) refuses; the decider does not
fall back to the next best size, and two arrays stayed at 256.

Chunk classification is done on the fly, with no work array: until
September 2026, each analysis allocated one byte and one pointer per chunk (140 MB for an
array of 15.6 million chunks), and the analyses cost 1 to 2 s on a 6.5 s run.
They now cost ~0.7 s on an 8.4 s `zero_or_value` run.

`CHUNK_LOG=advisor=debug` writes the full table of each array analysed at each tick (only one
array's with `RechunkPolicy::trace_array`, `--rechunk_trace_array <name>` in the benchmark).

## 3. The decider: when and where to

`RechunkDecider::consider()` (`rechunk_decider.h`, `internal/rechunk_decider_inline.h`) is
called at each **tick**: every `--advisor_period` iterations in the benchmark
(by default `max(10, iter_max / 20)`, i.e. 100 for 2,000 iterations; 0 disables it). It
takes the best size from the table, then applies the policy (`RechunkPolicy`). The library reads
none of these settings from the environment: a program sets the fields; the benchmark exposes
them as options (in brackets):

| setting | default | role |
|---|---|---|
| `stability_ticks` | 3 | the best size must stay the same for 3 ticks |
| `cooldown_ticks` | 5 | at least 5 ticks between two rechunks of the same array |
| `anti_reversal_ticks` | 30 | no return to a size left less than 30 ticks ago |
| `max_coarsen_factor` | **4** | a coarsening multiplies the size by 4 at most (`--rechunk_max_coarsen`) |
| `min_gain_bytes`, `min_gain_frac` | 8 MB, 15% | data-side gain thresholds (`--rechunk_min_gain_mb`) |
| `coarsen_gain_multiple` | 3 | a coarsening judged on data must gain 3 times the threshold |
| `coarsen_min_meta_gain_bytes` | 1 MB | minimum metadata-side gain (`--rechunk_coarsen_min_meta_mb`) |
| `coarsen_min_meta_rate` | 250 MB/s | metadata gain per second of estimated rebuild time (`--rechunk_coarsen_min_meta_rate`) |
| `coarsen_trust_ratio` | 0.5 | learning: a coarsening that returned less than half of its forecast blocks subsequent ones |
| `dry_run` | `true` | apply nothing (the benchmark sets it to `false`; `--rechunk_dry_run` keeps it) |
| `max_backoff_ticks` | 8 | an array whose verdict is a settled "no move" (already optimal, gain below the threshold) is analysed again after 2, 4, then up to 8 ticks; any other verdict brings it back to every tick (`--rechunk_backoff_max`, 0 or 1 disables) |
| `advisor_grid_bits` | 2 | the advisor's candidate sizes between the powers of two, see §2 (`--rechunk_grid_bits`) |
| `trace_array` | empty | the per-array traces (`churn` line of `CHUNK_LOG=rechunk=debug`, advisor table of `CHUNK_LOG=advisor=debug`) for this array only; empty: every array (`--rechunk_trace_array`) |
| `force_size`, `force_at`, `force_toggle`, `force_alt` | 0, 0, off, 64 | tests: re-chunk every array to `force_size` from iteration `force_at`, whatever the advisor says; `force_toggle` alternates with `force_alt` at every tick; ignored under `dry_run` (`--force_rechunk`, `--force_rechunk_at`, `--force_rechunk_toggle`, `--force_rechunk_alt`) |

A coarsening is accepted if **either** of two branches passes: the
**metadata** branch (metadata gain above its floor, and enough throughput given
the cost estimated by `rechunk_cost_ms()`), or the **data** branch (total gain above the
multiplied threshold). Since this "gain per cost" criterion was introduced, `min_gain_bytes` is no longer
enough to block coarsenings: to measure the cost of the analyses alone, use
`dry_run` (`--rechunk_dry_run`).

Learning measures the gain of a coarsening **on unchanged data**: at the next
tick, the row of the old size in the table (finer rows) gives the memory
the array would have had without the rechunk, on its current data. A plain before/after
comparison conflated the rechunk with how the data evolved over the period.

**Why a factor of 4.** Measured on `zero_any` with all arrays handed to the decider:

| factor | rechunks | end memory | gain on unchanged data / forecast |
|---|---|---|---|
| 2 | 44 | 6,729-6,737 MB | 3,655 / 3,693 MB (99%) |
| **4** | **33** | **6,539-6,542 MB** | 3,885 / 3,934 MB (98.8%) |
| 8 | 20 | 6,721-6,724 MB | (not measurable: the old size drops out of the table) |

The limit of 2 dated back to two large bad jumps measured before the
September 2026 fixes (skewed `VmRSS` measurement, leak of `zero_any` rows, folding by copy).
At 4, the old size stays within the two finer levels of the table, which keeps the
measurement on unchanged data and the ability to go back.

## 4. The rebuild: `rechunk_to()`

`internal/array_chunk_rechunk_inline.h` (the refill: `internal/array_chunk_rechunk_refill.h`). The steps, with their names in the
`CHUNK_LOG=rechunk=debug` trace:

1. **prologue**: at the old geometry, flush the array's deferred writes, then
   compress its pending candidates before removing them from the lists;
2. **tmp create**: build the new storage, at the new size;
3. **refill**: fill it in parallel (schedule `guided,16`).
   A new chunk whose sources are all at the first value is skipped. A new
   chunk whose sources were all compressed is **folded** right away. For
   **`zero_any`**, if all its sources are at the **same** second constant, that constant is
   **installed directly**, with no buffer and no copy (copying followed by folding left
   up to 640 MB of touched pages per array);
4. **flush+swap**: swap identities between the old and the new storage;
5. **tmp teardown**: destroy the old storage;
6. **old-pool drain**: drain the pools of the old size;
7. **slab sweep**: hand the slabs that have become empty back to the value arena, still
   resident: later rechunks and writes reuse them without a page fault.
   `CHUNK_RECHUNK_SWEEP_ADVISE=1` returns their pages to the system instead
   ([developer_settings.md](developer_settings.md)).

`rechunk_to()` refuses, with a warning, a call inside a parallel region or an invalid size (neither
a power of two nor a multiple of 64, or too large). If its tables cannot be allocated it throws
`std::bad_alloc` and the array keeps its elements and its chunk size; `RechunkDecider` then gives
the rechunk up with a warning ([api.md](api.md), section 3).

Every variant frees each old chunk as soon as it has been copied (`release_buffer()`: the
buffer back to the pool, the chunk to the first constant; a chunk at a second constant
points at shared data and is left alone) and, with the fast allocator under threads,
rebuilds **in slices** (16 at most, fewer for a small array; `BitArray`, bit-packed, keeps one
pass). Between slices, the pools of the old size are drained and the emptied slabs recycled for the
next slice, including in the **shared pool** when the old storage lives there: without this, the old
storage's memory stayed allocated until the end of the rebuild (on `rechunk_validation`, rebuild
peak 78 → 22 MB). Measured on `zero` at 64 threads: peak of +6.9 GB in one pass, +1.7 GB with 16
slices. On `zero_or_value` (x86-64, 2 threads, 10^8 elements, 1,000 iterations, three runs each,
November 2026) the run's peak goes from 1,772 to 1,724 MB: a rechunk of a storage that has its own
slabs adds 0 to 60 MB instead of 65 to 196 MB. An array's first rechunk still starts from the shared
pool (lazy affinity, section 5), whose slabs do not empty; the eager mode did no better there (peak
1,732 MB). `zero_any`'s peak, on this benchmark, is the initialisation's: its rechunks materialise
little.

## 5. Per-array allocators (affinity)

An array whose metadata exceeds 16 MiB (`CHUNK_ALLOC_AFFINITY_MIN_BYTES`) can
have its **own set of allocators** (an affinity key), per rank and per size. Its
buffers then share no slab with any other array: when it is rebuilt or
destroyed, its slabs empty completely and go back to the value arena, where later allocations
reuse them.

The price: one partly used slab per (rank, array, size) triple. With the 1 MiB slabs of the
former sixteen-page floor (64 KiB pages), this was ~780 MiB over the 16 arrays of the benchmark at
64 threads; the slabs are 256 KiB there now, a quarter of that.

Hence two modes, fixed per variant:

| mode | when an array gets its key | default for | why |
|---|---|---|---|
| **lazy** | at its first rechunk | `zero_or_value`, `zero_any` | they are mostly made of metadata: a start without per-array sets uses exactly as much as the static build (`zero_any`: 11,590 MB after initialisation, against 12,435 MB in eager mode) |
| **eager** | at its creation | `zero` | `zero` is mostly made of data, and its slice-by-slice rebuild only returns memory progressively if the old storage has its own slabs. In lazy mode, the first rechunk starts from shared slabs, which mix the blocks of several arrays and do not empty: +6.0 GB on top of 39.3 GB. `zero` peak: 41.2 GB in eager mode, 45.6 GB in lazy mode, for the same end memory |

The choice was measured against the other mode (Milan, `shrink_bench` int64 dyn, 64 threads,
three runs each, October 2026): `zero` in lazy mode costs +9.8% in time, +14.6% at the peak and
+11.8% at the end; `zero_any` in eager mode +7.4% at the peak; `zero_or_value` is the same either
way.

## 6. What must disappear with the old storage

A rechunk builds the new storage under a **new array identifier**
(`array_id`) and destroys the old one. Everything indexed by the old identifier must be
**freed**, not just emptied. Two leaks of this kind were fixed in September 2026:

- **`zero_any`**: the per-chunk metadata rows (constant type, 1 byte; second
  value, `sizeof(T)` bytes by default) were emptied by `clear()`, which keeps the capacity. On the
  benchmark with the 15 rechunked arrays: 10,276 → 6,730 MB at the end of the run;
- **all three variants**: the "in compression list" flag (1 byte per chunk)
  was never freed. `zero_any` −0.52 GB, `zero` −0.75 GB.

In addition, the **compression pass trigger threshold** and the **pool
budget**, computed from the total number of chunks, are now also recomputed when
a storage is destroyed, and no longer only when it is created. No measurable effect on time, but the thresholds
match the actual geometry again.

## 7. Results

Memory (GB) on `shrink_bench`, 64 threads, all arrays handed to the decider (the
benchmark default; `--advise_five` goes back to the five historical arrays):

| variant | static 64 (end) | dynamic without advisor (end) | **dynamic with advisor (end)** | static 256 (end) |
|---|---|---|---|---|
| `zero_any` | 12.7 | 12.7 | **6.0** | 7.3 |
| `zero_or_value` | 21.4 | 21.4 | **16.3** | 17.3 |
| `zero` | 43.6 | 44.6 | **40.3** | 40.2 |

Time cost of the advisor, measured on **the same binary** (averages over 3 rounds):

| dynamic `zero_or_value` | time | cost |
|---|---|---|
| without advisor (`--advisor_period 0`) | 8.38 s | — |
| analyses only (`--rechunk_dry_run`) | 9.07 s | +0.69 s |
| analyses and rechunks (30) | 11.43 s | +2.36 s |

For `zero_any`, the cost of the rechunks (33) ranges from 1 to 3.5 s depending on the measurement series. For
`zero_or_value`, the intervals that follow the rechunks are as fast as those before: the cost
is limited to the rebuilds.

## 8. Known limitations

- **`zero` after its rechunk: no longer slower than the size it lands on.** Dynamic `zero`
  used to run 1.5 to 2 times slower per iteration than static 1,024 after switching to 1,024,
  blamed on the state the rebuild left behind. The advisor's analyses at every tick were most of
  it (October 2026, inti, aarch64, LLVM, 64 threads: +22% -> +7% with `max_backoff_ticks`).
  Measured again at full size in November 2026 (inti, 72 threads, GCC, `OMP_PROC_BIND=true`,
  `--mode perf --iter_max 4000`, best of 3, `diag_zero_rechunk_slowdown.py`), against static
  1,024 over the same iterations:

  | dynamic `zero` | time / iteration | resident memory |
  |---|---|---|
  | no advisor (stays at 64, no rechunk) | 1.03 | 1.10 |
  | forced to 1,024 at iteration 1,700 (`--force_rechunk 1024 --force_rechunk_at 1700`) | **1.03** | 1.04 |
  | the advisor's choice (768, last rechunk at iteration 1,700) | 1.05 | 1.03 |

  A rechunk to 1,024 costs nothing beyond the 3% of the dynamic build itself, rechunk or not.
  No sign of a bad state either: no block freed by a rank that does not own its slab
  (`parked_foreign` 0), same IPC (4.4) and same share of the samples in the OpenMP barrier
  (about 14%) as the static run. What is left is the advisor's choice: it picks 768, at which
  `arr3`, `arr4` and `arr5` churn (99, 72 and 68 materialisations per iteration, about 430
  buffers freed per iteration against 5 for static), `arr4` and `arr5` keep densifying (+9 to
  +10% resident materialised chunks after the rechunk), and 768 holds no less memory than
  1,024 would: see the next item. Not explained: the 4% of resident memory a dynamic build
  forced to 1,024 holds above static 1,024.
- **The model is static.** The advisor bases its judgement on the current state of the chunks, not on
  future writes. A workload that writes heavily into constant regions can make a coarsening
  regrettable: this is the role of learning (`coarsen_trust_ratio`) and of the anti-reversal
  rule. On this benchmark at full size (see the previous item), the advisor settles `zero` at 768
  on arrays that keep densifying: about 2% per iteration and no memory gained against 1,024, the
  materialisations showing in the `churn` line of `CHUNK_LOG=rechunk=debug`.
- **Boolean arrays in the benchmark**: `array_bool` and `array_bool_bits` stay at their birth
  geometry unless `--advise_bool` hands them to the decider, so that the two bool containers
  are compared as they are. The rechunk of `Array<bool>` is checked by `rechunk_validation`
  (`bool-grow`, `bool-shrink`, `bool-uneven`, `bool-sliced`, every variant), that of
  `BitArray` by `bits_container_validation` (`zero_or_value` at dyn).
- **The peak is not always the starting geometry's**: a dynamic run that starts from 64 has
  the memory of static 64 after its initialisation; its rechunks then give memory back (the
  resident memory goes down) or slow its growth. The run's peak is the starting geometry's
  only when it comes at the initialisation; where the memory grows during the run, the peak
  stays below. Measured with `top` and `smaps_rollup` (x86-64, 8 threads, `shrink_bench`
  `--multiply 10 --iter_max 1000 --advisor_period 2`, against the same binary with
  `--rechunk_dry_run`, November 2026): `zero_any` goes down from 481 to 303 MiB after its
  rechunks and ends at 238 MiB instead of 545, its peak being the initialisation's (582 MiB);
  `zero_or_value` peaks at 1,342 MiB instead of 1,523, `zero` at 2,531 MiB instead of 2,736.
