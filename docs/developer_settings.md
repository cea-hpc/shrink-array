# Developer settings

> French version: [reglages_developpeur_fr.md](reglages_developpeur_fr.md).

> Status: November 2026. The switches for the library's developers: tuning of the decider and of
> the allocators, traces, forced rechunks, the benchmark, compilation macros, debugging and build
> options, the build scripts. They are **development tools**: not covered by the versioning policy
> of [CHANGELOG.md](../CHANGELOG.md), they can change or disappear in any release. What a user of
> the library sets is in [environment_variables.md](environment_variables.md).
>
> Unless stated otherwise, a variable is read only once, and `0` or an empty value is the same as
> leaving it unset -- except for `NO_IO`, `COMPRESS`, `BLK_HUGE` and `CHUNK_VALIDATION_CHILD`, on as soon
> as they are defined (even at `0`), and for the variables whose row says what `0` does. A variable
> that is not read is ignored without any message: when in doubt, check with
> ``grep -rn '"NAME"' chunk fast_allocators examples``.
>
> **Removal dates.** A switch that keeps an old behaviour, or a choice no build tests, carries a
> removal date in its row; at that date it goes, with its code path, unless a measurement written
> down here justifies keeping it. A new switch of that kind gets its date when it is added.

***

## 1. Tuning of the rebuild and the allocators

The decider's thresholds (`RechunkPolicy`) are not environment variables: a program sets the
fields, and `shrink_bench` exposes them as options (§4). See
[adaptive_rechunk.md](adaptive_rechunk.md) §3.

| variable | default | effect |
|---|---|---|
| `CHUNK_RECLAIM_THREADS` | 1 | threads issuing a sweep's `madvise` calls; `0`: the backend's team size (`max_threads()`). On Milan (64 threads), `0` is 3.5% faster for `zero_or_value` and the same for the other variants; it stays at 1 until it is measured on Grace, where 288 threads would issue them |
| `CHUNK_SECOND_VALUE_ID_LIMIT` | unset | test hook: lowers the number of identifiers of `zero_any`'s second-value registry (the region's capacity otherwise), and sizes the value table to match, so that a harness reaches the registry's limit with a few values (`second_value_registry_validation`, `second_value_reclaim_validation`); can only lower it |
| `CHUNK_RECHUNK_SWEEP_ADVISE` | unset | dynamic geometry: a re-chunk hands the empty slabs of the old geometry back to the kernel (`madvise`) instead of keeping them resident in the value arena for the next allocations. Off by default: on Turin, 128 threads, zero_or_value int64 dyn `--multiply 10`, the advice cost ~89 M page faults for ~336 GiB per run (one TLB shootdown per run of slabs, then one fault and kernel zeroing per page reused) |
| `CHUNK_DEFERRED_POOL_KB` | 64 | slab size of the deferred-write pools, in KiB (the operation slabs are never given back: larger means fewer allocator calls but more resident memory) |
| `CHUNK_PMP_JOIN_US` | 5000 | std backend with the library's teams on TBB (`shrink_array::tbb::use_tbb_for_library_teams()`): how long a team waits for its TBB tasks to start, in microseconds; the tasks started by then make the team (one thread, the caller, at worst), a later one returns at once; `0`: no wait. 5 ms rather than 200 us: a late task is otherwise taken and dropped by a TBB worker during the program's next region (144 threads: 79.5 s -> 50.9 s on the TBB bench) |
| `CHUNK_PMP_SPIN_US` | 1000 | std backend: how long a thread waiting at a team's barrier, at its end or for the next team spins before it sleeps, in microseconds (OpenMP's blocktime); `0`: sleep at once. Spinning: at 160 threads the re-chunk's slice-boundary drain went from 2.45 s to the order of the OpenMP build's 0.24 s |

`python/ab_settings_campaign.py` measures such a setting against the defaults (computation
time, peak and end memory) on `zero`, `zero_any` and `zero_or_value` at dyn, three runs per
point, interleaved; run it inside a job allocation (`--help` lists the points), and again with
the same `--out` to resume an interrupted campaign. Its first campaign (Milan, October 2026)
settled the allocator settings formerly read here: the affinity mode per variant, the
partial reclaim of the slabs in use, the reuse budget, and no sweep after the compression
passes (CHANGELOG.md, Removed).

## 2. Traces and diagnostics

The traces are messages in the library's log, chosen by `CHUNK_LOG` (see
[environment_variables.md](environment_variables.md)). The variables of the former traces
(`CHUNK_RECHUNK_TRACE`, `CHUNK_RECHUNK_TRACE_SLICES`, `CHUNK_RECHUNK_MEMTRACE`,
`CHUNK_RECHUNK_TRACE_MEM`, `CHUNK_AFFINITY_TRACE`, `CHUNK_RECYCLE_TRACE`, `FAST_ALLOC_TRACE`) and
of the former reports (`CHUNK_ARENA_REPORT`, `CHUNK_LEDGER_REPORT`, `CHUNK_OMPT_STATS`,
`CHUNK_CST2_PROBE`) are no longer read. A report is switched on by the level of
its channel, then written in full; a bare level (`CHUNK_LOG=info`) switches them all on, and the
arena's and OMPT's counters with them, which cost a little time.

| setting | what it prints |
|---|---|
| `CHUNK_LOG=rechunk=info` | the decider's moves (``decide <array>: re-chunk S=.. -> S'=.. ... [APPLIED]``, or `[dry-run] would re-chunk`), the time each one took (`done`) or that it was not done, the forced rechunks, and the arrays whose coarsening is disabled after a gain below the forecast (`learn`) |
| `CHUNK_LOG=rechunk=debug` (formerly `CHUNK_RECHUNK_TRACE`, and `CHUNK_RECHUNK_CHURN` for the churn) | in addition, the verdicts that wait, for each rechunk the duration of the phases and of the slices, and at each pass, per array analysed, the materialisations since the previous pass and an estimate of the transient cost they imply (`churn` line); for zero_any (and pattern), a `teardown split` line divides each rechunk's `tmp teardown` phase into its steps (flush, candidates, terminal sweep, park region, registry release, metadata tables, key drain, registry erase, `chunk_list_` unmap, rest) |
| `CHUNK_LOG=rechunk=trace` (formerly `CHUNK_RECHUNK_TRACE_SLICES`) | in addition, memory at each slice of the `zero` rebuild |
| `CHUNK_LOG=memory=info` (formerly `CHUNK_RECHUNK_MEMTRACE`) | at each advisor pass: exact memory, including the resident part of the buffer arena |
| `CHUNK_LOG=memory=debug` (formerly `CHUNK_RECHUNK_TRACE_MEM`) | in addition, the memory side of the rechunk trace: exact memory at each step (`rss` line), occupancy of the new geometry, chunks folded, refused and installed directly, allocator census. Costly (seconds per run at tens of GB): hence a channel separate from the timings |
| `CHUNK_LOG=advisor=info` | check builds: at an array's destruction, the chunk size that would have used the least memory, when it saves at least 10 % |
| `CHUNK_LOG=advisor=debug` (formerly `CHUNK_ADVISOR_TABLE`) | in addition, the full advisor table of each array analysed, at each pass |
| `CHUNK_LOG=affinity=debug` (formerly `CHUNK_AFFINITY_TRACE`) | each per-array set of allocators created (key, size, budget) |
| `CHUNK_LOG=compress=info` | every build: at an array's destruction, its compression census (and `zero_any`'s number of second values); the uniform chunks `zero_any`'s `compress()` found that no write had queued. Check builds, in addition: the blocks left to compress after the final flush, and `zero_any`'s constant blocks never queued; what `compress()` found that no write had queued (zero_or_value::Array, zero_any::Array); `compress=debug` adds zero_or_value::Array's per-chunk detail and, under OpenMP, a `dekker:` line per phase (its share in `membarrier()`, the form of the next one) |
| `CHUNK_LOG=arena=info` (formerly `CHUNK_ARENA_REPORT`) | the summary of the buffer arena at each drain point (slabs handed out, given back to the system; its `partial` line, the free pages given back from the slabs still in use; its `freepath` lines, counted only at this level) |
| `CHUNK_LOG=recycle=debug` / `recycle=trace` (formerly `CHUNK_RECYCLE_TRACE`) | check builds: the foreign blocks the deferred-write pool drops, on a doubling schedule / one line per block |
| `CHUNK_LOG=ledger=info` (formerly `CHUNK_LEDGER_REPORT`) | the report of the block registry (builds with the registry), at exit |
| `CHUNK_LOG=ompt=info` (formerly `CHUNK_OMPT_STATS`) | statistics of the synchronisation regions (OMPT builds), at exit |
| `CHUNK_LOG=compress=info` in `shrink_bench` (formerly `CHUNK_CST2_PROBE`) | `zero_any`: in addition, the report of the second-value registry at each advisor pass (`gc_mark_report()`) |
| `CHUNK_SECOND_VALUE_RECLAIM` | `zero_any`, `N`: every N iterations, frees the second values no chunk uses any more (`reclaim_second_values()`) and prints how many, then each type's identifiers in use against the capacity, free, reclaims and refusals (`second_value_stats()`) (benchmark, any build) |
| `ALLOC_TOKEN_REPORT` | `CHUNK_SANITIZER=token` builds always print, on exit, the allocations per token (the 40 largest); this sets how many: `0` none, `N` the N largest, `all` every token |
| `CHUNK_LOG=alloc=info` | one line when the library starts with the fast allocator, with its affinity threshold |
| `CHUNK_LOG=alloc=trace` (formerly `FAST_ALLOC_TRACE`) | one `munmap` line per emptied slab that a pool's reserve does not keep and that is freed |

The per-array traces (the `churn` line, the advisor table) cover every array the decider
analyses; `RechunkPolicy::trace_array` (`shrink_bench --rechunk_trace_array <name>`) restricts them
to one, as the former `=name` values of `CHUNK_RECHUNK_CHURN` and `CHUNK_ADVISOR_TABLE` did.

## 3. Forced rechunks (tests)

`RechunkPolicy::force_size` and its companions; in `shrink_bench`, the options:

| option | effect |
|---|---|
| `--force_rechunk <size>` | forces a rechunk to this size, even if the decider would not do it |
| `--force_rechunk_at <iteration>` | delays this forced rechunk until this iteration |
| `--force_rechunk_toggle` | rechunk at each pass, alternating with `--force_rechunk_alt <size>` (64 by default) |

## 4. The `shrink_bench` benchmark

| variable or option | effect |
|---|---|
| `--mode check\|perf` | `check` (default): small arrays, compared with the reference files of the vector baseline; `perf`: large arrays, timed |
| `--multiply <x>`, `--divisor <x>` | the arrays' and the intervals' sizes multiplied, divided by this real (1) |
| `--iter_max <n>` | number of iterations in `perf` mode (2000); `check` mode always runs 33 |
| `--checksum_only` | the vector baseline writes the checksums of its reference only, not the data: a run then passes or fails on the checksum alone |
| `--write_trace`, `--read_trace` | write the place of the first difference from the reference to a file; go straight to the place a previous run wrote |
| `--test_stl`, `--test_prealloc` | in addition, checks of the arrays' STL interface; of `alloc_chunk()` before a loop over a part of an array |
| `--advisor_period <n>` | period of the advisor passes, in iterations (default `max(10, iter_max / 20)`; 0 disables it) |
| `--advise_five` | only the five historical arrays are handed to the decider, and `array_mask` in a `zero_or_value` build (default: all arrays except `array_bool` and `array_bool_bits`, and `array_mask` in the other builds) |
| `--advise_bool` | `array_bool` and `array_bool_bits` are handed to the decider too (default: they stay at their birth geometry, so that the two bool containers are compared as they are) |
| `--rechunk_dry_run` | the decider analyses and logs, but applies no rechunk (`RechunkPolicy::dry_run`) |
| `--rechunk_max_coarsen <n>` | maximum factor of a coarsening (`max_coarsen_factor`, 4; 1 = no limit) |
| `--rechunk_min_gain_mb <x>` | absolute threshold for the data-side gain, in MB (`min_gain_bytes`, 8; 0 removes it) |
| `--rechunk_grid_bits <n>` | the advisor's candidate sizes between the powers of two: the multiples of 64 whose C / 64 has at most this many significant bits (`advisor_grid_bits`, 2: 192, 384, 768...; 3: 320, 448, 640 too; 1: powers of two only). See [adaptive_rechunk.md](adaptive_rechunk.md) §2 |
| `--rechunk_coarsen_min_meta_mb <x>` | minimum metadata gain of a coarsening, in MB (`coarsen_min_meta_gain_bytes`, 1; 0 removes it) |
| `--rechunk_coarsen_min_meta_rate <x>` | minimum metadata gain per second of estimated rebuild time, in MB/s (`coarsen_min_meta_rate`, 250; 0 removes it) |
| `--rechunk_backoff_max <n>` | longest back-off of a settled array, in passes (`max_backoff_ticks`, 8; 0 or 1 disables it) |
| `--rechunk_trace_array <name>` | the decider's per-array traces (`churn` line of `CHUNK_LOG=rechunk=debug`, advisor table of `CHUNK_LOG=advisor=debug`) for this array only (`trace_array`; default: every array) |
| `SHRINK_BENCH_EXACT_RSS` | `1`: all memory lines are exact (expensive) |
| `SHRINK_BENCH_RSS_SAMPLE_MS` | sampling period of the exact peak, in ms (disabled by default) |
| `CHUNK_BENCH_MEM_PERIOD` | period of the memory line, in iterations |
| `CHUNK_BENCH_KSUM_PERIOD` | period of the checksum line, in iterations |
| `SHRINK_BENCH_AUDIT_FREQ` | period of the compression audit (verification builds) |
| `CHUNK_BENCH_ULONG_BANDS` | number of distinct second values of the `unsigned long` array (4,096; 0 = no limit) |
| `CHUNK_BENCH_COMPRESS_ONLY` | zero_any builds: `0` builds `array_temp` without its `CompressOnly` list (plain zero_any, the same data), to compare the second values it registers (1) |
| `CHUNK_MALLOC_ARENAS` | number of glibc `malloc` arenas (0 = unchanged) |
| `SHRINK_BENCH_MALLOC_TRIM` | `1`: `malloc_trim` at each memory line, and not only at the checkpoints ("after init", "end"); distorts the curve and costs time in the timed loop |
| `SHRINK_BENCH_KEEP_POOLS` | `1`: no `trim_reuse_pools` at the checkpoints (the parked buffers, and with the fast allocator the emptied slabs, stay resident) |
| `BENCH_SCHED_BLOCK` | size of the scheduling blocks of the benchmark phases (64; 0 = contiguous slices) |
| `BENCH_RANK_TIMING` | `1`: every bench backend (OpenMP, std, TBB) times every region per rank (per virtual rank under TBB) and prints at exit, per call site, the split of the threads' time into busy / imbalance / launch / tail, and the serial time between regions (stderr, `[rank-timing]` lines). Under TBB the end of the phase (`finalize_parallel_phase`) is timed apart; elsewhere it falls in the tail where the library sees the regions (OMPT, `CHUNK_PHASES=auto` or `between` with libgomp), else in the serial time (the bench's own calls, between regions) |
| `BENCH_TBB_PARALLEL_PHASE` | `1`: TBB bench only. The bench's arena opens one oneTBB parallel phase for the whole run (`task_arena::start_parallel_phase()`, a oneTBB 2022.x preview, `TBB_PREVIEW_PARALLEL_PHASE` set by CMake). It only changes oneTBB's leave policy: a worker out of work may then stay in the arena, spinning, for 1 ms at most -- which it already may except on hybrid CPUs (P- and E-cores), where TBB makes it leave at once by default. Useful there only; no effect measured on a 72-thread AArch64 node. A line on stderr says whether it is on; ignored, and said so, with a oneTBB without the preview |
| `BENCH_TBB_LINGER_US` | `<us>`: TBB bench only. How long a region's task, its rank done, waits (spinning) for the other ranks before returning to TBB, so the worker stays in the arena past TBB's 1 ms when the ranks are imbalanced, for the finalize's team and the next region. It waits only once every rank has started, never longer than the budget. `0` (default): it returns at once |
| `BENCH_TBB_PIN` | On by default, `0` turns it off. TBB bench only, Linux. The TBB counterpart of `OMP_PROC_BIND=close`: a thread entering the bench's arena (the main thread included) is pinned to the CPU of its slot, slot `s` to the `s`-th CPU of the process's affinity mask at the arena's creation (cgroup, `taskset`), so that with the static partitioner rank `k` runs on the same core region after region. Leaving the arena, a thread gets the CPUs of the arena's slots (the first `max_concurrency()` of the mask), not every CPU of the process: the main thread's serial code between regions stays on the arena's socket. Unpinned, on a GH200 node at 256 threads, the bench took 50-70 s against 14 s pinned. Set `0` on a machine the run shares: a pinned thread cannot flee a busy core and the team waits for it at every join (15-30x slower beside a 3-job build, 14 threads). A line on stderr gives the CPUs used; ignored, and said so, elsewhere than on Linux |
| `BENCH_TBB_FINALIZE_INSIDE` | `1`: TBB bench only. Once every rank of a region is done, the first task to see it runs `finalize_parallel_phase()` itself, and the region's other tasks serve the library's teams (they take the team's join at once) instead of TBB tasks being enqueued and waited for -- 0.19 ms + 0.33 ms per finalize on a 72-thread AArch64 node with the tasks enqueued one by one (`BENCH_TBB_TEAM_LOOP`), for 0.19 ms of work. Only when no task of the region returned to TBB before (otherwise the finalize runs after the tasks, as without it); waits up to `BENCH_TBB_LINGER_US` (20 ms when unset) for the ranks. A line on stderr says it is on |
| `BENCH_TBB_TEAM_LOOP` | `1`: TBB bench only, for A/B under `BENCH_RANK_TIMING`. The bench's team launcher enqueues a library team's tasks one after the other, instead of the library's launch tree (`shrink_array::tbb::internal::enqueue_team_tree()`, fan-out 8). Unset or `0`: the tree. One line on stderr when it is on |
| `NO_IO`, `COMPRESS` | equivalents of `--no_io` and `--compress`; on as soon as they are defined, even at `0` |
| `--no_mask`, `--mask_scale <x>` | without `array_mask`; or its size, `x × sz` (default 1/32) |
| `--no_conn`, `--conn_scale <x>` | without `array_conn`, the mesh connectivity (`pattern::Array` in the `zero_or_value` and `zero_any` builds); or its size, about `x × sz` in whole rows (default 1/32) |
| `--no_struct` | without the arrays of structures (`Point3`, `Cell`) |

## 5. Compilation macros

Tuning values for which the headers give a default, and test hooks. The variant and geometry macros,
and how the shared options reach the headers, are in
[environment_variables.md](environment_variables.md) §3.

The build does not pass these macros to the programs: give a macro the same value to every
translation unit of a program, and to every shared object that includes the headers. The
link check (`chunk/internal/link_check.h`) refuses a program whose value differs from the
library's for the macros it lists; `CHUNK_DYN_MAX_SIZE`, `CHUNK_ALLOC_AFFINITY_MIN_BYTES`,
`CHUNK_NO_LEDGER` and `CHUNK_NO_FREE_GUARD` are not among them. Two values of `CHUNK_DYN_MAX_SIZE`,
which sizes the shared constant buffers, define inline entities differently: a compressed chunk
can then be read past its buffer.

| macro | effect |
|---|---|
| `CHUNK_DYN_MAX_SIZE=<n>` | dynamic geometry: largest chunk size a rechunk can reach, a power of two (4096); sizes the shared buffers of the constant values, `const_buffer_size × sizeof(T)` per distinct second value |
| `CHUNK_SECOND_VALUE_MAX_IDS=<n>`, `CHUNK_SECOND_VALUE_REGION_BYTES=<n>` | `zero_any` (and `pattern`): the second-value registry's capacity per element type, `4 << 20` identifiers and `2 << 30` bytes of region (64 bytes per identifier; the smaller bound wins), address space only until used. Past it a new second value is refused and its chunk stays materialised; the run-time warning names these macros. Header defaults (`second_value_registry.h`), not recorded in the generated options header (`build_options.h.in`): define the same value for the library and for every program that uses it (`CMAKE_CXX_FLAGS` of both builds) |
| `CHUNK_ALLOC_AFFINITY_MIN_BYTES=<bytes>` | metadata threshold above which an array can have its own allocators (16 MiB; 0 = never) |
| `CHUNK_COMPRESS_MAX_YIELDS=<n>` | how long a parked compressor waits before giving up its pass (10,000 *yields*; 0: give up at the first writer seen). See [synchronisation_dekker.md](synchronisation_dekker.md) |
| `CHUNK_WRITE_WAIT_MAX_YIELDS=<n>` | how long a writer facing a compressor waits before deferring its write (64 *yields*) |
| `CHUNK_READ_RECLAIM_SLOTS=<n>` | number of reader threads alive at once that are tracked individually by the buffer reclamation (1,024) |
| `CHUNK_STATS_MAX_THR=<n>` | number of ranks of the `CHUNK_STATS` counters (1,024) |
| `CHUNK_READ_DEP_ORDER=1` | **experimental**, AArch64 only, off under TSan: a pure read loads the chunk's `values` pointer relaxed, ordered with the element load by their address dependency instead of an acquire (`chunk_config::read_dep_order`, config.h). Under evaluation on Grace (`access_cost`): pass it in `CMAKE_CXX_FLAGS` of a build of its own |
| `CHUNK_TEST_READ_DELAY_EVERY=<n>`, `CHUNK_TEST_READ_DELAY_US=<µs>` | test hook: one read in N by a thread that requested it waits (50 µs), to widen the reader / reclamation window (`read_reclaim_validation`) |
| `CHUNK_TEST_PASS_DELAY_EVERY=<n>`, `CHUNK_TEST_PASS_DELAY_US=<µs>` | test hook: a delay (200 µs) in one compression pass in N |
| `CHUNK_LOG_MAX_LEVEL=<n>` | highest log level compiled in, from 0 (fatal) to 5 (trace, the default); the messages above it are removed from the build |
| `CHUNK_NO_LEDGER` | no block registry (`pool_ledger.h`), whatever the build; wins over `CHUNK_FORCE_LEDGER` |
| `CHUNK_NO_FREE_GUARD` | without the search for blocks parked twice, before the teardown frees them |
| `CHUNK_DIRTY_WORD_ALIGN=<bytes>` | alignment, hence size, of a word of the per-chunk dirty bitset (64 on aarch64, 128 elsewhere) |
| `CHUNK_SECOND_VALUE_LOOKUP_LOG2=<n>` | `zero_any`: log2 of the initial number of slots of the index from a second value to its buffer, per element type (18) |
| `CHUNK_MOTIF_REGION_BYTES=<n>`, `CHUNK_MOTIF_SEGMENT_BYTES=<n>` | `pattern`: address space reserved for the motifs, per element type (1 GiB), and the segment of it a chunk size owns (64 MiB) |
| `CHUNK_GCOV_DUMP` | coverage builds (`--coverage`): the fatal report writes the gcov counters before `abort()`, so the paths the death tests take are counted; set by the nightly coverage job |

The macros that set a layout, a table shared by every file or the allocation must have the same
value in the library and in the program: `CHUNK_DIRTY_WORD_ALIGN`, `CHUNK_READ_RECLAIM_SLOTS`,
`CHUNK_STATS_MAX_THR`, `CHUNK_SECOND_VALUE_REGION_BYTES`, `CHUNK_SECOND_VALUE_MAX_IDS`,
`CHUNK_SECOND_VALUE_LOOKUP_LOG2`, `CHUNK_MOTIF_REGION_BYTES`, `CHUNK_MOTIF_SEGMENT_BYTES`,
`FAST_ALLOC_STD_ALLOC`, `FAST_ALLOC_SIMD_SZ`, and ThreadSanitizer or
AddressSanitizer. A program built otherwise does not link, and the undefined symbol names the
setting (`chunk/internal/link_check.h`). Their defaults are in `internal/abi_settings.h` of chunk
and of fast_allocators.

The thresholds of `zero_any`'s compression passes are constants of `zero_any_chunk_def.h`.

## 6. CMake options

The options of [environment_variables.md](environment_variables.md) §2 are not repeated.

| option | default | effect |
|---|---|---|
| `CHUNK_DEFAULT_SIZE` | empty | the static size behind the library targets without a size (`chunk_zero_any`, ...) and used by several examples; empty: the first of `CHUNK_STATIC_SIZES` |
| `CHUNK_WITH_TBB` | `OFF` | std and serial builds: also build `tbb_validation`, and in a std build the TBB bench; needs oneTBB, which the library itself does not link |
| `CHUNK_WRITE_MARKING` | `ON` | `OFF`, prototype, with `CHUNK_PHASES=between` and without OMPT only: the writes queue nothing, a pass scans every chunk that has a buffer |
| `CHUNK_CHECK_JOBS`, `CHUNK_CHECK_EXCLUDE` | 4, empty | the `check` target: its number of tests at a time (`ctest -j`), and the tests it leaves out (`ctest -E`) |
| `CHUNK_DEVICE_CORE_CHECK` | `OFF` | build `device_core_validation`, which compares the code shared with a CUDA device with the host's; needs a CUDA compiler |
| `SHRINK_BENCH_DYN_SIZE` | 64 | starting size of the `_dyn` targets |
| `SHRINK_BENCH_INT64` | `OFF` | targets with 64-bit indices (`_int64`) |
| `SHRINK_BENCH_INT64_SIZES` | 1024 | with `SHRINK_BENCH_INT64`: the static chunk sizes that get an `_int64` twin, a subset of `CHUNK_STATIC_SIZES` (the `_dyn` targets always get one) |
| `SHRINK_INTEL_LIBM` | `ON` | x86-64: link Intel's libm if it is found |
| `CHUNK_INTEL_LIBM_DIR`, `CHUNK_INTEL_ICPX`, `CHUNK_INTEL_ICPX_GLOB` | empty, empty, `$CHUNK_INTEL_ICPX_GLOB` | where `SHRINK_INTEL_LIBM` finds the libm: its directory; else (after `$CMPLR_ROOT/lib` and the `icpx` of the `PATH`) an `icpx`, or a pattern of which the newest match is taken |
| `SHRINK_ARM_LIBM` | `OFF` | aarch64: link ArmPL's `libamath` (no gain measured on Grace) |
| `CHUNK_ARMPL_LIBM_DIR` | empty | the directory where `SHRINK_ARM_LIBM` finds `libamath.so`; empty: that of the armpl module |
| `ARMPL_ROOT` | `$ARMPL_ROOT`, else `$ARMPL_DIR` | Clang on aarch64: the ArmPL installation whose vector functions the fast-math targets of the examples use |
| `CHUNK_ICPX_O0_WORKAROUND` | `OFF` | workaround for an icpx internal error on three files |
| `CHUNK_MM_PROTECT` | `OFF` | the first-value buffer in a read-only mapping of its own (`mmap` + `mprotect`) instead of a constant array. Every build already stops with a segmentation fault on a write into a compressed chunk (`arr(i) = v`): the first-value and `bool` buffers are constant, the second-value blocks of `zero_or_value` read-only mappings, the second-value region of `zero_any` inaccessible |
| `CHUNK_LIB_UNITY` | `ON` | each variant archive (`chunk_zero_any_256`, ...) compiled as a single unit (unity build, 4 to 6 times less compilation); a file that has its own compile options stays separate |
| `SHRINK_BENCH_PRINT_MEM` | `ON` | `shrink_bench` prints its memory lines (after init, every freq_mem_report iterations, after a compression); `OFF` to time a run without the RSS reads behind them |
| `SHRINK_BENCH_ZSTD` | `ON` | `shrink_bench` compresses the reference files it writes with `--compress` (the oracles of `bench_and_test.py`) with zstd when libzstd is found, `.zst`; without libzstd, or `OFF`, with bzip2, `.bz2`, about 150 times slower to write. Either build reads both |
| `SHRINK_BENCH_UNITY` | `ON` | each `shrink_bench` executable compiled as a single unit (unity build, 3.5 to 4 times less compilation); `OFF` to compare timings with earlier campaigns, since inlining across benchmark files can change them; `SHRINK_BENCH_UNITY_BATCH` files per unit (0 = all) |
| `CHUNK_DEBUG_INFO` | `auto` | debug information of the optimised builds: `full` (`-g`), `lines` (`-g1`: function names and line tables, enough for perf and gdb backtraces, not the locals), `none`; `auto`: `full` with `CHUNK_CHECK_OPTIM` and no sanitizer, or with the `token` sanitizer; `lines` otherwise, the address, thread and undefined sanitizers included, `CHUNK_CHECK_OPTIM` or not (their reports need only the line tables). The machine code is the same; `lines` compiles 20 to 27 % faster with 40 % less peak memory. Debug builds always get `-g` |
| `CHUNK_VALIDATION_UNITY` | `ON` | the validation harnesses grouped into one executable per variant and geometry (unity build); `OFF`: one executable per harness |
| `CHUNK_VALIDATION_UNITY_BATCH` | 16 | with `CHUNK_VALIDATION_UNITY`: harnesses per translation unit of such an executable; 0: all those of a group in one unit (the longest unit then sets the build time, about 190 s with gcc 16). A smaller value (3) lowers the compiler's memory peak further on a machine with little memory |
| `CHUNK_BUILD_VALIDATION` | depends on the build | compile the harnesses of `examples/validation`, and with them the test hooks (`CHUNK_TEST_HOOKS`); by default `ON` in Debug, with `CHUNK_CHECK_OPTIM` or a sanitizer, `OFF` elsewhere (not cached: follows the current configuration) |
| `FAST_ALLOC_CHECK_LISTS` | `OFF` | stronger debug level for the slab lists: in Debug, full check of the list at each insertion and removal (slow); an ordinary Debug build keeps the light checks |
| `CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT` | `OFF` | default of the "aggressive" compression, a run-time switch: `CHUNK_AGGRESSIVE_COMPRESSION=1` (or `0`) sets it for a run. The pass between two phases is skipped, and all compression happens during the parallel regions, at unpredictable times. Slower, but it exercises the concurrent paths: a validation mode, which no longer needs a build of its own |
| `CHUNK_FORCE_LEDGER` | `OFF` | keeps the block registry (`pool_ledger.h`) active in threaded builds (OpenMP or std), where it is off by default: its global mutex serialises every allocation and free. Detects double frees and illegal returns to the reserve |
| `CHUNK_DEFERRED_DRAIN_THRESHOLD` | empty (4,096) | threshold at which a rank flushes its own queue |
| `CHUNK_FORCE_DEFER_EVERY` | 0 | one write in N through the deferred path, across the whole tree (validation; 32 threads at most). The writes of the sequential code too, which no pass ever defers: `ctest` runs the harnesses that check what this postpones with the hook off (`_validation_no_forced_defer`, `examples/validation/CMakeLists.txt`) |
| `CHUNK_VALIDATION_STRESS` | `OFF` | registers the `stress` tests (`ctest -L stress`): every harness with thread counts at each count of `CHUNK_VALIDATION_STRESS_THREADS`, and at 8 threads with forced deferrals and forced give-ups of `start()` ([contributing.md](contributing.md), section 2) |
| `CHUNK_VALIDATION_STRESS_THREADS` | `32;64` | the thread counts of the `stress` tests; on a big node, its core count |
| `CHUNK_DEBUG` | depends on the build | the library's debug checks; `ON` with `CMAKE_BUILD_TYPE=Debug` (not cached: follows the current configuration), and in the Debug configuration of a multi-config generator |
| `CHUNK_OPTIMISTIC_READS` | `ON` | pure reads re-checked against the reclaim epoch instead of announced (`read_reclaim.h`); in effect on x86-64 and AArch64 with the fast allocator, outside ThreadSanitizer only. `OFF`: every pure read announces itself |
| `CHUNK_POOL_NO_REUSE` | `OFF` | deferred-op pools without free list: every block a real `new` / `delete` (ASan, TSan) |
| `CHUNK_DO_CHECK` | `OFF` | every written value checked for NaN |
| `CHUNK_RECHUNK_LEDGERTRACE` | `OFF` | trace every block-registry transition |
| `CHUNK_RING_LOG_DEBUG`, `CHUNK_RING_LOG_OP` | `OFF` | debug ring log of every event (heavy); of the op-lifecycle events only (light) |
| `CHUNK_GLIBCXX_ASSERTIONS` | `OFF` | libstdc++ assertions (`_GLIBCXX_ASSERTIONS`) in the library and its consumers |
| `CHUNK_UBSAN` | `OFF` | UndefinedBehaviorSanitizer (to pair with ASan, not with TSan) |
| `CHUNK_ALIGN_CHECK` | `OFF` | abort if a slab block is misaligned for its type |
| `CHUNK_NO_IPA_ICF` | `OFF` | disables `-fipa-icf` (otherwise GCC merges identical functions, which scrambles call stacks) |
| `CHUNK_WARNINGS`, `CHUNK_WERROR` | `ON`, `OFF` | `-Wall -Wextra` on all builds; warnings as errors in Debug |
| `CHUNK_HEAVY_JOB_POOL` | empty | Ninja job pool for the executables compiled as a single unit (limits compilation memory) |
| `CHUNK_X86_MARCH` | `native` | GCC, Clang on x86-64: `-march=` of the optimised builds; a fixed level gives a binary independent of the machine (`x86-64-v3` in the nightly's ASan job, `native` faults there on Zen 5) |
| `CHUNK_NATIVE_TUNING` | ON (OFF in a project that consumes the library: add_subdirectory, FetchContent) | OFF: no target flag from the project at all (`-march=`/`-mcpu=native`, `-tp=host`, `-xHost`): the target is the caller's. The Spack recipe sets it OFF, so that the spec's `target=` is the one compiled for; the project's flag came after the wrapper's and won |
| `CHUNK_USE_LIBCXX` | `OFF` | Clang builds: `ON` for libc++ (`-stdlib=libc++`) instead of the compiler's default standard library, libstdc++ on Linux. A `-stdlib=` already in `CMAKE_CXX_FLAGS` (a parent project's, under `add_subdirectory` / FetchContent) is kept as it is. Not for AppleClang |
| `CHUNK_GCC_TOOLCHAIN_DIR` | `$CHUNK_GCC_TOOLCHAIN_DIR` (set by `scripts/site_env.sh`), else empty | Clang builds: the GCC installation whose libstdc++ and runtime clang uses (`--gcc-toolchain=`); empty: the driver's own choice. A path without `lib/gcc` (no GCC installation there) is ignored, with a warning; so is the variable when `CMAKE_CXX_FLAGS` already holds a `--gcc-toolchain=` |
| `CHUNK_USE_CCACHE` | `AUTO` | compile through ccache (>= 4.8): `AUTO` (when it is found, on `PATH` or with `-DCCACHE_EXECUTABLE=...`), `ON` (an error otherwise), `OFF`. The cache is split by host CPU, so `-march=native` objects never cross nodes; a `CMAKE_CXX_COMPILER_LAUNCHER` already given is kept |
| `CHUNK_COMPILE_PIPE` | `OFF` | pass `-pipe` to gcc / clang: the assembly goes to the assembler through a pipe instead of a file in `TMPDIR`. For cluster nodes whose `/tmp` is a tmpfs charged to the job, where the assembler can die of a SIGBUS on a large unit's file; `scripts/compile_all_gnu.sh` turns it on |
| `CHUNK_PGO`, `CHUNK_PGO_DIR` | `OFF`, `<build dir>/pgo-profile` | profile-guided optimisation of the C++ code, two passes in the same build dir: `GENERATE` instruments (GCC, Clang, IntelLLVM), the executables run write their profiles into `CHUNK_PGO_DIR`, `USE` recompiles with them (Clang: merged by `llvm-profdata` at configure time). `compile_all.sh --pgo=generate|use` sets it |
| `CHUNK_PGO_UPDATE` | `single` | with `CHUNK_PGO=GENERATE`: how the instrumented code updates its counters (`-fprofile-update=`, GCC and Clang). `single`: plain increments, a few lost when threads hit a counter at once, which does not move the branch proportions PGO reads. `atomic` / `prefer-atomic`: exact, but every hot branch is an atomic on a line all the threads write -- on Turin, a 16-thread training run took minutes to fill its arrays instead of a second or two |
| `CHUNK_USE_MOLD` | `AUTO` | link with mold: `AUTO` (when it is found and the build supports it), `ON` (an error otherwise), `OFF` |
| `CHUNK_VEC_REPORT` | `OFF` | fast-math targets of the examples: the compiler reports the loops it did not vectorise |
| `CHUNK_MODULES` | `OFF` | the `shrink_array` C++ module, experimental (CMake 4.2 or 4.3, Ninja, GCC 16, `import std`): the `chunk_<variant>_module` targets, installed as `shrink_array::<variant>_module`, the `module_api_<variant>` tests; `getting_started`, `bool_arrays`, `advisor_demo`, `mdspan_tiles`, `simple_array` and `vectorisation_demo` then import it instead of including the headers |
| `GETTING_STARTED_LIB`, `BOOL_ARRAYS_LIB` | `shrink_array::zero_any`, `shrink_array::zero_or_value` | `examples/getting_started` and `examples/bool_arrays` built on their own, against an installed library: the library target they link; with `-DCHUNK_MODULES=ON`, `GETTING_STARTED_MODULE` and `BOOL_ARRAYS_MODULE` (`shrink_array::zero_any_module`, `shrink_array::zero_or_value_module`): the module they import |
| `CHUNK_USE_GPERF`, `CHUNK_ENABLE_IWYU` | `OFF` | gperftools profiling; include-what-you-use during compilation |
| `CHUNK_ONEAPI_XHOST`, `CHUNK_ONEAPI_NO_INTEL_LIBS`, `CHUNK_ONEAPI_FAST_FP` | `OFF` | icpx: Intel-only binary (`-xHost`); no Intel runtime library; keep `-fp-model=fast` |

For clang builds on x86-64, `CHUNK_LIBMVEC_LINKS` (in the cache, computed at
configure time) tells whether the glibc vector library provides the math
functions of the benchmarks; otherwise, their loops stay scalar (glibc < 2.35).

## 7. The build scripts

`scripts/compile_all.sh` configures and builds the whole matrix (GNU, LLVM, oneAPI, AOCC,
NVHPC, sanitizers); it delegates the GNU builds to `scripts/compile_all_gnu.sh`, passing it
the common options. `--help` gives the full list.

| option | effect |
|---|---|
| `--dryrun` | print the commands without running them |
| `--build` | without reconfiguring (rebuild only) |
| `--fresh-cache` | delete the `CMakeCache.txt` of each selected build before configuring |
| `--debug-only` | only the Debug builds |
| `--only=<c>`, `--no-<c>` | a single compiler, or without it (`gnu`, `oneapi`, `nvhpc`, `llvm`, `aocc`, `acfl`; `oneapi` and `aocc` on x86-64 only, `acfl` on ARM only) |
| `--list-targets`, `--list-execs`, `--list` | list the configurations `--target` accepts (configured here or not, x86-64 or ARM only), the targets `--exec` accepts in each configured build directory, or both; nothing is built. They honour `--target=<glob>` and `--exec=<glob>` |
| `--with-nvhpc` | add NVHPC, disabled by default (about 1 h 30 per build on x86, with no gain) |
| `--no-sanitizers` | without the LLVM sanitizer builds |
| `--with-ledger` | add `cmake-build-omp-gnu-debug-ledger` (OpenMP Debug with `CHUNK_FORCE_LEDGER=ON`), disabled by default; a `--target` that selects it also builds it |
| `--with-token-sanitizer` | add `cmake-build-omp-llvm-debug-std-alloc-token-sanitizer` (`CHUNK_SANITIZER=token`), disabled by default; a `--target` that selects it also builds it; `--no-sanitizers` skips it |
| `--std=<n>` | C++ standard of the gnu configurations, 20, 23 or 26 (`CHUNK_CXX_STANDARD=<n>` does the same); by default each configuration has its own. At 26 only the gnu builds are made |
| `--target=<glob>` | only the configurations whose name matches (`omp-llvm`, a quoted shell glob, or a comma-separated list of them); a pattern that matches nothing is an error |
| `--exec=<glob>` | only the matching Ninja targets in each build (`shrink_bench_omp_zero_256`, or a quoted shell glob: ``'shrink_bench_*_zero_256'`` matches it regardless of the backend), or a comma-separated list of them |
| `--jobs=<n>` | number of configurations compiled at the same time (4 by default); the core budget is shared between them (a jobserver with ninja 1.13 or later, see below) |
| `--tmp[=<dir>]` | copy the sources (tracked and untracked files, not the ignored ones) to `<dir>/src` and build in `<dir>/build` (`${TMPDIR:-/tmp}/shrink-array-$USER` by default), without ccache; GCC's `cc1plus` and `cc1` are copied to `<dir>/compiler`, whose pages the kernel cannot drop when the memory is full (`CHUNK_TMP_COMPILER=off`: not copied); the logs are copied back to `$CHUNK_BUILD_ROOT/logs`. Refused when `<dir>` is a link, belongs to another user or is writable by others, and with less than `CHUNK_TMP_MIN_GB` (200 by default, 0: no check) GB free; a full run takes about 170 GB on x86. A tmpfs takes memory: remove `<dir>` when done |
| `--no-ccache` | configure every build with `CHUNK_USE_CCACHE=OFF` (`CHUNK_CCACHE=off` does the same): a full run mostly misses the cache |
| `--lto` | link-time optimisation (`CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`) on the optimised builds, not on the Debug, sanitizer or nvhpc ones; forwarded to `compile_all_gnu.sh`. The setting stays in each build dir's cache: give an LTO run its own `CHUNK_BUILD_ROOT` to keep the non-LTO builds for comparison |
| `--pgo=<pass>` | profile-guided optimisation in two passes on the same build dirs (the optimised builds, as `--lto`): `generate` instruments them; run their executables (a shrink_bench run with `--iter_max 200` is enough, an instrumented run is several times slower in parallel), which write the profiles into `<build dir>/pgo-profile`; `use` recompiles with them (`CHUNK_PGO`). Give these runs their own `CHUNK_BUILD_ROOT` too |
| `--no-hardening` | without `CHUNK_GLIBCXX_ASSERTIONS` or `CHUNK_UBSAN` on the Debug and sanitizer builds |
| `--llvm-cs=<n>` | add an LLVM build with `CHUNK_SIZE=n` |
| `--pool=<id>` | share the configurations with the other runs given the same `<id>` (one batch job per node, `shrink_gui`'s "Nodes" field): each builds those it claims first; `<id>` is a name under `$CHUNK_BUILD_ROOT/.pools/` or a directory all the nodes share |

What `--lto` and `--pgo` were worth, December 2026: std-llvm builds of one revision,
shrink_bench `--mode perf` on zero_int64_1024, best compute time, std and TBB backends.
On Turin (`--multiply 3`, 64 to 320 threads), PGO took 2 to 13 % off nearly every point
(one std point 9 % slower) with the same peak memory; LTO left std unchanged, made TBB 32 to
48 % slower and raised the peak memory by 2.5 %. On GH200 (64 to 288 threads, one run each,
the PGO run on another node), LTO made std 5 to 12 % slower from 128 threads and TBB up to
14 % faster; PGO moved the points between -12 % and +15 %, in no consistent direction. Neither
is on by default: LTO costs memory, and what PGO gives depends on the machine and needs a
training run.

Where the compilers come from, beside the modules the script loads: `CHUNK_LLVM_ROOT=<dir>`
for the llvm builds (`<dir>/bin/clang++`, LLVM's release tarball extracted, e.g. where the llvm
module has no OpenMP runtime); on ARM, `CHUNK_ACFL_ROOT=<prefix>` for the acfl family
(`spack location -i acfl`; else `armclang++` in `PATH`, the newest `$CCCWORKDIR/opt/*/acfl-*`,
an acfl module). oneTBB for the std builds' TBB targets: `TBBROOT`, `CHUNK_TBB_DIR`, or
the first one built for the node's architecture under `$CCCWORKDIR` (`tbb-<arch>`, `tbb/<arch>`,
`tbb`), `~/opt` (`tbb*`, `oneTBB*`) or `/opt` (`tbb*`); `CHUNK_WITH_TBB=0` leaves
them out, `CHUNK_TBB_TSAN_DIR` is the oneTBB built with TSan of the std TSan build. Without
modules, `CHUNK_GXX=<g++>` and `CHUNK_CLANGXX=<clang++>` name the gnu and llvm compilers.
`CHUNK_SITE=cea` or `local` replaces the detection of the site, `CHUNK_NO_MOLD=1` skips the script's
search for mold, and an empty `INT64_OPT=` leaves out the 64-bit-index bench targets.

`compile_all_gnu.sh` also accepts `--no-ipa-icf` (`CHUNK_NO_IPA_ICF=ON`). The compilation
memory per job is set by `CHUNK_MEM_PER_JOB_MB` (3,072 MB by default), and for the sanitizer
builds by `CHUNK_MEM_PER_JOB_MB_SANITIZER` (twice that) and `CHUNK_MEM_PER_JOB_MB_TSAN` (1.5
times, the ThreadSanitizer ones: gcc 16 peaks at 4.1 GB under TSan, 5.4 GB under ASan and UBSan,
on the heaviest shrink_bench unity file).

The compile jobs of the configurations built at the same time come from one budget, the cores
or what the memory holds. With ninja 1.13 or later (the ninja a build dir is configured with,
its `CMAKE_MAKE_PROGRAM`), the scripts share it through a GNU make jobserver: a configuration
that ends leaves its cores to the ones still running, and the last one finishes on the whole
node. The sanitizer builds take part too: when the memory is what limits the run, their compile
jobs weigh `CHUNK_MEM_PER_JOB_MB_SANITIZER / CHUNK_MEM_PER_JOB_MB` tokens each (`CHUNK_MEM_PER_JOB_MB_TSAN` for
ThreadSanitizer), rounded up to a quarter of a token (3/2 tokens for 4,608 MB against 3,072),
and `scripts/jobserver_broker.sh` gives their ninja a pool of its own, one token of it for that
many of the run's (3 of the run's for 2 of its own at 3/2). With an older ninja each
configuration keeps the share it was given at its start (`cores / --jobs`), and the last ones finish on that share alone. The scripts take the newest
ninja of `PATH` that runs on the node, ahead of the module's (a `~/.local/bin/ninja` 1.13 rather
than the module's 1.11), and when it is 1.13 or later they set `CHUNK_NINJA` to it.
`CHUNK_NINJA=<ninja>` configures the build dirs with that ninja (each dir that changes ninja
rebuilds in full once: the two versions do not read each other's `.ninja_log`); set by hand, it
wins (``CHUNK_NINJA=<the module's ninja>`` keeps the old one). `CHUNK_JOBSERVER=off` keeps the
fixed shares.

These budgets are the worst case of each kind of build, and most files need far less. When the
memory is what limits the run, `scripts/memory_gate.py` admits the compilers by the memory that is
really free: each one takes one token whatever its build, runs if its expected peak fits in the
free memory next to what the running ones still have to grow, and else waits stopped (`SIGSTOP`)
until there is room. The expected peak is the one measured when the same object was last compiled
(`.compile_peaks.json` in the build root), or in a build of the same compiler, type and sanitizer,
or for another variant of the same target; a file nothing is known of costs its budget. So the
number of compilers rises as the files get compiled, and is higher from the start in the next
runs. The run ends with a `[MEM]` line: the most compilers at once, and the lowest free memory.
`CHUNK_MEM_RESERVE_MB` is what it leaves free (5 % of the memory, between 1 and 8 GB);
`CHUNK_MEM_GATE=off` goes back to the budgets alone, as without `python3`.
With pages of 64 KB (AArch64) the kernel's count of a process's memory falls short by up to 2 x cores
pages for each core, so the gate counts the pages themselves (`smaps_rollup`, once per second for
each compiler) and keeps those peaks under names of their own (`aarch64:<build>`).
Under Slurm the job's own memory limit counts too, and it can be far below the node's: ask for all of it
(`-M 3027`, MB per core, on `gh200-bxi`, whose default is 1,600).
The gate holds for each running compiler all it is still expected to grow, as if all of them reached
their peak at once. `CHUNK_MEM_GATE_GROWTH=50` (percent, 10 to 100, default 100) holds half of it:
more compilers at once, at the risk of compilers killed for lack of memory. Under 100 the default
reserve is a tenth of the memory, at most 64 GB, and the youngest compilers are stopped when the
free memory falls under half of it.

The std threading backend (`CHUNK_THREADS=std`) has its own builds: `std-gnu`, `std-gnu-check`
and a ThreadSanitizer one from `compile_all_gnu.sh`, `std-llvm`, `std-llvm-check`, a
ThreadSanitizer one, `std-oneapi`, `std-nvhpc`, `std-aocc` and `std-acfl` from
`compile_all.sh`. They lengthen the compilation (``--target='omp-*'``
leaves them out, ``--target='std-*'`` builds only them). Their bench executables say so in their
name, `shrink_bench_std_*` (`shrink_bench_omp_*` in the OpenMP builds, `shrink_bench_serial_*`
in the serial ones): none of them uses OpenMP. The TBB bench (`shrink_bench_tbb_*`) and
`tbb_validation` need oneTBB in those builds: the scripts add `CHUNK_WITH_TBB=ON` when `TBBROOT`
is set (by oneAPI's environment script or `spack load intel-oneapi-tbb`) or when `CHUNK_WITH_TBB=1`, and say
so at the start; `CHUNK_WITH_TBB=0` leaves TBB out. The ThreadSanitizer std builds take TBB
only from `CHUNK_TBB_TSAN_DIR`, the CMake package directory of a oneTBB built with TSan.

Two gnu builds cover the other values of `CHUNK_PHASES`, with a few bench executables each:
`omp-gnu-region-end` (`between`) and `omp-gnu-automatic-phases` (`auto`).
`omp-gnu-debug-region-end` is the first of them in Debug.

## 8. Variables of the tools and of the tests

Read by the Python tools, the check scripts and a few harnesses, not by the library.

| variable | default | effect |
|---|---|---|
| `CHUNK_BUILD_ROOT` | depends on the tool | where the `cmake-build-<target>` directories are: default of `--build-root` in `bench_and_test.py` (unset: the current directory), `multi_launch_stress.py` (unset: the repository, with `--builds`) and `thread_speedup.py` (unset: `$CCCWORKDIR/shrink-array` if it exists, else the repository); `compile_all.sh` takes its builds there (unset: `$CCCWORKDIR/shrink-array`, else the repository, by `scripts/site_env.sh`). `shrink_gui` exports it in the scripts it submits |
| `CHUNK_BENCH_EVENTS` | unset | file the campaigns append their events to, one JSON record per line (default of `--events-file`); `shrink_gui` sets it and follows the file |
| `CHUNK_POOL_REF_WAIT` | 21,600 | `--pool` campaigns: seconds a job waits for the reference another job generates, before skipping what needs it |
| `CHUNK_POOL_DEAD` | 900 | `--pool` campaigns: seconds without a sign of life (one a minute) after which a job is held dead, and its reference no longer waited for |
| `CHUNK_POOL_BEAT` | 60 | `--pool` campaigns: seconds between two signs of life of a job; keep it well below `CHUNK_POOL_DEAD` |
| `CHUNK_POOL_POLL` | 2 | `--pool` campaigns: seconds between two looks at what the other jobs did |
| `CATCH_CRASH_EXE` | unset | default of `--exe` in `python/catch_crash.py` |
| `CLANG_FORMAT` | unset | the clang-format binary `scripts/check_format.py` runs, before `clang-format-23` and `clang-format` on the PATH (version 23 is required). `ctest` sets it to the one CMake found |
| `FK_SECONDS` | 2 | duration, in seconds, of the stress of `zero_or_value_foreign_key_validation` |
| `READ_RECLAIM_SECONDS`, `READ_RECLAIM_POLLUTE` | 2, 4 | `read_reclaim_validation`: its duration, in seconds; the chunks filled for each buffer given back, so that it is reused |
| `READ_RECLAIM_DELAY_US`, `READ_RECLAIM_PASS_DELAY_US` | 50, 200 | `read_reclaim_validation`: the delays of its test hooks in a read and in a compression pass, in microseconds |
| `BLK_HUGE` | unset | set: `blk_allocator_validation` also allocates its blocks past 2 GiB and 4 GiB (skipped otherwise) |
| `CHUNK_TEST_FORCE_DEFER_EVERY`, `CHUNK_TEST_START_GIVEUP_EVERY` | unset | read by the validation driver (`validation_driver.cpp`), in the builds with the test hooks: one write in N through the deferred path, one compression `start()` in N given up as if its writer window never opened. 0 turns the hook off, in a `CHUNK_FORCE_DEFER_EVERY` build too. Set by the `stress` tests; a harness that sets a hook itself overrides them |
| `CHUNK_VALIDATION_CHILD` | unset | set by a harness on the child processes it runs to watch them fail: the child disables its core dump. Not to be set by hand |
