# Measuring memory and time without fooling yourself

> French version: [mesures_performance_fr.md](mesures_performance_fr.md).

> Status: end of September 2026. This document gathers what the September 2026 campaigns on
> Grace (aarch64, 64 KiB pages, RHEL 9.6, 64 threads) taught us, often the hard way:
> several conclusions had to be withdrawn because the measuring instrument was lying.

***

## 1. Memory

### 1.1 `VmRSS` is wrong with several threads

`VmRSS` (`/proc/self/status`), `/proc/self/statm` and `ru_maxrss` (`getrusage`) read the
kernel's resident memory counters. These counters are kept **per thread**, and only folded
into the process total from time to time. With 64 threads taking page
faults, the total lags behind. Measured on `shrink_bench_omp_zero_any_dyn`:

| point | `VmRSS` | exact (`smaps_rollup`) | lag |
|---|---|---|---|
| initialisation | 9,576 MiB | 11,675 MiB | 2,099 MiB |
| start of steady state | 11,820 MiB | 12,436 MiB | 616 MiB |
| end of run | 11,870 MiB | 13,442 MiB | 1,571 MiB |

`VmRSS` had stayed at ~11.8 GiB for the whole run, while the process grew by one
gigabyte: we had wrongly concluded that the rechunks gained nothing.

### 1.2 The exact measurement: `smaps_rollup`

`/proc/self/smaps_rollup` walks the page tables at the time of the read: it is exact.
But its cost grows with resident memory (~10 to 20 ms for a 13 GB process): keep it
for checkpoints, never on a hot periodic path (the 200 reads that
the benchmark's timed loop used to make cost it 1 to 2 s).

In the library: `shrink_array::exact_rss_kib()` (`internal/exact_rss.h`). In the benchmark:

- the "Memory consumption **after init**" and "**end**" lines are exact;
- the periodic lines reread `statm` (lagging, but free), except with
  `SHRINK_BENCH_EXACT_RSS=1`;
- the "peak" is the maximum of `ru_maxrss` and of the exact reads;
  `SHRINK_BENCH_RSS_SAMPLE_MS=<ms>` adds background sampling;
- the memory traces (`CHUNK_LOG=memory=info` / `memory=debug`) read the exact value.

### 1.3 Locating memory

| question | tool |
|---|---|
| how much in chunk buffers, how much elsewhere? | `CHUNK_LOG=memory=info`: at each advisor tick, the exact memory, including the resident part of the buffer arena (`mincore`) |
| what are the slabs doing? | `CHUNK_LOG=warn,rechunk=info,arena=info` (slabs handed out, returned to the system) |
| which area of the address space is growing? | two `pmap -x <pid>` at two points in time, compared area by area |
| what does each rechunk return? | `CHUNK_LOG=memory=debug`: `rss` line (memory at each step, `end-entry`) |

A trap: the "materialised" counter of the stats build is a difference of counters
(allocated − freed). It is only correct if every free is counted, which was not the
case for frees without compression (rechunk, destruction) until the end of September 2026: we
had seen 12,982 MB "materialised" in a 12,012 MB process.

**Memory measurements, on the other hand, are reproducible**: from one run to the next and from one build to
the next, to within a megabyte. A single run is enough.

## 2. Time

### 2.1 Three sources of noise, much larger than the effects being sought

- **Bimodality, set at start-up.** Over ten identical runs without the advisor, seven at
  6.4-6.8 s and three at 7.7-8.0 s (+18%). `perf stat`: same frequency (3.26 GHz), same number
  of instructions, same last-level cache misses, but an IPC of 3.45 instead of
  3.95 and +10 points of cycles stalled on memory. Each memory access costs more,
  probably depending on the physical layout of the pages received at start-up. `zero_or_value` has an even
  more pronounced slow mode (~+40%, runs at 16 s instead of 11).
- **Drift between time windows.** The same binary, with no recompilation at all: 10.75 to
  11.53 s in one window, 9.49 to 10.08 s an hour later.
- **The gap between two builds of the same code.** Same commit, same options, no local
  change: one build at 10.5 s, another at 9.7 s, consistently. Probably the
  layout of the code in memory (alignment of the hot loops).

An **A/A test** (the same code, twice, alternating) gives the measure of the noise: on the
dynamic benchmarks at 64 threads, ~10% spread between extremes.

### 2.2 The rule

**Only compare times on the same binary**, changing the behaviour through an
environment variable, **alternating** the modes within the same time window, over **at
least three rounds**, and comparing the **averages**. Only keep a difference clearly
above 10%.

Comparing two builds (even on the same day, with the same options) is not reliable below
±10-15%. When it is unavoidable (measuring a code change), build both
in fresh directories with the same configuration, alternate, and be wary.

### 2.3 The switches made for this

| compare… | switch |
|---|---|
| without advisor / analyses only / with rechunks | `--advisor_period 0` / `--rechunk_dry_run` / nothing |
| maximum size of a coarsening step | `--rechunk_max_coarsen <n>` |

The full list is in [developer_settings.md](developer_settings.md).
The decider's settings are `shrink_bench` options (the library does not read them from any variable).
Beware: `--rechunk_min_gain_mb 1000000` no longer blocks coarsenings since the
"gain per cost" criterion was introduced; use `--rechunk_dry_run`.

### 2.4 What a threaded read costs

Measured on Grace (GCC 16, `-mcpu=native`, `access_cost_zero_any_256`, 2²⁷ elements, three
alternated rounds), by rebuilding the same tree four times with, in turn, the read section
removed (`ReadSection`, read_reclaim_inline.h: two release stores of the thread's sequence
and a compiler fence), the read gate removed (`sync_chunk`: an acquire load of the chunk's
dirty-bitset word), both, or neither. Removing them is only safe in such a measurement: these
read cases run no write and no compression pass alongside the reads. Array median, ns per
element:

| threads | case | all | no section | no gate | neither |
|---|---|---|---|---|---|
| 1 | read-varied | 2.172 | 0.934 | 2.169 | 0.639 |
| 1 | read-constant | 2.166 | 0.914 | 2.165 | 0.627 |
| 1 | read-second | 2.192 | 1.244 | 2.185 | 0.931 |
| 1 | read-random | 27.161 | 20.743 | 20.568 | 14.368 |
| 1 | read-bulk | 0.663 | 0.653 | 0.655 | 0.664 |
| 64 | read-varied | 0.035 | 0.020 | 0.035 | 0.019 |
| 64 | read-constant | 0.036 | 0.015 | 0.035 | 0.010 |
| 64 | read-second | 0.036 | 0.021 | 0.036 | 0.014 |
| 64 | read-random | 0.481 | 0.391 | 0.382 | 0.297 |
| 64 | read-bulk | 0.019 | 0.020 | 0.019 | 0.020 |

- **Sequential reads, one element at a time** (`operator[]`): the section is about half of
  the time (57% at 1 thread). The gate costs nothing while the section is there, and 0.3 ns
  once it is gone: the two costs do not add up. Most likely the compiler: a fence and two
  atomic stores per element keep it from vectorising or unrolling the loop. At 64 threads,
  read-varied without the section is already bound by memory bandwidth.
- **read-bulk** (`for_each_value`) is at the cost of "neither": it already amortises both.
  **Hot loops: `for_each_value` or the iterators, not `operator[]` element by element.**
- **Random reads**: the two costs add up, about a quarter of the time each. They are what
  the correctness rests on (the acquire of the dirty bit, the release order of the section's
  exit): nothing cheap to remove, and any change goes through formal/reader_reclaim.c first.
- **What came of it**: the read section is now optimistic on x86-64 and AArch64 (no store, no
  fence: a dependent re-check of an epoch, `CHUNK_OPTIMISTIC_READS`), and the dirty bit is read
  relaxed, its acquire fence taken out of line when it is set. Grace, against the announce, 1 and
  72 threads: element reads gcc -27 to -37 %, llvm -41 to -54 %; read-bulk, rmw and write within
  noise; read-random gcc +1 to 2 % (the re-check's dependent load after the miss), llvm +5 to
  6 % (zero, zero_or_value) and +1 % (zero_any): clang's dependency-ordered entry also makes the
  element's address wait for the epoch.
  With the acquire entry llvm's random reads are 1 to 8 % faster than the announce, but its
  element reads lose their gain (`chunk_config::optimistic_dep_entry`).
- **The memory orders are already the cheapest ones**: GCC 16 emits ldapr (RCpc) for the
  acquire loads of the read path; its ldar (seq_cst loads) are all in the compression, flush
  and end-of-phase paths.

### 2.5 libgomp's wait policy past 128 threads

Under libgomp's default wait policy, a thread waiting at a barrier or between two
regions spins a while, then sleeps in the kernel. Waking a team of 256 threads
spread over GH200's 4 sockets at every region costs more than the work:
`shrink_bench` `zero_any@dyn` (int64, gcc 16.1), compute time:

| threads | default | `OMP_WAIT_POLICY=active` | `passive` |
|---|---|---|---|
| 128 | 6.9 s | 6.5 s | 9.9 s |
| 256 | 11.2 s | 6.75 s | 16.2 s |

`GOMP_SPINCOUNT=10000000` gives the same as `active`; zero_or_value the same
picture (12.4 -> 7.6 s at 256). In the profile, the default spent ~20 % in
`gomp_team_barrier_wait_end` and ~15 % of threads idle between regions. The
library cannot choose for the program (libgomp reads its environment when it
loads), so a scaling measurement passes **`OMP_WAIT_POLICY=active`**: the
Python runners (`numa_launch.pinned_env`, `thread_speedup.py`) set it unless
the environment names another. The cost: every waiting thread keeps its core
busy -- a run sharing its cores (a build beside it) wants `passive`.

### 2.6 What each `CHUNK_PHASES` costs with GCC

`shrink_bench --mode perf`, chunks of 256, Turin (2 x 160 Zen 5 cores), GCC 16.1, threads bound close,
`OMP_WAIT_POLICY=active`; December 2026, medians of 3 to 6 runs. The modes are those of
[getting_started.md](getting_started.md), section 5.

Memory, in GB, at 32 threads: the peak of the whole run (`ru_maxrss`), then the resident memory
after the initial fill and at the end.

| variant | mode | peak | after the fill | at the end |
|---|---|---|---|---|
| `zero_any` | `manual` | 5.1 | 2.2 | 5.0 |
| | `auto` | 5.1 | 2.2 | 5.1 |
| | `between` | **45.1** | 3.0 | 5.8 |
| `zero_or_value` | `manual` | 23.3 | 18.5 | 22.8 |
| | `auto` | 23.3 | 18.5 | 22.8 |
| | `between` | **43.9** | 19.6 | 24.3 |
| `zero` | `manual` | 49.4 | 42.6 | 48.2 |
| | `auto` | 49.4 | 42.6 | 48.1 |
| | `between` | 49.5 | 42.6 | 48.2 |

Time, in seconds: the compute loop, then the whole program.

| variant | mode | compute, 32 threads | whole, 32 | compute, 160 threads | whole, 160 |
|---|---|---|---|---|---|
| `zero_any` | `manual` | 16.2 | 21.4 | 5.9 | 7.8 |
| | `auto` | 16.0 | 21.1 | 6.1 | 8.1 |
| | `between` | 13.1 | 19.2 | 5.2 | 10.0 |
| `zero_or_value` | `manual` | 15.6 | 21.9 | 5.9 | 10.0 |
| | `auto` | 15.6 | 22.0 | 5.8 | 10.0 |
| | `between` | 12.0 | 20.5 | 4.6 | 19.1 |
| `zero` | `manual` | 12.4 | 18.1 | 4.6 | 8.2 |
| | `auto` | 12.5 | 18.1 | 4.6 | 7.9 |
| | `between` | 9.0 | 13.6 | 3.6 | 7.2 |

`auto` costs what `manual` costs. `between` computes faster, but the benchmark fills every array in
ONE region, which holds them uncompressed until it ends: that is most of the peak. The same fill in
several regions, `zero_any` at 32 threads:

| regions of the fill | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| peak with `between`, GB | 45.2 | 19.0 | 13.0 | 13.0 |

What remains is two other regions of the benchmark, not split here: the fill of the struct arrays
(8 GB written at once), then a reset that rewrites 167 million elements of most arrays in one region.
In `between` the peak follows what the largest region writes, about 60 to 90 bytes per element here;
the length of that reset is random, and other seeds gave 11 to 45 GB. `manual` stayed at 5 GB or less.

## 3. Recipes

**The cost of the advisor on the same binary** (three rounds, averages):

```
rm -f /tmp/modes.txt
for r in 1 2 3; do
  for mode in no_advisor dry_run normal; do
    case $mode in
      no_advisor) opt="--advisor_period 0" ;;
      dry_run)    opt="--rechunk_dry_run" ;;
      normal)     opt="" ;;
    esac
    t=$(OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active $BIN --mode perf --no_io $opt 2>/dev/null \
        | grep -oE "Elapsed time computation : [0-9.]+" | awk '{print $NF}')
    echo "$mode $t" >> /tmp/modes.txt
  done
done
awk '{ s[$1] += $2; n[$1]++ } END { for (k in s) printf "%-26s %.2f s\n", k, s[k] / n[k] }' /tmp/modes.txt
```

**The duration of each interval between two advisor ticks**, to see whether a
slowdown comes from the rechunks or from what follows them:

```
tick_times() {
  env "$@" CHUNK_LOG=warn,memory=info,rechunk=info OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active \
    $BIN --mode perf --no_io 2>&1 >/dev/null \
  | while read -r l; do
      case "$l" in
        *"[memory][I]"*)  echo "T $(date +%s.%N) ${l#*tick }" ;;
        *APPLIED*)        echo "R" ;;
      esac
    done \
  | awk '$1 == "R" { nr++; next }
         { t = $2; k = $3; if (p != "") printf "  %2d->%-2d %5.2f s%s\n", pk, k, t - p, nr ? sprintf("   (%d rechunks)", nr) : ""; p = t; pk = k; nr = 0 }'
}
```

**Second-by-second behaviour** (busy cores, IPC, cycles stalled on memory):

```
perf stat -I 1000 -x, -e task-clock,cycles:u,instructions:u,stall_backend_mem:u -o /tmp/pi.csv -- $BIN --mode perf --no_io
```

The number of busy cores is `task-clock / 1000` for each second. This is what showed
that `zero`, after its rechunk, only kept ~40 cores busy instead of ~52.

**User time, system time, page faults**:
`/usr/bin/time -f "%e s real, %U s user, %S s system, %R minor faults" $BIN …`.

**Fragmentation of the node's memory**: `cat /proc/buddyinfo`. On a kernel with
64 KiB pages, the last column counts the free 512 MiB blocks.

**What tells a slow run from a fast one** (the bimodality of 2.1): `python/bimodal_probe.py`
runs the same binary N times and records, for each run, the pages per NUMA node, AnonHugePages,
the free memory and free top-order blocks of each node before the run, and the perf counters
per thousand instructions (TLB walks, L1D / L2 refills, remote accesses). It splits the runs at
the largest time gap and says which quantities separate the two groups. `--mode` alternates
environments (`--mode "" --mode "CHUNK_RECLAIM_THREADS=0"`, `--mode "numactl --membind=0"`).

```
python3 python/bimodal_probe.py --runs 12 -- $BIN --mode perf --no_io
```

## 4. Traps encountered

- **A binary that was not rebuilt**, or a script that was not applied: an
  environment variable that no code reads is ignored without any message. Check with
  `strings $BIN | grep VARIABLE_NAME`, or through the expected effect.
- **An inherited CMake cache**: options from old configurations stay in
  `CMakeCache.txt`. When in doubt, reconfigure in a fresh directory. To compare two
  builds, the command `ninja -C <build> -t commands <target>` shows the options actually
  used.
- **A fresh build does not have the intended options**: `CHUNK_OPENMP` is `OFF` by default, and a serial
  benchmark runs on a single core. Check the backend in the executable's name: `shrink_bench_omp_*`,
  `shrink_bench_std_*` or `shrink_bench_serial_*`.
- **The assembler is too old** for `-mcpu=native` with GCC 16 ("unknown architecture"):
  load recent `binutils`.
- **A `std::vector` baseline initialised on one thread**: `std::vector<T> v(n)` writes its
  zeros from the constructing thread, so the creation is serial and every page sits on that
  thread's NUMA node; the parallel loops that follow read remote memory, and the chunked
  arrays, which allocate nothing at creation, look faster than they are. `shrink_bench`
  and the examples use a baseline zeroed in parallel (`examples/common/baseline_vector.h`): keep it
  when you add a phase or a type, and do not compare its creation times with runs made before
  that change.
- **An array size computed as `int`**: 8 × 10⁹ overflows and becomes negative. The
  targets with 64-bit indices (`_int64`) do not have this problem.
