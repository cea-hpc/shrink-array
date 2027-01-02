# Changelog

All notable changes to shrink-array. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow the policy below.

## Versioning policy

Two version numbers, both `MAJOR.MINOR.PATCH`:

| component | where it is set | installed as |
|---|---|---|
| the chunk library | the top-level `CMakeLists.txt` (`project(shrink_array VERSION X.Y.Z)`) | the `shrink_array` CMake package (`find_package(shrink_array X.Y)`) |
| fast_allocators | `fast_allocators/CMakeLists.txt` (`ALLOCATORS_*_VERSION`) | the `fast_allocators` package |

The **public interface** that the version describes is:

- the headers of `chunk/public/chunk/` that are not in `internal/`, and the names of
  `docs/api.md` they declare: `scripts/public_api.txt` lists them, and `check_public_api` fails
  when one is added, moved, removed or renamed without the list. The members of the public
  classes that name the library's machinery (`ManagerType`, `Manager`, `ChunkType`,
  `ChunkListType`, `ProxyType`, `get_chunk_list()`) are not part of it;
- the installed CMake targets (`shrink_array::zero_any_256`, `shrink_array::zero_any`, ...) and
  the variables `find_package(shrink_array)` sets;
- the CMake options and the environment variables of `docs/environment_variables.md` (the user
  settings); those of `docs/developer_settings.md` are development tools, which can change in any
  release;
- the documented behaviour: what is compressed, the thread contract, the sequential points.

Everything under `internal/`, the benchmark, the harnesses and the scripts can change in any
release.

| bump | when | examples |
|---|---|---|
| **MAJOR** | a change that can break a correct consumer: a public name, target, option or variable removed or renamed with no compatibility path, a changed contract | removing `zero_one_value::Array::set_second_value`; dropping `chunk::chunk_zero` |
| **MINOR** | an addition, or a change with a compatibility path (the old name kept, deprecated) | new targets installed; a user option renamed with the old spelling still accepted |
| **PATCH** | a fix that changes no interface and no layout of a type of the headers | a race fixed; a wrong value in a trace |

The installed package declares `SameMajorVersion` compatibility: `find_package(shrink_array 1.2)`
accepts any 1.x at or above 1.2. A deprecated name stays for at least one MINOR release and is
removed only by the next MAJOR.

**Before 1.0** (0.x versions), as SemVer allows, a MINOR release plays the role of a MAJOR one
(it may break) and PATCH covers additions and fixes; the package then declares
`SameMinorVersion`: `find_package(shrink_array 0.3)` accepts 0.3.x only.

**Binary compatibility**: most of the engine is in the headers and is inlined into the program, so
a change of layout of one of their types (a member added, an alignment changed) breaks a program
compiled with the previous headers even when no name changes. Such a change takes a MINOR release
before 1.0 (a MAJOR from 1.0), never a PATCH: the soname changes with it (`lib*.so.0.MINOR`). The
library also checks the release itself: a program compiled with the headers of one release does
not link against another, and a shared library replaced under it stops the program at its first
array (`chunk/internal/link_check.h`, `undefined symbol ... shrink_array_version<0, 4, 1>`).

**fast_allocators** follows the same rules for its own interface. The chunk library pins the
exact fast_allocators version it was built with (`CHUNK_FAST_ALLOCATORS_VERSION` in
`chunk/CMakeLists.txt`, checked at configure time): bumping fast_allocators means bumping that
pin too, and chunk's version with it: a new MAJOR of fast_allocators takes a MINOR of chunk before
1.0 (a MAJOR from 1.0), any other bump at least its PATCH.

**Releasing**: run the stress campaign of [contributing.md](docs/contributing.md) (section 2) on a
Grace and a Turin node, move the entries of *Unreleased* under the new version and date, set the
numbers in the two `CMakeLists.txt`, tag `vX.Y.Z` (the Spack recipe downloads tags), and give
the tag's checksum to the recipe.

## Unreleased

### Added

- `shrink_gui`: a "Memory per core" field (`-M`), by default all of the node's memory as
  `ccc_mpinfo` gives it, where the scheduler's own default can be half of it (`gh200-bxi`). In the
  site file: `memory` in `[batch]` and `[detached]`, `mem_per_core` in `[partitions.<name>]`.
- `check_int64`, a source check: the library's 64-bit integers are `std::int64_t`, not `long`, which
  has 32 bits on Windows. The CI also compiles the library as where the two types differ.
- GCC 12 builds the library (not the examples nor the harnesses, which need GCC 13). Its standard
  library has no `<format>`: {fmt} 8.1 or later replaces it, header-only, there and only there
  (`fast_allocators/internal/format_lib.h`); an installed package asks for it (`find_dependency`).
  The CI builds and installs the library with GCC 12. GCC 11 stays out: its `std::vector` cannot be
  constant-initialised, which the library's static objects rely on.
- The CI builds and tests `CHUNK_PHASES=between` with GCC 14: only `compile_all.sh` did.
- The versioned interface catches up with `docs/api.md`: `replay_deferred_writes()`, `written(i)` and
  the members `handed_out`, `in_use()` and `exhausted` of `SecondValueStats` are in
  `scripts/public_api.txt`. `docs/api.md` names the members of `RechunkPolicy` and the result types it
  left out, and `check_public_api` compares the two.

### Changed

- Run-time geometry: `import_array()` gives the array the chunk size of the export. It returned
  false when that size was not the one a new array takes -- the export of an array re-chunked by
  `rechunk_to()` or by a `RechunkDecider`, which could not even be imported back into itself. A static
  build still refuses another size than its own (`differential_validation`).
- Element writes are faster. With GCC 16, which left the small functions of the write path out of
  line, 12 to 35 % less time per write at 1 thread and 6 to 23 % at 12 (Ryzen 9900X); with clang,
  the read-modify-writes of `zero`, whose body was passed by value, take 58 % less at 1 thread.
- The library's system calls are in three internal headers, `os_memory.h`, `os_process.h` and
  `os_diagnostics.h`, but for the interposition of libgomp's entry points (`gomp_region_end.cpp`).
  `fast_alloc::page_size()` (`tc_allocator.h`) is deprecated: use `fast_alloc::os::page_size()`.
- An element write asks OpenMP for the thread number only, no longer for the nesting level too (GCC,
  builds without OMPT): 3 to 7 % less time per write at 1 thread.
- A destroyed array gives its buffers back last chunk first, so that the next array takes them in
  increasing addresses. They came back reversed, and a sequential read of the new array took up to
  2.7 times longer (Ryzen 9900X, 1 thread: 1.8 against 0.64 ns an element).
- A compression pass gives the buffers back last chunk first too: an array compressed, then written
  again, gets them in increasing addresses, and its sequential reads keep their speed (`pattern`,
  chunks compressed to motifs: 1.74 against 2.14 ns an element, Ryzen 9900X, 1 thread).
  `pool_accounting_validation` and `pattern_validation` check the order.
- Documentation: destroying an array that several threads have written is a sequential point, as
  `clear()` is.
- Check builds stop, with a message, on contracts that nothing verified: a write by another thread,
  inside a region, during such a destruction, `Runtime::force_compression()` or
  `zero_or_value`'s `set_second_value()` with a new value; two threads ending the phase at once;
  `import_chunk()` past the last chunk or without data (`contract_checks_validation`).
- Std backend: two application threads that write outside any phase, without
  `begin_parallel_phase()`, stop the program with a message, in every build, as with OpenMP. They
  gave wrong values without one (`zero`) or a segfault. Threads that write there one after the
  other hand over with `finalize_parallel_phase()`, or by exiting (`foreign_threads_validation`).
- Std backend: an exception that leaves the body of a parallel region or loop stops the program at any
  team size, with a message that gives its text. With one thread, or on a loop too short for a team,
  it reached the caller: a program could catch at one thread what ended it at eight. OpenMP already
  stopped in both cases; a serial build still hands the exception to the caller
  (`exceptions_validation`).
- `bench_and_test.py`: the speedup against the baseline is on the computation time, the timed
  iterations, when both runs print it. It was on the wall time, whose fill and process start, common
  to every variant, pulled it towards 1. `bench_summary.csv` has that time in a last column,
  `AvgCompute_s`; `AvgTime_s` is still the wall time. Speedups of earlier campaigns do not compare.

### Fixed

- `release_chunk_pools()` in a program that goes on using the library. With the fast allocator
  and threads, it forgot the buffers that the destroyed arrays had parked instead of giving them
  back: the memory of every array destroyed before a call stayed resident, call after call. In a
  serial build with the fast allocator, the first array written after a call stopped the program
  (`TCSlab: element size 0`): the call had reset its allocator's element size. The buffers now go
  back to their slabs and the emptied slabs to the system, and the serial allocator serves again
  (`pool_release_validation`).
- `CHUNK_STATS`: a second `Runtime::init()` (the program's own after a first array, which runs
  one) no longer resets the counters already accumulated. A rank at or past
  `CHUNK_STATS_MAX_THR` (1,024) counted in rank 0's slot without a word: the first one now says
  so on stderr, once, the figures being approximate from there.
- Run-time geometry: `rechunk_to()` of an array that holds elements lost the capacity a `reserve()`
  had given it -- the array came back with the chunks of its size only, and the next growth
  reallocated its tables. The capacity is kept, as it already was for an empty array
  (`rechunk_validation`, `reserved-capacity`).
- OMPT and `CHUNK_PHASES=auto` builds: the end of an outermost parallel region opened by another
  thread of the program -- a threaded BLAS on a `std::thread` -- ended the library's phase while the
  main thread wrote the arrays outside any region: deferred writes replayed and a compression pass
  run under that thread's writes, with no handshake (a possible lost write or memory corruption).
  Such a region, opened while another thread holds the arrays outside a region, is now a phase only
  from the first use of an array by one of its threads, and its end ends a phase only then; a region
  at whose end another thread has taken the arrays ends none (`foreign_region_validation`,
  `docs/getting_started.md` section 5).
- A thread that resized, swapped or bulk-filled a work array of its own inside a region also replayed
  the deferred writes of the other threads' work arrays, whose destruction then walked every thread's
  candidate list without a lock while the threads appended to them: a possible memory corruption, and
  a stop in the check builds. It took a write deferred at that moment, by a compression pass on the
  same chunk. The thread now replays its own only (`array_id_reuse_validation`). Found by the stress
  tests.
- OMPT builds (clang with libomp, oneAPI) whose tool the OpenMP runtime did not load
  (`OMP_TOOL=disabled`, another tool found first) stop at the first write deferred in a region that
  `begin_parallel_phase()` did not begin. Nothing replayed those writes: wrong values, with one
  warning at the start. A program that makes the phase calls itself runs without the tool
  (`phase_protocol_validation`, which now runs in OMPT builds too).
- Memory that grew without bound in a multi-threaded build whose program opens no phase: an array
  written by one thread and released by a team left most of its buffers on the lists of threads that
  take none, and only a phase end put them back (25 MB a round for 4 M doubles at 4 threads). The
  release does it now. Without the fast allocator the memory settles at about one array per thread.
- `shrink_gui` could lose data. "git pull" during a merge resolved by hand aborted it: refused now.
  Deleting a run with its outputs took the logs another run had written in the same directory while
  this one waited in the queue, and, when `squeue` did not answer, the files of a run still writing.
- `shrink_gui`, states and numbers: "après ... si elle réussit" started the run even when the
  compilation had failed (the batch script always exited 0); an error count read while `squeue`
  failed stayed for good, and told the end of a run that was still going; "Récupérer" brings the
  outputs of every node of a job of several; a QoS without a time limit was ignored; `sinfo`'s
  columns, which are not aligned, were misread.
- `shrink_gui`: closing the window while the jobs of a submission are still being sent, or stopped,
  asks first; it left the jobs already submitted to do the whole campaign without a word.
- `shrink_gui`, the window: "Reprendre ses options" and a replay of failures keep the duration;
  an answer of the machine just left is dropped, and a submission of several jobs stops there; an
  unclosed quote in an option is reported; a closed window makes no more calls.
- Multi-config generators (Visual Studio, Xcode, Ninja Multi-Config): the debug checks and the target
  flags follow the configuration built. They followed `CMAKE_BUILD_TYPE`, which these generators
  ignore: a Debug build had no debug check and was compiled with `-march=native`. The installed
  headers are those of the configuration installed: one configuration per prefix.
- `-DCHUNK_SIZE=N` builds that static size alone, unless `CHUNK_STATIC_SIZES` is given. It was defined
  on top of each library's own size, and which one won depended on their digits: with 128,
  `chunk_zero_1024` had chunks of 128. `compile_all.sh --llvm-cs=N` has `_N` targets now.
  `scripts/check_build_config.sh` checks both in the CI.
- `thread_speedup.py`: a point that printed no computation time was read on the wall time against a
  base on the computation time; the whole curve is then on the wall time. `--merge` labelled every
  speedup with the smallest thread count of the runs, even those measured against another: they are
  recomputed against a count that all the curves measured.
- `a.set_chunk_size(n)` on an empty array no longer changes the size the arrays built after it are born
  at, `set_active_chunk_size()`'s, as `docs/api.md` said.
- `CHUNK_THREAD_CAPACITY`: a value that is not entirely a number (`300abc`) is refused by the std
  backend's rank registry too, which took the 300; a negative one is warned about. The variable is
  read once, with one warning.
- `CHUNK_PHASES=between`, check builds: a write that overlaps the destruction of a shared array or a new
  second value inside a region stops the program, as in the other modes. The direct write path of
  that mode did not test it.
- `CHUNK_STD_ALLOC=ON`: the chunks' buffers are aligned on the element type. They were on 32 bytes
  whatever the type, too little for `alignas(64)` and above: undefined behaviour, and a stop in the
  check builds. The default allocator was right (`overaligned_validation`).
- `CMAKE_CXX_FLAGS_RELEASE`, `CMAKE_CXX_FLAGS_RELWITHDEBINFO` and `CMAKE_CXX_FLAGS_DEBUG` given by the
  caller (a package, a preset, a project that includes this one) are used: the library replaced them
  with its own without a word.
  Its own flags are unchanged when none is given. `scripts/check_caller_flags.sh` checks it in the CI.
- Clang builds: the constant block that compressed chunks share is aligned on the element type. It was
  on 8 bytes whatever the type, and reading a compressed chunk of an `alignas(32)` type (or above)
  crashed, with either allocator. GCC builds were right.
- `zero::Array`: a compression pass that rank 0 ran before another thread of its team had reached the
  library was not guarded, and could lose a write that thread made during the pass. It took
  `OMP_NUM_THREADS=1` and a first region opened with `num_threads(n)`. A pass is now guarded
  whenever a parallel region is active (`late_rank_pass_validation`).
- `a[i] *= v` and `a[i] /= v` on a class element, in the three variants, did nothing when the element
  equalled `T{}`, as if every `T{}` absorbed a product (a gain whose default is 1 does not), nor when
  `v` equalled `T(1)`, which is `{1, 0, 0}` for an aggregate `{x, y, z}`. Both are now computed.
  Integers and floating point were right.
- `a[i] *= 1` and `a[i] /= 1` with a `std::complex` operand are computed: skipped, they kept the sign
  of a zero, or an infinity, that `std::complex` arithmetic changes. Found by
  `differential_validation`, which now also draws `short`, `std::complex` and two classes, the
  other compound operations, and compound operations by a team.
- `zero_or_value`: two second values could share one block, and an array read back the other's value.
  It took a structure without `CHUNK_VALUE_IDENTITY` with a NaN member (any other second value of the
  type then matched it), or a `std::array` of structures with it, two values differing in the sign of a
  zero. A `std::array` of a type whose `ValueIdentity` has no `less()` is now refused at compile time.
  The other element types were right.
- Serial `zero::Array`: after a `resize()` that ended inside a chunk, writing zeros to all its elements
  did not compress it; it waited for `compress()`.
- A `std::bad_alloc` thrown by a compression pass or by the replay of the deferred writes no longer
  stops the automatic passes for the rest of the program.
- Documentation: `resize()`, `assign()` and `clear()` give back the room `reserve()` made.
- `pattern::Array` no longer fills memory with motifs no chunk uses. Data that repeats nothing had
  one chunk in 256 registered as a motif by a hash collision, and the motif stayed after the chunk
  was written again, until `reclaim_second_values()`: a 64 MiB array rewritten with random data held
  49 MiB of them after 200 phases. The probation table compares 24 bits of the hash, not 8. The
  values were never wrong.
- `compile_all.sh --tmp` copies GCC's `cc1plus` to the node too. On GH200 the kernel, short of
  memory next to the cores, dropped the compiler's pages and read them again from Lustre without end:
  the OpenMP GCC builds take 641 s, and had not finished after 38 minutes with the compiler on Lustre
  and as many compilers at once. `CHUNK_TMP_COMPILER=off` leaves it out.
- `scripts/memory_gate.py` read too little memory on kernels with 64 KB pages (GH200: 234 GB for
  compilers that held 395): it now counts the pages, and keeps the peaks of those machines apart.
- CI: a ThreadSanitizer false positive in `tbb_validation`, the end of a library team's oneTBB task
  against a new `task_arena` at the same address, is suppressed (`tsan_tbb.supp`).
- Spack recipe: with Spack 1.0, an install with the default `sizes` stopped on an error (the default,
  `256,1024`, came as one value).
- CI: the nightly's coverage tests ran into their timeouts (2 to 17 of them a night, on the slower
  runners) under a green job. They are dealt to three jobs, with 2 hours a test, and a test that
  fails now fails its job; one report is made of the three.

## 0.5.0 -- 2026-12-23

Breaking changes and a layout change of header types (see Changed and Removed): before 1.0, a
MINOR; `find_package(shrink_array 0.5)` and the soname `lib*.so.0.5` follow. fast_allocators is
4.0.0, a MAJOR for its own interface: `TCTypeAllocator` gains a member (`remote_head_`, the
blocks other threads free back to their owner: 144 to 152 bytes) and the public
`TCSlabPool::advise_recycled_slabs()` is removed; the chunk library pins 4.0.0.

### Added

- GPU: `zero_any::DeviceArray(n, CompressOnly{...})` (`chunk/device/array.h`), and the same
  constructor in the Kokkos and Arcane facades and the `DynArray`s: the host `CompressOnly` on
  the device. A chunk folds only to `T{}` and the values of the list, on every path that folds
  (the pass, a whole-chunk write, a re-chunk, `assign(state)`); `set_compress_only()`,
  `compress_only_values()`. `CompressOnly` moves to `chunk/internal/compress_only.h` (the
  standard library only, for nvcc and hipcc), included by `chunk/zero_any_array.h` as before.
  New harness `device_compress_only_validation`. An addition: MINOR.

- `CHUNK_MEM_GATE_GROWTH=<10..100>` for `compile_all.sh`'s memory gate: the share of the compilers'
  expected memory growth that is held for them (100 % by default, unchanged).
- `CHUNK_PHASES` (CMake: `manual` by default, `auto`, `between`), for an OpenMP program compiled with
  GCC, whose libgomp has no OMPT, and whose regions cannot be edited: a bare `#pragma omp parallel`
  then needs no phase call. The library sees the regions by defining libgomp's entry points in front
  of it (`chunk/private/gomp_region_end.cpp`); a program whose regions it would not see is stopped
  (`auto`) or warned (`between`).
  - `auto`: compression during the regions, as OMPT allows with Clang, by the same code
    (`chunk/private/region_events.h`). `getting_started_ompt` then builds and runs with GCC. New
    harness `automatic_phases_validation`.
  - `between`: compression at the end of the regions only; accesses carry nothing to guard against a
    concurrent pass, and a region holds what it fills uncompressed until it ends. Without libgomp the
    program calls the new `compress_all()` (`chunk/phases.h`). New harness
    `explicit_compression_validation`.
  An addition: MINOR.

- `compile_all_gnu.sh`: configuration `omp-gnu-region-end` (`CHUNK_PHASES=between`: no
  phase call, the library compresses at the end of the regions). Three executables only,
  `shrink_bench_omp_zero_any_256` and the two `vector` ones, its reference and its baseline: about
  80 s on a Turin node. `compile_with_cmake` takes the targets to build after the compiler.
  `bench_and_test.py` checks and times it by default, `zero_any@256` alone.
- `compile_all_gnu.sh`: configuration `omp-gnu-debug-region-end`, the same in Debug.
- `compile_all_gnu.sh`: configuration `omp-gnu-automatic-phases` (`CHUNK_PHASES=auto`),
  `zero_any` and `zero_or_value` in 256 with the two `vector` ones. `multi_launch_stress.py --builds`
  runs the binaries such a partly built configuration has, instead of skipping it.
- `shrink_bench`: the initial fill is one parallel region where compression runs inside the regions
  (the case it is made for), and four where it waits for their end
  (`CHUNK_PHASES=between`), so that each step's buffers are given back before the next.
  Peak of `zero_any@256`, `--mode perf`, without embedded compression: 45 GB -> 26 GB.

- `compile_all.sh --tmp[=<dir>]`: the sources are copied to a node-local disk (`/tmp`, a tmpfs on
  GH200) and the builds run there without ccache; the logs are copied back to
  `$CHUNK_BUILD_ROOT/logs`. On GH200 a run from the NFS home into Lustre kept the CPU 59 % idle:
  65 compilers were waiting for file pages, and ccache missed 97 % of the calls while cleaning a
  full 100 GB cache. `--no-ccache` (or `CHUNK_CCACHE=off`) alone configures the builds with
  `CHUNK_USE_CCACHE=OFF`.

- The versioned interface catches up with `docs/api.md` (audit E4): `alloc_chunk` and
  `make_block_compression` (the containers), `ChunkKind` (`chunk/chunk_exchange.h`, the field
  `ChunkState::kind`), `tbb::PhaseBody` (`chunk/tbb_adaptor.h`) are listed in
  `scripts/public_api.txt`. New public header `chunk/value_identity.h`: `ValueIdentity<T>` and
  `CHUNK_VALUE_IDENTITY`, which `docs/getting_started.md` taught from `chunk/internal/`. The
  diagnostics `print_all_reuse_pool_breakdown()` and `gc_mark_report()`, `ElementRef` and
  `CHUNK_LOOSE_ELEMENT_REF` are stated outside the versioned interface. `docs/api.md` §2 lists
  `pattern::Array`, §8 `chunk_config::use_second_value`. Additions: MINOR.

- `zero_any::Array(n, CompressOnly{v1, v2, ...})` (`chunk/zero_any_array.h`): the values a
  chunk may be compressed to, besides `T{}`, for an array whose constants are known. A chunk
  uniform at another value stays materialised and registers no second value. An empty list is
  plain `zero_any`; `CompressOnly(range)` takes a `std::vector` or a `std::span`;
  `compress_only_values()` returns the list. The list goes with the contents (copy, move, swap,
  re-chunk), `resize()` and `assign()` keep it, `import_array()` applies the target's. A list
  longer than 8 is sorted and searched by halves. New harness `compress_only_validation`
  (zero_any, static and dyn); `shrink_bench --mode check` (zero_any builds) checks it on an
  eight-chunk array of its own, the workload unchanged. An addition: MINOR.
- shrink_bench: `array_temp`, a temperature field whose constants are known (the ambient, a
  preheat temperature, a melt zone, 0 for no material) swept each iteration by a front at a new
  uniform value. zero_any builds construct it with `CompressOnly{ambient, preheat, melt}` and
  report, at the end of the run, the distinct values its chunks hold and the double second values
  registered during the compute loop (the count is the registry's, so every `Array<double>`'s,
  `array_quant`'s levels included: compare it with a `CHUNK_BENCH_COMPRESS_ONLY=0` run, which
  builds `array_temp` without the list, the same data). A new reference file
  (`data_array_temp_*`): regenerate the references (`--regen-ref`).

- `a[i] = {x, y, z};` compiles, as on a `std::vector`, for a class element type (an aggregate,
  `std::array`, `std::complex`): the assignment of `ElementRef` was a template on the operand
  type alone, and a braced list has no type to deduce it from.
- `CHUNK_VALUE_IDENTITY(Type, members...)` (`chunk/internal/same_value.h`): the
  `ValueIdentity<Type>` specialisation of an aggregate in one line, its members compared with
  `same_value()`, so that a `-0.0` member is kept. Every member, in declaration order;
  `signed_zero_validation` uses it.

- `stress` tests (`-DCHUNK_VALIDATION_STRESS=ON`, `ctest -L stress`, off by default): every
  validation harness with thread counts also at the counts of `CHUNK_VALIDATION_STRESS_THREADS`
  (`32;64`; a big node's core count), and at 8 threads with one write in 5 deferred and one
  compression `start()` in 3 given up -- a new test hook, `start_giveup_every`, set with the
  forced deferrals from `CHUNK_TEST_START_GIVEUP_EVERY` / `CHUNK_TEST_FORCE_DEFER_EVERY`. The
  harnesses ran at 8 threads at most, where those give-ups hardly ever happen. A release now
  runs them on a Grace and a Turin node (docs/contributing.md, section 2). The harnesses that
  cannot run with forced deferrals (those a `CHUNK_FORCE_DEFER_EVERY` build runs with the hook
  off, and `range_counters_validation`) keep the give-ups only. `pool_accounting_validation`
  and `second_value_reclaim_validation` write whole chunks per thread: at 288 or 640 threads
  a chunk split between ranks took a buffer twice, or was missed by the pass. Its keyed-set
  case accepts one round of buffers more after rounds of writes from rank 0 (the pass leaves a
  buffer on the list of the rank whose share holds its chunk): flat over 20 rounds on GH200.

### Changed

- `zero`: `a[i] *= 1` and `a[i] /= 1` write nothing, as in `zero_any` and `zero_or_value`: no atomic
  operation and no deferred op for a value they leave unchanged (`*=` / `/=` / `%=` are written once,
  in `ProxyBase`).
- `a[i] %= m` on an element of a class type that has an `operator%` (a fixed-point or big-integer type)
  does not compile any more. It compiled and left the element unchanged, with an error on the log for
  `zero_or_value` and `zero_any`, silently for `zero`. `%=` is for integer elements, as `<<=` and `>>=`.
- `CHUNK_PMP_SPIN_US` and `CHUNK_PMP_JOIN_US` (std backend) are read as the other variables are: a
  value that is not a whole number (`12x`) is refused with a warning on channel `env` and the default
  kept, where `12x` was taken as 12. The parser (`env_parse.h`) moved to fast_allocators, which uses it
  for these and for `CHUNK_RECLAIM_THREADS`; chunk's `shrink_array::env_number` and the others are
  unchanged.
- `compile_all.sh --exec="*int64*"` builds the 64-bit-index benches in `omp-gnu-region-end`
  (`CHUNK_PHASES=between`) too; without `--exec` that configuration builds its three benches, as before.
- `zero`, `zero_or_value`: the registry of the live arrays is a hash map, no longer walked whole
  each time an array is built, resized or destroyed. With 10,000 live `zero_or_value` arrays a
  `resize()` took 28.7 us, now 1.1. No change with a few arrays; `zero_any` had such a map.
- `compress()` of `zero::Array` and `zero_any::Array` does what `zero_or_value::Array`'s does: the queued
  chunks, then the constant chunks no write had queued, which its scan of the array used to find and
  leave (`zero_any`'s compressed nothing at all but with `CHUNK_PHASES=between`). Inside a region it no
  longer scans; `zero_any`'s takes there the chunks the calling thread queued.
- `push_back()` / `emplace_back()` past the capacity double it, as `std::vector`'s, instead of adding
  one chunk: without `reserve()` the cost was quadratic (64 M zeros in `zero_any@256`: 13.6 s, now
  0.22 s). The spare chunks hold no buffer, only their descriptor and table slots; `capacity()` can
  now be twice `size()`.
- `shrink_bench`: the ctest checks (`shrink_bench_<backend>_<variant>_check_<size>`) are registered
  with `CHUNK_BUILD_DYN=OFF` too. They run the static sizes, but a build without the `_dyn`
  libraries had none, without a word. A plain `ctest` there now runs them (about 22 GB of
  reference files, deleted at the end); `ctest -L validation` does not.
- Nightly: `read_reclaim_validation` under ASan with the standard allocator, where a late read is a
  use-after-free ASan sees.
- The number of an array (`array_id`) goes back to the free ones when it is destroyed
  (`chunk/internal/array_ids.h`), and the next array of its type takes it. The per-array tables are
  as long as the largest number of arrays alive at once; they grew with every array ever built
  (constructions, copies, moves, the temporary of `rechunk_to()`), and kept 28 bytes each for `zero`
  and `zero_or_value`, 92 for `zero_any`. New harness `array_id_reuse_validation`.
- `compile_all.sh`, when the memory limits the number of compilers: they are admitted by the memory
  really free (`scripts/memory_gate.py`) instead of a worst-case budget each, 6 GB for an ASan job
  when most files peak at 1 to 3 GB. The peaks measured are kept in `.compile_peaks.json`, in the
  build root. `CHUNK_MEM_GATE=off` goes back to the budgets; see
  [developer_settings.md](docs/developer_settings.md).
- The chunk variant libraries and fast_allocators are compiled as position-independent code
  (`POSITION_INDEPENDENT_CODE ON`): an installed `.a` can now be linked into a shared object of the
  user's (a plugin, a Python extension). On Turin (gcc 15.2, shrink_bench int64, `zero@dyn` and
  `zero_any@1024`, 64 and 320 threads) the cost is 0 to 2.2 %, below the 4.5 % between two orders of
  the same runs.

- Docs: `fork()` is stated unsupported in a child once the parent has created an array
  (`docs/getting_started.md` §6, `docs/design.md` §14, and their French versions). No
  pthread_atfork handler takes the allocator and log locks, so such a child can block on its first
  allocation or log line, or, with the std backend, on its first team. `fork()` followed by `exec`
  is fine.

- `CHUNK_VALIDATION_UNITY_BATCH` is 16 by default (was 0: every harness of a group in one unity
  translation unit). Building the validation harnesses (Turin, gcc 16.1, `-j32`): 194 s to 161 s,
  +4 % CPU, the compiler's memory peak 5.4 GB to 3.9 GB. A build directory configured before keeps
  its cached value.

- shrink_bench: the fast-math targets (`shrink_bench_<backend>_vector_perf`, `_vector_int64_perf`)
  refuse `--mode check`. The reference they wrote differs from the strict results in the last bits
  (`-funsafe-math-optimizations`), the differences grow over the iterations, and the check builds
  failed on some element past 1e-10, depending on the seed: "not equal" on two values that print
  the same, a library defect in appearance. `shrink_bench_<backend>_vector_check` writes the
  reference, for the int64 targets too; new `shrink_bench_<backend>_vector_int64_check`
  (`SHRINK_BENCH_INT64=ON`), strict, for an array past 2^31 - 1 elements (`--multiply`).

- A program compiled with another value than its library of a macro that sets a layout, a table
  shared by every file or the allocation (`CHUNK_DIRTY_WORD_ALIGN`, `CHUNK_READ_RECLAIM_SLOTS`,
  `CHUNK_STATS_MAX_THR`, `CHUNK_SECOND_VALUE_REGION_BYTES`, `CHUNK_SECOND_VALUE_MAX_IDS`,
  `CHUNK_SECOND_VALUE_LOOKUP_LOG2`, `CHUNK_MOTIF_REGION_BYTES`, `CHUNK_MOTIF_SEGMENT_BYTES`,
  `FAST_ALLOC_STD_ALLOC`, `FAST_ALLOC_SIMD_SZ`), or with ThreadSanitizer or
  AddressSanitizer when the library was not (or the reverse), no longer links: the undefined symbol
  names the setting and the program's value (`link_check.h`). It compiled before, and went wrong in
  silence. The defaults of these macros are in `internal/abi_settings.h` of chunk and of
  fast_allocators (audit D2).

- A program compiled with the headers of one release no longer links against the library of
  another (`undefined symbol ... shrink_array_version<0, 4, 1>`, `fast_allocators_version<...>`),
  and a shared library replaced under it by another release of the same soname stops the program
  at its first array instead of running with the old layouts inlined. The versioning policy above
  now says that a change of layout takes a MINOR release before 1.0, and a new MAJOR of
  fast_allocators a MINOR of chunk: 0.4.1 had taken fast_allocators from 2.5.0 to 3.0.0 under the
  same `.so.0.4` (audit D3).

- `-Werror=conditionally-supported` is no longer given to the programs that use an installed
  library: it applies to their whole files and refused there the `dlsym` idiom (a cast between
  function and object pointers) as well as an element passed to `printf`. The library's own builds
  keep it; a program that wants `std::printf("%f", a[i])` refused by GCC adds it (`docs/api.md`)
  (audit D4).

- Installation and configuration (audit D6): the exported targets files are installed with the
  `chunk-devel` / `fast_allocators-devel` components of the config files that include them (a
  per-component install missed them); the exported include directory is `CMAKE_INSTALL_INCLUDEDIR`,
  not a hard-coded `include`; `CHUNK_DEFAULT_SIZE` is empty by default and worked out at every
  configure, so it follows `CHUNK_STATIC_SIZES` when the list changes (a value no longer in the list
  is reported and replaced by the first size); nvc++ gets `-Kieee`, which a test of the compiler
  identifier `PGI` (`NVHPC` since CMake 3.20) never gave it.

- A Clang build no longer appends `-stdlib=libstdc++` after a `-stdlib=` already in
  `CMAKE_CXX_FLAGS`: under `add_subdirectory` / FetchContent, a parent project built with libc++
  had the library compiled against libstdc++. AppleClang is left to its own libc++ (audit A8 of
  the build findings).

- Maintenance scripts on a shared machine (audit D9): `scripts/coverity_submit.sh` no longer
  runs a `cov-build` found under a predictable `/tmp/$USER` path (the tool goes to
  `${XDG_CACHE_HOME:-~/.cache}/coverity`, the build tree to the repository's `build-cov`, and a
  `/tmp` path given for either must belong to the user, writable by them alone, with no link on
  the way), and gives the Coverity token to curl on its standard input instead of its command
  line, as `.github/workflows/coverity.yml` now does too. `scripts/diag_alloc.sh` writes its
  logs in its build tree instead of fixed names in `/tmp` (no collision between users, and the
  race count no longer reads an earlier run's logs), and is executable.

- The nightly coverage job installs gcovr and its dependencies with `--require-hashes` from
  `.github/gcovr-requirements.txt`, which Dependabot now keeps up to date, as it does the actions
  (audit D8, the rest).

- Documentation (audit E4, E5): `docs/api.md` presents `ValueIdentity<T>` and
  `CHUNK_VALUE_IDENTITY`, already public in `docs/getting_started.md` and `scripts/public_api.txt`;
  `docs/design.md` sends the phase contract to `chunk/phases.h` and `docs/api.md` §6, and
  `docs/threading_backends.md` is cited as the plan of the `threads` branch, not as the contract.

- Removed: three compilation macros that no build, test or script ever set.
  `SHRINK_AGGRESSIVE_INLINE` (`__attribute__((flatten))` on the element accessors);
  `CHUNK_TUNING_LEVEL`, whose levels 1 and 2 changed zero_or_value's compression thresholds
  (level 3, the default, is kept, as zero_any's levels were); `FAST_ALLOC_ALIGN`, which sent the
  allocator's fallback blocks through the 32-byte aligned allocation (nothing relies on that
  alignment; the value buffers and the bucket ladder are aligned without it).

- The build no longer holds paths of the CEA machines: CMake takes the defaults of
  `CHUNK_GCC_TOOLCHAIN_DIR`, `CHUNK_INTEL_ICPX_GLOB` and `ARMPL_ROOT` from the environment variables
  of the same names (`ARMPL_DIR` for the last one, as Arm's module sets it), empty when unset.
  `scripts/site_env.sh`, which the build scripts source, sets them on the CEA site, so
  `compile_all.sh` builds as before; a hand-made configure there needs `source scripts/site_env.sh`
  first, or the options on the command line (audit C3).

- Removed: the array-new and array-delete operators of the chunk classes, with their header and
  harness, left from the raw chunk arrays of 2025. Nothing called them: the arrays build their
  chunk list from a team (`parallel_storage_init.h`).

- A growing `resize()` copies the descriptors of the kept chunks from a team when they take 2 MiB
  or more, outside a region: `std::vector` copied them on the calling thread, and so placed their
  pages on one NUMA node. Growing a `zero_any` array of 4.2 million chunks by 1/8, laptop:
  33-41 ms to 21-25 ms at 8 threads, 35 ms to 28 ms at 20. `bulk_write_team_validation`.

- `simple_array_vector`, `access_cost_pattern` and the vector materials of `multi_mat` use
  `shrink_bench`'s `BaselineVector`, moved to `examples/common/`: a `std::vector` zeroed in
  parallel. Their plain `std::vector` was zeroed by one thread, all its pages on that thread's
  NUMA node. Their vector times do not compare with earlier runs.

- The repository starts at 0.3.0 (2026-12-11): its history was cut there, the tags and releases
  0.1.0 to 0.2.1 are gone, and every commit identifier changed, those of the tags `v0.3.0`,
  `v0.4.0` and `v0.4.1` included (their sources are the same). The Spack recipe pins the new
  ones, and lists no version before 0.3.0. A clone made before that date has to be made again.
- Nothing on stdout unless asked. The start-up banner (`Using "fast allocator" for chunks`), the
  line each array printed when destroyed, `zero_any`'s `Type: ... Number of compression values`
  and the registry's `[second_value] N distinct second values` are log messages now (the banner
  on channel `alloc`, the others on `compress`, level `info`): `CHUNK_LOG=compress=info,alloc=info`
  brings them back, on stderr, `CHUNK_LOG_FILE` or the program's sink. The end-of-life census (a
  scan of every materialised chunk) runs only when its line is shown or in a `CHUNK_STATS` build,
  whose `still compressed (at exit)` counter is unchanged. 2,000 work arrays of 65,536 `double`
  wrote 2,002 lines before.

- `zero_any`, `pattern`: running out of second-value identifiers (4 M distinct constants per
  element type by default, `CHUNK_SECOND_VALUE_MAX_IDS`) no longer stops the process. A chunk at a
  new constant then stays materialised, its values right; the values already registered still
  compress, and a `reclaim_second_values()` gives the freed identifiers to new ones. A warning (on
  by default) says it when it first happens, and the number of refusals when the last array of the
  type goes; `second_value_stats()` has a new field, `exhausted`, that counts them. Past
  the limit, `import_chunk()` fills such a chunk as elements.
- PGO: `CHUNK_PGO=GENERATE` instruments with `-fprofile-update=single` by default, GCC and Clang
  (new `CHUNK_PGO_UPDATE`: `single`, `atomic`, `prefer-atomic`; GCC used `prefer-atomic`, Clang
  `atomic`). With atomic counters every hot branch is an atomic on a line all the threads write:
  on Turin a training run at 160 threads had not filled its arrays after 20 minutes.
- TBB benchmark: `BENCH_TBB_PIN` is on by default (`BENCH_TBB_PIN=0` turns it off). Unpinned, on a
  GH200 node, TBB at 256 threads took 50-70 s on `zero_int64_1024`, against 14 s pinned (std:
  8.5 s), which made the TBB speedup curves look far worse than the library is.
- TBB (`shrink_array::tbb`, `use_tbb_for_library_teams()`): a library team's tasks are enqueued as
  a tree (fan-out 8: each task enqueues its share of the rest before joining) instead of one after
  the other by the thread that opens the team. On a GH200 node at 256 threads a TBB enqueue cost
  3.9 us, so the 255 tasks of a team took 1 ms to start, for about 0.2 ms of work: the teams of
  `finalize_parallel_phase()` went from 7.4-7.9 s to 3.9-4.0 s of a `zero_int64_1024` run
  (`--multiply 3`), and its compute time from 15.9-16.3 s to 12.2-12.4 s (std: 8.6-8.8 s); at
  128 threads, finalize 2.2-2.4 s to 1.5-1.6 s.

### Removed

- `Runtime`'s private no-op geometry setters, `set_chunk_size()`, `set_chunk_shift()` and
  `set_modulo_chunk()`, kept "so existing call sites keep compiling" after the chunk size became a
  compile-time constant: private since the interface freeze, no call site in the tree could reach
  them. An array's own `set_chunk_size()` (an empty array's geometry) is another method, untouched.
  Not an interface change: the names were not public.
- Dead code, no caller in the tree: `Runtime::get_chunk_size()`, `get_modulo_chunk()` and
  `get_block_size()` (private), `ArrayChunkBase::chunk_modulo()`,
  `zero::Proxy::create_value(bool)`, `TCSlabPool::advise_recycled_slabs()` (chunk calls the
  arena's `advise_recycled()` itself), and the ring-log events `lambda_async_assign` and
  `store_value`, never logged.
- Four one-use internal headers: `map_helper.h` (`zero_or_value_pointer_map.h` names
  `std::map<T, int, ValueLess<T>>` itself), `next_power_of_2.h` (`std::bit_ceil`), `int_alloc.h`
  (`svalloc` / `svfree` and their aligned forms) and `pmp_alloc.h`, whose
  `FAST_ALLOC_PMP_MAX_THREADS`, `FAST_ALLOC_PMP_THREAD_RANK` and
  `FAST_ALLOC_PMP_IN_PARALLEL_REGION` forwarded to `pmp::max_threads()`, `pmp::thread_rank()` and
  `pmp::in_parallel()`, which return the same 1 / 0 / false in a serial build. Installed but
  internal: not an interface change.

### Fixed

- std backend in a ThreadSanitizer build: a dynamic loop could hang when `CHUNK_PMP_SPIN_US=0`. The
  threads waiting for the loop's slot now pause between two reads, so that TSan lets the thread that
  prepares it write. The other builds are unchanged.

- `pattern`: a global array compressed from a static destructor (its own `compress()`, or a pass that
  its writes start) wrote into a freed buffer: the pass's two per-thread scratch containers were
  `thread_local` objects, which the main thread destroys before the static objects. They are now
  reached through a pointer that outlives them (`internal::reusable_thread_local()`).
  `pattern_validation`, case Y, fails on the previous code.

- Every variant: a write deferred from a static destructor (a global array written there while a
  pass holds its chunk; any write of a `CHUNK_FORCE_DEFER_EVERY` build) took its op and its context
  from the thread's pools, `thread_local` objects already destroyed: the process ended on a signal.
  The pool descriptors, the byte allocators and the free lists are now reached through
  `internal::reusable_thread_local()` too; the pools built after the thread's destructors are not
  freed. `pattern_validation`, case Y, writes that way where the test hooks are compiled in, and
  fails on the previous code.
- Every variant: from a static destructor, `copy_range_mt()` / `transform_range_mt()` /
  `transform_ranges_mt()` wrote the span's values into a freed buffer, and `compress()` or `resize()`
  inside a parallel region appended the buffers it releases to a freed list: the thread's span
  buffer (`range_ops.h`) and the batch of `read_reclaim::PassScope` were `thread_local` objects,
  destroyed before the static objects. Both, and the two scratch buffers of the chunk-size analysis
  of a `pattern` array, now go through `internal::reusable_thread_local()`. `pattern_validation`,
  case Y, fails on the previous code for the first two; the third was not reproduced.
- `zero_any`, `pattern`: `compress()` outside a region now replays the writes still deferred before
  its pass (`replay_deferred_writes()`, the flush of `finalize_parallel_phase()` alone). The pass
  scanned the buffers without them: a chunk of a known motif was taken off the candidate list and
  stayed materialised until its next rewrite. Seen only with the forced deferrals of the test hooks,
  from serial code; the values were right. `pattern_validation`, case Z, fails on the previous code.
- `zero`, `CHUNK_STATS` with OpenMP or std threads: an assignment that was not deferred was counted
  twice in `write` (1000 assignments: 2000 writes; `zero_any` and `zero_or_value` counted 1000).
- GPU: `finish_all(a, b, ...)` (and `facade::finish_all`, the Kokkos and Arcane `end_write(a, b, ...)`)
  stopped at the first array whose `finish()` threw: the arrays after it kept their phase open,
  their appends not replayed and their fresh buffers not settled. Every array is now finished, then
  the error is rethrown as it was, or, when several arrays failed, one `std::runtime_error` names
  each. `device_write_validation`, "finish_all".

- `scripts/device_check.sh` (GPU audit): a build tree configured with another `CUDA_ARCH`,
  `HIP_ARCH`, ROCm, compiler or generator is configured afresh instead of rebuilt as it was
  (`build-device-*/device_check.config` records the configuration, the Kokkos tree too); a bench
  that ends with an error makes the script end with 1; the validations run are every
  `device_*_validation*` test of the configure, `device_memory_validation_zero` included, which
  the fixed list had left out.

- GPU, Kokkos facade: `parallel_for_in_steps` aborted the program on an array of more than
  2^31 - 1 elements ("Kokkos::RangePolicy bound type error"): each slice was launched with its
  absolute bounds in a `RangePolicy<>`, whose index is 32 bits on CUDA and HIP. It takes a 64-bit
  index now; `kokkos_adaptor.h` says a program's own loops past 2^31 - 1 need one too.
  `kokkos_validation`, "steps past 2^31" (2^31 + 2053 zeros, written around 2^31).

- GPU: `DynArray::set_chunk_size()` and `DynArray::assign()` at another chunk size dropped the
  second value (zero_or_value) and the CompressOnly list (zero_any): the new `device::Array` they
  build started without them, so chunks folded to `T{}` instead of the second value, or to values
  outside the list. They carry both now, as a re-chunk and `assign()` at the same size did; a
  state's own second value still replaces the array's. `device_rechunk_validation`, "settings
  kept".

- GPU mdspan tile operations: `fill_box`, `update_tiles` and `reduce_tiles` on a tiled view with an
  extent of 0 past the first divided by zero in the tile grid (SIGFPE); they do nothing there now.
  `fill_box` left the padding of an edge tile it covers at its old value, so that tile never came
  out uniform and stayed materialised (3 of 4 tiles of a 40 x 40 view filled whole); it fills that
  padding too, as on the host. `kokkos_mdspan_validation`, "edge tiles, empty views".

- CI: `device.yml` builds every device and Kokkos validation the configure registers (`ctest -N`,
  as `device_check.sh`), not a hand list that had fallen behind: 10 of the 17 device validations
  and `kokkos_mdspan_validation` were never compiled. The Kokkos examples that are no tests
  (`kokkos_mdspan_tiles`, `kokkos_steps_bench`, `kokkos_getting_started`) are named too. The
  Arcane facade stays out, said in the workflow: no image has Arcane with CUDA or HIP. `ci.yml`
  runs on the gpu branch too (push and pull requests), whose shared headers had no host CI
  before the merge into develop.

- Docs: `docs/gpu_design.md` and `docs/conception_gpu_fr.md` sections 10 and 12 described the first design,
  not the code. Section 10 now says what the device code does: relaxed atomics only, through
  `atomics.h` (no acquire, release or fence in a kernel, and why), the one bounded wait of
  `Writer::assign`'s claim, facades that add host fences only. Section 12: the decisions taken
  (`backend.h`, `atomics.h`, `warp.h`; nvcc, with clang `-x cuda` supported), the real CMake
  target and options, no Spack variant yet, and the real API in place of the sketch. A note in
  6.1 sends the prototype's acquire/release protocol to section 10. `CHUNK_DEVICE_LANGUAGE`'s
  help no longer says HIP builds one validation only.

- Formal: `formal/device_claim.c` models a phase of two kernels (`TWO_KERNELS`): an element
  written in each, which the fixes of December 17 cover and the one-kernel model could not reach
  -- `Array::keep_late` / `replay_late` (a failed span written after a later `assign()`) and the
  vote of `Writer::write` on a chunk that appended. Two mutations, `MUT_NO_KEEP_LATE` and
  `MUT_SPAN_VOTE_IGNORES_APP`, are refused. GenMC 0.20 against LLVM 19: the 140 verdicts of
  `run_genmc.sh` as expected; `formal_native_device_claim_two_kernels` runs the case natively.
  `docs/formal_models.md` section 11 with the new executions.

- GPU: an array made by `DeviceArray(n)` (and `KokkosArray`, `ArcaneArray`) lost writes after a
  `compress()` that folded a chunk: the pass gave back the free pieces of the arena's virtual range
  (arrays of 128 MiB or more), and the next phase larger than the earlier ones overran the
  append-buffer ("writes lost"; 2^25 doubles, one chunk folded: 31 million). `compress()` now leaves
  such an array its buffer per chunk; `shrink_to_fit()` still gives the memory back, and the next
  `writer()` or `host_writer()` grows it again. A `DynArray(n)` lost them after a re-chunk, whatever
  its size: the new array had an arena of the chunks materialised and 1024 appends. It now takes the
  promise and the append-buffer's size (`full_arena()`, `keep_full_arena()`, `append_capacity()`,
  `device::rechunked()`). `device_resize_validation`, "full arena"; `device_rechunk_validation`, "across a re-chunk".

- GPU: `Writer::assign` then `Writer::write` (or `parallel_for_chunks`, `fill_range`) on the same
  elements in one phase: if the arena had run out, `finish()` replayed the older `assign()` values
  over the later ones, with no error. `device_assign_validation`, "then chunk-aligned writes".
  The reverse too: spans of `Writer::write` that failed, then `assign()` to their elements, and
  `finish(f)` put the spans' values back. Same validation, "failed spans,
  then assign()".

- GPU: `md::reduce_tiles` and `md::update_tiles` on a `pattern` array took a motif chunk for a
  uniform tile: wrong results, with no error. New `View::one_constant(c)`: no buffer and no motif.
  `kokkos_mdspan_validation`, "motif tiles".

- GPU: more than two failed spans of `Writer::write` per chunk in one phase (a caller's own kernel,
  the arena exhausted) made every later `finish()` of the array throw. The phase is now finished: the
  spans the list holds are written, the others reported once ("spans lost"), and the array goes on.
  `device_write_validation`, "four spans a chunk".

- GPU: a host phase (`host_writer()`) from a small arena grew it an eighth at a time and threw at its
  64th arena (from one buffer: at chunk 9755). The arena now doubles in the last quarter of its slots,
  up to a buffer per chunk. `device_hybrid_validation`, "a host phase over 60000 chunks".

- GPU: an arena made with no buffer whose first growth passed its virtual range could later grow an
  ordinary arena as if it were the range, its length past its allocation: buffers out of bounds.
  `device_arena_validation`, "outgrown at once".

- GPU: `device::RechunkDecider` (`chunk/device/rechunk_decider.h`) kept its state by array address
  and never dropped it, as the host decider did: an array built where a destroyed one lived
  inherited its back-off, cooldown and anti-reversal sizes. `consider()` now starts such an array
  afresh (`instance_serial()` of the `DynArray`s); new `forget(key)` and `tracked()`.
  `device_rechunk_validation`, "address reuse".

- `zero_or_value`: a compression pass inside a region that was declined, a flush of deferred writes
  being in progress, was never asked again once every constant chunk was in the candidate list: the
  region went on without compressing. The next write now asks again, as in `zero` and `zero_any`.
  `read_reclaim_validation compound` failed on it (its premise) in about 20 % of the runs on a
  loaded GH200.
- `zero_any`, `zero_or_value`: `a[i] *= g` and `a[i] /= g` did not compile on an element of a class type
  that has `operator*` / `operator/` but no conversion from an integer: the test "is g 1?" built a `T`
  from `1`. That test is now made only where it compiles (`ProxyBase::is_compound_identity()`);
  `open_types_validation` checks it with such a type.
- A loop that builds and destroys arrays no longer grows without bound (threaded builds). The
  buffers of an array of at most 500 chunks, or of any array destroyed by one thread of a region,
  all went to the reuse list of the thread that destroyed it, where the other threads never look:
  they allocated anew at every round. They now go to the thread that will ask for them, at once
  outside a region (OpenMP builds), at the next phase end otherwise. The same for `resize()`.
- `CHUNK_AGGRESSIVE_COMPRESSION=1`: `compress_all()`, and `zero_or_value::Array::compress()` outside
  a region, compress the queued chunks as documented. They left them, as the end of a phase does in
  this mode; the two other variants' `compress()` did not.
- `ctest` in a `CHUNK_FORCE_DEFER_EVERY=N` build: 40 tests failed with no wrong behaviour of the
  library. The switch defers writes of the sequential code too, which no compression pass does, and
  these tests check what that postpones (a count of buffers, a raw export, a fold by `compress()`).
  They run with the hook off there; `CHUNK_TEST_FORCE_DEFER_EVERY=0` turns it off in such a build.
- `a[i] + u`, `-`, `*`, `/` and `u + a[i]`, ..., on a non-const array whose element and operand are
  both small (`char`, `short`, `bool`): the result was cut to the small type (`unsigned char`
  5 + 254 gave 3, `bool` true + true gave true). It is an `int`, as with plain variables, a const
  array or two elements. A `T{a[i] + u}` with such a T is now a narrowing, as on a `std::vector`.
- `transform_ranges_mt()` called from the operation of another `transform_ranges_mt()`, on other
  arrays: the outer call wrote wrong values, or read freed memory. Both used the thread's one
  buffer of the sources; a nested call now has its own.
- Check builds: iterating over a chunk that holds a deferred write, from several threads at once,
  could stop the program ("a write was deferred onto chunk ... during the iteration") although the
  write had been applied: the thread that applied it lowered the chunk's count after releasing the
  queue. Release builds only walked the queues once more.
- A write could be lost: a thread's deferred write to an element, then the chunk's constant
  written over it by the same thread (`a[i] = 0`, `fill_range_mt()`), while another thread read
  another element of the chunk. The constant was skipped as already there when that read applied the
  deferred write between the two looks of the test. A window of a few nanoseconds; found by reading,
  shown with a delay in the window. Every variant, threaded builds that compress during the regions.
- A program that includes only `chunk/zero_or_value_array.h` compiles again in a check build with the
  dynamic geometry: `range_ops.h` called a function declared after it.
- `zero_or_value::Array::compress()` called by the team inside a region: a thread already back from the
  call and reading the array could get a value of another array. The buffers of the chunks it compressed
  were released without waiting for the readers, as the other passes do.
- `zero::Array::resize()` to a smaller size ending inside a chunk: the elements past the new size go
  back to zero in that chunk's buffer. They kept the chunk materialised when all its elements were zero
  again (one buffer per array shrunk; the values read were right).
- `zero_any::Array::reclaim_second_values()` out of memory: `std::bad_alloc` leaves the registry as it
  was. Identifiers were freed twice at the next call, and chunks then read the value of others.
- A global `zero_any::Array` (or `pattern::Array`) filled after its construction reads its values during
  the static destruction: its chunks compressed to a second value read 0.
- `zero::Array<Bit>` compiled, and its destruction zeroed memory past its buffers: the elements
  of other arrays were lost. It is refused at compile time, as is `zero_any::Array<Bit>`, with a
  message that names `BitArray` (`chunk/bit_array.h`), which is not affected.
- `zero_or_value::Array::set_second_value()` that runs out of memory: the array keeps its old second
  value, and the call can be made again. The new value could stay half registered: `second_value()`
  gave it although the call had failed, and no array declaring it compressed its chunks any more,
  for the rest of the program. A `zero_or_value` array whose construction ran out of memory could
  also make a later one crash.
- An array built after `release_chunk_pools()` (static geometry, `zero_or_value` and `zero_any`,
  threaded builds) parks its buffers again: the call destroyed the per-thread lists themselves, and a
  later array's buffers were pushed onto destroyed vectors. The lists now give their storage back and
  stay usable.
- Registering more than 64 (variant, element type) pairs: the larger table of managers is owned
  before it is published. An allocation failure at that point left the readers a freed table.
- A large array destroyed inside a parallel region (dynamic geometry, its own allocators) no longer
  leaves its set of allocators and reuse lists registered for the life of the process: the set is
  destroyed at the next array destruction or re-chunk outside a region.
- A `zero::Array` that owns its allocators (a large array in a dynamic-geometry build) takes back the
  buffers its compressions release. They were parked on the shared list of the size, where the array
  never looks: each chunk written again after a compression took a new block and left the old one
  parked (six times the buffers after six rounds in `pool_accounting_validation`).
- Dynamic geometry: building a `BitArray` no longer changes the process-wide chunk size for the time
  of its construction. An array another thread of the region built at that moment was born with
  chunks 8 times larger, or with a size and an index split that did not match. A birth size no array
  has used yet is no longer registered from inside a region either (the tables it writes are read
  by the other threads): the `BitArray` is born at the process-wide size there, and
  `set_chunk_size()` refuses such a size there with a warning.
- Threaded builds: `need_load_balance_reuse_list()` no longer answers true when fewer buffers are
  parked than there are ranks, where `load_balance_reuse_list()` does nothing, nor right after a balance that left the remainder of
  the division on one rank.
- Destroying a `zero_any::Array` no longer empties the candidate lists of the `zero_or_value` arrays
  of the program: their queued chunks were scanned, left as they were, and never compressed by
  `compress_all()` or a phase end afterwards. Threaded builds without OMPT.
- A direct write by rank 4094 (`CHUNK_THREAD_CAPACITY` of 4095 or more) applies first the deferred
  writes other ranks queued on the chunk: it took them for its own, and one of them could replay
  over the newer value.
- `CHUNK_PHASES=between` with libgomp: the candidates counted to decide a pass at a region's end no
  longer include one per second value and rank of the `zero_or_value` arrays, which made the pass due
  at every look from four second values on.
- `CHUNK_AGGRESSIVE_COMPRESSION=1` where the library ends the phases itself (OMPT,
  `CHUNK_PHASES=auto`): the pass between two phases is skipped, as documented and as where the
  program makes the phase calls. It still ran at every region end.
- `finalize_parallel_phase_after_flush()` inside an active region does nothing, as
  `finalize_parallel_phase()`: it ended the enclosing phase under the team's other threads, which
  stopped at their next deferred write or wrote to queues just destroyed.
- `CHUNK_STATS`, serial builds: `zero_any` counts the bytes its compressions free, and the buffers
  released with an array. It counted neither: the report showed no byte freed.
  `pool_accounting_validation` compares the bytes freed with those taken, on every variant.
- `CHUNK_LOG=rechunk=debug`: the churn trace divides by the phases that ran. The phases ended by
  `finalize_parallel_phase()`, hence by `parallel_phase()`, were not counted, and the trace gave the
  chunks of several phases as those of one.
- `ChunkSizeAdvisor`: a candidate chunk that would hold -0.0 beside +0.0 is no longer forecast as
  compressed, and one full of the same NaN is. The advisor compared with `==`, a compression
  compares the bits.
- `examples/multi_mat/manage_ompt.cpp`, the OMPT tool given as a model: a nested region of several
  threads that never touches the arrays (a solver's inner team) no longer stops the program. The
  tool also clears the cached rank at the end of a region, as the library's.
- Serial builds: an element type so large that a chunk's buffer does not fit in the allocation block
  (2 MiB after `Runtime::init(false)`, 15 MiB otherwise) no longer stops the program at the first
  write. The slabs grow to hold it, as in threaded builds. `alloc_chunk_validation` covers it.
- `fast_alloc::SlabArena::resident_bytes()`, which is `noexcept`, no longer allocates memory: out of
  memory, it ended the program without a message.
- shrink_bench: the reference files of the `double` arrays are removed after the tests with the
  others; `--read_trace` reads back the trace of a `bool` array; the compression audit of the `zero`
  and `zero_any` builds, run inside a parallel region, did not look for the uniform chunks that no
  write had queued.
- `Runtime::init()` no longer warns that "chunk sizes can't be larger than one page": it compared a
  number of elements to bytes, and a type's slabs always hold its largest buffer.
- `Runtime::force_compression()`: a thread reading while it ran could get a value the element
  never held. The buffers it releases now wait for the readers; with `CHUNK_PHASES=between` it
  does nothing inside a region, as `compress_all()`.
  never held (audit C4). The buffers it releases now wait for the readers.
- Threaded builds: a thread that ends gives its reader slot back (`CHUNK_READ_RECLAIM_SLOTS`, 1,024).
  A program that had created more reading threads than that over its run, the std backend's or its
  own, sent every later one through a shared counter, on which a compression pass could wait long.
- Threaded builds: a compound write that changes nothing (`a[i] += 0` on a zero) no longer gives a
  compressed chunk a buffer because the thread has, or had, a deferred write on another chunk.
  `compress_all()` did not free these buffers, only `a.compress()` did.
- `CHUNK_PHASES=auto` (GCC's libgomp): a parallel region opened inside a region of one thread
  (`if(0)`, `num_threads(1)`) no longer stops the program at its first deferred write. Its threads now
  begin the phase, as they do with OMPT.
- `zero_or_value::Array::compress()` inside a parallel region, `CHUNK_PHASES=between`: it does nothing
  there, as `zero`'s and `zero_any`'s and as documented. It compressed, where nothing protects the
  other threads' writes in that mode, and lost some of them without a message.
  `explicit_compression_validation` calls it beside seven writers.
- `rechunk_to()` given up for lack of memory (`std::bad_alloc`), threaded builds: the chunks that
  were queued for compression before the call can be queued again. They stayed flagged as queued,
  in no list, and were never compressed afterwards.
- The compression statistics (`CHUNK_LOG=compress=info`, `CHUNK_STATS`) no longer count the temporary
  array of a `rechunk_to()` given up, nor an empty array with a reserved capacity at each re-chunk.
- Std backend, and the application's own threads: a thread keeps its rank until its last
  `thread_local` destructor. An array that is a `thread_local` object of the program could be
  destroyed under a rank already given to another thread: two threads then used the same per-rank
  structures, which have no lock.
- Std backend: a team's size and the schedule of its `for_runtime` loops are read once. Changed by
  another thread meanwhile, they made a reduction write past its results, or a loop run some
  iterations twice. A team is capped at 65535 threads.
- The slab arena writes its warnings and its report outside its lock: a sink (`logging::set_sink`)
  that uses an array there no longer blocks for ever. `Sink` documents the case left, a fatal record.
- `CHUNK_LOG_FILE` longer than the path buffer (4 KiB) is refused with a warning; the log was written
  to a file of the cut name.
- Serial builds: `compute_sum_allocated_size_tc_alloc()` counts bytes throughout; the slabs of
  `TCTypeAllocator` were counted in elements. An element size whose product with the type's size
  wraps is refused, and a value slab of 2 GiB or more no longer gets a negative capacity.
- Ring log (`CHUNK_RING_LOG_*`): usable from static arrays, and past 2^32 events.
- `zero_or_value::Array::set_second_value()` on an array already written, serial builds: the chunks
  fold to the new value once filled with it. Their counters still counted the old one, and the
  chunks stayed uncompressed until `compress()`.
- `zero_or_value`'s compression statistics (`CHUNK_LOG=compress=info`, `CHUNK_STATS`): a chunk
  constant to a value that is neither `T{}` nor the array's second value is no longer counted as
  compressed, and a constant partial last chunk is.
- `resize()`, `reserve()` and `push_back()` past the capacity, when memory runs out: the array keeps
  its elements, size and capacity, and `std::bad_alloc` can be caught. The size and the chunk count
  were changed before the allocations: the array's destructor then read past its chunk list and
  crashed. A constructor that throws no longer leaves a dead array registered. New harness
  `alloc_failure_validation`.
- `rechunk_to()` when memory runs out: `std::bad_alloc` can be caught and the array keeps its
  elements, size and chunk size. The process stayed at the size not reached, at which every later
  array was built, and a buffer refused inside the rebuild's parallel region ended the program.
  `RechunkDecider` gives such a re-chunk up with a warning.
- OpenMP without OMPT, GCC: a region with a smaller team between the writes of a phase and its
  `finalize_parallel_phase()` could overwrite deferred writes. libgomp ends the threads the smaller
  team does not need, and the memory of the writes they had queued went back for reuse. It is now
  kept until the phase end, as the std backend already did.
- Std backend: when a worker thread cannot be started (`ulimit -u`, a cgroup limit), the team runs
  on one thread, with a warning, instead of throwing `std::system_error` or ending the program.
- `fast_alloc::BlkAllocator::alloc_array()` built with `FAST_ALLOC_STD_ALLOC` is aligned to
  `fast_alloc::alignment` at every size. A slab is no longer lost when the arena's table of live
  slabs cannot grow.
- `compile_all.sh --tmp` refuses a directory that is a link, belongs to another user or is
  writable by others: it runs scripts from it, under a name anyone can guess in `/tmp`.
- CI: a GCC build with `CHUNK_PHASES=auto` on every push; `getting_started_ompt` runs wherever it
  is built. Three ThreadSanitizer suppression files that nothing used are removed.
- Documentation: what happens when memory runs out, `RechunkPolicy::dry_run` on by default, the
  bzip2 headers the benchmark needs.
- Test oracles that could not fail. The fuzz phase of `bench_and_test.py` looked for the
  checksum of its two runs in stderr, where it never is: it compares them now, and a run without
  one is an error. `shrink_bench --test_stl` exits with code 1 when a check fails. After a checksum
  miss, `shrink_bench --mode check` compared magnitudes: a lost negation passed.
  `differential_validation` took any refusal of `import_array()` for a pass, and
  `no_init_release_validation` a release that gave no memory back.
- `finalize_parallel_phase_after_flush()`: writes deferred after
  `finalize_parallel_phase_only_flush()`, against its contract, are applied by the ordinary drain.
  The walk of its own it had left them counted as pending: a check build stopped later, at the
  array's destruction ("counter drift"). The log now says what the program did.

- A compression pass reads the bound of its scan of the writer flags after its barrier, not before: a
  thread writing for the first time with a rank above every rank seen could be left out of the scan
  while missing the chunk's mark, and its write be lost. Found by an audit, never observed; shown in
  the C++ memory model by `formal/rank_bound.c`.
- std backend (`CHUNK_THREADS=std`): a wake-up could be lost and a team stay asleep for ever at a
  barrier, a team start or a team end. The notify of libstdc++ (gcc 16) reads its count of
  sleeping threads with a plain load, which could go before the write it announces. A fence now
  separates them. Seen with `CHUNK_PMP_SPIN_US=0`; the default 1 ms spin made it rare, not
  impossible. New ctest `team_sync_validation_storm`.
- `shrink_array::tbb::parallel_for(first, last, step, f)`: the number of iterations is computed in
  `std::size_t`. Near the end of the index type (`0` to `SIZE_MAX` by 2, `0` to `INT_MAX` by 2) it
  overflowed, and the loop ran no index at all, without a word.
- OMPT builds (clang with libomp): a host `#pragma omp teams` of one team, with parallel regions
  inside, no longer stops the program for "top-level OpenMP teams at once": libomp begins the
  league and those regions at level 0, and each was counted as a team. A league of several teams
  is still refused once an array exists. `concurrent_teams_validation` C and D.
- `zero_any`: two equal values of an aggregate with padding and no `CHUNK_VALUE_IDENTITY` hashed
  apart when their padding differed, and each took a second-value identifier. The padding is
  cleared before the hash, where the compiler can (`__builtin_clear_padding`: GCC 11, Clang 23).
- `CHUNK_THREAD_CAPACITY` at 65536 or more is ignored with a warning (channel `env`), as the std
  backend already did for its rank registry: a typo ended in a `bad_alloc` with no message.
- `CHUNK_STATS`: the report sums every rank that worked, not the first `omp_get_max_threads()` at
  the time of the report, which left out the ranks of a larger `num_threads()`.
- `zero_or_value`: the chunk's copy assignment, which did not compile once used, is deleted.
- CI: the Sonar analysis takes its coverage from the nightly runs of develop only; the Python
  tests' packages are installed with `--require-hashes`
  (`.github/python-tests-requirements.txt`, dependencies included); the nightly
  Spack check fails if it finds no library to look at. `formal/run_genmc.sh` accepts GenMC's own
  verdict lines only: a model that did not compile passed for the error a mutation expects.
- `zero_or_value` and `zero_any`: a compound write that leaves the element as it is (`+= 0`,
  `-= 0`, `|= 0`, `&= ~0`, `>>= k` on 0) no longer materialises a chunk folded to a constant. The
  write gave the chunk a buffer and, old value equal to new, neither the marking nor the counters
  queued it: it kept the buffer until a `compress()`. Such a write is now skipped, as zero already
  did for its first value. `mark_path_validation` scenario D checks it on every variant.

- fast_allocators: an out-of-memory in `SlabArena::deallocate()` or `recycle_batch()` (both
  `noexcept`) is reported (`FAST_ALLOC_FATAL`) instead of ending the process through
  `std::terminate` with no message; a new slab no longer leaks its header when its block cannot be
  allocated. The log's file stream (`CHUNK_LOG_FILE`) is published atomically: a thread logging
  while another read the configuration raced on it.

- `pattern::Array`:
  - `install_motif()` (and `import_chunk()` of a motif) left the chunk typed as the first value:
    a path that rebuilds a constant chunk from its type would have read it as zeros. It is
    typed as a motif, as a compression types it.
  - The completion rule now also queues the write of the last element below `size()` of an
    array's partial last chunk, whose tail is never written; before, only the chunk's own last
    element counted, and such a chunk filled in order was never queued.
  - `reclaim_motifs()` is refused inside a parallel region and counted in
    `MotifStats::refused_parallel`. It ran there, where its mark can miss a chunk compressed
    meanwhile, and the motif of that chunk be handed to another.

- `docs/getting_started.md` (+ `_fr`): the phase example shows the `if constexpr
  (needs_explicit_phases)` that the text referred to as "as above", and `getting_started_ompt` is
  said to refuse an OpenMP library without OMPT, not every library without it (a serial build
  compiles it).

- Serial builds (counter mode): `fill_range()`, `copy_range()` and the bit-packed bulk store tried
  one constant on an array's partial last chunk. There the counters also count the tail past
  `size()`, so both constants may look full; the element check refused the first and the chunk
  stayed materialised although it held the second. A refused constant now lets the other be tried.

- The re-chunk (`release_sources`, the second-value index of the refill) and the chunk-size scan
  chose their branch by the build's variant flags (`chunk_config::use_zero`, `use_zero_or_value`),
  not by the array's chunk type: in a build holding several variants, a `zero_or_value::Array` took
  `zero`'s path, and a `zero::Array` failed to compile against `zero_or_value`'s. They test the
  type now (`is_zero_chunk_v`, `is_zero_or_value_chunk_v`), as `range_ops.h` does.

- `import_chunk()` on a chunk wholly past `size()` (the chunks of a `reserve()`): the motif branch
  computed `end - begin` with `end` below `begin`, which wrapped, and the import allocated that
  many elements (`pattern::Array`: aborted). Such a chunk holds no element; nothing is imported.

- Deferred-op and context pools: one pool per object size and arena, whatever type of that size a
  thread uses first. The pool was keyed on the first type: after a phase end's registry reset, a
  thread whose first op of that size was of another type bound a new pool and cut a new slab, while
  the old one kept its free list and the blocks other threads handed back to it, unused until that
  type came first again. Memory only, bounded; `pool_accounting_validation` case 7.

- `pattern::Array`: a read of a motif chunk could return `motif[j]` plus a constant's second value,
  a value the chunk never held. The pointer came back to the reader's motif through a constant:
  a writer materialised the chunk, a pass made it constant, a writer materialised it again, and a
  second pass, on another thread inside the region, switched it back to the same motif while the
  first pass was still in its grace period. The reader's re-check then passed. A pass inside a
  region that compresses to a motif now waits for the readers in flight first, once per batch.
  The GenMC model `formal/motif_offset.c` checks the two-pass case (`TWO_PASSES`, mutation
  `MUT_NO_MOTIF_WAIT`); `docs/algo_pattern.md` section 6 described the ABA as harmless.

- `parallel_phase([] {})` ends the phase again in the OMPT builds (clang with libomp). At -O2 and
  above, LLVM's OpenMPOpt deleted the region because it had no side effect, so there was no
  `parallel_end` callback and no phase end: the chunks zeroed by serial writes stayed materialised.
  The team body now has a compiler fence, which emits no instruction. In `rechunk_validation`, the
  serial pass of `max-size` now ends the phase that its writes opened. This fixes the 9 `dyn`
  failures (`pool_accounting_validation_*_dyn_*`, `rechunk_validation_*_dyn_max-size`) seen with
  clang 22 and 23.
- The README and `docs/getting_started.md` say that a build of the repository is tuned for the machine
  that compiles it, and how to install for others (`-DCHUNK_NATIVE_TUNING=OFF`).
- The source checks cover what they say (audit D10): license headers on the `.c`, `.cu`, YAML, TOML and
  suppression files and the scripts without a suffix; raw reads on a line that starts with `*`; a root
  without sources is an error.
- CI (audit D8): `check_doxygen` runs on the C++20 branches, a `ctest` selection that matches no test
  fails, and Spack, the apt.llvm.org key and `clang-format` are checked against known values.

- Examples: `vectorisation_demo` read elements other threads were still initialising (the
  calculations index through a shuffled permutation, after `nowait` loops): a barrier now follows
  the initialisation, and every loop shares the interval out the same way (`schedule(static)`).
  `vectorisation_demo` and `simple_array` mark their phases without OMPT (libgomp): their
  regions write chunk arrays.

- `pattern::Array`, check builds (Debug, `CHUNK_CHECK_OPTIM`): the motifs are read-only once
  registered, so a raw store through a motif's address faults instead of changing every chunk with
  that motif. `docs/api.md` says what `a(i) = v` without `alloc_chunk()` does in each build. Release
  builds are unchanged.

- Campaign scripts (audit F). `--pool`: a job killed outright is recognised after 15 minutes
  (`CHUNK_POOL_DEAD`), where the others waited up to 6 hours for its reference, and the units it
  had claimed are named at the end; a pool is kept 30 days after its last use, not 7 after its start.
  `multi_launch_stress.py`: a run is killed after `--run-timeout` (6 h by default), and a run that
  hangs or cannot start stops the campaign with an error. `bench_and_test.py --rerun-failed` no
  longer hangs on the test it replays, refuses a list another user owns or can write (it holds
  commands), and exits 3, not 0, when failures remain that cannot be replayed. Its summary compares
  the compression-only configurations to their base configuration's `vector`, memory guard included.
  `thread_speedup.py` reads `OMP_PROC_BIND=true` as `close`.

- `shrink_gui` (audit F). A run waiting for another one no longer gives up when `squeue` fails to
  answer. A run whose `meta.json` cannot be read is listed as such, instead of no list at all. A call
  without an answer is given up (3 minutes, 30 for those that change or move something), where the
  table stayed frozen. A submission of N jobs refused on the way offers to stop those already
  accepted. The site file's templates are checked as they will be used (lone brace, `{x!r}`). A
  failed fetch no longer stops those after it.

- `bench_and_test.py` keeps its timings when it is stopped from outside (`scancel`, `ccc_mdel`, the
  job's time limit, shrink_gui's stop): they were only written at the end of the campaign.
  `bench_summary.csv` is rewritten after each measured point, so a `SIGKILL` loses the current one
  only; `SIGTERM` now ends the run as Ctrl+C does (partial summary, "end" event, `--pool` stopped,
  the ctest tree killed), with exit code 143.

- `zero_any::Array<long double>` built with Clang: a write into a uniform chunk could crash
  (SIGSEGV). The marking filter read the read-only first-value buffer through a 16-byte atomic
  load, which Clang may emit as a compare-and-swap, a write to the processor (`cmpxchg16b`: seen
  with clang 18, `-march=native`). Elements wider than 8 bytes are no longer read that way, as with
  GCC, except by clang 23 or later with AVX, whose load is a plain one.
  `second_value_registry_validation`, case G.

- Serial dynamic builds with `CHUNK_DYN_MAX_SIZE` at 65536 or more: a chunk of 65536 elements or
  more never compressed again once written (`zero`, `zero_or_value`), its 16-bit counters unable to
  reach the chunk size; the values stayed right. The counters are 32-bit in those builds only
  (audit B10). `rechunk_validation`, case `max-size`.

- `CHUNK_STATS` "reuse pool bytes" and the per-size breakdown count the buffers parked on an
  array's own lists too (a re-chunked array with a chunk table of 16 MiB or more), as documented;
  the breakdown gives the affinity key of each line (audit B11). `pool_accounting_validation`.

- The slab metadata heap says why the process stops when it cannot map a chunk. It threw
  `std::bad_alloc`, which its `noexcept` callers turned into a bare `std::terminate()`; it now ends
  in the library's fatal report (size, cause, backtrace), as the arenas do. Seen first with
  `vm.overcommit_memory=2`, where each 4 MiB chunk is charged whole when it is mapped (audit B8).
  `slab_meta_validation`, "out of memory".

- The slab metadata heap gives back to the other threads what one thread frees for them. A freed
  object stayed with the freeing thread, so a thread destroying the slabs of the others (an
  allocator set at a re-chunk) piled the objects up while the others mapped new chunks: 84 MiB in
  1000 re-chunks of a 512 MiB array on two threads. `slab_meta_validation`, "freed by another
  thread".

- Dynamic builds, arrays with their own allocator set (chunk table of 16 MiB or more): the set
  of allocators and reuse lists, one per rank, is destroyed once the array has left it
  (re-chunk, `clear()`, destructor), its empty slabs going back to the value arena. Each re-chunk
  left one behind for the life of the process, which every later drain and trim at that size
  walked (audit B8). A set that still holds a block is kept and tried again at the next one.
  `pool_accounting_validation`, case 6.

- `pattern::Array`: a motif reclaim gives the region's empty segments back. A segment belonged for
  good to the first chunk size that took it, so after 16 sizes of one element type (dynamic
  builds) no other size was compressed to motifs, even with every array destroyed, and the pages
  of the freed motifs stayed resident. `pattern_validation`, case V.

- A compression pass run by a smaller team than the writers' left the upper ranks' candidates in
  their lists, so their chunks stayed materialised until a larger team passed: `zero::Array` on
  every threaded backend (OpenMP after a region with more threads than the default team; the std
  backend with TBB, when TBB starts some of the team's tasks late), `zero_any` in OMPT builds. The
  pass now sweeps the ranks past its team in every variant. No value was wrong. Seen in the CI
  (`tbb_validation`, "folded", under TSan); `thread_growth_validation`, "shrunk team".

- `rechunk_to()` on a `reserve()`d, empty array changes its geometry and keeps the capacity: it
  stayed at the old size with a `set_chunk_size refused` warning. `RechunkDecider::consider()`
  logs and measures only a re-chunk that was done: a refused one booked an event, then an
  "after" measurement of no gain banned coarsening the array for the rest of the run (audit B9).
  `advisor_edge_validation`: cases `reserved`, `phantom`.

- Documentation against the code (audit E3, E5): the default of `CHUNK_LOG` is
  `warn,rechunk=info`, not "warnings and errors only" (README, `docs/api.md`, `log.h`);
  `CHUNK_VARIANTS` (environment_variables.md), `CHUNK_RECHUNK_SWEEP_ADVISE`,
  `CHUNK_SECOND_VALUE_MAX_IDS` and `CHUNK_SECOND_VALUE_REGION_BYTES` (developer_settings.md)
  documented; `copy_range`, `copy_range_mt` and `transform_range_mt` state that their source must
  not read the target; `docs/threading_backends.md` marked as the record of the `threads` branch,
  the phase contract being `phases.h` and `docs/api.md` §6.

- `pattern::Array` rewritten in bulk -- `copy_range`, `copy_range_mt`, `transform_ranges_mt`,
  `transform_range_mt` -- over chunks that hold a buffer: the chunks were queued only when they
  could be uniform, which a motif is not, and stayed materialised (0 motif chunks of 64 in the
  new `pattern_validation` case U, 64 after). The bulk paths now apply the element path's
  completion rule: a span that writes a chunk's first or last element queues it, and the pass
  decides whether it is a motif.

- `transform_ranges_mt` documentation (`docs/api.md`, `range_ops.h`): a span where every source
  is compressed calls `op` once, but the target chunk takes a buffer unless it already holds the
  result, and the next compression pass folds it back; the docs said it stayed without a buffer.

- `fill_range`, `copy_range` and their `_mt` forms on an array whose size is not a multiple of
  the chunk size: the last, partial chunk made uniform was never queued (`zero_any`, and
  `zero_or_value` at its second value) -- the filter read offsets S/2 and S-1, past `size()`,
  where the buffer keeps the old constant -- and stayed materialised, where the element loop
  folds it. The filters, and the offsets the `_mt` forms store as relaxed atomics, now count the
  elements below `size()`, as the element path does; this also closes a formal data race between
  `fill_range_mt` and a concurrent element write on that chunk. Serial `BitArray`: a partial last
  chunk set all-true by a bulk write now folds, as with the element loop.

- `shrink_array::tbb::parallel_for` on the serial backend: the body ran without
  `finalize_parallel_phase()`, which a serial build needs for `zero_any` and `pattern` (it drains
  their compression backlog): chunks made constant by the call stayed materialised (all 64 of
  the `tbb_validation` case, before). The adaptor now ends the phase on every backend.
  `docs/api.md` and `phases.h` no longer call the phase functions no-ops in serial builds.

- `zero_or_value::Array::compress()` in OMPT builds (clang, libomp): the chunks queued by writes
  made outside any parallel region were not folded -- their pass comes at the end of the next
  region -- and the audit left them materialised. `compress()` now drains this array's
  candidates first in those builds too, as `zero::Array::compress()` does. Seen in the clang
  nightly (`alloc_chunk_validation` zero_or_value, case `compress()`).

- `bool_arrays` example under the std backend (`-DCHUNK_THREADS=std`): its loop was a
  `#pragma omp for` inside `parallel_phase()`, ignored there, so every rank wrote every element
  (a data race TSan reports). The team shares the loop itself now,
  `pmp::current_team().for_static_chunks(0, n, 1, ...)`, on every backend (as `getting_started`).

- `zero::Array::compress()` called inside a parallel region by several threads at once, each on
  its own array, every thread draining every rank's candidate list at the same time: corrupted
  lists, `std::length_error` or SIGSEGV (`multi_mat` under OpenMP aborted on every run, since the
  drain `compress()` gained earlier in this release). Inside a region `compress()` now drains the
  calling thread's list only, this array's candidates; the chunks other threads queued wait for
  their next pass.

- **Short-lived threads no longer grow the process** (threads of the application's own: the std
  backend, the TBB adaptor). Each thread that made or freed one slab header mapped 4 MiB of
  address space for the slab metadata heap and left it behind when it exited: 2 MiB resident per
  such thread with transparent huge pages, without bound (a thread writing 2 MiB of new values
  cost 4 MiB). A thread that exits now leaves its chunk and its free lists to the next thread, so
  the heap maps no more chunks than there are threads alive at once
  (`slab_meta_validation`). The list of the caches left is guarded by a mutex: the spin lock of
  its first version could hang a program with more threads than cores (one run in 120 of
  `std_thread_validation` under ThreadSanitizer).
- **`RechunkDecider::consider()`: an array built at the address of a destroyed one starts
  afresh.** The decider kept its state by address alone and never dropped it: a work array
  recreated at each step (a local array in a time loop, a reused `std::vector<Array>` slot)
  inherited the dead array's back-off (not analysed for up to 8 ticks), its coarsening ban, its
  anti-reversal sizes, and a pending "after" measurement that then compared two unrelated arrays.
  Each array object now has a number of its own (`instance_serial()`), and a state left by
  another object is dropped. New `RechunkDecider::forget(key)`, for an array about to be
  destroyed or a caller of `observe()` that reuses a key, and `tracked()`.
- `zero_any` on `std::complex`, `std::array` and the aggregates declared with
  `CHUNK_VALUE_IDENTITY`: the marking filter (two elements of the chunk already at the written
  value) and the `elsewhere` clause now apply to them too. Their elements are stored and, by the
  filter, read part by part through lock-free relaxed atomics (the scalars as before, whole); a
  torn read only costs a hint. Before, they skipped the filter, and a chunk of theirs compressed
  to V, mixed, then uniform at W stayed materialised. `CHUNK_VALUE_IDENTITY` also writes
  `mut_parts()`, the members by reference. `compress_roundtrip_validation`'s `third-value` case
  runs on `std::complex<double>` and a three-`double` aggregate too.

- `zero_any`: a chunk compressed once to a value V, then rewritten with varied values, then
  uniformly at a third value W, was never queued again and stayed materialised for good,
  `shrink_to_fit()` included (it only drains the candidate lists). None of the marking clauses
  saw it: no write left V (the chunk was mixed), and the chunk already had a second value. The
  rule gains a clause, `elsewhere`, for the scalar types: a write of a value that is neither zero
  nor the chunk's second value, behind the same two-element filter as the discovery of a second
  value. The pass already compressed such a chunk at W. `compress_roundtrip_validation` gains the
  case `third-value`; `docs/algo_zero_any.md` §4 lists the clause.

- The first program of the README and of `docs/getting_started.md` (`parallel_phase()` around a
  `#pragma omp for`) was said to run once, serially, without OpenMP. With the std backend
  (`CHUNK_THREADS=std`) the lambda runs on every rank of the team and the pragma is gone: every
  rank ran the whole loop and wrote every element at the same time as the others, against the
  library's own thread rules (the values came out right only because all ranks wrote the same).
  The text now says what each backend does and gives `pmp::current_team().for_static()`, which
  every backend shares out; `examples/getting_started/getting_started.cpp`, a test of the std
  builds too, uses it. `pmp::current_team()` and `for_static` are listed in the public interface
  (`docs/api.md`, `scripts/public_api.txt`): `phases.h` already pointed to them.

- `zero_any`: materialising a chunk compressed to a second value filled the new buffer from the
  chunk's slot, then published it against whatever constant the chunk held at that moment. Without
  a writer flag (`alloc_chunk()`) nothing keeps a compression pass away: a chunk that another thread
  materialised, wrote and a pass recompressed to another second value in between took a buffer of
  the old value, and the writes were lost. The fill value is now read from the constant loaded
  before the fill, the publication expects that very constant, and `alloc_chunk()` looks again while
  the chunk is still constant. Found by reading; no harness reproduces the window.

- `rechunk_to()` drained the array's deferred writes at the old geometry without `force`, against
  the rule `flush_pending_deferred_ops()` states for a re-chunk: the pending counter can read 0
  while an op is queued. Such an op was missing from the refill; the forced drain just before the
  swap then applied it to the old storage, which the swap throws away: a lost write. The first
  drain is forced too.

- `rechunk_to()` on an empty array changed the geometry of the whole process: its path for an
  empty array went through `set_chunk_size()`, which makes the size the calling thread's active
  one, and every array built afterwards was born at it. The path now puts back the sizes it found,
  as a re-chunk with elements does. `rechunk_validation` gains the case `empty-ambient`.

- `rechunk_to()`, and so `rechunk_all_to()` and `RechunkDecider::consider()`, called inside a
  parallel region (or, std backend, an open application phase) went ahead: it swaps the storage,
  switches the process geometry and drains every rank's queues while the other threads still read,
  write and allocate at the old one, corrupting the allocators silently. It is refused now, with a
  warning in every build, like an invalid size.

- The read-only first-value buffer: the result of its `mprotect(PROT_READ)` was ignored. A failure
  left the buffer every chunk compressed to the first value shares writable, without a word: a stray
  store through it would have changed them all. Fatal now, as a failed `mmap` of it already was.

- `check_doxygen` needs Doxygen 1.9.8 (the version the documentation is made with), not 1.9: a
  1.9.1 reported 135 warning lines on sources it misreads, whatever the change under test; it is
  now skipped (77) before 1.9.8, as it was before 1.9.

- `CHUNK_VALUE_IDENTITY(Type, members...)` now also writes `hash()`: the 64 bits `zero_any`'s
  second-value index mixes, every member folded (`internal::value_hash_bits`, moved to
  `same_value.h`, calls it first). A `ValueIdentity` without `hash()` is still hashed on its first
  8 bytes, so an aggregate of two doubles whose first is shared degraded the index past 64
  constants (lookups back to the chain scan, `reclaim_second_values()` refused). A hand-written
  specialisation can add `static std::uint64_t hash(const T&) noexcept`.
  `second_value_registry_validation` gains phase F (200 such aggregates).

- `rechunk_all_to()` walked the element type's array registry while each `rechunk_to()` it called
  registered its temporary array in that same registry and erased it again. When the insertion
  reallocated (a `std::vector` at capacity; `zero_any`'s 17th key, which moves its small table to the
  large one), the walk went on through freed storage: a heap-use-after-free under ASan, a wild call
  through a garbage key at worst. The keys are now copied first, then re-chunked. `index64_validation`
  gains the case `rechunk-all-16` (dynamic builds: sixteen `Array<float, int>`); under ASan, without
  the fix, it stops on the heap-use-after-free for `zero` and `zero_any`.

- OMPT builds: `compress_now_and_trim_pools()` (through `TypeStateRegistry::trim_reuse_pools()`)
  could deadlock in `SlabArena::advise_recycled()`. With `CHUNK_RECLAIM_THREADS` other than 1 the
  advice runs from a team opened under the arena's lock; the team's `parallel_end` ran the phase
  end on the same thread, whose arena report (`CHUNK_LOG=info` and above) takes that lock again.
  The OMPT callbacks are now suspended around the call, as for the compression pass.

- `pattern::Array::install_motif()` (and so `import_chunk()` of a motif chunk) stored a null values
  pointer and returned `true` when `MotifRegion<T>` refused the motif (no segment left for its size:
  the region full, or more than 16 chunk sizes used in a dynamic build). The chunk then read as a
  buffer of its own at address 0: a SIGSEGV at its first access. It now returns `false` and leaves
  the chunk at the first constant, as documented in `docs/algo_pattern.md` §3; `import_chunk()`
  writes the elements instead. `pattern_validation` gains case T (`unsigned short`, every segment
  taken by other sizes); without the fix it ends in a SIGSEGV.

- `zero`, threaded builds: a bitwise compound operation that leaves a compressed chunk's constant
  alone (`|= 0`, `<<= 1`, `&= x` on a zero chunk) materialised the chunk for good, a 0 -> 0 write
  being never queued. The operation is now tried on the constant first, as the serial counter build
  already did. The same for `+= 0` and `-= 0` (`arithmetic_assign`), which now return before the
  write when the element is zero and the operation keeps it (no deferred op queued).
  `alloc_chunk_validation` gains the case `noop compound`.

- `zero_or_value`, a NaN second value of a `long double` (and of a `std::complex` or `std::array`
  of them): `same_value()` never held for it and the order of the second-value index took a NaN
  for equivalent to every key, which is no strict weak order. In a serial build the arrays declared
  after it were aliased to its block and read NaN from their compressed chunks. A NaN is now an
  equivalence class of its own (sign and value bytes), ordered after the numbers.
  `signed_zero_validation` gains the cases `long double NaN`.

- `zero::Array::compress()` only scanned for the residual, against its documentation (a full
  compression pass). It now drains the queued candidates first, as `zero_or_value::Array::compress()`
  does. `alloc_chunk_validation` gains the case `compress()` (not for `zero_any`, whose `compress()`
  reports only).

- `zero_or_value::Array::set_second_value()`, the chunks still queued: a chunk full of the old
  second value and not yet folded stayed in that value's candidate list, and the type-wide pass
  (`compress_now_and_trim_pools()`, the end of a phase), which sweeps a list with the record of
  its value, folded it onto the old read-only block after the call -- on an array that no longer
  knew the block, so the next write was a SIGSEGV again. The call now drains the array's own
  candidates first, as `resize()` does, before it gives the folded chunks a buffer. OpenMP builds
  (a serial build queues none). `alloc_chunk_validation` gains the cases `queued` and `queued T{}`.

- `zero`, with `-DCHUNK_STD_ALLOC=ON`: a fresh buffer was left at the zero bytes `calloc` returns,
  and `zero_fill_fresh()` filled it with `T{}` only for the pooled allocator. For a class type
  whose `T{}` is not all-zero bytes (`struct S { int v = 7; }`), the rest of a chunk that a write
  had materialised read 0 where a `std::vector` reads 7. The fill now also runs for every
  non-arithmetic `T` on the std path (threaded and serial). `zero_or_value` and `zero_any` were
  not concerned. `alloc_chunk_validation` gains the case `nonzero T{}`.

- `zero_or_value::Array::set_second_value()` on an array whose chunks were already compressed to its
  second value left them on the old value's read-only block, which the array no longer recognised
  after the call (also when going back to `T{}`): the first write into one was a SIGSEGV, and so
  was its release. The call now gives each such chunk its own buffer holding the old value, as
  `alloc_chunk()` does; they fold again once written and queued. `alloc_chunk_validation` gains
  the cases `redeclare` and `redeclare T{}`.

- `Runtime::force_compression()`: its documentation promised every pending candidate and asked for
  no quiet point. It folds the calling thread's list only, and without the writer/compressor
  handshake (a null proxy), so a write from another thread onto a candidate it folds is lost.
  `chunk/runtime.h`, `docs/api.md` and `docs/api_fr.md` now say so: a sequential point, one call
  per thread to fold every rank's list. No code change.

- `zero_any`: the second-value index hashed only the first 8 bytes of a value, and
  `index_publish()` doubled its table at every failed publication even once the index was
  degraded. For a type wider than 8 bytes (`std::complex<double>`, `std::array<double, N>`,
  `long double`), about 65 constants sharing their first 8 bytes degraded the index, and every
  further compression of such a constant doubled the table until `bad_alloc` in a `noexcept`
  function. The hash now covers the whole value, in agreement with `same_value()`; a degraded
  index no longer grows. `second_value_registry_validation` gains phase E (200
  `std::complex<double>` constants with one real part).

- `zero_any`: two kinds of value were still hashed in part only by the second-value index:
  `long double`, through the `double` it converts to, and an aggregate of integers without
  `CHUNK_VALUE_IDENTITY`, on its first 8 bytes. Past 64 constants alike in that part the index was
  degraded: lookups back to the chain scan under a lock, `reclaim_second_values()` refused; the
  values stayed right. Both are now hashed whole. An aggregate with padding or a floating-point
  member still needs `CHUNK_VALUE_IDENTITY` (or a `hash()`). `second_value_registry_validation`
  gains phases G and H.

- `pattern`: a compound `*=`, `/=` or `%=` on a chunk compressed to a motif dropped the write when
  the result equalled the motif's offset, taken for "still the second value", and the marking
  after it tripped the invariant "a motif chunk read without its offset slot" (values wrong
  otherwise): `operators_validation` of `pattern` at chunk size 256, ~70 % of runs at 48 to 96
  threads. The chunk is now materialised first, as the assignment and the deferred replay already
  did; in 0.4.1 (`21b747486`). `pattern_validation` gains the compound operators on chunks
  sharing a motif, and `*= 0` on a motif at offset 0, which aborted at 1 thread.

- `zero`: a deferred `+=` / `-=` (its replay, `execute_simple_operation_async`) stored the value
  and marked nothing, where the direct path marks the chunk: a `-=` bringing a chunk's last
  non-zero element back to zero left it materialised for the run, and `shrink_to_fit()` never
  folded it. Values were right. Found by the stress tests' forced deferrals
  (`compound_ops_validation`, zero 1024, even at 1 thread); in 0.4.1 (`c262d5e93`).

- Overflow guards on sizes near the limits (`8a513a0ad`): `SlabArena::allocate_locked` compares
  by difference and refuses a slab past `SIZE_MAX / 4`; `slab_meta_heap` sends a request past its
  bound to the global heap before rounding (a size near `SIZE_MAX` rounded to 0);
  `ArrayChunkBase::chunks_for()` stops the run past `INT_MAX` chunks instead of wrapping the chunk
  index.

- `load_balance_reuse_list()` crashed (SIGSEGV) in the `zero_any` and `zero_or_value` builds:
  it read the `zero` variant's free-block lists whatever the build, and indexed them for every
  rank up to the rank bound, past the end of a list that variant never sized.
  `need_load_balance_reuse_list()` read the same wrong lists, so answered `false`. Both now read
  the build's own variant, at the ambient geometry, for the ranks its lists hold.
  `pool_accounting_validation` calls them with buffers parked.

- OpenMP builds: destroying an array woke the whole team to park its buffers, even a small
  array in a serial program. 2,000 arrays of 65,536 `double` (257 chunks) took 2.5 s to destroy
  at 320 threads on Turin (1.2 s with `OMP_WAIT_POLICY=active`), 0.01 s at 1 thread, and the
  spinning workers slowed the next creations. The park step of `clear_core()` (`zero`,
  `zero_or_value`, `zero_any`) now takes the team only above 500 chunks and outside a region,
  the bound the census already used: 0.012 s at 320 threads, as at 1 thread.

- `zero_any`, GCC builds: the second-value registry's lock-free lookups (`index_table`, `head`,
  `region_begin`) shared a cache line with what every registration of a new value writes
  (`insert_mutex`, the cached `tail`), so threads registering values slowed the others' lookups.
  The written fields (`insert_mutex`, `tail`, `region_used`, `free_ids_count`) now each fill
  their own 128-byte line (`chunk/internal/isolated.h`: `IsolatedAtomic`, `IsolatedMutex`,
  `IsolatedValue`, alignas on the type, whatever the linker puts next to them). GH200,
  `shrink_bench zero_any@dyn`: GCC 8.07 -> 7.53 s at 128 threads, 8.30 -> 7.68 s at 256 (the
  init loops that register the second values 1.50 -> 0.76 s); LLVM, whose layout already kept
  the lock apart, unchanged within 2 % (`2c34ddaf4`).

- LLVM OpenMP builds at 256 threads (GH200, `zero_any`): the write path's Dekker flag
  `dekker::asymmetric_mode`, read by every write, shared its cache line with
  `num_thread_flushing` (one `fetch_add` / `fetch_sub` per flush) and the heavy-barrier counters:
  `alignas(128)` on a variable aligns only its start, and the compiler packed other globals after
  it. 92 % of the cycles of `assign_impl<double>` stalled on that line; the init loops of
  `shrink_bench zero_any@dyn` took 5.1 s instead of 2.0 s, slower at 256 threads than at 128.
  These globals are now `IsolatedAtomic<T>` (`alignas(128)` on the type, `sizeof` 128): llvm 256
  threads 10.5 -> 7.5 s, computation unchanged, gnu unchanged (its layout was not exposed).
  Validated with the harnesses (`-DCHUNK_BUILD_VALIDATION=ON`, Release) on MI300A: OpenMP GCC 16.1
  and LLVM 22.1.6 554/554, std 538/538, serial 525/525 (`5cdb0c5a8`; its message's "21/21" counts
  the source checks only, the harnesses were not built).

- A Clang configure at the CEA failed (`Could NOT find Threads`): the default
  `CHUNK_GCC_TOOLCHAIN_DIR` was `/ccc/products/gcc-15.2.0`, which holds no GCC installation (it
  is under `system/default`), and its `--gcc-toolchain=` came after the caller's own in
  `CMAKE_CXX_FLAGS`, so it won: clang linked nothing (`crtbeginS.o`, `-lstdc++` not found). The
  default is now `/ccc/products/gcc-15.2.0/system/default`, a directory without `lib/gcc` is
  ignored with a warning, and nothing is added when `CMAKE_CXX_FLAGS` already holds a
  `--gcc-toolchain=`.

- Without OMPT (GCC's libgomp), a bare `#pragma omp parallel` -- `begin_parallel_phase()` and
  `finalize_parallel_phase()` both forgotten -- left values wrong with no message in a release
  build once the team size changed between regions (`zero_any`, 4 elements in 2^18). The check
  on a write deferred by a thread that skipped `begin_parallel_phase()` now runs in every build,
  release included: the program stops with a message instead. It sits on the deferred path
  only, which a normal run almost never takes: no cost on the write path. A program that forgets
  only `begin_parallel_phase()`, which read back right in release, now stops too, as it already
  did in check builds. `phase_protocol_validation` gains the case.

- OpenMP builds: two host threads using the arrays at once outside any parallel region (an
  application's `std::thread`s, a thread pool) both took rank 0 -- every thread outside a region
  is rank 0 -- and shared its unlocked structures: "double free or corruption" or a hang, with
  no message. Level 0 is now held by one host thread at a time, from its first
  rank there until a phase boundary (`begin_parallel_phase()`, the phase's end, a top-level
  region under OMPT) or its exit; a second thread taking a rank there meanwhile stops the
  program, in every build, with a message pointing to `CHUNK_THREADS=std`. Checked only when a
  thread fills its rank cache: no cost on the write path. Not seen: the master, its cache filled
  in a region, writing outside one while a single other thread does. New harness
  `foreign_threads_validation`.

- `arr(i)`, the raw reference, written on a chunk compressed to the first value: the write went
  into the buffer that all such chunks of every array of `T` share, and changed that element in
  all of them, silently. The buffer is `const` now, in read-only memory: the write faults at the
  culprit, in every build, at no cost. New harness `raw_ref_validation`.

- `arr(i)` written on a chunk compressed to a second value, the same misuse: `zero_or_value`'s
  block of that value (and the `true` block of `bool` and `Bit`) was writable, so the write
  changed the element in every chunk of every array of `T` compressed to that value, silently;
  `zero_any`'s second-value region was readable and writable without holding anything, so the
  write was lost and `arr(i)` read 0. Every build now faults at the culprit: the `true` block is
  `const` (`.rodata`), each `zero_or_value` block is filled once to the widest chunk and made
  read-only (`mprotect`), carved from 2 MiB reservations, and the `zero_any` region is
  `PROT_NONE`. No cost on the read or write path; a block is rounded up to a page (at most 3 KiB
  more per distinct second value, for 1- and 2-byte types). `CHUNK_MM_PROTECT` now only moves the
  first-value buffer to a mapping of its own. `raw_ref_validation` gains the two cases.

- `zero_or_value` with a class element type whose `ValueIdentity` keeps `-0.0` apart and which
  has an `operator<`: its second values were keyed by `operator<`, which takes `{-0.0}` and
  `{+0.0}` for one key, so a second array's `-0.0` chunks went unmatched (64 of 64 kept instead
  of 0). `ValueIdentity<T>` may define `less()`, the order of its `same()`, which `ValueLess`
  uses; `CHUNK_VALUE_IDENTITY` writes it; a hand-written specialisation without `less()` no
  longer compiles with `zero_or_value` (a `static_assert` says why). `signed_zero_validation`
  gains the `second-value-keys` case.

- Coverity, analysis of 2026-12-08 (5 new defects): the vendored `ankerl::unordered_dense` index
  storage no longer allocates for zero groups (an `allocate(0)` block that `clear()` would never
  give back; unreachable, as a table always has a group); `RechunkDecider` takes its policy by
  `const&`; the bench's `compress_file` / `decompress_file` have no code after branches that all
  return.
- nvc++ builds the library again (nvhpc 26.3; the nvhpc section of `compile_all.sh` is off by
  default, so nobody had seen it fail). Three front-end problems, each worked around (each also
  reduced to a few-line reproducer):
  - every nvhpc since 22.2 rejects an in-class `static inline V& x = x_storage_.value;` member
    of a class template ("has already been initialized"). The 24 such references (the
    `Immortal` recipe of `internal/immortal.h`) are declared in the class and defined after it;
    still references to constant-initialised storage, with unchanged uses;
  - nvc++ does not know `#pragma omp masked`: `master` under `__NVCOMPILER` (`pmp::Team::masked`
    and two validations);
  - since nvhpc 25.9, a constraint `requires(const P& p) { p.operator bool(); }` is false when
    `P` was given through an alias, so `bool b = bits[i]` found no conversion on a `BitArray`.
    `ElementRef`'s `operator bool` is constrained by `is_packed_bit_v<T>`, like the proxy's.

## Unreleased -- branch `gpu` (experimental, in no release)

The GPU arrays (`chunk/public/chunk/device/`, `shrink_array::device`) and what goes with them,
on the `gpu` branch only: none of it is in 0.4.1 or an earlier release.

### Added

- `DeviceBitArray<S>` (`chunk/device/bit_array.h`, be8c6d3bc): the `BitArray` on the GPU,
  `device::Array<Bit, S, zero_or_value>`, bools packed 32 to a word, second value always `true`.
  A warp composes each word from two ballots (a plain store for a whole word, atomic `and` / `or`
  otherwise); `compress()` by word; `assign(state)` / `image()` move a chunk as its S / 8 bytes, and
  `export_array` / `import_array` (`chunk_exchange.h`) take a host `BitArray`. The facades
  (9f16917a6): `KokkosBitArray<S>`, `KokkosBitDynArray`, `ArcaneBitArray<S>`, `ArcaneBitDynArray`,
  whose write-phase element takes `|=`, `&=`, `^=`. Checked by `device_bit_validation`,
  `device_bit_convert_validation`, `kokkos_validation` and `arcane_validation`.

- mdspan on the GPU arrays (`chunk/device/kokkos_mdspan.h`, `kokkos_mdspan_tile_ops.h`, December
  2026, up to 971ee91c1): views of a Kokkos array in several dimensions, tiled so that a uniform
  region compresses whatever its width, and the tile operations (`fill_box`, `update_tiles`,
  `reduce_tiles`). For a `DynArray`, `chunk_tiled_view`, `chunk_tiled_size` and `tile_shape` in
  `visit()` (fdb8a4cbb). `examples/kokkos/kokkos_mdspan_tiles.cu` (ed9fb7156), checked by
  `kokkos_mdspan_validation`.

- A large device array's arena grows in place (fe689827d): `VmRange` (`chunk/device/backend.h`)
  reserves device addresses once and maps pieces at their end (`cuMem*`, `hipMem*`; under CUDA
  through `cudaGetDriverEntryPoint`, no libcuda to link). The first arena of an array of 64
  granules of 2 MiB at least is such a range: `grow()` maps the next piece and lengthens every
  shard, `release_free()` unmaps the newest pieces none of whose buffers is in use, on the device
  since b131c7c6e (MI300A, kokkos_shrink_bench zero_any 2^27 from 1/64: `release_free()` 126 ->
  15 ms, the loop 595-728 -> 568-571 ms). `CHUNK_VM_ARENA=0` keeps the arenas everywhere, `=1`
  takes a range for any array of known size. Checked by `device_arena_validation`.

- `host_twin_bench` (`examples/host_twin_bench/`, 4e7bdf811): `kokkos_shrink_bench`'s workload
  (same arrays, bands, windows, kernels and report lines) on the host arrays, as OpenMP loops,
  against flat arrays: its loop total against the GPU's is the port's speed-up on this workload.
  The targets `host_twin_bench_zero_1024`, `host_twin_bench_zero_or_value_1024` and
  `host_twin_bench_zero_any_1024`, smoke tests under ctest with `-DCHUNK_OPENMP=ON`.

- The device facades' `footprint()` (`KokkosArray`, `ArcaneArray`, their `DynArray`): what the
  device holds for the array, the arena's free buffers included. `bytes()` leaves them out: an
  array made by `DeviceArray(n)` starts with a first arena of a buffer per chunk, the flat
  array's memory, kept while any chunk holds a buffer.
  `kokkos_getting_started` and `arcane_getting_started` printed `bytes()` as the memory held:
  41 % of the flat array on a T1000, where the device held 104 %. They print `footprint()` now,
  `bytes()` beside it, and the figure after `shrink_to_fit()`.

- The device arrays' `shrink_to_fit()` gives an `Array(n)`'s flat memory back: the arena's new
  `compact_in_place()` moves the buffers in use to the start of its virtual range (one kernel
  pass, the descriptors repointed) and unmaps the pieces past them but a reserve of an eighth.
  It gave back only what lay past the last buffer in use, so a single chunk at the end kept the
  whole first arena. `kokkos_getting_started` on a T1000: 89 % of the flat array held before,
  49 % after (104 % before the change). A virtual range is now mapped in pieces of a 32nd of its
  reservation, so that the compaction can cut between them; without a virtual range,
  `shrink_to_fit()` is unchanged. `device_resize_validation` checks the four variants.

- The hybrid mode of the GPU arrays (experimental, stage 6 of docs/gpu_design.md 11):
  `device::Memory` (`device`, `shared`), `Array(n, Memory::shared)` and a trailing `Memory`
  argument on the other constructors (device arrays, facades, `DynArray`); `memory()`,
  `host_view()`, `host_writer()` (`device::HostWriter`: `assign`, `load`, from any host thread),
  `end_host_write()`. The descriptors, arenas and motif table in managed memory, read and written
  in place by the host between phases; `DeviceArena::take_host` / `give_back_host`.
  `device_hybrid_validation`, `device_hybrid_bench` (in `device_check.sh`'s benches), and the
  hybrid cases of `kokkos_validation` and `arcane_validation`.

- The dynamic chunk size of the GPU arrays (experimental, stage 5 of docs/gpu_design.md 9.3):
  `device::DynArray<T, V, Sizes...>` (`chunk/device/dyn_array.h`) and its per-variant names
  `zero::DeviceDynArray<T>`, `zero_any::`, `zero_or_value::`, `pattern::` (chunk sizes 256 to
  2048), `KokkosDynArray` and `ArcaneDynArray` for the facades: `set_chunk_size`, `rechunk_to`,
  `analyze`, `adapt`, `visit` (the caller's kernels on the array of the moment), with the sizing,
  `compress`, the conversion (`DynArray(state)` at the state's chunk size) and the range
  operations. `chunk/device/rechunk.h`: `ChunkSizeAdvisor::analyze` (the materialised windows
  and model memory at S/4 .. 4S, exact), `rechunk_copy` (a copy into another chunk size that
  comes out compressed), `restrict_best`, `adapt_size`. The facades' `Array` takes over a
  `std::unique_ptr<device::Array>`. Checked by `device_rechunk_validation` (against a host
  model), `kokkos_validation` and `arcane_validation`.

- The sizing of the host arrays on the GPU arrays (experimental, `device::Array` and both
  facades): `resize(n, v)` (the new elements read `v`, as `std::vector`; past `n` the chunks give
  their buffers back to the arena), `reserve(n)`, `clear()`, `shrink_to_fit()` (`compress()`, the
  free arenas back to the device, the chunk tables fitted to the size), `capacity()`, `empty()`.
  The chunk tables grow by half at least; an array made by `DeviceArray(n)` keeps its arena of a
  buffer per chunk as it grows (doubled at least: within `max_arenas`). `ArcaneArray` takes the
  queue first (`resize(queue, n, v)`). Checked by `device_resize_validation`, `kokkos_validation`
  and `arcane_validation`.

- The range operations on the GPU arrays (experimental, `chunk/device/range_ops.h`):
  `fill_range`, `copy_range` (from a device pointer, a contiguous container -- a `Kokkos::View`,
  an Arcane `Span` -- or another device array of any variant and chunk size), `transform_range`,
  `transform_ranges` (sources: device arrays, the target included, pointers, containers) and
  `read_range`, the host's `chunk/range_ops.h` for every variant. Each is a phase of its own on
  `parallel_for_chunks`: a chunk the range covers whole and that ends up uniform folds to its
  constant with no buffer where the variant can hold it. The Kokkos facade has them as free
  functions on `KokkosArray` (a fence first), the Arcane one on `ArcaneArray` with the queue
  first (`fill_range(queue, a, ...)`). `native() const` on both facades. Checked by
  `device_range_validation`, `kokkos_validation` and `arcane_validation`.

- `pattern::DeviceArray<T, S = 1024>`, `DeviceView`, `DeviceWriter` (`chunk/device/pattern_array.h`),
  `pattern::KokkosArray` and `pattern::ArcaneArray` (experimental): the pattern variant on the
  GPU (docs/gpu_design.md 8.4), `device::Array<T, S, device::Variant::pattern>`, integers.
  `compress()` admits a shape two whole chunks share (64 motifs at most, found on the device:
  `chunk/device/motif.h`) and makes every chunk of that shape a motif chunk, no buffer;
  `motif_count()`, `motif_bytes()`. `Array(state)` / `assign(state)` keep a host
  `pattern::Array`'s motif chunks, `image()` exports them. Checked by
  `device_pattern_validation`, `device_pattern_convert_validation` (host <-> device),
  `kokkos_validation` and `arcane_validation`; measured by `device_pattern_bench`.

- The GPU arrays under the host variants' names (experimental, chunk/device/):
  `zero::DeviceArray<T, S = 1024>`, `zero_any::DeviceArray`, `zero_or_value::DeviceArray`, with
  their `DeviceView` and `DeviceWriter` (`chunk/device/zero_array.h`, `zero_any_array.h`,
  `zero_or_value_array.h`) and `KokkosArray` (`kokkos_adaptor.h`), aliases of
  `device::Array<T, S, Variant>`. `device::Array` gains the host arrays' `Array(n)` (a first arena
  of one buffer per chunk, `default_arena()`: no phase can exhaust it, no write is lost), `Array(state)`, `chunk_size()`, `stats()`,
  `written_chunk_count()`, `value_type` and `variant`. The installed CMake target
  `shrink_array::device` (`chunk::chunk_device`): the include path and C++20, header-only. These
  headers join `scripts/public_api.txt`, the other ones of chunk/device/ stay the
  implementation; `device_api_validation` checks the names and the shared API. `KokkosArray` gains the same
  members: `KokkosArray(state)`, `assign(state)`, `image()`, `to_host()`, `set_second_value()`,
  `second_value()`, `written_chunk_count()`, `stats()` (no more `native()` for them), checked by
  `kokkos_validation`; `examples/kokkos/kokkos_getting_started.cu`, a Kokkos program from
  creation to reads. `ArcaneArray` (`chunk/device/arcane_adaptor.h`, experimental), the same
  facade for Arcane's accelerator API (`RUNCOMMAND_LOOP1`, the `RunQueue` waited for by every
  call that runs the library's kernels), and `examples/arcane/arcane_getting_started.cc`
  (CMake option `CHUNK_DEVICE_ARCANE`, an installed Arcane with CUDA or HIP), and `arcane_validation`
  (kokkos_validation's checks through the Arcane facade).

- `chunk/device/` (experimental, outside the frozen interface): `device::ChunkDesc`, the
  device format of a chunk (its buffer, or `nullptr` and its constant), and `device::View`,
  its read path and the uniformity test of the compression pass, all `CHUNK_HD`.
  `device_core_validation` reads views on the device and on the host and compares them
  (`double`, `float`, `int`, `std::complex<double>`; S = 256 and 1024).

- `chunk/device/arena.h` (experimental): `device::DeviceArena`, the buffers of a device array
  -- arenas split into 128 shards (a bump and a free-stack segment each), taken by write
  kernels, given back by the compression pass, grown between phases -- on `backend.h` (CUDA
  or HIP, chosen by the compiler) and `atomics.h` (relaxed device atomics).
  `device_arena_validation` checks it under concurrent takes; `-DCHUNK_DEVICE_LANGUAGE=HIP`
  builds it for AMD. `check_naming` accepts the CUDA / HIP runtime's spellings.

- `chunk/device/block_write.h`, `array.h` (experimental): the chunk-aligned write with no
  device-scope acquire or release (`device::Writer::write`, `device::Array::parallel_for_chunks`,
  `finish`): fresh buffers marked in a per-chunk bitmap and settled after the kernel, spans
  the arena could not serve written again after it grows. `device_write_validation` checks it
  against a host mirror.

- `chunk/device/compress.h` (experimental): `device::Array::compress()`, the fold-back pass,
  one warp per chunk; the buffers of the folded chunks go back to the arena.
  `device_write_validation` runs it after every round against a host model.

- Host <-> device conversion (experimental): `device::Array::assign(ArrayState)` and
  `image()`, with `export_array()` / `import_array()` on the host side, in two translation
  units (nvcc cannot compile the host arrays' headers). `ChunkKind`, `ChunkState` and
  `ArrayState` moved to `chunk/internal/chunk_state.h`, included by `chunk_exchange.h`: its
  interface is unchanged. `device_convert_validation` checks a round trip.

- `device::Writer::assign` / `load` and `device::Array::finish()` (experimental,
  docs/gpu_assign.md): writes at arbitrary indices from any thread, with no device-scope
  acquire or release: a claim (relaxed CAS to a busy mark) before the buffer, published empty
  and tagged fresh, the elements marked in the chunk's bitmap and the rest filled after the
  kernel; a bounded wait, then the append-buffer, replayed by `finish()` (the last append of
  each element, unless a direct write came after). `device_assign_validation` checks it.

- The `zero` variant on the device (experimental): `device::Variant`, a template parameter of
  `ChunkDesc`, `View`, `Writer` and `Array` (`zero_any` by default). Its descriptor is the
  pointer alone and a compressed chunk reads `T{}`; `compress()` folds only to `T{}`. The device
  validations run both variants.

- `device_memory_validation_zero_any` / `device_memory_validation_zero` (experimental): the same writes on a host array
  and a device array of the same variant, the layouts compared chunk by chunk after each
  compression (stage 1's "same final memory" criterion). One known difference: a partial last
  chunk uniform over its valid elements folds on the device, not on the host (zero_any).

- The facades' calls over several arrays take DynArrays too (experimental):
  `kokkos::end_write(a...)`, `kokkos::compress(a...)` and Arcane's `end_write(queue, a...)`,
  `compress(queue, a...)` accept any mix of `Array` and `DynArray`. `facade::finish_all` and
  `facade::compress_all` keep `device::finish_all` / `device::compress_all` when every chunk size
  is known at compile time; with a DynArray among them, the same waits over the arrays of the
  moment (`device::wait_counters`: one wait for all the counters, then each array's end; the
  settle launches are no longer batched in one kernel). A phase over several DynArrays waits
  once instead of once per array: `kokkos_shrink_bench --split_kernels` (fifteen DynArrays)
  -37 to -40 % on its loop (GH200), -30 % (MI300A); its `compress()` 245 -> 170 ms, the
  Array run's (GH200). `kokkos_validation` checks one `end_write` and one `compress` over three
  DynArrays against the same arrays one by one.

### Changed

- A device array's fixed cost, for small arrays (`zero_any::DeviceArray<double>` up to a chunk,
  T1000): 225 -> 49 KiB of device memory, 93 -> 48 µs to build, 46 -> 22 µs to destroy. The
  spare slots follow the chunks (twice them, a power of two from 64 to 16384; 16384, 128 KiB,
  for every array before), the append-buffer's default floor follows the size (1024 to 4096
  entries; 4096 before); the fixed-size members (counters, scratch, spare slots, append-buffer)
  are one allocation, the two pinned counter copies one, and `release(nullptr)` calls nothing.
  docs/api.md 11: the fixed cost and the sizes the library is meant for.

- The core layer of 0.4.1: `float_bits` uses `__builtin_bit_cast` in device code (HIP has no
  device `std::memcpy`).

- The GPU design documents split in two: `docs/gpu_design.md` / `docs/conception_gpu_fr.md`
  keep the design and, in section 13, the stages and where they stand (848 and 888 lines
  instead of 1839 and 1936); the measurements that section had piled up, stage by stage with
  their commits, are in `docs/gpu_journal.md` (English only), where new ones go. What the
  facades share moved to section 12.3.

- The host and device re-chunk deciders share their hysteresis, `chunk/internal/rechunk_hysteresis.h`:
  the per-array state (damping, cooldown, the visited ring of the anti-reversal, the back-off),
  the order of the verdicts, the cap on a coarsening (with the host's coarsening ban) and the
  default thresholds, which `RechunkPolicy`, `device::RechunkPolicy` and the three `adapt()`
  (`device::DynArray`, both facades) now read from `internal::rechunk_defaults` instead of four
  copies. Each decider keeps its own gain gate. The host's verdicts are unchanged: the
  `rechunk=debug` traces of `shrink_bench` zero dyn are identical before and after.

- The Kokkos and Arcane facades share one implementation of what does not depend on the
  framework, `chunk/device/facade.h`: `Ref`, `WriteAccess`, the slicing of
  `parallel_for_in_steps`, and the bases `facade::ArrayCore` / `facade::DynArrayCore` (construction,
  sizes, counters, `visit`, the re-chunk copy) that `kokkos::Array`, `arcane::Array` and their
  `DynArray` derive from; each facade keeps only its ordering (`Kokkos::fence`, the queue's barrier
  and a device synchronisation). `kokkos::Ref` and `kokkos::WriteAccess` (and Arcane's) are now
  aliases of the shared ones. `arcane::DynArray` gains the constructor with a first arena
  (`n, chunk_size, arena_buffers, constant, append_capacity, where`) Kokkos's had. A chunk size
  outside a DynArray's sizes is refused with one message for both facades.

- The pattern variant's motif arithmetic (a + b and a - b wrapping on the unsigned type of the
  same width) has one definition, `internal::wrapping_add` / `internal::wrapping_sub`
  (`chunk/internal/wrapping.h`, `CHUNK_HD`), for the host's `pattern::Chunk` and ArrayState
  export and the device's motif chunks, instead of five copies. `device_core_validation` checks
  it on the device against the host (signed char to long, overflow both ways).

### Fixed

- GPU, audit of the branch: a growth of the arena while a phase was open lost the phase's fresh
  and lost lists (`Array::fit_lost_list()` allocated new ones without their entries). A kernel of
  `Writer::assign`, then `expect_phase_demand()` and `writer()` again (or a growing `resize()`),
  then `compress()` before `finish()`: a device fault ("misaligned address"), the pass settling
  chunk numbers read from an uninitialised list. The entries are copied. Behind it, `compress()`
  on a phase that had left appends settled the fresh buffers only: the `finish()` after the pass
  replayed the appends over the elements a later kernel had written directly, which read the older
  value. `compress()` now finishes such a phase first (`finish_end()`; it throws as `finish()`
  does). `device_write_validation`, "a growth in an open phase".

- GPU, `pattern`, audit of the branch: with more repeated shapes than the motif table holds (64),
  the repeats of the last pass stayed recorded; `assign(state)` emptied the table without them, and
  a `compress()` that runs no pass (an empty array: `resize(0)`, `assign()` of an empty state)
  admitted them -- `make_motif` on a chunk without a buffer, a device fault ("illegal memory
  access"). `assign()` and a `compress()` without a pass now empty the repeats.
  `device_pattern_validation`, "more repeated shapes than the table".

- GPU, audit of the branch, the Kokkos and Arcane `DynArray`: `set_chunk_size()` and `assign()` at
  another chunk size dropped the second value (`zero_or_value`) and the CompressOnly list
  (`zero_any`): the new array was built without them, where `device::DynArray` carries them. A
  whole array at the second value then stayed materialised, and unlisted values folded. Both
  facades carry them now (`facade::DynArrayCore::carry_settings()`). `kokkos_validation` and
  `arcane_validation`, "settings kept".

- GPU, audit of the branch, `ChunkSizeAdvisor::analyze()`: a chunk folded to a value that folds no
  more (the second value or the CompressOnly list changed since) counted as compressed at every
  size. `adapt()` then moved to the largest size, where `rechunk_copy` materialised every such
  chunk (64 chunks of 2048 doubles for 2 KiB of descriptors). They count as materialised at the
  other sizes. `device_rechunk_validation`, "chunks folded to the old second value".

- GPU, audit of the branch, `RechunkDecider` on a `DynArray` with a gap in its sizes (256 and 1024)
  under a coarsening cap of 2 or 3: the capped step picked a size the array is not instantiated
  for, and `rechunk_to()` threw `std::invalid_argument` out of `consider()`. The cap now looks at
  the array's sizes only (`ChunkSizeEstimate::allowed`, set by `restrict_best()`), and with none
  within the cap the array moves to its nearest coarser size. `device_rechunk_validation`, "sizes
  256 and 1024".

- GPU, audit of the branch, the facades' write access: `w(i) = v(j)` between two elements did not
  compile (`facade::Ref` has a reference member: its deleted copy assignment was chosen over
  `operator=(T)`). `Ref` has a copy assignment that reads the element. `kokkos_validation`,
  "wa(i) = wb(i)".

- GPU, audit of the branch: `finish(f)` called again after an allocation or a growth of the arena
  had failed inside it lost the phase's late writes, the `Writer::assign` calls that came after a
  failed `Writer::write` span over the same elements. The first call had already unpacked the
  append-buffer's entries (which say what spans failed before them) or settled the bits the list
  of late writes is read from; the second listed none, and the spans went over them: 1200
  elements read the older value, nothing reported, for a failure at 22 of the 23 allocations of
  the call. A round of the replay now records how far it went (`ReplayProgress`: unpacked,
  deduplicated, late writes listed) and a second call resumes there; the spans are pending as soon
  as their rewrite starts, so a new phase is refused until `finish(f)` has written them.
  `device_resize_validation`, "finish(f) again".

- GPU, audit of the branch, `DeviceArena::compact_in_place()` (`shrink_to_fit()` of an array in a
  virtual range): with a buffer in use past the cut that no descriptor names -- a parked or lost
  buffer of a phase not finished --, the descriptors were repointed before the counts were
  compared, then every shard was marked bumped whole with only the free buffers before the cut
  stacked: the free buffers past the cut stayed out of the stacks for good, counted in use (4095
  of 5120). The descriptors that name a buffer past the cut are counted first, and nothing is
  touched when they disagree with the buffers in use. `device_arena_validation`,
  "compact_in_place, one buffer in use unnamed".

- GPU, audit of the branch, three small ones. `Array::parallel_for_chunks(lo, hi, f)` checked
  nothing: a range outside the array indexed the descriptors past their table; it now throws
  `std::out_of_range`, and a grid of 0 is one block (`device_write_validation`). `assign(state)`
  and `image()` always took 64 MiB of staging on the device (and on the host for `assign()`), for
  an array with no chunk to transfer too: sized by the chunks to transfer. The Arcane
  `reserve(queue, n)` did not wait for the tables' copies, which `docs/api.md` says it does.

- GPU, audit of the branch: an array that learns its size after its construction never had its
  arena in a virtual range -- `Array(0)` then `resize(n)`, and the destination of every re-chunk
  (`rechunk_to()`, `adapt()`: `Array(0, buffers)` then a resize) --, so a `DynArray` lost the
  range at its first change of chunk size: each growth another arena, memory given back by whole
  arenas only. `resize()` of an empty array now moves its arena, every buffer free, into a range
  for the new size (`DeviceArena::move_in_place()`), under the constructor's rule.
  `device_resize_validation`, "an array sized after its construction".

- GPU, audit of the branch: `assign(state)` released the array's buffers, then grew the arena and
  took its staging buffers: one of these allocations failing left descriptors without a buffer,
  neither the old contents nor the state's, behind the exception. What may fail for want of
  memory now comes first, the array untouched until then (5 failure points of 5, three
  variants). `device_resize_validation`, "assign(state) under allocation failures".

- GPU, audit of the branch: `RechunkDecider::consider()` recorded a move before `rechunk_to()`
  had made it; a re-chunk that threw for want of memory left the array at its size with the
  cooldown running (no move for `cooldown_ticks`: 17 failure points of 20) and that size, never
  left, in the anti-reversal ring. The array's history is put back as it was before the tick.
  `device_resize_validation`, "RechunkDecider::consider() under allocation failures".

- The hybrid mode (`Memory::shared`) on a GPU without concurrent managed access (an RTX 4060
  under WSL): a host phase whose arena ran out crashed (SIGSEGV) when several host threads wrote.
  `DeviceArena::grow()` zeroed and copied the new blocks with device memsets and copies, during
  which the whole managed memory is out of the host's reach. The host does that work itself there
  (`concurrent_managed_access()` in `chunk/device/backend.h`); nothing changes on the other
  machines. `device_hybrid_validation` crashed at every run there, and passes.
- The GPU arrays when a device allocation fails (`cudaMalloc`, `hipMalloc`, `cudaMallocHost`
  throw `std::runtime_error` through `allocate()`): the constructor of `device::Array` left the
  blocks allocated before the failing one, `set_table_capacity()` (`resize()`, `reserve()`,
  `shrink_to_fit()`) gave a table back before allocating its successor, so that a failure left
  a pointer to freed memory that the destructor freed again, and the temporary blocks of
  `finish()`, the append replay, `assign()`, `image()`, `to_host()`, the arena's compaction
  and the re-chunk advisor were lost on an exception. The blocks now have owners (`DeviceBuffer`, `PinnedBuffer`
  in `chunk/device/backend.h`): the arrays, the arenas and those paths give them back whatever
  throws, and a table is replaced only once all its successors are allocated. `resize()` grows
  the arena before it changes the size: a growth that fails leaves the array as it was.
  `device_resize_validation` makes each allocation of a construction, a `resize()`, a
  `reserve()` and a `shrink_to_fit()` fail in turn (`CHUNK_DEVICE_ALLOC_HOOK`, that target
  only) and checks that no block is left nor given back twice.

## 0.4.1 -- 2026-12-07

Additions and fixes, no change to the chunk library's interface (before 1.0, a PATCH).
fast_allocators is 3.0.0: its slab types are renamed with no compatibility path (see Changed),
a MAJOR for its own interface; the chunk library pins 3.0.0.

### Added

- Optimistic pure reads (`CHUNK_OPTIMISTIC_READS`, `ON` by default): on x86-64 and AArch64, with
  the fast allocator and outside ThreadSanitizer, a pure read inside a parallel region no longer
  announces itself to the compression passes (a store and a fence per read). It re-checks a
  reclaim epoch after its loads, ordered there by an address dependency on the value, and reads
  again if a pass began meanwhile. The passes release their buffers as before: no memory held
  longer. Grace, against the announce, 1 and 72 threads: element reads 27 to 54 % faster,
  read-bulk, read-modify-write and writes unchanged, random reads 1 to 6 % slower; shrink_bench:
  the same peak memory within 1 %. `OFF`, and on other architectures, the announce as before.
  The ordering is the hardware's, not C++'s: `formal/optimistic_read.c` checks it with GenMC under
  ARMv8 and TSO, and shows it fails under RC11 and IMM, as it must. With them, the passes'
  grace period takes no `membarrier()` (only the compressor's rare scans still announce, with a
  `seq_cst` fence): at 72 threads on Grace a pass released its buffers after 1 to 6 µs instead of
  25 to 630, and the writers completed up to twice as many passes in the same time. `read_reclaim_validation` gains
  a `bulk` mode (whole blocks through `for_each_value`); the nightly CI runs it with the read-delay
  hook on AArch64 and x86, and the check build with the option `OFF`.

- `pyproject.toml`: the Python tools' dependencies, declared as extras of a distribution that
  installs no module -- `pip install ".[gui]"` (PySide6, and tomli before Python 3.11),
  `".[plot]"` (matplotlib), `".[test]"` (pytest, PySide6); the tools still run from the tree.
  A constraints file pins the versions the CI's Python job installs (pytest 9.1.1,
  PySide6 6.9.3), which `ci.yml` named itself before.
- `scripts/compile_all.sh --pgo=generate|use` (and `compile_all_gnu.sh`), CMake option `CHUNK_PGO`
  (`OFF`, `GENERATE`, `USE`) and `CHUNK_PGO_DIR`: profile-guided optimisation of the C++ code, in two
  passes on the same build directories (the optimised ones, as `--lto`). GCC, Clang and IntelLLVM
  (whose `.profraw` files are merged by `llvm-profdata` at configure time). On the development
  machine, shrink_bench zero_any trained on another size: 15 to 20 % off the total time.
- `scripts/compile_all.sh --lto` (and `compile_all_gnu.sh --lto`): link-time optimisation
  (`CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`) on the optimised builds, not on the Debug, sanitizer
  and nvhpc ones; every other configure gets it OFF. With a Clang-based compiler and LTO, the
  top-level CMakeLists links with lld instead of mold: mold and ld.bfd read LLVM bitcode only
  through LLVMgold.so, which some LLVM installs lack.
- `transform_ranges_mt(dst, first, last, op, a, b, ...)` (`chunk/range_ops.h`): `dst[i] = op(a[i], b[i], ...)`
  computed chunk by chunk. The sources -- chunked arrays of any variant, chunk size and element
  type, or contiguous containers -- are read by blocks, `op` runs in a plain loop over contiguous
  values, and each chunk span is stored with one write session; where every source is compressed
  on the span, `op` is called once and the span is filled with its result, so that the target
  chunk is not materialised. Callable from several threads on their own indices. A loop over two
  arrays written element by element, `c[i] = a[i] + k * b[i]`, costs 13 to 23 times a
  `std::vector`'s on the development machine (2 cores, GCC 13, `zero_any`, 2^25 doubles); through
  `transform_ranges_mt` 1.7 times on dense data, and a fifth to a quarter of the vector's time
  when nine chunks in ten are compressed. A source that is also the target is not supported.
  Behind it, `read_range_or_constant()`, the bulk read that reports a compressed chunk instead of
  copying it. New harness transform_ranges_validation.
- differential_validation, a harness that draws its operations: random sequences of container
  operations (writes, compound operations, `resize`, `push_back`, `assign`, `swap`, copies and
  moves, `compress`, `shrink_to_fit`, the range operations, `alloc_chunk`, export / import,
  parallel phases, `rechunk_to` at dyn) applied to an array and to a `std::vector`, the two read
  back in full after each. A difference prints the seed and the last operations. In the grouped
  executables, static and dyn, at 1 and 8 threads.

- The start of a core layer shared with a future GPU backend (docs/gpu_design.md, stage 1):
  `CHUNK_HD` (`chunk/internal/host_device.h`) is `__host__ __device__` in a CUDA or HIP
  translation unit and nothing otherwise. It marks `same_value`, `identity_less`,
  `ValueIdentity::same`, `log2int`, `StaticChunkSize` and `ChunkElems`, and the uniformity test
  of the compression scans, now the free function `internal::walk_constant`
  (`chunk/internal/constant_walk.h`) that `ChunkBase::walk_constant` calls. CPU builds are
  unchanged. `-DCHUNK_DEVICE_CORE_CHECK=ON` builds device_core_validation, which runs these
  functions in a CUDA kernel and compares them with the host, signed zeros and NaN payloads
  included, for float, double, `std::complex` and `std::array` (nvcc 13.1 and 13.3, clang 23).
  `same_value` and `identity_less` read the parts of a `std::complex` or a `std::array` through
  `internal::part()`, since `real()`, `imag()` and `std::array::operator[]` are host functions
  to nvcc. nvcc only warns about such a call, so the check builds with `-Werror=all-warnings`.
- `CHUNK_DEKKER` (`auto`, `asymmetric`, `symmetric`) is a documented user setting
  (docs/environment_variables.md): the shape of the write/compression handshake. `auto` chooses
  it per phase under OpenMP and keeps the asymmetric one under the std and TBB backends (where
  shrink_bench shows no `membarrier()` storm: `symmetric` was 1 to 15 % slower on GH200 and
  Grace). Values are now matched exactly: `0` means `auto`, as for the other variables
  (it pinned the asymmetric shape), and an unknown value is `auto` with a warning on the `env`
  channel (any value not starting with `s` pinned the asymmetric shape, silently).

### Changed

- The read path keeps no ordered operation in a caller's loop: the dirty bit of `sync_chunk()` is
  read relaxed and its acquire fence taken out of line when it is set, and the value-hiding asm
  of the dependency-ordered load is no longer volatile. clang kept an OpenMP reduction variable in
  memory across each of them (`sum += a[i]` at 2.2 ns per element against gcc's 0.9 on x86).
- `ProxyBase::load_value()` -- the re-read of a read-modify-write, of a compound operation, of the
  marking after a store -- no longer opens a read section: its callers hold the write session, so
  no pass can release the buffer under it.
- fast_allocators (breaking: 3.0.0): the slab types are named after their free list, `fast_alloc::InPayloadSlab`
  (was `TCAllocator`), `SideLinkSlab` (was `TCCAllocator`) and `FixedGeometrySlab` (was
  `TCAllocatorEB`); the size-class allocator `StaticConstArray` is `SizeClassLadder`, and a
  slab's size is read through `TCSlab::slab_bytes()` (the public member `block_allocator` is
  gone).
- Vendored ankerl::unordered_dense updated from 5.3.3 to 5.4.0
  (`third_party/chunk/vendor/ankerl/unordered_dense.h`, `third_party/chunk/vendor/ankerl/stl.h`).
  Same hash values and iteration order. Upstream dropped its FLATTEN macro: the insert's
  append_value is no longer `flatten` (faster compiles; upstream measures a few percent more
  instructions on gcc inserts, none on clang). The two nvc++ patches are carried over, the
  NOINLINE one without its FLATTEN line.
- Fast allocator, re-chunks: the empty slabs of the old geometry go to the value arena's recycled
  lists, resident, instead of being advised away at the end of each re-chunk; the next re-chunk
  and the next writes take them back without faulting the pages in again (Turin, 128 threads,
  zero_or_value int64 dyn: ~89 M page faults per run and a TLB shootdown per `madvise()`).
  `CHUNK_RECHUNK_SWEEP_ADVISE=1` advises them away as before. `trim_reuse_pools()` now gives
  back the recycled slabs nobody took (one `madvise()` per run of adjacent slabs), and a sweep
  no longer advises again a slab it already gave back (502 `madvise()` instead of 815 on a small
  local run). End-of-run RSS on the laptop, 8 threads: 1741 -> 1613 MB.

### Fixed

- The last chunk of an array whose size is not a multiple of the chunk size never folded back
  when its elements became uniform at a constant other than the one it held, because the
  compression scan compared the whole buffer, the elements past `size()` included, and those
  keep the old constant. At most one buffer per array stayed materialised; the GPU arrays,
  which compare only the elements below the size, fold it. The scan now stops at `size()`.
  A candidate carries the array's size cell next to its geometry, and the pass reads the size
  when it scans the chunk (`ChunkElems::at()`): `push_back()` grows the size without emptying
  the candidate lists, so a count taken at the enqueue would fold a pushed element away. The
  cell lives on the heap and goes with the chunks (`swap()`, `rechunk_to()`). `zero_any` also
  queued no such chunk: its filter compared the chunk's last element, one of the tail. The
  re-chunk's fold and the check builds' sweeps stop at the size too. `zero_or_value`'s serial
  build folds by per-chunk counters, which count the whole buffer: on a partial last chunk a
  counter that reaches the elements below the size is now enough to try the fold, which is
  confirmed on those elements (`counter_says_full()`, out of line: the write path's common
  case still pays one compare; serial `access_cost` writes unchanged). Covered: `zero_any` and
  `zero_or_value` in every build. `shrink_to_fit_validation` gains the case, with
  a `push_back()` into the queued chunk and a `resize()` up that must read `T{}` past the old
  size.
- `swap()` between two arrays of different chunk sizes (a run-time geometry build, one of them
  rechunked by `rechunk_to()` or the decider) aborted a check build ("mismatched chunk
  geometry") while a release build did it right, and while a move -- the same exchange, geometry
  included -- was accepted in both. The geometry goes with the chunks, as in a move: the check
  is gone, the documentation says so, and `swap_move_validation` is built at the run-time
  geometry too, with a swap after a rechunk.
- Serial builds, `zero` and `zero_or_value`: a value stored through the raw reference
  `operator()(i)` (after `alloc_chunk()`) could be lost. These builds decide to fold a chunk
  from per-chunk counters of its constants, kept by the writes through `operator[]` alone; the
  raw store left them claiming "all constant", and the next `operator[]` write of the constant
  into that chunk folded it, the raw value with it. The buffer is now counted before a fold:
  when it disagrees, the chunk stays and the counters are set from the buffer. One scan of a
  chunk per fold. Found by `differential_validation` (`bool`, seed 6); `alloc_chunk_validation`
  has the case (`mixed`). OpenMP builds were not affected (no counters).
- The `membarrier()` registration ran once per element type instead of once per process: the
  first arrays of several element types built on several threads at once each ran it, and
  each wrote the start time of the phase (a plain variable) and the protocol shape, which a
  late one could change under a phase already started. Eight threads, eight types: eight
  registrations, on every run. It now runs once, the other callers waiting for it;
  `membarrier_init_validation` checks the count.

## 0.4.0 -- 2026-11-23

A breaking release: every compatibility path for a former name is gone (see Removed).
fast_allocators is 2.5.0.

### Changed

- `ParamChunk::set_decalage_chunk()` is `set_chunk_shift()` (a no-op kept for old call sites, as
  before); the former name is not kept (see Removed). Internally ChunkSizePolicy's decalage() is
  `shift()`, and `print_info_chunk()` prints "chunk shift" instead of "decalage chunk".
- `shrink_gui` 0.18, "cette machine": the launcher defaults to
  `systemd-run --user --scope -q -p MemoryMax=90% -p MemorySwapMax=0` where `systemd-run --user`
  works, so that a run out of memory is killed alone instead of bringing WSL down (a launcher
  saved before stays as it was).
- `CHUNK_NATIVE_TUNING` defaults to OFF in a project that consumes the library (`add_subdirectory`,
  FetchContent): the library's objects no longer get `-march=native` / `-mcpu=native` while the
  project's do not; the project's own target flags apply. It sets `CHUNK_NATIVE_TUNING=ON` before
  including the library to have the former behaviour. Top level: unchanged (ON).
- The first and second values have the names the documentation and the statistics give them:
  the `const_val1` / `const_val2` (and `const2`) names of the chunks, proxies and registry
  follow. `is_const_val1()` / `is_const_val2()` are `is_first_value()` / `is_second_value()`,
  `get_const_val1()` / `get_const_val2()` are `first_value_ptr()` / `second_value_ptr()`,
  `ArrayConstVal2Holder` is `SecondValueRegistry` (`internal/second_value_registry.h`),
  `find_or_set_idx_const_val2()` is `find_or_register_second_value()`, and the others alike
  (all internal). The developer settings follow: `CHUNK_SECOND_VALUE_ID_LIMIT`,
  `CHUNK_SECOND_VALUE_RECLAIM`, and the compile-time `CHUNK_SECOND_VALUE_REGION_BYTES`,
  `CHUNK_SECOND_VALUE_MAX_IDS`, `CHUNK_SECOND_VALUE_LOOKUP_LOG2`; their `CHUNK_CONST_VAL2_*` /
  `CHUNK_CONST2_RECLAIM` names are no longer read (see Removed). The harnesses
  `const2_registry_validation` and `const2_reclaim_validation` are
  `second_value_registry_validation` and `second_value_reclaim_validation`, the
  `rechunk_validation` cases `val2-*` are `second-value-*`.

### Removed

- python/multi_launch_stress_gdb.py: referenced nowhere (no script, document or `shrink_gui`
  program).
- `CHUNK_CST_VAL2_ID_LIMIT` and `CHUNK_CST2_RECLAIM`, the names these two settings had before
  0.3.0, as 0.3.0 announced: `CHUNK_SECOND_VALUE_ID_LIMIT` and `CHUNK_SECOND_VALUE_RECLAIM`
  above.
- **Every compatibility path for a former name** (breaking, hence 0.4.0). The
  names deprecated in 0.3.0 and those kept "until 1.0" since 0.1.3 / 0.2.0 are gone; a former
  name no longer compiles, configures or is read:
  - the headers `chunk/manage_ompt.h`, `chunk/param_chunk.h`, `chunk/array_chunk_bits.h`,
    `chunk/array_chunk_range_ops.h`, `chunk/zero_one_value_array.h` (include `chunk/phases.h`,
    `chunk/runtime.h`, `chunk/bit_array.h`, `chunk/range_ops.h`, `chunk/zero_or_value_array.h`);
  - the `[[deprecated]]` names `ParamChunk`, `Runtime::init_indexes()` (both forms),
    `Runtime::set_decalage_chunk()`, `destroy_block_chunk()`, `ArrayChunkBits`,
    `build_config::has_not_ompt`, `chunk_config::use_zero_one_value`, the namespace
    `zero_one_value`, `get_second_value()`, `get_nb_chunk_written()` (use `Runtime`,
    `Runtime::init()`, `set_chunk_shift()`, `Runtime::shutdown()`, `BitArray`,
    `build_config::needs_explicit_phases`, `chunk_config::use_zero_or_value`, `zero_or_value`,
    `second_value()`, `written_chunk_count()`), and the macro `CHUNK_VARIANT_ZERO_ONE_VALUE`
    (`CHUNK_VARIANT_ZERO_OR_VALUE`); `docs/api.md` keeps the table of the 0.3 renames;
  - the CMake option names without `CHUNK_` (`OMP`, `SANITIZER`, `CHECK_OPTIM`, `USE_LIBCXX`,
    ...: 0.3.0 lists them), no longer read at the top level; the `CHUNK_VARIANTS` spelling
    `zero_one_value`, now refused with the new name as `chunk`, `chunk2`, `chunk2a` are; the
    targets `chunk::chunk_zero_one_value*`, `chunk_zero_one_value*` and
    `shrink_array::zero_one_value*` (link `shrink_array::zero_or_value*`);
  - the compile-time `CHUNK_CONST_VAL2_REGION_BYTES`, `CHUNK_CONST_VAL2_MAX_IDS`,
    `CHUNK_CONST_VAL2_INDEX_LOG2` and the variables `CHUNK_CONST_VAL2_ID_LIMIT`,
    `CHUNK_CONST2_RECLAIM` (the `CHUNK_SECOND_VALUE_*` names above);
  - the switches of before `CHUNK_LOG`: `FAST_ALLOC_TRACE`, `CHUNK_ARENA_REPORT`,
    `CHUNK_LEDGER_REPORT`, `CHUNK_OMPT_STATS`, `CHUNK_CST2_PROBE` (`CHUNK_LOG=alloc=trace`,
    `arena=info`, `ledger=info`, `ompt=info`, `compress=info`). fast_allocators is 2.5.0
    (`CHUNK_FAST_ALLOCATORS_VERSION` follows);
  - in the scripts, `CHUNK_BUILD_REP` (`CHUNK_BUILD_ROOT`) and `python/omp_speedup.py`
    (`python/thread_speedup.py`). The data recorded under old names (variant labels in perf
    databases and summaries, `shrink_gui` runs of `omp_speedup.py`) are still read.
  `find_package(chunk)` stays, deprecated: `find_package(shrink_array)` loads it.

### Fixed

- Clang or oneAPI with an OpenMP runtime that never loads an OMPT tool defined in the
  executable -- Ubuntu 24.04's `libomp5-18` binds its own weak `ompt_start_tool` at link time
  and searches only the objects loaded after it, so `-rdynamic` does not help -- built the
  library with its tool anyway: the regions ran with their phase boundaries missing (chunks
  left materialised, the concurrent-teams invariants broken; 40 validation tests of the nightly
  clang 18 job). The configure step now runs a probe (`cmake/ompt_probe.cpp`) and, when the
  runtime does not call it, builds without the tool (`CHUNK_OPT_OMPT` 0, `shrink_array_OMPT`
  OFF) with a warning. The verdict is cached in `CHUNK_OMPT_TOOL_LOADS`, which can also be set
  to skip the probe; it is not run when cross-compiling without an emulator.
- OMPT builds, a region opened inside a parallel region of one thread (`OMP_NUM_THREADS=1`, an
  inactive region: `omp_in_parallel()` is false there) -- the teardown census of an array
  destroyed under `omp single` -- passed for the end of a phase: its compression pass emptied the
  other arrays' candidate lists in the middle of the region. A region now ends the phase only if
  it began at the top level; the one-thread region itself still ends it. multi_mat's own OMPT
  tool had the same test and is fixed alike. `zero_or_value_shared_state_validation`
  (bool-construct, 1 thread) and `nested_region_validation` cover it.
- `zero_or_value`, the other arrays of a type when one array goes (destroyed, cleared, copy- or
  move-assigned, swapped):
  - the record of each second value (its constant block's index) was a pointer to the array
    that declared the value last. Once that array was destroyed, or took another value, the
    other arrays declaring the value were no longer drained by the passes -- or a pass followed
    a dangling pointer. The type now keeps its own copy of each record;
  - the pass that `clear()` runs at a sequential point emptied the other arrays' candidate lists
    without compressing them, so a temporary destroyed between two phases left their chunks
    materialised. It now compresses them, and runs only outside any region, an inactive
    one-thread region included.
  The new `bystander_validation` (every variant, 1 and 8 threads) checks that copy/move-assign,
  swap, `clear()` and `shrink_to_fit()` of one array leave two bystander arrays -- one compressed,
  one materialised -- as they were; `zero_or_value_shared_state_validation` gains the destroyed,
  cleared, assigned and swapped owner cases.
- `zero_or_value`: `set_second_value(T{})` on an array that had another second value took the
  new-value path (T{}'s sentinel index reads as "not registered"): it gave T{} a block of its
  own and replaced the T{} key every array without a second value is drained under. Called at
  a sequential point, the T{} record took a real index; inside a region, the T{} candidates
  other arrays had queued were dropped, their chunks left materialised. The call now puts the
  array back to "no second value". `zero_or_value_shared_state_validation` (zero-key case).
- Smaller findings of the rescan of 2026-11-20:
  - `RechunkDecider`: with `max_coarsen_factor` at 1 or 0 ("no cap", `--rechunk_max_coarsen`),
    an array banned from coarsening went on being coarsened;
  - `ChunkSizeAdvisor::analyze()` with `Options::max_mat_scans` at 0 divided by it when it
    sampled the materialised chunks (read from the code, not reproduced: at least one chunk
    is read now);
  - `zero::Chunk`'s copy-assignment named a member that does not exist (nothing instantiated it);
  - a shared library's soname carried the major version alone while two 0.x minor versions are
    declared incompatible: `lib<name>.so.0.<minor>` at 0.x;
  - `find_package(shrink_array)` through `shrink_array_DIR` alone did not find the
    fast_allocators installed with it, and could take another installation's;
  - a former option name (`-DOMP=OFF`, `-DSANITIZER=...`) given to a tree already configured
    printed its deprecation and was ignored;
  - fast_allocators built alone with the std backend stopped on a static_assert
    (`ALLOCATORS_THREADED` followed `ALLOCATORS_OMP` only);
  - the Spack recipe accepted `threads=std` and `+tbb` at 0.1.3 and `+stats` up to 0.1.1,
    versions that ignore those options (serial libraries installed for `threads=std`);
  - scripts/check_tracked.py followed relative Python imports only: an untracked module of
    `shrink_gui`, whose imports are absolute, passed the check;
  - docs: `zero_any::Array::compress()` reports and compresses nothing, and `shrink_to_fit()` is
    refused inside a region (`docs/api.md`, `docs/getting_started.md` said otherwise).
- `resize()` (and what goes through it: `reserve()`, `assign()`, a growing `push_back()`) of a
  shared array inside a region, from one thread while the team waits (`omp single`), as
  `docs/getting_started.md` section 5 allows: it purged the calling thread's candidate list
  only, the other ranks kept pointers into the chunk list it reallocates and flags in the row
  it replaces (an invariant failure in the check builds, a use after free in the others). An
  array other ranks have queued chunks of has its candidates drained on every rank; a work
  array of the calling thread, on its own rank as before (the three variants).
- `zero_or_value`, serial builds, an array without a declared second value: `+=`, `-=`, `++`,
  `--` and the bitwise operators on a zero element moved one of the chunk's two constant
  counters only, so the element still counted as zero; the next plain write that zeroed the
  rest of the chunk folded it, and the element read 0. Each counter now moves on its own
  (`Proxy::count_constant_transitions()`), as in a plain assignment.
- `zero`, OpenMP: a compression pass triggered from the write path took no writer handshake
  when `omp_get_max_threads()` was 1 -- the size of the next region, also inside a team opened
  with `num_threads(4)` under `OMP_NUM_THREADS=1`: chunks were folded under their writers
  (200 to 300 writes lost per run of the new case of nested_region_validation). The pass
  looks at the ranks that may hold work (`chunk_rank_bound()`).
- `a[i] = b[j]` between arrays of two element types (a `double` array from an `int` one): a
  deferred write kept a copy of `b`'s proxy and read `b[j]` when it was replayed, at the end
  of the phase -- the value by then, or freed storage after a resize of `b`. The value is
  read when the statement runs, as between two arrays of one type (the three variants).
- `alloc_chunk()` (the three variants), found by the new alloc_chunk_validation:
  - on a chunk compressed to a second value (`zero_or_value`, `zero_any`, bool's `true`) it
    installed a buffer filled with the first constant: the chunk read `T{}` from then on, in
    every build. It keeps the constant the chunk held; a serial `zero_or_value` also records
    the chunk's count of it;
  - in a dynamic build the buffer had the chunk size the calling thread used last (another
    array's, or the process-wide one), not the array's: the stores that followed overran it.
    The array's geometry and allocator set are pinned first, as the write proxies do.
- `operator()(i)`, the raw reference, did not compile on a `zero_or_value::Array` of a non-bool
  type in the check builds (the chunk's "materialised?" check instantiated a bool-only member):
  the member is constrained, and the check is made by the array, which has the second-value
  index.
- `shrink_gui` 0.19, "Supprimer" and "Arrêter" (the cluster-side helper now checks what the
  window assumed):
  - a run's own output directory was removed with the outputs of later runs written below it
    (a run given the default base as its output directory): refused when another run announces
    a directory in it, or when it holds files written after the run ended;
  - in a shared output directory, the files written after the run ended are no longer taken
    for its own (a later run deleted without its outputs, or launched by hand, lost them);
  - a run still active, or whose state cannot be known from here (started from another login
    node, no squeue), could be deleted: the helper refuses the first and wants a second
    confirmation for the other;
  - "Arrêter" on a local or detached run that had ended sent SIGTERM to whatever process group
    had its PID by then: refused once the run has an exit code, and the PID is tied to the run
    by its start time and the boot id, so that a PID reused after a restart of WSL is neither
    shown "en cours" nor signalled;
  - "Arrêter" marked a batch run "arrêté" before trying to cancel it, also when the cancel
    failed or the run had already ended with its exit code: marked once cancelled only.
- `shrink_gui`, "Supprimer" with the run's own output directory: the directory the log announces
  is removed whole only when every file in it was written after the run was submitted, it holds
  no git repository and is no mount point; the former guard (absolute, not `/` nor the home,
  three levels deep) let a log naming e.g. `~/Documents` have it removed.
- A relocatable install with the optimised libm: `SHRINK_INTEL_LIBM` (on by default, when oneAPI's
  `libimf` is found) and `SHRINK_ARM_LIBM` linked it into every target of the directory with an
  absolute path and rpath, the libraries included: the installed chunk-targets.cmake and
  fast_allocators-targets.cmake named `/opt/intel/.../libimf.so`. Only the project's executables
  (`examples/`) link it now.
- The installed fast_allocators-config.cmake calls `find_dependency(Threads)`: with the std backend its target
  links `Threads::Threads`, and a project that found fast_allocators alone (without chunk) failed
  to link.
- `zero_any`: every `a[i] += x` ran `ensure_writable_storage()`, which re-armed the per-chunk
  pointers the write engine's `set_info_on_chunk()` had just armed and tested both constants,
  on a chunk already materialised as well: about 44 instructions per operation. It runs only on
  a constant chunk now (a materialised one stays so for the write session); `pattern::Array`,
  whose motif chunks are neither constant, keeps the full path. Instructions per `+=` (1
  thread, steady state): 308 -> 259.
- `zero_or_value` and `zero_any` (and `pattern::Array`): `a[i] += x` cost more than a read plus a
  write (16.4 ns on Grace), and `zero_any`'s `a[i] = v` paid the same stall. Every write runs
  `set_info_on_chunk()`, which was called out of line: it stored into the proxy, on the caller's
  stack, with 8- and 4-byte stores that the caller's 16-byte reloads of the proxy spanned -- a
  store the core cannot forward, so each write waited for it to reach the cache. It is forced
  inline. `access_cost`, x86, 1 thread: `rmw` 13.2 -> 6.0 ns (`zero_or_value`), 17.1 -> 9.8 ns
  (`zero_any`), `zero_any`'s `write-varied` 14.5 -> 8.9 ns; 14 threads, `zero_or_value`'s `rmw`
  1.60 -> 0.85 ns. Not measured on Grace yet.
- Check builds, `zero_any` and `pattern::Array`: the destructor (noexcept) runs `clear()`, whose
  chunk-size prediction allocates a summary and formats a log line; a `std::bad_alloc` there
  would have called `std::terminate()`. The prediction, a log line only, is skipped on an
  exception (Coverity 661905, 661906).
- Compound operations with an operand that is not clean for the element (`int` `*= 1.5`,
  `int` `%= 4294967299L`; concept_is_clean_assignment.h): the rule -- the operand converted to `T`
  first, with an `HPC WARNING` -- held for `+=` / `-=` of `zero_or_value` and `zero_any` only.
  `zero`'s `+=` / `-=` computed in the common type on the direct path and converted on the
  deferred one (`-1 += 0.5`: 0 or -1); `*=` / `/=` / `%=` of every variant took the operand as it
  came, without warning, and `zero_or_value` gave 3 for `2 *= 1.5` in a serial build, 2 in an OpenMP
  one. Every compound operator of every variant now has the two overloads `+=` had: a clean operand
  computes as a plain `T` does, any other is converted to `T` at the operator, with the warning, so
  every path below gets a `T`. `docs/api.md` §4 states the rule; `mixed_operand_compound_validation`
  checks it, direct and deferred, in every variant.
- `zero_or_value`: a copy-assignment `a = b`, `b` declaring another second value than `a`,
  wrote `b`'s elements into the constant block of `a`'s old second value -- a block every array
  declaring that value shares: their compressed chunks read `b`'s elements afterwards.
  `operator=` switched the value before copying, so `a`'s chunks still on the old block passed as
  materialised. It now releases `a`'s chunks first when the second value changes, as the
  move-assignment does. `zero_or_value_shared_state_validation` checks it.
- `zero_or_value::Array<bool>` (and the bit arrays): building one installed a fresh, empty `true`
  candidate list on every rank, dropping the chunks the other live bool arrays had queued -- never
  queued again, never compressed by the passes -- and freeing the list under a thread of another
  bool array writing into it, for one built inside a region. The list is installed once.
  `zero_or_value_shared_state_validation` checks it.
- Every variant, a parallel region of one thread (`OMP_NUM_THREADS=1`): the teardown of a work
  array built in the region took the region for a sequential point -- one thread's region is
  inactive, `omp_in_parallel()` is false there -- and ran the pass over every type's candidate
  lists that `clear()` runs at one, a walk that empties them without compressing: what every array
  had queued in the region was never compressed. The own-rank test (`teardown_on_own_rank()`)
  counts an inactive region as a region. `zero_or_value_shared_state_validation` checks it.
- Install of a std-alloc build (`CHUNK_STD_ALLOC`, Spack's `~fast_alloc`): the handful of
  fast_allocators headers it installs with chunk missed three that the others include --
  `internal/append_text.h` (from `log_core.h` and `fatal.h`), `internal/pmp_loops_inline.h`
  and `internal/pmp_std_inline.h` -- so no consumer of such an install compiled. They are
  installed, and `check_tracked` (rule 6) recomputes the list from chunk's includes and fails
  when one is missing.

## 0.3.0 -- 2026-11-18

### Added

- `scripts/compile_all.sh --list-targets`, `--list-execs`, `--list`: the configurations
  `--target` accepts (configured here or not, x86-64 or ARM only), the targets `--exec` accepts
  in each configured build directory, or both, without building; they honour `--target=<glob>`
  and `--exec=<glob>`.
- `scripts/compile_all.sh` builds with Arm Compiler for Linux on ARM (the `acfl` family:
  `omp-acfl`, `std-acfl`, `omp-acfl-debug`; `--only=acfl`, `--no-acfl`), the ARM counterpart
  of the x86-only `oneapi` and `aocc`. `armclang++` comes from `CHUNK_ACFL_ROOT` (an install
  prefix, as `spack location -i acfl` prints it), from the `PATH` (`spack load acfl`), from
  the newest `$CCCWORKDIR/opt/*/acfl-*` (a Spack install tree there) or from an `acfl` module;
  none found, the family is skipped. `bench_runner` and `build_arm.txt` list the two
  optimised builds.
- `shrink_array::tbb::use_tbb_for_library_teams()` (`chunk/tbb_adaptor.h`), called by every
  adaptor call: under the std backend, the library's own teams (the flush and compression pass of
  `finalize_parallel_phase()`, a re-chunk, a parallel initialisation) take their workers from TBB
  instead of the std backend's pool, so that a TBB program no longer runs two sets of threads
  competing for the cores. A team is made of the TBB tasks that started within
  `CHUNK_PMP_JOIN_US` (developer setting, 200 us): TBB does not promise to start them at once,
  and a later task returns without joining. TBB bench, 24 threads: computation -9.4%,
  involuntary context switches 16.3 M -> 0.6 M. Underneath, `pmp::set_team_launcher()` (any
  runtime that can start tasks).
- `shrink_gui` 0.17: "Nettoyer les builds…", beside "Builds up to date". Lists every configured
  build of the build root (every architecture) with what cleaning it frees, and removes from
  the checked ones what the next build re-creates: the object files (about half of a build),
  their dependency files, the precompiled headers, the static libraries. The executables, the
  shared libraries and the build files stay: the next `compile_all.sh` recompiles everything,
  with no new configuration. The build check of `run.sh` knows a cleaned build: until its next
  build it is up to date if `ninja -n` said so just before the clean (`.shrink_gui_cleaned`)
  and no source, header or CMake file of the repository changed since
  (`docs/shrink_gui.md` §5).
- CI (P3 of the audit): four gaps closed. Per push, `fetch-content`: `examples/fetch_content`
  (new) consumes the checkout with `FetchContent`, and the job checks that the consumer keeps
  its build type, flags, `doc` target and tests, and installs nothing of the library. Nightly:
  `oldest-compilers` (GCC 13 and Clang 18, the minimum the README and the recipe state, never
  built by the CI), `x86-openmp-ubsan` (`SANITIZER=undefined`, new: UBSan, the first report
  stops the program; 256 and `_dyn`), and `spack` (the recipe installed from the checkout for
  `target=x86_64_v3`, no target flag from the project, no AVX-512 instruction in the
  libraries, `getting_started` built against the install).
- The four `seq_cst` fences that closed the phase functions (`finalize_parallel_phase()`, its
  `only_flush` / `after_flush` halves, `finalize_barrier_phase()`;
  `chunk/private/type_state_registry.cpp`) are gone, and `CHUNK_PHASE_FENCES` with them. They
  were kept as "empirically load-bearing" since one unexplained checksum in August 2026; no
  handshake needs them as far as the code reads (each has its own barrier), and several defects
  that lost deferred writes at phase boundaries were fixed since. Settled by measure: several tens
  of thousands of `shrink_bench --mode check` runs on AArch64, the weaker memory model, with the
  fences off (`CHUNK_PHASE_FENCES=0`), not one checksum different from `std::vector`'s.
- `shrink_gui` 0.16: an environment field under the extra arguments (`NAME=value` words),
  exported in `run.sh` and `node.sh` before the command -- `CHUNK_LLVM_ROOT=~/llvm-22` for
  `compile_all.sh`, a run-time switch of the library for a bench. Exported before
  `scripts/site_env.sh` and again after it (the run's value wins); a leading `~/` is the home
  directory of the machine the run is on. Kept per program, written to `meta.json` (`env`),
  taken back by "Reprendre ses options", shown before the command and in the run's log.
- `shrink_gui`: the left panel ("Où et comment", "Quoi") scrolls when the window is shorter
  than it, and "Soumettre" stays below it, always in view: with one more field the button was
  pushed out of a laptop screen.
- SonarQube Cloud (project `cea-hpc_shrink-array`): `.github/workflows/sonar.yml` analyses
  the tree on every push to develop and main, and on demand, with the rules of SonarQube for IDE
  (SonarLint) -- the C++ from CMake's compilation database, one entry per source file, nothing
  compiled; `sonar-project.properties` says what is analysed. Needs the `SONAR_TOKEN` secret
  (without it the job stops, green). `scripts/sonar_export.py` writes every issue of a branch
  to one JSON or CSV file (`--hotspots` adds the security hotspots), through the Web API and
  the shell's Kerberos proxy, as `coverity_submit.sh` does; past the API's 10,000 issues per
  query it splits the query by language, type, severity, rule or directory.
- `docs/design.md` (`docs/conception_fr.md` in French), the design document: requirements and
  non-goals, the parts and their scope, static polymorphism, build-time configuration, the
  access paths, the concurrency model, memory, dynamic geometry, backends, the decisions with
  the alternatives rejected, known limits. Linked from `docs/README.md` and both READMEs;
  `check_docs.py` checks the pair.
- `shrink_bench --advise_bool`: hands `array_bool` and `array_bool_bits` to the re-chunk decider
  (off by default: the two bool containers stay at their birth geometry, to be compared as
  they are). `rechunk_validation` gains `bool-sliced`: `Array<bool>` through the sliced
  rebuild, for the three variants.
- `docs/gpu_design.md`, the English version of the GPU design document
  (`docs/conception_gpu_fr.md`); `check_docs.py` checks the pair like the others.
- `multi_launch_stress.py --peak_threads N [--peak_share F]`: most thread counts drawn near N,
  the top of the speedup curve, the others still uniform over the range. In `shrink_gui` too.
- `diag_zero_rechunk_slowdown.py`: the resident memory against the static run, the churn per array
  after the last re-chunk and, with `--perf`, the samples' share in the compression passes.
- **Three additions to the public interface**, what the examples needed from `internal/`:
  `chunk/threads.h` (new): `pmp::max_threads()`, `pmp::team_size()`, `pmp::thread_rank()`, the
  threads of whatever backend the build has (OpenMP, std, serial), instead of
  `CHUNK_PMP_MAX_THREADS`; `chunk/print.h` (was `chunk/internal/print.h`): `print` / `println`;
  `set_active_chunk_size()`, `set_thread_chunk_size()` (through `chunk/chunk_size_advisor.h`)
  and `zero_any::Chunk` (through `chunk/zero_any_array.h`, for `sizeof` in the advisor's
  options), and the arrays' `set_chunk_size()` (an empty array's geometry). 18 public headers. `simple_array`, `vectorisation_demo`, `variant_compare`,
  `access_cost`, `advisor_demo`, `getting_started` and `bool_arrays` include public headers
  only, and `check_public_api` fails when an example outside the harnesses and the benchmarks
  includes an internal one.
- `CHUNK_USE_CCACHE` (`AUTO`, `ON`, `OFF`): the build compiles through ccache (>= 4.8) when it
  finds it, on the `PATH` or with `-DCCACHE_EXECUTABLE=...`. A branch switch or a pull that leaves
  the library headers alone gets the unity units of `shrink_bench` and the validation back from
  the cache (a rebuild after `ninja clean`: 93 s to 0 s). The cache is split by host CPU, so
  `-march=native` objects never go from one kind of node to another; `coverity_submit.sh`
  configures with it `OFF`.

### Changed

- fast_allocators is 2.4.0: it had changed since 0.2.1 (the team launcher of the std backend,
  among others) with its number left at 2.3.0.
- The variant `zero_one_value` is `zero_or_value`: the name read "zero-one value", an array
  of 0s and 1s, when the second value is any value. Namespace, header
  (`chunk/zero_or_value_array.h`), `chunk_config::use_zero_or_value`,
  `CHUNK_VARIANT_ZERO_OR_VALUE`, the value of `CHUNK_VARIANTS`, the targets and library files
  (`chunk_zero_or_value_256`), the executables and tests (`validation_zero_or_value_256`), the
  documents (`docs/algo_zero_or_value.md`), the Spack recipe and the Python tools. The former
  name still works where a program or a script may say it -- the header, the namespace and the
  flag (deprecated), the macro, `CHUNK_VARIANTS` and the target names (with a deprecation
  message), the labels of the perf databases recorded before -- until the next minor version.
  Not the library files: `libchunk_zero_one_value_256.a` has no former copy.
- The statistics line of an array says "N second value", the words of the documents; it was
  "N type-2".
- French names and abbreviations in English, in the sources, the examples and the documents
  (internal names; nothing of the public interface): `nb` (nombre) is `n` (`n_val_eq_zero_`,
  `n_blocks`, `n_threads`), the increm and decrem prefixes are inc and dec (the statistics
  counters: `inc_chunk_write`, ...), `somme` is `total` (`total_chunk_create`), `raz` (remise à zéro) is
  `reset`, `recup` is `reclaim` (`reclaim_value`), `kdeb` / `kfin` are `kbegin` / `kend`
  (examples/multi_mat), `nbmat` is `n_materials`, `freq_conso_mem` is `freq_mem_report`.
- `CHUNK_BUILD_REP` (répertoire) is `CHUNK_BUILD_ROOT`, the name the Python tools read already:
  `compile_all.sh` and `scripts/site_env.sh` take their builds there. The former name is still
  read when the new one is unset, with a deprecation line; it goes at 0.3.
- `ind` (indice) is `idx` in the names (`get_idx_second_value`, `set_info_second_value_idx`, a
  bare `ind` is `idx`), and the arrays' `IndType` is `IndexType` (`Ind`, `IndT`: `Index`, `IndexT`).
- `cst` (constante) is `const` in the names: `const_val1`, `const_val2`, `is_const_val2`,
  `ConstSlot` in `chunk/internal/const_slot.h`, `const_buffer_size`, a bare `cst` is `constant`;
  the harnesses `const2_reclaim_validation` and `const2_registry_validation`. The variables
  `CHUNK_CONST2_RECLAIM` and `CHUNK_CONST_VAL2_ID_LIMIT` (`CHUNK_CST2_RECLAIM`,
  `CHUNK_CST_VAL2_ID_LIMIT`: still read when the new name is unset, with a warning; they go at
  0.3), the build-time `CHUNK_CONST_VAL2_MAX_IDS`, `CHUNK_CONST_VAL2_REGION_BYTES`,
  `CHUNK_CONST_VAL2_INDEX_LOG2`. `CHUNK_CST2_PROBE` keeps its name: it is a former variable
  `CHUNK_LOG` reads for compatibility.
- `elt` (élément) is `elem` in the allocator's names (`InfoFreeElem`, `free_elem_pow2`,
  `clear_info_free_elem`, ...), as everywhere else; `CalcType` (calcul) is `ComputeType`.
- `num` (numéro), the offset of an element in its chunk, is `elem_offset` (`elem_offset_`,
  `get_elem_offset()`), and `num_compress_value` (which of the two constants) `const_index`.
  examples/multi_mat: `MatArrayBase`, `MatZeroArray`, `MatZeroOrValueArray`, `MatVectorArray`
  (`VectCom`, `VectChunk`, `VectZeroOrValue`, `Vect`).
- `tab` (French: tableau) is `array` in the names of the sources, examples and documents:
  `array_int`, `array_bool`, ... of `shrink_bench` (`tab_int`, ...), `arr1` ... `arr5` and `arr`
  (`tab1`, `tab`), the library's `array_is_inside_chunk_list_to_compress`,
  `get_array_second_value`, `ArrayConstVal2Holder` in `chunk/internal/array_const_val2_holder.h`
  (`tab_cst_val2_holder.h`), ... The statistics name an array `[array_0 double]`
  (`[tab_0 double]`), and `shrink_bench`'s reference files are `data_array_<name>_<k>.bin`
  (`data_tab_*`): an oracle directory made before is made again by the next campaign.
- Internal names, none of them part of the interface. Headers of `chunk/internal/`:
  `concept_is_clean_assignment.h` (its name was misspelt), `pmp_chunk.h` and `chunk_tuples.h`
  (`PMP_CHUNK.h` and `TChunk.h` were the two files not in snake_case), `pow2.h` (`func_p2.h`),
  `crtp_support.h` (`crp_helper.h`). The French abbreviations: an array's number is `array_id`
  (`num_tab`), their count `array_count` (`nb_tab`), `ArrayUsers` (`TabUsers`); a chunk's number
  is `chunk_index` (`num_chunk`), their count `chunk_count_` (`nb_chunk_`). The registry of the
  arrays is `array_registry` (`share_info_array`). Examples:
  `examples/multi_mat` and its executables `multi_mat`, `multi_mat_embedded` (the one directory
  with a hyphen), `examples/vectorisation_demo` (`test_vecto_chunk`: an example, not a test);
  the harnesses `compress_roundtrip_validation` and `pool_accounting_validation` take the
  suffix of the others, and their ctest names with it.
- Std backend with the library's teams on TBB: `CHUNK_PMP_JOIN_US`, how long such a team waits
  for its TBB tasks to start, is 5 ms by default instead of 200 us. On a 144-thread AArch64 node
  the TBB bench (`shrink_bench_tbb_zero_any_int64_dyn --multiply 3 --mode perf`) ran 79.5 s with
  200 us and 50.9 s with 5 ms: the finalize 21 s -> 13.9 s, and the program's own regions
  52.5 s -> 31.1 s, since a task that missed its team was taken and dropped by a TBB worker
  during the next region (`BENCH_RANK_TIMING`'s launch share 13% -> 2.2%). Only TBB's teams
  wait so: the OpenMP backend and the std backend's own pool are untouched.
- The CMake package is `shrink_array`, the project's name: `find_package(shrink_array)`, and
  targets without the repeated word -- `shrink_array::zero_any`, `shrink_array::zero_any_256`,
  `shrink_array::zero_any_dyn` (`zero` and `zero_or_value` alike), `shrink_array::vector`,
  `shrink_array::chunk` -- installed and in the build tree (`add_subdirectory()`,
  `FetchContent`). Its variables are `shrink_array_STATIC_SIZES`, `shrink_array_DEFAULT_SIZE`,
  `shrink_array_HAS_DYN`, `shrink_array_OPENMP`, `shrink_array_THREADS`, `shrink_array_OMPT`,
  `shrink_array_STD_ALLOC`. The project had three names (`shrink-array`, `shrink_array`,
  `chunk`), and `chunk` is one another package may take in a shared prefix.
  `find_package(chunk)` and the `chunk::chunk_…` targets still work, with a deprecation
  message, until the next minor version. Unchanged: the `#include "chunk/…"` paths, the
  `CHUNK_` options, the names of the library files.
- CMake options without a prefix have one: `OMP` is `CHUNK_OPENMP`, `SANITIZER` is
  `CHUNK_SANITIZER`, `CHECK_OPTIM` is `CHUNK_CHECK_OPTIM`, and likewise `CHUNK_USE_LIBCXX`,
  `CHUNK_USE_MOLD`, `CHUNK_USE_GPERF`, `CHUNK_ENABLE_IWYU`, `CHUNK_GCC_TOOLCHAIN_DIR`,
  `CHUNK_INTEL_ICPX`, `CHUNK_INTEL_ICPX_GLOB`, `CHUNK_INTEL_LIBM_DIR`, `CHUNK_ONEAPI_FAST_FP`,
  `CHUNK_ONEAPI_NO_INTEL_LIBS`, `CHUNK_ONEAPI_XHOST`, `CHUNK_ARMPL_LIBM_DIR`;
  `HAVE_AGGRESSIVE_COMPRESSION` is `CHUNK_AGGRESSIVE_COMPRESSION_DEFAULT`. A project that took
  the library in with `add_subdirectory()` or `FetchContent` shared those names with it in its
  cache. The former names are still read, with a deprecation message, when the project is
  built on its own (`-DOMP=ON` sets `CHUNK_OPENMP`); as a subproject it ignores them.
- Public names, before the interface is published more widely. `ParamChunk` is `Runtime`
  (`chunk/runtime.h`), `ParamChunk::init_indexes()` is `Runtime::init()` and
  `destroy_block_chunk()` is `Runtime::shutdown()`: the façade's name said neither what it is
  nor what the two calls do. The phase calls are in `chunk/phases.h` (`chunk/manage_ompt.h`
  named the one build that does not need them) and `build_config::has_not_ompt` is
  `build_config::needs_explicit_phases`. `ArrayChunkBits` is `BitArray` (`chunk/bit_array.h`);
  `chunk/array_chunk_range_ops.h` is `chunk/range_ops.h`. `get_second_value()` is
  `second_value()` and `get_nb_chunk_written()` is `written_chunk_count()`, as `size()` and
  `chunk_size()` have no `get_`. `max_threads()`, `team_size()` and `thread_rank()` are
  reachable from `shrink_array::` (they were `shrink_array::pmp::` only). Every former name
  still compiles: the four headers include the new ones, the others are `[[deprecated]]` and
  forward. They go at the next minor version; `docs/api.md` has the table.
- `AllTypeChunk` is now `TypeStateRegistry`, and its two policies
  `TypeStateRegistryParallelInterface` and `TypeStateRegistryDynInterface`: the class is the
  process-wide registry of the per-type managers (`TypeState`), not a chunk. Its files
  follow: `type_state_registry.h`, `type_state_registry_decl.h`,
  `type_state_registry_inline.h` (`chunk/internal/`) and `chunk/private/type_state_registry.cpp`.
  Internal: no public header names it.
- `ChunkSizeAdvisor::analyze()` was one function of 837 lines; it is now 38, and its counting
  passes are the member functions of `internal::ChunkSizeScan` (`chunk/internal/chunk_size_scan.h`,
  bodies in `chunk_size_scan_inline.h`): the candidate sizes, the classification, the runs of
  constant chunks per part and their serial merge, the sampling, the ambiguous windows of a
  picked chunk, the motif forecast of `pattern::Array` -- one function each, the longest of 57
  lines. The table's rows come from `internal::advisor_row()`. Same interface, same report:
  the old and the new `analyze()` were run in one process on the same arrays of the four
  containers (`double`, `int`, `long`, `bool`, `Bit`; six sets of options; 1, 2 and 4 threads)
  and compared field by field, 5,040 reports without a difference, in the same time.
- `USE_LIBCXX` is `OFF` by default: a Clang build uses the standard library the compiler picks
  by itself (libstdc++ on Linux), `-DUSE_LIBCXX=ON` asks for libc++. The default was `ON`, and
  the first configure failed on a Clang installed without libc++; the build scripts, the CI
  jobs and the Spack recipe all passed `OFF` already.
- `CITATION.cff` at the root (GitHub's "Cite this repository"), and a "Citing" section in the
  READMEs.
- Spack recipe: `maintainers`, and the form the builtin repository's style check accepts (lines
  of 99 columns at most, the test of the `sizes` values as a function), so that the file can be
  submitted there unchanged.
- std backend: `Team::barrier()` spins for `CHUNK_PMP_SPIN_US` (default 1000 us) before sleeping,
  as OpenMP's blocktime does, instead of a `std::barrier` that slept on a futex almost at once;
  `single()` is lock-free (one CAS on a team-wide mark, no mutex, no map slot per construct); the
  pool's hand-offs spin for the same budget. At 160 threads the re-chunk's slice-boundary drain
  took 2.45 s in the TBB bench against 0.24 s with OpenMP, the time in the team's
  synchronisation. `CHUNK_PMP_SPIN_US=0` sleeps at once (the former behaviour, for A/B).
  `team_sync_validation` (and `team_sync_validation_nospin`) checks barriers, singles and many
  teams in a row; `--bench` prints their cost.
- The end-of-life census line of a zero array says what the variant compresses: "few all-zero
  chunks — zero compresses only all-zero chunks" instead of "compression marginal vs
  std::vector", which read as a failure on an array zero cannot help. `shrink_bench` says
  before `array_conn`'s line, in zero builds, that a connectivity is pattern::Array's case.
- `fill_range_mt` skips a chunk already at the fill value with one test, as `fill_range` does,
  instead of arming it element by element; `fill_range` does the same on its `bool` path.
- **The public interface, narrowed and frozen** (breaking). The public headers are what
  `docs/api.md` documents; `pmp_chunk.h`, `type_state_registry.h`, `chunk_traits.h`,
  `global_stats_chunk_list.h`, `ring_log_debug.h`, `singleton.h`, `term_color.h`,
  `type_name.h`, `zero_chunk.h`, `zero_or_value_chunk.h`, `zero_any_chunk.h`, `pattern_chunk.h`,
  `zero_chunk_def.h`, `zero_or_value_chunk_def.h` and `zero_any_chunk_def.h` are under
  `chunk/internal/` (a program that included one includes the array's header instead).
  `release_chunk_pools()` and `destroy_block_chunk()` come with `chunk/param_chunk.h` (they
  were in `chunk/zero_chunk.h`). `ManagerType`, `Manager`, `ChunkType`, `ChunkListType`,
  `ProxyType` and `get_chunk_list()` are not part of the interface any more. The interface is
  `scripts/public_api.txt`, checked by `check_public_api` (ctest).
- **`ManagerChunk` is `TypeState`**: the shared state of one (variant, element type) -- reuse
  pools, compression candidates, per-rank allocators, deferred flush -- named after what it is.
  `ManagerChunkInt` is `TypeStateInterface`, `ManagerChunkDynInterface` /
  `ManagerChunkParallelInterface` / `ManagerChunkDynImpl` / `ManagerChunkParallelImpl` are
  `TypeStateDynInterface` / `TypeStateParallelInterface` / `TypeStateDynImpl` /
  `TypeStateParallelImpl`, and `internal/manager_chunk*.h` are `internal/type_state*.h`
  (`chunk/private/manager_chunk.cpp`: `type_state.cpp`). All internal: no interface change.
- Re-chunk: `zero_or_value` and `zero_any` (and `pattern`) free each old chunk as soon as the
  rebuild has copied it, as `zero` did, and rebuild in 16 slices with the fast allocator under
  threads: each slice boundary recycles the slabs the slice emptied into the next slice's
  allocations (`array_chunk_rechunk_refill.h`; the chunks' new `release_st()`), `bool`
  arrays included; `ArrayChunkBits` (bit-packed) keeps one pass. `zero_or_value_dyn`, x86-64, 2 threads, 10^8 elements: run peak 1,772 ->
  1,724 MB, end +0.9% (the recycled slabs stay resident, as for `zero`); `zero_any`'s peak
  on this benchmark is the initialisation's, unchanged. `rechunk_validation` gains
  `sliced-val2-grow` and `sliced-val2-uneven`: sliced rebuilds mixing zero, second-value and
  live sources.
- With gcc 16.2 and later, `shrink_bench.cpp` is compiled inside the unity unit of its
  executable again: the `-fno-tree-vectorize` that dodged gcc 16's AVX2 ICE stays for gcc 16.0
  and 16.1 only. Compiled apart, the driver instantiated the whole library a second time: about
  30 % less compilation per bench executable (113 s to 79 s for `shrink_bench_omp_zero_any_256`).
- `CHUNK_DEBUG_INFO=auto` gives `lines` (`-g1`) to the address, thread and undefined sanitizer
  builds too, with `CHUNK_CHECK_OPTIM` or without: their reports need only the function names
  and the line tables (the same stacks, inlined frames included, with gcc and Clang), and the
  optimised sanitizer builds are the slowest to compile: the unity unit of
  `shrink_bench_omp_zero_any_256` under ThreadSanitizer takes 128 s and 3.5 GB instead of 162 s
  and 5.0 GB (gcc 16.2). `full` stays for `CHUNK_CHECK_OPTIM` without a sanitizer and for the
  `token` sanitizer; `-DCHUNK_DEBUG_INFO=full` brings the locals back for a debugger.

### Removed

- `CHUNK_CRTP_USE_DEDUCING_THIS` and `CHUNK_CRTP_FORCE_DEDUCING_THIS`, and the deducing-this
  variant of `add_to_compression_list_async()` they selected: develop is C++20, where it was
  never compiled; the cpp23 branch has that form alone.
- `python/run_test.py`: it ran a `test/test1` that no longer exists, under a path left as
  `????` when the tree went public; `bench_runner` averages the memory over runs.
- `chunk/debug.h`, which nothing included (`print_backtrace` is
  `fast_alloc::logging::print_backtrace`).
- **The other compatibility paths kept until 1.0** (breaking). The variant macros
  `CHUNK_VARIANT_V1`, `CHUNK_VARIANT_V2`, `CHUNK_VARIANT_V2A` (use `CHUNK_VARIANT_ZERO`,
  `CHUNK_VARIANT_ZERO_OR_VALUE`, `CHUNK_VARIANT_ZERO_ANY`); the `CHUNK_VARIANTS` spellings
  `chunk`, `chunk2`, `chunk2a`, now refused with the new name; the targets `chunk::chunk_v1*`,
  `chunk::chunk_v2*`, `chunk::chunk_v2a*` (link `chunk::chunk_zero*`, `chunk::chunk_zero_or_value*`,
  `chunk::chunk_zero_any*`). In the scripts, an old variant label on a command line (`chunk2a`,
  `chunk2a@dyn`, `tbb_chunk2`...) is refused with its new name, and `bench_and_test.py`'s
  hidden `--mem-chunk2a-vs-chunk2-max` is gone; the data recorded before the rename (perf
  databases, summaries, logs) are still read, their old labels as the new names.
- **The former C++ names kept until 1.0** (breaking: the next release is 0.3.0). The 45
  `[[deprecated]]` aliases: `ArrayChunk`, `ArrayChunk2`, `ArrayChunk2A` (use `zero::Array`,
  `zero_or_value::Array`, `zero_any::Array`), `Chunk2`, `Chunk2A`, `Proxy2`, `Proxy2A` and the
  former `Chunk` / `Proxy` (use the variant's namespace), `use_chunk`, `use_chunk2`,
  `use_chunk2a`, `use_chunk2or2a` (use `use_zero`, `use_zero_or_value`, `use_zero_any`,
  `use_second_value`), the arrays' `chunk_type`, `manager_type`, `proxy_type`, `ind_type`,
  `chunk_list_type` (use `ChunkType`, `ManagerType`, `ProxyType`, `IndexType`, `ChunkListType`),
  `getChunkList()` (use `get_chunk_list()`), `ManagerChunk2`, `ManagerChunk2A` (use `Manager`),
  `pattern::Array::install_motif_for_test()` (use `install_motif()`),
  `ParamChunk::ChunkStats()` (use `chunk_stats()`), `ParamChunk::check_pow2()` (use
  `check_chunk_size()`), `ParamChunk::get_decalage_chunk()` and `chunk_decalage()` (use
  `i / chunk_size()`), `factor_div_somme_chunk_buffer_resuse`; in fast_allocators,
  `addAllocatedSize()`, `add_TCTypeAllocator_inst()`, `remove_TCTypeAllocator_inst()`,
  `SIZE_BLOCK` (use `add_allocated_size()`, `add_tc_type_allocator_inst()`,
  `remove_tc_type_allocator_inst()`, `size_block`). And the headers of the former names:
  `chunk/array_chunk.h`, `chunk/array_chunk2.h`, `chunk/array_chunk2A.h`, `chunk/chunk_def.h`,
  `chunk/chunk2_def.h`, `chunk/chunk2A_def.h`, `chunk/chunk_std.h`, `chunk/chunk2_std.h`,
  `chunk/chunk2A_std.h` (include `chunk/zero_array.h`, `chunk/zero_chunk.h`, ... instead). The
  proxies' `HPC WARNING` diagnostics on mixed-type operators stay.

### Fixed

- The Spack recipe built the released versions wrong since the CMake options took their
  `CHUNK_` prefix: 0.1.0 to 0.2.1 know `OMP`, `USE_LIBCXX`, `USE_MOLD` and `CHECK_OPTIM` only,
  ignored the new names and took their defaults -- serial libraries with `threads=openmp`,
  libc++ with Clang, no `+checks`. The recipe gives these versions their own names.
- TBB: the library's own teams run in the program's arena. `use_tbb_for_library_teams()`
  launched them (the flush and compression pass of `finalize_parallel_phase()`, a re-chunk) in
  a `task_arena` of its own, so TBB's workers left the program's arena for that one and came
  back at every phase. On a 144-thread AArch64 node the TBB bench took about three times the
  OpenMP one: per compute region, 12.7 ms for 3.2 ms of work per rank, a rank waiting 2.5 ms
  for its task to start, and 23 s in `finalize_parallel_phase()` over the run. The tasks now go
  to the calling thread's arena (`oneapi::tbb::this_task_arena::enqueue`, oneTBB 2021.6 and
  later), and `use_tbb_for_library_teams(arena)` names the arena for a program that runs its
  regions in an explicit `task_arena`; `shrink_bench` does. `BENCH_RANK_TIMING` printed the
  time of `finalize_parallel_phase()` as a part of the serial time, which it is not, and left
  it out of the thread-time it splits: its report gives the three wall times apart, and a
  finalize share.
- `multi_mat` built with gcc on x86-64: the compute loop (`LoopsSimd::omp_foreach_simd_red_sum`,
  `cos + sin + tan` under `omp simd`) never vectorised. glibc declares its vector `cos`, `sin`
  and `tan` (libmvec) to gcc only under `__FAST_MATH__`, which the flags of
  `chunk_enable_fast_math` do not define; gcc reported "function is not vectorizable" (the
  "loop vectorized" it printed at the same pragma was the reduction across the lanes). The
  target now adds `-ffast-math` with gcc on x86-64 Linux, except in a `CHUNK_DO_CHECK` build
  (its NaN check would fold away). That was enough with gcc 13.3 (8 lanes with AVX-512, the
  run on the `std::vector` materials about 2.3 times faster), not with gcc 14 to 16 on Intel
  tunings (alderlake, generic, skylake): they no longer emit hardware gathers (the
  Downfall/GDS mitigation), and the emulated gathers gave up on the load of the indirection's
  data pointer, left inside the `omp simd reduction` loop ("no vectype for stmt ...
  _M_start"). The loop now reads the indirection through `ll.data()`, taken once: gcc 14, 15
  and 16 vectorise it on every tuning (libmvec's _ZGVdN4v_cos, _sin and _tan with AVX2; gcc 16,
  i9-12900H, 2 M cells, 8 materials, 100 iterations, 2 threads: the whole run 24.3-27.6 s
  -> 21.0-22.5 s). `shrink_bench` is left as it was. The comment of
  `chunk_enable_fast_math` says it, and that clang knows libmvec's `tan` only since LLVM 19.
- Check builds (`CHECK_OPTIM`, and the sanitizer and Debug builds) were several times slower
  than the others under OpenMP: the cross-check of a proxy's `array_id` against the registry,
  done on every write (`zero_any`) and every replayed op (`zero`), took the registries' shared
  lock, and every thread bounced its reader count (`pthread_rwlock_rdlock` + `unlock` were 91 %
  of `shrink_bench_omp_zero_any_dyn`). A thread now skips a check it already made on the same
  array and `array_id` while no registry has changed: a generation counter that
  `RegistryWriteLock` bumps, and a per-thread memo of 16 sets of 4 ways (a direct-mapped one
  let two arrays written in turn evict each other in about one run out of two, depending on
  where ASLR put them). The bench at 14 threads: 7–8 s → 0.6–1.1 s.
- Check builds: the count of second-value lookups in flight (`GlobalVecHolder::LookupGuard`,
  which lets a reclaim detect a lookup running alongside it) was one atomic shared by every
  thread, two locked RMWs per lookup: about 90 % of `find_or_set_ind_cst_val2()`, and 13 % of
  the bench on a many-core machine. One counter per thread on a cache line of its own, summed
  by the reclaim; the seq_cst handshake is unchanged.
- Check builds, `zero_or_value` (and `ArrayChunkBits`): the comparison of a proxy's armed
  second-value index and `array_id` with the registry, on every write
  (`ProxySpec::armed_inf_array()`), took the registries' shared lock too: 95 % of
  `shrink_bench_omp_zero_or_value_1024` at 160 threads. It goes through the same per-thread memo.
  At 14 threads, `--mode perf --divisor 10 --iter_max 100`: 82–89 s → 1.7–1.8 s.
- `TCSlab::alloc_block()` tested its capacity after computing it: `block_allocator -
  sizeof(void*)` is unsigned and wraps for a slab smaller than the back-pointer, and the
  quotient, cast to `int`, could come out positive (a slab of 1 byte and elements of 3: a
  capacity of 1,431,655,763) and pass the "does not fit" test. The sizes are now compared before
  the subtraction, and an element size below 1 is refused with them. No size the library asks
  for reaches it (Coverity 661091).
- `vectorisation_demo` and `multi_mat`: `main()` catches `std::exception` and says it, as the
  other examples do, instead of ending in `std::terminate()` (Coverity 661907, 661959, 661960).
- Documentation brought back in line with the sources, in both languages.
  `docs/algo_pattern_fr.md` §5 lacked the paragraph on the OMPT pass
  (`Chunk::compress_to_motif()`). `docs/developer_settings.md` lists the CMake options it
  missed (`SHRINK_BENCH_INT64_SIZES`, `CHUNK_VALIDATION_UNITY_BATCH`, `CHUNK_GCC_TOOLCHAIN_DIR`,
  `USE_MOLD`, `CHUNK_VEC_REPORT`, `GETTING_STARTED_LIB`, `BOOL_ARRAYS_LIB`) and, in a new §8,
  the variables the tools and the harnesses read (`CHUNK_BUILD_ROOT`, `CHUNK_BENCH_EVENTS`,
  `CHUNK_POOL_REF_WAIT`, `CHUNK_POOL_POLL`, `CATCH_CRASH_EXE`, `CLANG_FORMAT`, `FK_SECONDS`,
  `BLK_HUGE`, `CHUNK_VALIDATION_CHILD`); `docs/environment_variables.md` §2 has
  `SHRINK_ARRAY_BUILD_EXAMPLES` and `SHRINK_ARRAY_BUILD_TESTS`. `docs/contributing.md` names
  `check_public_api`, `check_format` and `check_doxygen` in its table of checks;
  `docs/formal_models.md` says the native models keep their assertions (`-UNDEBUG`);
  `docs/synchronisation_dekker.md` §4.3 says a `membarrier` that fails once registered stops the
  program. `docs/README.md` no longer claims every document has a French version
  (`docs/threading_backends.md` is in English only) and its code table names `pattern_array.h`,
  `threads.h`, the `fetch_content` example and the other formal models. The Doxygen comments of
  the constructors and of `resize()` state what a thread may do inside a region.
- `resize()` inside a parallel region compressed chunks of other arrays under their writers.
  Its drain ran the compression pass, which takes no writer handshake there, on the calling
  thread's WHOLE candidate list: right for the array being resized, which only that thread
  writes, wrong for a shared array the thread had also written -- another thread could be
  writing that chunk (ThreadSanitizer: 9 races on a probe; a lost or torn value in principle).
  The copy constructor goes through the same drain. The pass now runs on the resized array's
  candidates only, the others set aside for its duration (`internal/own_candidates.h`,
  `drain_own_candidates()` in the three variants). For zero_or_value the same call also
  sweeps, on the calling rank, that array's candidates queued under an earlier second value,
  which the in-region drain left pointing into the reallocated chunk list.
  `region_storage_validation`'s whole-team case now grows each thread's array with chunks of
  the shared one in its list.
- OpenMP without OMPT (libgomp): a thread whose rank cache was left over from another team --
  `begin_parallel_phase()` forgotten, then a team that changed -- used another thread's per-rank
  structures (deferred queue, candidate list, flush lock), which that thread uses without a
  lock: hangs, crashes and aborts in about half the runs of `phase_protocol_validation`'s new
  "stale rank cache, no begin" case. Nothing clears the cache there (no implicit-task callback),
  so the builds without checks now re-read the rank on every use (`get_thr_rank_fast()`: one
  `omp_get_level()` and one `omp_get_thread_num()`; 2 to 5 % of `shrink_bench`'s computation
  time at 8 threads); check builds keep stopping on the stale cache. 45 runs out of 45 pass.
- Packaging (P1 and P4 of the audit). **Spack**: the package was built for the build host
  whatever `target=` said -- the project's `-march=native` (`-mcpu=native`, `-tp=host`) came
  after the wrapper's flag and won; `CHUNK_NATIVE_TUNING=OFF` (new, default ON) adds no target
  flag and the recipe sets it. The recipe also declares what it used without saying: the C
  compiler (`formal/`), `bzip2` for `+examples`, Python for the tests. **`-DNDEBUG`**: the
  project's own Release and RelWithDebInfo flags dropped CMake's `-DNDEBUG`, so a release
  library carried its `assert()`s; they are compiled out again, except in the builds that are
  there to check (`CHECK_OPTIM`, sanitizers, Debug). The reverse for `formal/`: its native models
  state their property with `assert()` and were built with CMake's C Release flags, `-DNDEBUG`
  included -- the six `formal_native_*` tests passed whatever the model did; they now build
  with `-UNDEBUG`. **Workflows**: the 21 `uses:` are pinned by commit, the release in a comment,
  and `.github/dependabot.yml` proposes the updates. The `doc` target is defined at the top
  level only (a consumer's own `doc` target stopped its configure).
- std backend: a thread building, re-chunking or destroying a large array outside a region could
  deadlock with another thread's team. It held the cold-path lock and waited for the pool (one
  team at a time) while a member of the team holding the pool waited for that lock to build its
  own array (ThreadSanitizer's lock-order inversion in `bulk_write_team_validation`). The pool
  no longer makes a team wait: when another thread's team holds it, the new team runs as a team
  of one on its caller, as a nested or application-phase team already does.
- Building or destroying arrays from several threads of a region at once corrupted the heap
  (a crash in most runs: 15 of 16 with a work array per thread and per iteration). The
  constructor grew the per-array tables that every write of every other thread indexes, and
  wrote the identity registry and the manager's totals with no lock. Building and destroying an
  array now take a cold-path lock (`internal/cold_path_lock.h`); the tables indexed by
  `array_id` no longer move their rows (`internal/stable_table.h`); the two thresholds the write
  path reads are atomics; the identity registries have a reader lock. A work array destroyed
  inside a region is torn down on its thread's rank alone (`internal/array_users.h`: no walk of
  the other ranks' lists, no pass over the other arrays, no allocator set of its own) after one
  `read_reclaim` grace period. Arrays another rank has used keep the sequential-point teardown.
  `resize()`, copies and `rechunk_to()` stay sequential points. `region_storage_validation`
  gains the whole-team case; `docs/getting_started.md` states the contract.
- A deferred enqueue raised its writer flag on the chunk it was deferred for -- a chunk the
  compressor had marked -- so a pass parked in `start()` (whose window is "no writer on a chunk
  I marked") waited for the very writers its mark had sent to the slow path, on its yield
  budget, and could give up. The enqueue publishes a tag instead of the chunk: the flushers
  still see a raised flag, the compressor's window skips it. `formal/writer_compressor.c`
  already lowered the flag before the capture.
- `wait_before_materialise()` (`zero_any`, `pattern`) waited for the compressor's mark with a
  pause and no yield, against the library's rule (1000 pauses, then a yield): with more threads
  than cores (the std backend, TBB) a thread could spin a whole time slice while the pass that
  holds the mark waited for a core. It yields after 1000 pauses now.
- `dekker::heavy_barrier()` ignored the return of `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)`.
  Under the asymmetric handshake the writers announce with a compiler barrier only, so a failed
  call -- after a successful registration it cannot fail but under a seccomp filter installed
  later -- would let a pass free a buffer a writer is in, silently. It stops now, in every
  build, with the errno.
- `zero_any` (and `pattern`): a pass handed its candidates' queue flags back after all its
  scans, while the scan had already lowered the mark of a candidate it dropped. A writer that
  found that mark down and made the chunk constant met the flag still "queued" and gave up; the
  pass then released the flag, and the chunk stayed constant and materialised in no list until
  its next write: memory not reclaimed, no wrong value -- F6's window, open again for those
  chunks (`formal/queue_handback.c`'s `MUT_HANDBACK_AFTER_UNMARK`). Each candidate's flag is
  handed back in the scan, before its mark can go down, as `zero` and `zero_or_value` do.
  `docs/formal_models.md` section 8.7.
- A second `ParamChunk::init_indexes()` with the other argument (or `init_indexes(false)` after
  the first array had run `init_indexes(true)`) changed the allocation block size: the
  allocators registered afterwards cut their slabs to another size than the earlier ones of the
  same element type, against the one-slab-size-per-type invariant `slab_of()` relies on
  (`tc_allocator.h`). Out of contract (`docs/api.md`: once), now enforced: a call that would
  change the block size is ignored with a warning; the same size again is a harmless repeat.
  `pool_accounting_validation` checks both.
- `a.push_back(a(i))` and `a.resize(n, a(i))` past the capacity, with an element of more than 16
  bytes (passed by reference): `resize()` ran first, and its compression pass could release the
  buffer `a(i)` points into, which the write of the new element could then reuse, filled with the
  constant, before the value was read. Both copy the value before `resize()`, as `assign()`
  already did. `open_types_validation` checks both on a 24-byte struct (`zero` and `zero_any`:
  `zero_or_value` has no `a(i)` on a non-`bool` element).
- `docs/api.md` section 7 said `set_thread_chunk_size(n)` gives "the chunk size of the arrays the
  calling thread builds next"; a new array still took the process-wide size. It routes the
  calling thread's chunk allocations, and the library sets it before each of them: the table
  and the function's comment say so, and point to `set_active_chunk_size()` and
  `a.set_chunk_size()` for a new array's geometry.
- `import_array(b, export_array(a))` returned `false` whenever `a` had another chunk count than a
  fresh array of its size: after `a.reserve(10000)` (40 chunks for 10 elements), or for an array
  grown by 256 `push_back` (1 chunk, against 2 for a fresh array of 256). A checkpoint could
  refuse to load. `import_array()` imports the chunks that hold elements, the first
  `ceil(size / chunk_size)`, and refuses only another chunk size or a state with fewer chunks
  than its size needs. `chunk_exchange_validation` imports both kinds of array.
- A negative size was accepted: `a.resize(-1)` threw nothing and left `size() == -1`,
  `a.reserve(-1)` raised the capacity to 4,294,967,296, `Array(-1)` built an array. They throw
  `std::length_error` now, as `std::vector`, and leave the array as it was. `shrink_bench
  --test_stl` checks the three, against `std::vector` too.
- `a.set_chunk_size(n)` on an array that had chunks changed its geometry without moving them:
  on 100,000 written elements, 64 -> 1024 left the 1563 chunks where they were, and `a[99000]`
  read another element; the size also became the birth size of every array built afterwards.
  The documentation said "the geometry of an EMPTY array", nothing enforced it. Another size on
  an array that has chunks is now refused with a warning, geometry kept (`rechunk_to()` moves
  the elements); the same size stays accepted. `advisor_demo`, which built an `Array(1)` then
  set another size, builds an `Array(0)`. `rechunk_validation`'s refusal case checks it.
- `rechunk_to()` corrupted the heap on an array ending less than a chunk below `INT_MAX` (an `int`
  index, `_dyn` build): a `zero_any::Array<int8_t>` of `INT_MAX` elements, its last ten written,
  re-chunked 4096 -> 2048, stopped on a glibc `malloc.c` assertion. The end of the last chunk,
  `base + chunk_size`, was computed in the index type and wrapped negative, and `hi - lo` became a
  huge `memcpy` length. Computed in `long long`, as `write_range_by_chunks` already did.
  `index64_validation`'s `int-top-rechunk` case re-chunks such an array to the other geometry and
  back.
- The sign of a zero was lost: a `-0.0` written to an array read back `+0.0` (`1.0 / x` went
  from `-inf` to `+inf`, `std::signbit`, `std::copysign`, `std::atan2` changed), for `float`,
  `double` and `std::complex`, in the three variants -- a write onto a chunk compressed to zero,
  a whole chunk written in parallel, a materialised chunk rewritten then compressed, a single
  element onto a `+0.0`, `fill_range`/`fill_range_mt`. Every "already there" / "the run is the
  constant" decision compared with `==`, and `-0.0 == +0.0`. They now go through
  `same_value()` (`internal/same_value.h`): the bits for `float` and `double` (a run of `-0.0`
  is no longer compressed to the zero constant -- in `zero_any` it compresses to its own
  constant; a run of one NaN payload now compresses and reads back bit for bit), `==` and the
  sign bit for `long double`, part by part for `std::complex` and `std::array`, `==` for the
  other types. An aggregate of floating-point members keeps comparing them with its `==`
  unless it specialises `shrink_array::ValueIdentity<T>`. `zero_or_value` orders its second
  values to match (`ValueLess`): `-0.0` can be a second value. `signed_zero_validation` checks
  every case, bit for bit, in each variant.
- `ChunkSizeAdvisor` counted a `pattern::Array`'s motif chunks as materialised, at every size:
  its model of an array of motifs was off by two orders of magnitude, and blind to what a
  coarsening loses. With the decider applying, a `pattern::Array<int>` of 2^26 elements (8
  local motifs, irregular offsets) was re-chunked 256 -> 1024, from 5.25 MB to 270 MB, and
  kept there. The advisor now counts them (`ChunkSizeEstimate::motif`, new, appended; `mat`
  no longer includes them; `mem_bytes` adds one entry per distinct motif) and forecasts them
  at the other sizes from the motif pointers and offsets. `pattern_validation` gains S.
- CI: the source-check step ran 8 of the 10 check scripts of `scripts/`; `check_public_api`
  (the frozen interface) and `check_inline_bodies` ran under ctest only. Both are in the loop.
- `README.md` and `README_fr.md` gave the version as 0.1.
- `check_doxygen.py` run by hand with no Doxygen installed ended on a
  `FileNotFoundError` traceback: it says Doxygen is not found and exits 77 (skipped).

## 0.2.1 -- 2026-11-05

### Added

- `access_cost`: a `read-bulk` case, the varied array read through `for_each_value()` (each
  thread its slice): one read gate per chunk and one read section per block instead of both per
  element. On a 2-core x86 VM, 1.10 times the vector against 3.2 for the element read
  (`read-varied`); `python/access_cost.py` lists it.

- `CHUNK_READ_DEP_ORDER=1` (experimental, AArch64, a macro in `CMAKE_CXX_FLAGS`): a pure read
  (`ChunkBase::element_at`) loads the chunk's `values` relaxed, ordered with the loads through it
  -- the element, the second value -- by their address dependency instead of an acquire. On
  Grace every read costs 2.4 ns whatever the chunk's state (x86: 1.1 to 1.8): the hypothesis is
  that each acquire load (LDAPR) holds the next element's loads, and the loop runs at the
  latency of its two acquires (the read gate's and this one). Off by default, under evaluation
  with `access_cost`.

- `examples/bool_arrays`: the two boolean containers of a `zero_one_value` build side by side --
  `zero_one_value::Array<bool>` (a byte per element) and `ArrayChunkBits` (a bit per element, the
  layout of `std::vector<bool>`, neighbouring elements writable from different threads) -- the
  same mask written from every thread, read back, and the data each keeps (`ctest -L examples`).
  `docs/variants.md` gets the section they lacked ("Booleans: two containers": what a
  materialised chunk holds, the write, the threads, when to choose which), and
  `zero_one_value::Array`'s comment names both.

- `CHUNK_X86_MARCH` (GCC and Clang on x86-64, default `native`): the `-march=` of the optimised
  builds, for a binary that must not depend on the machine (`docs/developer_settings.md`). The
  nightly's ASan job sets `x86-64-v3`: with `-march=native` on Zen 5, GCC 14 aligns slots of the
  frame on 64 bytes, ASan's fake stack can leave them 32 bytes off, and an aligned `vmovdqa64`
  faults (\#GP). The two SEGV of 2026-11-02 in `read_reclaim_validation` of `zero_one_value`
  were this, not the library: on EPYC 9V45 the same commit fails 3 times of 3 at `native` and
  passes 2 times of 2 at `x86-64-v3`.

- The check builds' `FLUSH_PROBE` also rejects non-canonical op pointers and vptrs, and looks at
  `flush_deferred` too. On a failure the nightly's ASan job prints the CPU, the stacks of every
  thread, and keeps the core dumps and the binaries as artifacts.

- `thread_speedup.py --merge DIR [DIR ...] --out OUTDIR` merges the output
  directories of several runs -- the jobs of a `--pool` over several nodes,
  each of which only draws the executables it claimed -- into one, with no
  measurement: the rows of every `summary.csv` and `results.csv`, a
  `meta.json` naming the directories merged, and `plot.gp` and `speedup.png`
  drawn by the functions a run uses, titled with the hosts merged. An
  executable found in several directories is taken from the first one given;
  that and any difference of CPU model, target, `--mode`, `--multiply`,
  `--metric`, `--numa`, executable arguments or thread list are warnings on
  stderr. shrink_gui's Graphique tab has an « Enregistrer l'image… » ("Save
  image…") button on each of its pages: the chart as shown (a pool's gathered
  curves included), as PNG or SVG.

- `dyn_geometry_validation` checks the refused chunk sizes: wider than
  `cst_buffer_size` or neither a power of two nor a multiple of 64,
  `chunk_size_error` says why, and `set_active_chunk_size` and `rechunk_to`
  keep the geometry with one warning on the rechunk channel; `pool_accounting`
  checks that `need_load_balance_list_block_free()` is false once the pools
  are released. Both were at 0 % in the coverage report.

- `bit_words_validation` checks an empty bitmap (`nbits = 0`: `fill_bits`
  writes nothing, `scan_words` says all_false, `count_ones` 0), and
  `log_validation` a `std::complex` and a type with no formatter on the
  message path (not only in the fatal children), still with no allocation:
  branches the coverage report had at 0 %.

- Two header-only harnesses for helpers the coverage report had at 0 % or
  close (`ctest -L validation`): `env_parse_validation` (every refusal of
  `parse_number`, `env_number`'s fallback with its warning on the env
  channel, `arg_number`, `env_flag`) and `chunk_index_sample_validation` (the
  chunk sample of the compression-residual messages: the text, "(+N more)",
  the cut at the stack buffer's size, a 64-bit element index).

- Coverage builds: with `-DCHUNK_GCOV_DUMP` (the nightly's gcov job sets it)
  the fatal report writes the gcov counters before `abort()`, which skips the
  exit handler that writes them: the paths the death tests take (the fatal
  report, the invariant and bad-pointer checks) are counted, where they read
  as never run.

- The TBB bench's 64-bit twins, `shrink_bench_tbb_<variant>_int64_<1024|dyn>`
  (std builds with oneTBB and `SHRINK_BENCH_INT64`, as the std benches have
  theirs): the TBB regions past INT_MAX elements. `thread_speedup.py
  --all-exec --int64` takes them too.

### Changed

- `zero_any`'s second-value table (`GlobalVecHolder<T>::value_by_id`, the value behind each
  identifier) is no longer a static array of 4 Mi values per element type but a pointer to an
  `mmap(MAP_NORESERVE)` reservation made at the type's first array, next to the identifier
  region, sized by `CHUNK_CST_VAL2_ID_LIMIT` when set, its pages given back at the last clear.
  The static array was 332 MiB of bss in the benchmark (32 MiB for a `double`, 96 for a 24-byte
  type): free while untouched for a trivial type, but an element type whose default constructor
  is not `constexpr` (which `ArrayChunkElement` allows) had it dynamically initialised at
  startup -- 101 MB of RSS before `main` for one 24-byte type, 3 MB now -- and every type counted
  against `RLIMIT_AS` and, under strict overcommit, the commit charge. bss of
  `shrink_bench_omp_zero_any_256`: 348 MB -> 0.27 MB. The price: reading a second value back
  loads the table's pointer first (one L1 hit, independent of the identifier's computation).
  Below measurement on Grace (aarch64, 1 thread, spread 0-1%): `access_cost`'s new
  `read-second` case 2.413 ns per element against 2.409 for `read-constant`, which does not
  touch the table, and 2.415 for `read-varied`. On a 2-core x86 VM, within the noise as well
  (`read-second` +1.8% at the minimum; the benchmark at 2 threads -6%, sd 8-10%, HWM
  unchanged). `region_init()` is now serialised by a mutex and
  publishes `region_begin` last: a thread that lost the race could find it set before
  `region_end` and `id_limit`.

- `access_cost`: a `read-second` case, an array all at 1.5 (zero_any: every chunk compressed to a
  second value, read back through the value table); `python/access_cost.py` lists it.

- The internal names that kept an old variant label (`chunk2`, `chunk2a`,
  `V1`/`V2`/`V2A`) say the variant: the candidate lists are
  `zero_candidates(_thr)`, `zero_one_value_candidates_thr`,
  `zero_one_value_candidates_map_thr`, `zero_any_candidates(_thr)` (were
  `chunk_to_compress_potentially(_thr)`, `chunk2_...`, `map_chunk2_...`,
  `chunk2a_...`), with their accessors and `remove_from_<variant>_candidates_*`;
  their types `ZeroComp`, `ZeroCompThr`, `ZeroOneValueComp`,
  `ZeroOneValueCompThr`, `ZeroOneValueCompMap`, `ZeroOneValueCompByValue`,
  `ZeroAnyComp`, `ZeroAnyCompThr`, `ZeroAnyCompOf` (were `TChunkComp`,
  `TChunk2Comp`, `MapTypeChunk2P`, `TChunk2AComp`...); the concepts
  `IsZeroOneValue`, `IsSecondValueFamily` (were `IsChunk2`,
  `IsChunk2OrZeroAnyFamily`); the class aliases `SecondValueBase`, `Manager`
  (were `Base2`, `ManagerChunk2`, `ManagerChunk2A`), `CandidateTuples`,
  `CandidateValueTuples` (were `VecTupleChunk*pInt2`);
  `ZeroOneValueInfArrayPolicy`, `CHUNK_LINK_CHECK_ZERO/_ZERO_ONE_VALUE/_ZERO_ANY`
  and the multi-mat example's `VectZeroOneValue`; the traits
  `is_zero_array_v`, `is_zero_or_value_array_v`, `is_zero_any_family_array_v`
  (were `is_v1_v`, `is_v2_v`, `is_v2a_family_v`), the link-check symbol
  `variant_zero_*_zero_or_value_*_zero_any_*_size_*_dyn_*` (was
  `variant_v1_*_v2_*_v2a_*_...`: a library built before it does not link with a
  program built after) and the `PointerMap` of each variant in messages and
  docs (was `PointerMapChunk`, `PointerMapChunk2A`). Generic `chunk` names (the
  block of CHUNK_SIZE values, common to the variants: `ChunkBase`,
  `ManagerChunk`, `ParamChunk`...) stay.

- The `std::initializer_list` constructor of every array is implicit, as `std::vector`'s:
  `Array<T> a = {1, 2, 3};`, and a braced list as an argument or a return value. It was explicit
  in `zero_one_value` and `pattern` only.

### Deprecated

- `zero_one_value::Array::ManagerChunk2` and `zero_any::Array::ManagerChunk2A`:
  use `Manager`. Kept until 1.0.

### Fixed

- `CHUNK_DO_CHECK=ON` builds compile again. The proxies' write paths called
  `global_check_write_nan()`, defined nowhere; they now go through
  `chunk_config::CheckNaN<do_check>::maybe()`, as the reads do, so `CheckNaN::update(false)`
  turns the write check off too. And `CheckNaN<true>::maybe()` (config.h) called
  `global_check_nan()` before any declaration of it: for a `double` argument-dependent lookup
  finds nothing, so every TU that saw config.h before global_check.h failed (GCC 13). The
  overloads are now declared in config.h, under `CHUNK_OPT_DO_CHECK`.

- `make_block_compression()` inside a parallel region is refused: check builds stop, the others
  log an error and skip the pass. Run with no proxy, it took no writer handshake and, in `zero`
  and `zero_one_value`, no reader grace period: it compressed chunks other threads were writing
  or reading (stale reads, seen with a `read_reclaim` harness). It is a sequential point; in a
  region the writers' own passes compress. `resize()`, which an owning thread may call in a
  region, drains through `drain_candidates()`, its released buffers held for a grace period.

- `multi-mat-embedded`: its OMPT tool skips the initial task and the barrier that closes a region,
  as the library's does. It hung at start-up under libomp.

- The copy of a `zero_one_value` proxy no longer reads indeterminate values: `second_value_` and
  `ind_` have default initialisers (`ProxyBase`'s `ptr_on_array_` and `num_chunk_` too, Coverity
  CID 661511). No measurable cost in `access_cost` or `shrink_bench`.

- `scripts/coverity_submit.sh` goes on when the compiler module is missing, with `CXX` or the
  `g++` on `PATH`; it stopped before the capture.

- `pattern::Array` compresses to motifs in an OMPT build (clang, Intel: `CHUNK_HAVE_OMPT`).
  There the pass at each region's end is `compress_chunk_to_compress_in_par()`, chunk by chunk
  through `compress()`, which only knew the two constants: no chunk ever became a motif
  (`pattern_validation` failed under clang, the nightly's new clang job). A chunk `compress()`
  leaves materialised now goes through `pattern::Chunk::compress_to_motif()`: the admission rule
  and the `block_clear_motif()` order of the claimed pass (docs/algo_pattern.md, section 5).
  `chunk_exchange_validation` accepts, for pattern, an imported materialised chunk found
  compressed to a motif since (its copy is the motif's second sighting).

## 0.2.0 -- 2026-10-30

### Added

- `CHUNK_BREAK_ON_FAILURE`: under a debugger (gdb, cuda-gdb, gdbserver, lldb, lldb-server, read
  from `TracerPid` and the tracer's name, without allocating), an invariant failure or a
  `FAST_ALLOC_FATAL`, its report written, raises `SIGTRAP`: the debugger stops on the failing
  thread with its frames live, and continuing aborts as before. strace and the other tracers,
  TotalView and DDT do not stop; without a debugger nothing changes. `0` never stops, `1` always
  (`docs/environment_variables.md`). `log_break_on_failure` checks it under gdb and strace.
- shrink_gui 0.15: the partition list also offers the partitions the machine lists at the
  connection check (`[batch] partition_info`: `ccc_mpinfo` on inti, ``sinfo -o '%P %c %D %a'`` in
  `slurm_example.toml`), beside the site file's `[partitions]`, which win for a name in both. Their
  directives, launcher and detached options come from the site's new `[discovered]` templates
  (`{name}`, `{cores}` per node), their architecture from a pattern on the name (`arm`); `skip`
  leaves some out. The table read is remembered for the next start.
  `python3 -m shrink_gui.partitions` shows, on the cluster, what the window reads from it.
- `formal/queue_handback.c`: the end of a compression pass against the candidate marking of a
  writer -- F6 (`docs/formal_models.md`, section 8.7, fixed: see Fixed).
- `thread_speedup.py --pool=<id>` and shrink_gui's "Nodes" field for it: N one-node batch jobs
  share the executable list, as `compile_all.sh --pool` shares its configurations; each job
  measures the executables it claims first (an atomic `mkdir` in
  `<out base>/.pools/<id>/`), in its own output directory. The Chart and Summary tabs of any
  of the jobs gather the whole submission; "Compare with" lists such a submission once.
- `python/ab_settings_campaign.py`: the A/B campaign of the developer settings still read from the
  environment: each value against the defaults, computation time and peak / end memory of
  `shrink_bench` on the three variants at dyn, resumable, with a report of the deviations and
  of the noise (`docs/developer_settings.md` §1). Its first campaign fixed seven settings (see
  Removed); its points left, for Grace, are `CHUNK_RECLAIM_THREADS` and
  `CHUNK_DEFERRED_POOL_KB`.
- `CHUNK_LOG=rechunk=debug`: a `teardown split` line after each re-chunk's phases divides the
  `tmp teardown` phase (the old storage's destruction) into its steps, for zero_any and pattern;
  `scripts/rechunk_trace_summary.py` sums it. Measured on Milan, this phase was 56 % of the
  re-chunk time of `shrink_bench_zero_any_dyn`.
- Fast allocator: a sweep (`trim_reuse_pools()`, a re-chunk, a destruction) also gives back the
  free pages of the value slabs still in use (`TCSlab::advise_free_pages`), as `malloc_trim`
  does inside glibc's heaps: a slab no longer stays resident whole for its last few live buffers.
  The value slabs keep their free-list links aside, so a free element is never written to; the
  last page, the back-pointer's, is kept. The `CHUNK_ARENA_REPORT` `partial` line counts it.
  Measured on Milan (64 threads, three runs each): without it, the end memory is 7.5% higher for
  `zero_any` and 1% for `zero_one_value`, at the same time.
- fast_allocators 2.3.0 (the one above); `CHUNK_FAST_ALLOCATORS_VERSION` follows.
- shrink_gui runs on PySide6 6.2 and 6.3: QFormLayout's setRowVisible() / isRowVisible() came
  with Qt 6.4, and the window stopped at start-up without them (AttributeError in
  machine_panel). `widgets.RowVisibleFormLayout` provides them on every 6.x -- Qt's own from
  6.4, the row's widgets hidden one by one before (a hidden row then keeps its vertical spacing).
- shrink_gui: the Log pane shows, as soon as a job is submitted, the run directory, the
  program's command line and the submission command (`cd <run> && ccc_msub job.sh`, with the
  batch system's answer); until now it stayed empty while the job waited in the queue, since
  run.sh prints its `[gui] command:` line on the node. `submit.log` starts with the command too.
- CI: the per-push workflow builds and validates the std backend with oneTBB, and runs it under ThreadSanitizer.
- CI on AArch64: the per-push workflow runs the OpenMP check build, the examples, the install
  test and the native GenMC runs on GitHub's `ubuntu-24.04-arm` runner too -- the weak memory
  model the handshakes were modelled for, which x86-64 cannot exercise. A nightly workflow
  (`.github/workflows/nightly.yml`, develop every night, any branch on demand) runs on AArch64
  what is too long for a push: the std backend with oneTBB under ThreadSanitizer, and the
  OpenMP `_dyn` build with its re-chunk harnesses.
- OpenMP is no longer required: the library runs its own parallel work on a
  backend chosen at build time, CMake `CHUNK_THREADS=openmp|std|serial`
  (empty, the default: from `OMP`, as before). `std` runs the teams on
  `std::jthread` workers of the library's own, standard C++ only. Recorded
  in the installed package as `chunk_THREADS`; the targets of a std build
  carry `FAST_ALLOC_PMP_STD=1`, and a file compiled without it is refused.
- Under the std backend, the arrays can be written from the program's own
  threads -- `std::thread`, TBB, a pool of its own. Each takes a dense rank
  from a registry (given back when the thread exits); the phase contract is
  the serial one: `begin_parallel_phase()` on every thread that writes,
  `finalize_parallel_phase()` once, after they stopped
  ([docs/getting_started.md](docs/getting_started.md) §5). New harness
  `std_thread_validation`.
- `shrink_array::tbb::parallel_for` (`chunk/tbb_adaptor.h`, header-only):
  `oneapi::tbb::parallel_for` with the phase calls made for it, for a TBB
  program on the std backend. The library never links TBB. CMake
  `CHUNK_WITH_TBB` (off) builds what needs oneTBB: the harness
  `tbb_validation` and the TBB bench `shrink_bench_tbb_<variant>_<size>`.
- shrink_bench runs on every backend from one source
  (`examples/shrink_bench/bench_par.h`): OpenMP builds keep the same
  worksharing pragmas (the reductions are per-thread partials, in every
  build); std builds, which compiled the bench without OpenMP and so ran
  its loops on one thread, now run them on the std backend; the TBB bench runs them
  as TBB tasks.
- The test tooling runs the std backend and the TBB bench. `compile_all.sh` builds
  `std-llvm`, `std-llvm-check` and a ThreadSanitizer build, next to the `std-gnu*` builds of
  `compile_all_gnu.sh` (the builds take longer; ``--target='omp-*'`` leaves them out), and says at
  the start whether oneTBB is used. `bench_and_test.py` runs the std builds by default and the
  TBB bench as the variants `tbb_chunk`, `tbb_chunk2`, `tbb_chunk2a`. `multi_launch_stress.py`
  runs `tbb_chunk2` next to `chunk2` by default, the six variants with `--all_exec`, and its
  build lists include the std builds.
- Spack: variant `threads=openmp|std|serial` (default `openmp`), and `+tbb`
  for the TBB examples (with `+examples threads=std`).
- `compile_all.sh --pool=<id>` (and `compile_all_gnu.sh`): runs given the same id share the
  configurations, each built by the first run that claims it. `shrink_gui` 0.14 uses it for
  its "Nodes" field: `compile_all.sh` over N one-node batch jobs, and "Start: after" waits for
  all of them (`docs/shrink_gui.md`, section 3).

### Changed

- The version is 0.2.0. Before 1.0 the installed package declares `SameMinorVersion`:
  `find_package(chunk 0.1)` does not find it, ask for `find_package(chunk 0.2)` (the README,
  getting_started and examples/getting_started do).

- The decider's "[RECHUNK-LEARN]" line, written to stdout when a coarsening
  freed less than the model predicted and is disabled for that array, is a
  log message like its neighbours: `CHUNK_LOG(info, rechunk, "learn ...")`,
  shown by default (rechunk=info), on the log's stream (stderr, the sink or
  CHUNK_LOG_FILE) rather than stdout.

- `SecondValueProxyBase::is_cst_val_new_value_is_other_cst_val()` is now
  `passes_mark_pre_check()` (internal): it has dispatched to the variant's
  `pre_check_mark_for_compression()` since September, and its name and comment still said the
  narrow test it replaced ("the chunk at one constant, the other one written"), which invited a
  fix back to the bug. `docs/algo_zero_one_value.md`: an array without a second value is queued
  under `T{}`, not never (`has_candidate_list` is a guard before the flag's CAS).
- The `shrink_bench` executables carry the threading backend of their build in their name:
  `shrink_bench_<backend>_<variant>_<size>` with `<backend>` `omp`, `std` or `serial`
  (`CHUNK_THREADS_BACKEND`), e.g. `shrink_bench_omp_zero_any_256`, `shrink_bench_std_zero_dyn`,
  `shrink_bench_serial_zero_one_value_1024`; likewise `shrink_bench_<backend>_<variant>_int64_<size>`,
  `shrink_bench_<backend>_vector_check` / `_vector_perf` / `_vector_int64_perf` and
  `shrink_bench_<backend>_std_alloc_<size>`. A binary of a `cmake-build-std-*` build now says
  that it runs without OpenMP. The ctest names follow
  (`shrink_bench_<backend>_<variant>_check_<size>`, `shrink_bench_<backend>_vector_check`); the
  TBB bench keeps `shrink_bench_tbb_<variant>_<size>`, and the validation harnesses and the
  fixture names do not change. The old names are gone: `bench_and_test.py`,
  `thread_speedup.py`, `multi_launch_stress.py` and the other scripts look for the new ones
  only (each of the three backend names, a build directory holding one;
  `bench_runner/settings.py`'s `bench_exe_names`), never for the old ones, which a build
  directory rebuilt since still holds, stale. Rebuild to get the new names. shrink_gui still
  reads the old names in the results of past runs. `compile_all.sh --exec=` matches the real
  target names: ``--exec='shrink_bench_*_zero_256'`` for every backend.
- shrink_gui: the options form lists the options in alphabetical order (dashes and case aside)
  rather than in the script's declaration order; the positional arguments stay first, in the
  script's order, since the command line keeps them in it.
- `thread_speedup.py --all-exec` takes the TBB bench too (`shrink_bench_tbb_<variant>_<size>`,
  after the other executables, in the std builds made with oneTBB; none with `--int64`, it has
  no 64-bit declination). shrink_gui's speedup chart reads its names: the colour of its variant,
  the shape of its size, a dash-dot line (dash-dot-dot for B) -- they were grey stars.
- `python/omp_speedup.py` is `python/thread_speedup.py`: its curves are not OpenMP's only, the
  std::thread backend's (`std-*` targets) and the TBB bench's (`shrink_bench_tbb_*`) too. Its
  default output directory is `$CCCWORKDIR/thread_speedup/` (else `~/thread_speedup/`).
  shrink_gui offers it under the new name and reads the runs recorded under the old one as its
  own (reuse, outputs, Chart).
- `zero` re-chunk: the recycled slabs the last slice of the rebuild did not take stay resident
  for the next allocations, instead of being given back to the system (the former
  `CHUNK_RECHUNK_KEEP_RECYCLED=1`, now the only behaviour). Milan, `zero_dyn`, 64 threads, three
  runs each: 11.7 s against 13.2 s of computation, for +0.1% of memory at the end of the run and
  +0.3% at the peak.
- The re-chunk decider reads no environment variable: its thresholds and its test hooks are
  `RechunkPolicy` fields only, which a program sets. New fields: `advisor_grid_bits` (the
  advisor's grid between the powers of two, 2), and the forced re-chunk of the tests,
  `force_size`, `force_at`, `force_toggle`, `force_alt`. `shrink_bench` exposes them as options:
  `--rechunk_dry_run`, `--rechunk_max_coarsen`, `--rechunk_min_gain_mb`, `--rechunk_grid_bits`,
  `--rechunk_coarsen_min_meta_mb`, `--rechunk_coarsen_min_meta_rate`, `--rechunk_backoff_max`,
  `--force_rechunk`, `--force_rechunk_at`, `--force_rechunk_toggle`, `--force_rechunk_alt`, plus
  `--advisor_period` and `--advise_five` for its own schedule. `bench_and_test.py`'s re-chunk
  phase and `diag_zero_rechunk_slowdown.py` pass them.
- The library's reports are log levels, no longer environment variables: the buffer arena's
  summary (with its `partial` and `freepath` lines and the free-path counters) is
  `CHUNK_LOG=arena=info`, the block registry's report at exit `ledger=info`, the OMPT
  statistics at exit `ompt=info`, and `shrink_bench`'s report of zero_any's second-value
  registry at each advisor pass `compress=info` (its heading, `cst2-gc @ iter <k>`, is a log line
  now). A report is switched on by its channel's level and then written in full; a bare
  `CHUNK_LOG=info` switches them all on. `diag_zero_rechunk_slowdown.py` asks for `arena=info`,
  and reads the `freepath` lines as the log writes them: its `[FREEPATH]` pattern matched
  nothing since the log.
- The decider's two per-array traces are log levels, no longer environment variables: the churn
  line (materialisations per pass, the transient they imply) is `CHUNK_LOG=rechunk=debug`
  (it was `rechunk=info`, switched on by `CHUNK_RECHUNK_CHURN`), and the advisor's full table at
  each pass is `CHUNK_LOG=advisor=debug`, written to the log (`CHUNK_LOG_FILE`) instead of
  stdout. The former `=<name>` form is the new `RechunkPolicy::trace_array` (empty: every array;
  `shrink_bench --rechunk_trace_array <name>`). `ChunkSizeAdvisor<T>::log()` writes a report to
  the log as `print()` does to stdout. The decider reads no environment variable any more.
- `shrink_bench`: `tab_conn` holds about `sz / 32` ints by default, `--conn_scale <x>` sets it
  (`x × sz`, whole rows). At `sz` its dense gather and renumbering took ~87% of a run (zero_any,
  8 threads, `--divisor 2`: 64.8 s with it, 8.4 s without with GCC 16, 140 s against 19 s with
  icpx) and hid every other phase -- what looked like a regression of the bench.
- The re-chunks are on screen again by default: the `rechunk` log channel
  starts at `info` (`CHUNK_LOG` unset means `warn,rechunk=info`), so each
  re-chunk the decider applies writes its ``decide <array>: re-chunk S=..
  -> S'=.. [APPLIED]`` line, as `[RECHUNK-DECIDE]` did before the log. Since
  the log, the channel started at `warn` with the others and nothing was
  shown. `CHUNK_LOG=warn` (a bare level sets every channel) hides it.
- Fast allocator: the value slabs are no longer floored at sixteen pages. The floor capped the
  last page an emptied slab used to keep; a sweep now gives the slab back whole, and the floor
  only made the slabs larger on 64 KiB-page nodes -- 1 MiB at 64 threads instead of 256 KiB --
  hence a larger partly-used slab per (rank, element type, array, size), and more memory kept
  resident by a slab's last few live buffers. Each element type's slab is floored at one page
  and at its largest buffer instead (`value_slab.h`). Unchanged on 4 KiB pages.
- The three array classes live in a namespace each, named after what they compress:
  `zero::Array` (was `ArrayChunk`), `zero_one_value::Array` (was `ArrayChunk2`),
  `zero_any::Array` (was `ArrayChunk2A`). The chunk and proxy classes, the CMake targets and
  the package keep their names for now.
- The headers follow: `chunk/zero_array.h`, `chunk/zero_one_value_array.h` and
  `chunk/zero_any_array.h` (were `chunk/array_chunk.h`, `array_chunk2.h`, `array_chunk2A.h`),
  and so do the files of `chunk/internal/` and `chunk/private/` that belong to one of the three
  classes (`zero_any_array_inline.h`, `zero_one_value_array_parallel.h`, `zero_array.cpp`, ...).
  The files shared by several of them (`array_chunk_base.h`, `array_chunk_core.h`, ...) keep
  their names.
- The chunk and proxy classes of each variant move into its namespace: `zero::Chunk`,
  `zero_one_value::Chunk`, `zero_any::Chunk` (were `Chunk`, `Chunk2`, `Chunk2A`), `zero::Proxy`,
  `zero_one_value::Proxy`, `zero_any::Proxy` (were `Proxy`, `Proxy2`, `Proxy2A`), and so do their
  definitions, specs, policies, pointer maps and array mixins (`zero_any::ChunkThreadPolicy` was
  `Chunk2AOmpPolicy`, `zero_one_value::RechunkHooks` was `RechunkHooks2`, ...). The bases shared by
  `zero_one_value` and `zero_any` become `SecondValueChunkBase`, `SecondValueProxyBase` and
  `SecondValueArrayBase` (were `Chunk2Base`, `Proxy2Base`, `ArrayChunk2Base`).
- The thread-model policies are named after `build_config::threaded`, which selects their
  specialisation under OpenMP and under the std backend alike: `ChunkThreadPolicy` in each
  variant's namespace (was `ChunkOmpPolicy`), `CompressionManagerThreadPolicy` (was
  `CompressionManagerOmpPolicy`).
- Their files follow: `chunk/zero_chunk.h`, `zero_one_value_chunk.h`, `zero_any_chunk.h` (were
  `chunk_std.h`, `chunk2_std.h`, `chunk2A_std.h`), `zero_chunk_def.h`, ... (were `chunk_def.h`, ...),
  `chunk/internal/zero_any_proxy.h`, ... (were proxy.h, proxy2.h, proxy2A.h), and
  `second_value_chunk_base.h`, `second_value_proxy_base.h`, `second_value_array_base.h` (were
  chunk2_base.h, proxy2_base.h, array_chunk2_base.h).
- The build names the variants after their namespace too: `CHUNK_VARIANTS` takes `zero`,
  `zero_one_value`, `zero_any` (was `chunk`, `chunk2`, `chunk2a`); the libraries are
  `chunk_zero_<size>`, `chunk_zero_one_value_<size>`, `chunk_zero_any_<size>`, `..._dyn` and the bare
  `chunk::chunk_zero_any`, ... (were `chunk_v1_*`, `chunk_v2_*`, `chunk_v2a_*`); the macros
  `CHUNK_VARIANT_ZERO`, `CHUNK_VARIANT_ZERO_ONE_VALUE`, `CHUNK_VARIANT_ZERO_ANY` (were
  `CHUNK_VARIANT_V1`, `_V2`, `_V2A`); `chunk_config::use_zero`, `use_zero_one_value`, `use_zero_any`,
  `use_second_value` (were `use_chunk`, `use_chunk2`, `use_chunk2a`, `use_chunk2or2a`); and the
  executables and tests, `shrink_bench_zero_any_256`, `validation_zero_dyn`, ... (were
  `shrink_bench_chunk2a_256`, ...).
- The python scripts use the new labels too: `bench_and_test.py` (`bench_runner`),
  `multi_launch_stress.py`, `omp_speedup.py`, `access_cost.py`, `perf_db.py` and `shrink_gui` take
  and show `zero`, `zero_one_value`, `zero_any`, `tbb_zero`, ... (`--variants`, `--exec`,
  `--stats-mark-ratio-min zero_any=0.4`, ...), and so does the CHUNK_STATS tag the library prints.
  The old labels (chunk, chunk2a@256, tbb_chunk2, ...) are still read as their new names until
  1.0: on the command line, with a note on stderr, and in the perf databases, bench_summary.csv
  files, logs, CHUNK_STATS tags and executable names (shrink_bench_chunk2a_dyn) written before.
  `--mem-zero-any-vs-zero-one-value-max` was --mem-chunk2a-vs-chunk2-max (still accepted, hidden),
  and `diag_zero_rechunk_slowdown.py` was diag_v1_rechunk_slowdown.py.
- The documentation and the README name the variants by their namespace, `zero`,
  `zero_one_value`, `zero_any` (were Chunk or v1, Chunk2, Chunk2A); `docs/algo_zero.md`,
  `docs/algo_zero_one_value.md`, `docs/algo_zero_any.md` and their French versions (`_fr.md`)
  were algo_chunk.md, algo_chunk2.md, algo_chunk2a.md.
- Types are PascalCase, with no `xxx_type` exception: the member aliases of the arrays
  (`chunk_type`, `manager_type`, `proxy_type`, `ind_type`, `chunk_list_type`) and the
  internal ones (`index_type`, `cst_val1_type`) become `ChunkType`, `ManagerType`, `ProxyType`,
  `IndType`, `ChunkListType`, `IndexType`, `CstVal1Type`; `chunk_template_of` and
  `for_each_type_impl` become `ChunkTemplateOf` and `ForEachTypeImpl`. The template parameters
  that carried those names are now `ChunkT`, `ProxyT`, `IntType`, `IndexT`. The former spellings of
  the five public aliases stay on `ArrayChunk`, `ArrayChunk2` and `ArrayChunk2A` as
  `[[deprecated]]` aliases until 1.0. Only the standard library's own names (`value_type`,
  `size_type`, ...) keep their shape; `scripts/check_naming.py` and
  `scripts/clang_tidy_naming.yaml` now say so.
- The library's `omp critical` sections are `std::mutex`es and its
  `omp atomic` updates `std::atomic_ref`s; every OpenMP construct sits in one
  file of the backend (`fast_allocators/internal/pmp_loops.h`). The OpenMP
  build runs the same regions, with the same clauses.
- Spack: the variant `openmp` is replaced by `threads` (`+openmp` is now
  `threads=openmp`, `~openmp` `threads=serial`).
- Vendored ankerl::unordered_dense updated from 5.3.1 to 5.3.3, its two local patches (nvc++)
  carried over: `__has_cpp_attribute` is probed with `defined()` first (MSVC 19.16); no other
  change.

### Deprecated

- `CHUNK_ARENA_REPORT`, `CHUNK_LEDGER_REPORT`, `CHUNK_OMPT_STATS` and `CHUNK_CST2_PROBE`: they set
  `CHUNK_LOG=arena=info`, `ledger=info`, `ompt=info` and `compress=info`, with a warning (see
  Changed); set means non-empty and not starting with `0`, for the two that any value used to
  switch on. Removal planned for 2026-12-31.
- `FAST_ALLOC_TRACE` (it sets `CHUNK_LOG=alloc=trace`, with a warning): removal planned for
  2026-12-31.
- `python/omp_speedup.py`: runs `thread_speedup.py` with the same arguments (one line on stderr
  says so), for the commands and job scripts that call it; to be removed in a later release.
- `ArrayChunk`, `ArrayChunk2` and `ArrayChunk2A`: alias templates of the classes above, with a
  `[[deprecated]]` attribute, until 1.0.
- `chunk/array_chunk.h`, `chunk/array_chunk2.h` and `chunk/array_chunk2A.h`: they include the
  new header and emit a `#warning`, until 1.0.
- `Chunk`, `Chunk2`, `Chunk2A`, `Proxy`, `Proxy2` and `Proxy2A`: `[[deprecated]]` alias templates of
  the classes above, until 1.0.
- `chunk/chunk_std.h`, `chunk2_std.h`, `chunk2A_std.h`, `chunk_def.h`, `chunk2_def.h` and
  `chunk2A_def.h`: they include the new header and emit a `#warning`, until 1.0.
- The former `CHUNK_VARIANTS` values (a CMake deprecation message), library names (INTERFACE
  targets with a `DEPRECATION` property, installed), `CHUNK_VARIANT_V*` macros (defined from the new
  ones, and the other way round) and `chunk_config::use_chunk*` constants (`[[deprecated]]`), until 1.0.
- `zero_any::ChunkDef::factor_div_somme_chunk_buffer_resuse`, a misspelling: now
  `factor_div_somme_chunk_buffer_reuse`, the old name a `[[deprecated]]` constant until 1.0.

### Removed

- The levels 1 to 3 of `CHUNK2A_COMPRESS_LEVEL` (zero_any's compression thresholds), never built
  or tested, and the macro with them: the thresholds are constants of `zero_any_chunk_def.h`
  (500 and 50, the former level 0). Their removal was planned for 2026-12-31.
- The CMake option `CHUNK_RECLAIM_EMPTY_SLABS` (and `FAST_ALLOC_OPT_RECLAIM_EMPTY_SLABS`,
  `CHUNK_OPT_RECLAIM_EMPTY_SLABS`, `alloc_config::reclaim_empty_slabs`,
  `build_config::reclaim_empty_slabs`): the sweeps always give emptied slabs back, as the default
  did; `OFF` was measured costlier in memory for no time saved, and its removal was planned for
  2026-12-31. A cache that still sets it `OFF` gets a configure warning. The fast allocator's
  start-up line no longer prints it.
- `scripts/diag_zero_rechunk_slowdown.py`, a copy of `python/diag_zero_rechunk_slowdown.py`
  that had drifted from it; the one kept gains the copy's check of the missing executables.
- The developer settings fixed by the first `ab_settings_campaign.py` campaign (Milan,
  `shrink_bench` int64 dyn, `zero`, `zero_any` and `zero_one_value`, 64 threads, three
  interleaved runs per point; noise 0.3%, 1.1% and 2.5% of the time):
  - `CHUNK_ALLOC_AFFINITY_EAGER`: the mode is fixed per variant, as its default was -- eager for
    `zero` (lazy: +9.8% of time, +14.6% at the peak, +11.8% at the end), lazy for `zero_any`
    (eager: +7.4% at the peak) and `zero_one_value` (the same either way).
  - `CHUNK_RECLAIM_PARTIAL`: the free pages of the slabs in use are always given back (without
    it, +7.5% of end memory for `zero_any`, +1% for `zero_one_value`, no time saved).
  - `CHUNK_SLAB_FULLEST_FIRST`, with the re-chaining of the slabs by occupancy
    (`TCTypeCAllocator::order_fullest_first`): no effect on time or memory, on any variant.
  - `CHUNK_RECLAIM_PHASE_KEEP`, with the sweep after every compression pass it switched on
    (`ManagerChunk::sweep_empty_slabs_int`): +74% to +251% of time for no memory saved, whatever
    the number of slabs kept.
  - `CHUNK_REUSE_SHARE_DIV` (50), `CHUNK_REUSE_FLOOR_KB` (500 buffers, 100 for an array with
    its own allocators) and `CHUNK_RECLAIM_MIN_SLABS` (0): within the noise at 25 and 100, at no
    floor and 4 MiB per rank, at 16 slabs.

  `ManagerChunk::reuse_floor_buffers()` goes with `CHUNK_REUSE_FLOOR_KB`, and the `keep_empty`
  argument of `ManagerChunk::sweep_empty_slabs()` with the per-pass sweep.
  `diag_zero_rechunk_slowdown.py` loses its `dyn_lazy` run. `CHUNK_RECLAIM_THREADS` stays
  (1) until it is measured on Grace: `0` was 3.5% faster for `zero_one_value` on Milan.
- Developer settings measured on Milan (64 threads, `zero`, `zero_any` and `zero_one_value`
  dyn, three runs each) and fixed at the value that won or that changed nothing:
  `CHUNK_RECHUNK_RECYCLE` (recycling is always on: 29% slower without),
  `CHUNK_RECHUNK_KEEP_RECYCLED` and `CHUNK_RECHUNK_KEEP_RECYCLED_MB` (see Changed),
  `CHUNK_RECHUNK_SCHEDULE` (`guided,16`: `static` and `dynamic,64` within 1% except
  `zero_one_value`, where `static` is 7.6% slower), `CHUNK_THP` (the kernel's THP mode decides:
  `never` and `1` changed neither time nor memory), `CHUNK_SLAB_MIN_PAGES` (no measurable
  effect; its removal was planned) and `CHUNK_RECHUNK_SLICES` (16: with the recycled slabs kept,
  32, 64 and 128 slices are 1.3%, 5.2% and 6.5% slower at 64 threads, five runs each; 8 is 1.8%
  faster for +0.5% of memory). `alloc_config::thp_advise()`, `thp_never()` and
  `advise_thp_region()` go with `CHUNK_THP`. `scripts/bench_recycle.sh` loses its recycling
  dimension, and `diag_zero_rechunk_slowdown.py` its `dyn_static1` and `dyn_norecycle` runs.
- `CHUNK_RECHUNK_DRY_RUN` (a user setting of `docs/environment_variables.md`): set
  `RechunkPolicy::dry_run` (`shrink_bench --rechunk_dry_run`).
- The decider's developer variables `CHUNK_RECHUNK_MAX_COARSEN`, `CHUNK_ADVISOR_MIN_GAIN_MB`,
  `CHUNK_ADVISOR_GRID_BITS`, `CHUNK_ADVISOR_BACKOFF_MAX`, `CHUNK_COARSEN_MIN_META_MB`,
  `CHUNK_COARSEN_MIN_META_RATE`, `CHUNK_FORCE_RECHUNK`, `CHUNK_FORCE_RECHUNK_AT`,
  `CHUNK_FORCE_RECHUNK_TOGGLE` and `CHUNK_FORCE_RECHUNK_ALT`, and the benchmark's
  `CHUNK_ADVISOR_PERIOD` and `SHRINK_BENCH_ADVISE_ALL`: the `RechunkPolicy` fields and
  `shrink_bench` options of Changed. Set, they are ignored without a message.
- `ChunkSizeAdvisor<T>::default_grid_bits()` (it read `CHUNK_ADVISOR_GRID_BITS`):
  `Options::grid_bits` defaults to 2.
- The deprecated trace switches `CHUNK_RECHUNK_TRACE`, `CHUNK_RECHUNK_TRACE_SLICES`,
  `CHUNK_RECHUNK_MEMTRACE`, `CHUNK_RECHUNK_TRACE_MEM`, `CHUNK_AFFINITY_TRACE` and
  `CHUNK_RECYCLE_TRACE`: `CHUNK_LOG` (`rechunk=debug`, `rechunk=trace`, `memory=info`,
  `memory=debug`, `affinity=debug`, `recycle=trace`). `FAST_ALLOC_TRACE` stays, deprecated.
- `CHUNK_RECHUNK_CHURN` and `CHUNK_ADVISOR_TABLE`: `CHUNK_LOG=rechunk=debug` and
  `CHUNK_LOG=advisor=debug`, with `RechunkPolicy::trace_array` for a single array (see Changed).
  Set, they are ignored without a message.
- `CHUNK_RECHUNK_REUSE_LIST` and the chunk list buffer a re-chunk kept for the next one
  (`ArrayChunkCore::spare_chunk_list_`): see Fixed.
- Two internal headers nothing included: `chunk/internal/diag_mutex.h` (the lock of the
  diagnostic reports, which are `CHUNK_LOG` lines now) and `chunk/internal/nano_sleeper.h`.

### Fixed

- The compression passes of `zero`, `zero_one_value` and `zero_any` (threaded builds): a write that
  made a chunk constant while its pass handed it back -- between the pass's `steal_unmark()` and
  the reset of its "queued" flag -- met the flag still up and did not queue it, and the reset
  then dropped the chunk from every list: it stayed materialised until written again (memory,
  no wrong value). The flag now has a "handed back" state the pass sets before it lifts its
  marks; a writer that finds it notes itself ("written meanwhile") and the pass queues the
  chunk again (`chunk/internal/queue_flag.h`; F6, `docs/formal_models.md` section 8.7, model
  `formal/queue_handback.c`). Cost: one compare more on a refused marking, an exchange and a
  CAS per candidate in a pass.
- `fill_range_mt()`, `copy_range_mt()`, `transform_range_mt()` on `zero_any` elements with relaxed
  access (`double`, `int`, ...): two threads filling the two ends of one chunk could both read the
  other's edge before its store (store buffering, allowed on x86 and AArch64) and neither queue
  the chunk they left uniform. The filter now looks again after a seq_cst fence when its first
  look says "not uniform". The check builds' audit counted 6 to 52 such chunks per
  `shrink_bench` run at 16 to 128 threads on Milan. Model: `formal/range_edges.c`
  (`docs/formal_models.md`, section 8.8, F7).
- `fill_range_mt()`, `copy_range_mt()`, `transform_range_mt()` on a `zero_any` array of an element
  type without relaxed element access (`std::complex<double>`, the aggregates): a span that did not
  cover its whole chunk -- the ends of a range off a chunk boundary -- never queued the chunk, even
  when it completed it uniform, and the chunk stayed materialised for the run. Any uniform span
  queues it now; the pass drops it if the rest of the chunk differs. The check builds' audit
  ("never queued for compression") counted 34 to 140 such chunks of `tab_complex` per run of
  `shrink_bench` at `--divisor 10 --iter_max 1000` on Milan, at every thread count, 1 included;
  none now. `fill_range_mt_validation` checks the case.
- `compile_all.sh` no longer loads a hard-coded `gcc/15.2.0`: it loads `gcc/15.2.0` where it exists,
  else the newest `gcc/<ver>` module, for llvm, oneapi, nvhpc and aocc. On a machine without
  15.2.0 the gcc load failed, then the llvm module, which needs a gcc, failed too, and the llvm
  builds silently used the system `clang++`. The gcc is now loaded before llvm, and a failed
  `module load llvm/<ver>` stops the script with what the module requires (`module show`).
- `compile_all_gnu.sh` on aarch64 loads `binutils/2.43` where it exists, else the newest binutils
  module, and stops if the assembler is still the system one (RHEL 9: 2.35, too old for gcc 16
  `-mcpu=native`): a missing or conflicting binutils module used to go unnoticed until the build
  died on unknown instructions. The llvm and nvhpc sections of `compile_all.sh` print the `as` /
  `ld` they use and warn on aarch64 when it is the system one.
- Serial builds (no OpenMP, no std backend): `finalize_parallel_phase()` did not drain the
  `zero_any` family's compression candidates. The in-loop pass only runs past half the list
  maximum, so a backlog below it waited to the end of the run, and chunks written for the last
  time stayed materialised. The end-of-run census hid it for the constants, which it classifies
  on content, but not for `pattern`'s motifs: `shrink_bench_zero_any_256` (`--divisor 100
  --iter_max 2000`, seed 42) left 206 of `tab_conn`'s 1217 chunks materialised in serial, and
  0 under OpenMP, and the seq/omp compare of bench_and_test.py reported it as
  `SEQ_OMP_COMPARE_MISMATCH` (539706 against 539912). The phase end now runs the same pass as
  the in-loop trigger.
- bench_and_test.py's scalability guard: an OOM kill ends its curve, since the next thread
  counts have arrays of the same size and would be killed the same way. For the `vector`
  reference it is a note rather than an error: it holds the uncompressed arrays, so it is the
  first not to fit a job sized for the compressed ones. Before, `vector` at `--multiply 2`
  logged four `SCALING_RUN_FAIL` per config on a node without the memory for it.
- `thread_speedup.py` (formerly `omp_speedup.py`) takes `CHUNK_NUM_THREADS` out of the runs'
  environment: the std backend and the TBB bench read it before `OMP_NUM_THREADS`, so a value
  left in the shell pinned every point of a `std-*` run to one thread count.
- shrink_gui: the legends of the Graphique tab are readable again. Set in one row at the top,
  they cut every label short -- with `thread_speedup.py --all-exec` (a dozen executables, twice
  over in a comparison) no label was left. They sit on the right now, one entry a line, with the
  full label on hover; the speedup chart has one entry per executable, its marker (colour: the
  variant, shape: the size), B's dashed twin of an A curve adding none.
- The teardown verbs (`release_chunk_pools()`, `destroy_block_chunk()`, `delete_chunk_allocator()`,
  `clear_all_list_block_free_thr()`, `delete_list_block_chunk_free_itself()`) and
  `shrink_to_fit()`'s pool trim refused a call from inside a parallel region in check builds
  only, and four of them not even there. In a release build every thread of the team emptied the
  same pools at once (double frees, broken lists). All six refuse it in every build now: a check
  build aborts, the others print one line on stderr and skip the call.
- The per-chunk vectors (the chunk list, `zero_any`'s second-value and constant-type rows, the
  candidate flags, the dirty bitset) are mapped by their allocator (`NoInitAllocator`) from
  1 MiB on, and unmapped when freed. They came from glibc's heap below its mmap threshold, which
  grows up to 32 MiB each time a mapped block is freed: after a re-chunk freed one list, the
  next ones went to the heap, which kept them resident once freed. `zero_any_dyn`
  (`--divisor 10`, default glibc settings): 1387 MB at iteration 1990, 815 MB now; peak 1389 MB,
  1076 MB now. At 10^9 elements the lists exceed 32 MiB and were already mapped.
- Re-chunk: the old geometry's chunk list came back to the system. `CHUNK_RECHUNK_REUSE_LIST`
  (on by default) kept a dying storage's chunk list buffer for the next re-chunk of the same
  chunk type, and took it whenever it was at most 4x too large: a coarsening 64 -> 256 kept the
  64 list resident whole for a list a quarter of it, and the last spare of each type was never
  freed (16 bytes per chunk: 250 MB per 10^9-element array at S=64). `zero_any_dyn`
  (`--mode perf --divisor 10`) ended at 1165 MB against 761 MB for static 256; 807 MB now
  (64 threads, full size: 7895 MB -> 5138 MB, static 256: 5088 MB). The reuse is gone, setting
  and code (see Removed).
- `shrink_to_fit()` and `ParamChunk::force_compression()` left uniform `zero_any` chunks
  materialised in a serial build (OpenMP off): a serial `zero_any` queues its compression
  candidates and folds them in batches of half the list from the write path, and both swept the
  last, partial batch only in the OpenMP builds. Up to that many chunks kept a buffer -- right
  values, memory not given back (the cpp26 branch's second-value registry test saw 1750 second
  values for 2000). They sweep in every build now; `shrink_to_fit_validation` checks it In the threaded builds,
  `shrink_to_fit()` also folds every rank's candidates now, not the calling thread's alone: with the
  end-of-phase pass off (`CHUNK_AGGRESSIVE_COMPRESSION=1`), 44 of 100 uniform chunks kept their
  buffer at 8 threads (`shrink_to_fit_validation_*_aggressive_8thr`).
- `compile_all.sh`: the slot pool (`.build-slots.<host>.<pid>`) and the log directory
  (`logs/<date>-<host>-<pid>`) of a run carry the host name. In a `$CHUNK_BUILD_REP` shared by
  several nodes, two runs with the same pid used the same slot pool.
- Chunk2A: the deferred replay of `=` stored the element with a plain store
  while another writer's uniform-chunk scan read it as a relaxed atomic -- a
  data race (found by TSan on the std backend, present under OpenMP too).
  Same machine code on x86 and AArch64, so no value was wrong.
- Build: the flags of one C++ compiler (icpx's `-fp-model=precise` and
  `-fimf-use-svml=true`, nvc++'s `-tp=host`, `-xHost`, `-no-intel-lib`, the
  mold link options) apply to C++ only. With `CXX=icpx` alone the C targets of
  `formal/` build with the system cc, and GCC stopped on them.
- Std backend: `finalize_parallel_phase()` closes the application phase
  again. Its early return for a nested region tested `in_parallel()`, which
  the application phase makes true: the phase never ended, and the check
  builds stopped at `release_chunk_pools()`. It now tests an active team.
  A `parallel_phase()` opened during an application phase is nested in it:
  it no longer ends that phase, and its begin is not a second begin.

## 0.1.3 -- 2026-10-22

### Added

- `examples/getting_started/getting_started_ompt.cpp`: the first program with
  plain `#pragma omp parallel for` loops and no `parallel_phase()`, for an OMPT
  build (Clang, oneAPI), checked element by element against the same function
  run on a `std::vector` (ctest `getting_started_ompt`, OMPT builds only).
- Reduced models of the three lock-free handshakes -- writer / compressor,
  compressor / flush, readers / buffer reclamation -- checked by GenMC
  (`formal/`, `docs/formal_models.md`): the protocols of the source verified
  under RC11 and IMM, twelve mutations refused (six of them the library
  as it once was, the lost replay without the compressor's second look
  among them) and four findings: three fixed (see Fixed: F2 to F4), one
  closed by removing the build it was in (F1, see Removed). New ctest label
  `formal`.
- One log for both libraries (`chunk/log.h`, built on
  `fast_allocators/internal/log_core.h`): every message has a level and a
  channel, `CHUNK_LOG` (default `warn`) says which are written, e.g.
  `CHUNK_LOG=warn,rechunk=debug`, and `CHUNK_LOG_FILE` where (stderr by
  default). A program can set the levels with `shrink_array::logging::configure()`
  and receive every message in its own logger with
  `shrink_array::logging::set_sink()`. A message is formatted on the stack (no
  allocation) and written as one line, `[shrink_array][channel][level][tid] text`.
  New harness `log_validation`. The library's other stderr messages move to it
  in the next steps.

### Changed

- Aggressive compression is a run-time switch, `CHUNK_AGGRESSIVE_COMPRESSION=1`
  (the CMake option `HAVE_AGGRESSIVE_COMPRESSION` only sets its default): every
  site that reads it is a phase boundary, a teardown or a check-build audit.
  `compile_all*.sh` no longer builds `omp-gnu-have-aggressive-compression`,
  `omp-llvm-have-aggressive-compression` and `omp-gnu-debug-have-aggressive-compression`;
  `bench_and_test.py` and `multi_launch_stress.py` run those names as the base
  build with the variable set. The two optimised TSan builds lose the switch from
  their name: `omp-gnu-relwithdebinfo-check-thread-sanitizer`,
  `omp-llvm-relwithdebinfo-check-thread-sanitizer` (run them with the variable for
  the same coverage).
- The thread capacity (the ranks the per-thread structures are sized for) is at
  least 256, besides `omp_get_max_threads()` and the cores: a team larger than
  the node's cores -- a `num_threads()` clause, a component that picks its own
  team, a job granted two cores -- no longer stops the program. About 1 KiB per
  element type and per rank, built once; `CHUNK_THREAD_CAPACITY` still raises it.
- Less compilation, the same measured binaries. The optimised builds carry
  function names and line tables only (`-g1`), full `-g` where a debugger reads
  locals (`CHECK_OPTIM`, sanitizers): `CHUNK_DEBUG_INFO` (auto, full, lines,
  none). Same machine code; 20 to 27 % less compilation and 40 % less peak
  memory on the bench and validation units. And `CHUNK_STATIC_SIZES` defaults
  to `auto`: `256;1024`, but 256 alone (with dyn) in a Debug or sanitizer build
  of this project, a third fewer libraries and executables there.
  `bench_and_test.py` skips the sizes a configuration does not build. Existing
  build directories keep their cached list: `compile_all.sh --fresh-cache`.
- Constants are snake_case everywhere, as the standard library's; UPPER_CASE is left to
  macros. 84 names change, all internal but one: `fast_alloc::SIZE_BLOCK` is now
  `fast_alloc::size_block`, the former name kept as a deprecated alias. `check_naming` (a
  source check, in ctest and the CI) keeps it so.
- One naming convention over the whole tree ([docs/contributing.md](docs/contributing.md)
  section 3): snake_case functions, variables, constants and enumerators, a `_` at the end of
  private and protected data members, PascalCase types, aliases, concepts and template
  parameters, `chunk2a` inside a snake_case name, no reserved `__` name. About 400 names
  change, all internal but those listed under Deprecated. `check_naming` now checks the
  enumerators, the camelCase names, the types and template parameters and the reserved names;
  `scripts/clang_tidy_naming.yaml` gives clang-tidy the rest.
- An invariant failure is reported by one thread only (when a race is seen by
  several threads at once, their reports no longer interleave), as one block
  on stderr followed by the backtrace, and its message is formatted without
  allocating; it then reaches the program's sink (`set_sink()`) or
  `CHUNK_LOG_FILE`, as a record of level fatal.
- A double free caught at teardown, a drain that does not settle and deferred
  writes about to be lost stop a check build (as before) and, in the other
  builds, are errors of the log (channels `pool`, `drain`) instead of raw
  stderr lines.
- The re-chunk traces go through the log, with a new channel `memory` for the
  probes that cost: `CHUNK_LOG=rechunk=debug` (phase times, rebuild schedule,
  slice split; formerly `CHUNK_RECHUNK_TRACE`), `rechunk=trace` (memory per
  slice; `CHUNK_RECHUNK_TRACE_SLICES`), `memory=info` (memory split at each
  advisor tick; `CHUNK_RECHUNK_MEMTRACE`), `memory=debug` (exact memory at
  each re-chunk step, census; `CHUNK_RECHUNK_TRACE_MEM`). The former variables
  still work, with a deprecation warning; `0` now means unset for them too.
- The re-chunk decider's lines are no longer written by default:
  `rechunk=info` writes its moves (``decide <array>: re-chunk S=.. -> S'=..
  ... [APPLIED]``), `rechunk=debug` its waits too. `CHUNK_RECHUNK_DRY_RUN`,
  `CHUNK_RECHUNK_CHURN` and `CHUNK_FORCE_RECHUNK` switch `rechunk=info` on.
  python/bench_runner and multi_launch_stress.py set
  `CHUNK_LOG=warn,rechunk=info` unless it is set; their parser,
  rechunk_trace_summary.py and diag_v1_rechunk_slowdown.py read the new and
  the former format.
- A refused `rechunk_to()`, `set_chunk_size()` or `set_active_chunk_size()` is
  a warning of channel `rechunk` (written by default, as before); the notices
  of `CHUNK_RECHUNK_KEEP_RECYCLED(_MB)` are of level info (no longer written
  by default); check builds' chunk-size prediction is `advisor=info`, and its
  scan is skipped when not written.
- Manager, compression audits, pool and ledger reports, OMPT go through the
  log: a drain left with deferred operations at teardown is an error of
  channel `drain` (the first 16); the check builds' compression audits and the
  compression residual of `compress()` are `compress=info` (no longer written
  by default; ArrayChunk2's per-chunk detail at `compress=debug`); the
  per-array allocator sets are `affinity=debug` (formerly
  `CHUNK_AFFINITY_TRACE`, deprecated); the OMPT tool's warnings are of channel
  `ompt`, and with `CHUNK_REQUIRE_OMPT=1` an invariant failure. Reports asked
  for explicitly -- `print_all_reuse_pool_breakdown()`, `CHUNK_LEDGER_REPORT`,
  `CHUNK_OMPT_STATS`, `compress_int(true)`, the `CHUNK_RECHUNK_LEDGERTRACE`
  build -- are written whatever `CHUNK_LOG` says (`CHUNK_LOG_ALWAYS`), through
  the sink.
- fast_allocators goes through the log too, and its fatal failures (an
  allocation or a `mmap` that fails, a slab handed out twice, an element that
  does not fit a slab) through the same fatal report as an invariant failure
  (`FAST_ALLOC_FATAL`, `fast_allocators/internal/fatal.h`, which also holds
  `print_backtrace()` now -- `chunk/debug.h` forwards to it): one block on
  stderr headed `[CRITICAL_FAILURE]`, the backtrace, the program's sink, one
  reporting thread. A slab freed or recycled twice is a warning of channel
  `arena`, an invalid `CHUNK_RECLAIM_MIN_SLABS` / `CHUNK_THP` a warning of
  `env` (the `CHUNK_THP` notices are of level info), a failed trim or
  `posix_memalign` an `alloc` message; `CHUNK_ARENA_REPORT` is a report
  (written whatever `CHUNK_LOG` says); the slab evictions are `alloc=trace`
  (formerly `FAST_ALLOC_TRACE`, deprecated).
- The library's remaining messages go through the log: the warnings of
  `set_second_value()` and of a static build's ignored setters (`ParamChunk`)
  and the one-page caution (`warn`, channel `general`); a compound operator a
  bool element has not (`error`); the second-value registry's warnings
  (identifiers past half used, degraded index, refused reclaim: `warn`,
  channel `compress`); a deferred replay retried past its cap outside check
  builds (`drain`); `gc_mark_report()` and the `verbose` build's candidate-list
  lines (reports, written whatever `CHUNK_LOG` says); the foreign blocks the
  deferred-write pool drops (`recycle=debug`, every one at `recycle=trace`,
  formerly `CHUNK_RECYCLE_TRACE`, deprecated; no longer written by default in
  check builds); a lookup of an unknown array key, before its invariant failure
  (`error`).
- The warnings on an environment variable or an argument that is not a valid
  number go through the log: `[shrink_array][env][W][tid] NAME="value" is not a
  valid value: ...` instead of `[env] NAME=...`.
- fast_allocators 2.2.0 (the log, the snake_case names with their deprecated aliases);
  `CHUNK_FAST_ALLOCATORS_VERSION` follows.

### Deprecated

- The trace switches of before the log, replaced by `CHUNK_LOG` levels: `CHUNK_RECHUNK_TRACE`
  (`rechunk=debug`), `CHUNK_RECHUNK_TRACE_SLICES` (`rechunk=trace`), `CHUNK_RECHUNK_MEMTRACE`
  (`memory=info`), `CHUNK_RECHUNK_TRACE_MEM` (`memory=debug`), `CHUNK_AFFINITY_TRACE`
  (`affinity=debug`), `CHUNK_RECYCLE_TRACE` (`recycle=trace`), `FAST_ALLOC_TRACE`
  (`alloc=trace`). Still accepted -- each sets its level, with a warning -- and to be removed in
  0.3.0. They are developer settings ([docs/developer_settings.md](docs/developer_settings.md)),
  outside the versioning policy; the deprecation period is a courtesy to the scripts that set them.
- `getChunkList()` (ArrayChunk, ArrayChunk2, ArrayChunk2A) and `ParamChunk::ChunkStats()`,
  renamed `get_chunk_list()` and `ParamChunk::chunk_stats()`: functions and methods are
  snake_case. The former names stay, `[[deprecated]]`, until 1.0.
- fast_allocators (`fast_allocators/tc_allocator.h`): `VTCTypeAllocator::addAllocatedSize()`,
  `TCTypeAllocatorEBC::addAllocatedSize()`, `add_TCTypeAllocator_inst()` and
  `remove_TCTypeAllocator_inst()`, renamed `add_allocated_size()`, `add_tc_type_allocator_inst()`
  and `remove_tc_type_allocator_inst()`. The former names stay, `[[deprecated]]`, until
  fast_allocators 3.0; a class derived from `VTCTypeAllocator` overrides the new name.

### Removed

- The `SHRINK_SMALL_CHUNK` build (a `-D` compiler define, no CMake option): 8-byte chunks with
  no per-chunk pending counter and no steal mark, hence a coarse read gate (any pending op
  anywhere made a dirty-chunk read flush) and a global write gate on `hard_inflight_`. No test
  or CI job built it, and it was a second write protocol to model-check. Its gate also had a
  hole, up to 0.1.2: it read `hard_inflight_` relaxed, so on AArch64 a writer that saw a pass
  over could still load the buffer that pass had just returned and write into it (F1 in
  `docs/formal_models.md`, found by the GenMC model). An OpenMP chunk is 16 bytes; an 8-byte
  chunk with the per-chunk gates is not achievable cleanly (`chunk/config.h`).

### Fixed

- Two top-level OpenMP teams writing arrays at once -- opened by two host
  threads, two components each on its own `std::thread` -- shared ranks 0..n-1
  of the per-thread structures: one team's phase end replayed the other's
  writes, and in a release build the values came out wrong, silently. The
  second team now stops the program with a message, in every build once an
  array exists: under OMPT when it begins (a `parallel_begin` callback counts
  the top-level regions), without OMPT at its `begin_parallel_phase()`. Nested
  regions are not concerned. New harness `concurrent_teams_validation`.
- A parallel region nested in a phase -- a solver or BLAS call opening its own
  region, a component calling `parallel_phase()` inside the program's -- ended
  the phase at its own end: under OMPT the runtime reports every region's end,
  and the library flushed every rank's deferred writes while the enclosing team
  was still writing them (writes lost, crashes); without OMPT the nested
  `parallel_phase()`'s `finalize_parallel_phase()` did the same. Only the
  outermost region's end is a phase boundary now, and `finalize_parallel_phase()`
  does nothing inside a region. `nested_region_validation` has the two cases,
  with writes deferred when the nested regions end.
- `set_chunk_size()` accepted, on an empty array of a `_dyn` build, a size wider than
  `cst_buffer_size` (e.g. twice it): the array's constant chunks then read the shared constant
  buffers out of bounds. It checked only that the size is a power of two or a multiple of 64;
  `rechunk_to()` and `set_active_chunk_size()` also checked the width. The three setters and
  `ParamChunk::check_chunk_size()` now share one rule, `chunk_size_error()`, and refuse such a
  size with a warning, geometry kept. Present in 0.1.2.
- A writer materialising a chunk that a pass marked right after the writer's
  gate check spun on the mark while the pass, parked, waited for that
  writer's flag: both stalled for the whole `CHUNK_COMPRESS_MAX_YIELDS`
  budget, then the pass was abandoned. A fast-path writer no longer waits
  before materialising: the pass holding the mark is parked on its flag and
  cannot steal (`wait_before_materialise()` takes the caller's rank;
  `WriteCompressSyncPolicy::is_thread_writing_on()`). Found by the model.
- The odd entry store of a read section was relaxed. The reclaimer, having
  seen a slot odd, waits for it to move, and may then read the next read's
  entry; by C++20 that relaxed store synchronised with nothing, so only the
  AArch64 and x86 mappings kept the previous read's load before the free of
  the buffer. It is a release store: +1.9 % on access_cost's worst read case
  at 1 thread on Grace, within the spread, nothing measurable at 64. Found
  by the GenMC model (`formal/`).
- A reader past `CHUNK_READ_RECLAIM_SLOTS` announced itself with a seq_cst
  increment alone; by C11 that is not an announce (store buffering against
  the pass's acquire load of the counter), though the AArch64 and x86
  mappings make it one. It is followed by the light fence of the slot path.
  Found by the GenMC model (`formal/`).
- A "wait" line of the re-chunk decider ended with a stray `0` when the array
  had no back-off.
- An invariant failure inside a program's log sink, while the log was reading
  its configuration, blocked instead of stopping the program.
- The Spack recipe pinned, for 0.1.0, 0.1.1 and 0.1.2, commits of before a history rewrite that
  are not on GitHub: an install of one of those versions could not fetch. It now pins what each
  tag points to.
- A cache entry declared by a subdirectory no longer hides the list the top level resolved
  (policy CMP0126 NEW, CMake 3.21+): an older `chunk/CMakeLists.txt`, which declared
  `CHUNK_STATIC_SIZES` in the cache, configured over a cached `auto` saw `auto` and stopped on
  `CHUNK_DEFAULT_SIZE=256 is not in CHUNK_STATIC_SIZES`.

## 0.1.2 -- 2026-10-16

### Added

- Fast allocator: `CHUNK_REUSE_SHARE_DIV` and `CHUNK_REUSE_FLOOR_KB` (developer
  settings) set the reuse budget -- how many freed buffers a rank keeps parked
  for its next allocations -- whose default counts every chunk created,
  compressed ones included, so at 99 % compression it parks about twice the
  buffers actually materialised. `CHUNK_RECLAIM_PHASE_KEEP=K` gives the empty
  slabs back to the system after every compression pass, keeping K per
  allocator instance (off by default: it costs page faults).
- `ArrayChunk2A<T>::second_value_stats()`: where the type's second-value
  identifiers stand -- in use against the capacity (running out stops the run),
  free, the reclaims run and what they freed, the reclaims refused by cause
  (parallel region, re-chunk, degraded index), and the degradation. A refused
  `reclaim_second_values()` returns 0 as one with nothing to free does; this
  tells them apart. Relaxed reads, callable at any time. shrink_bench prints it
  per type with `CHUNK_CST2_RECLAIM=N`.
- Validation coverage: the round-trip harnesses run at every static size
  built (`CHUNK_STATIC_SIZES`, so 1024 too), not the default one only;
  `index64_validation_*_dyn_np2` starts at 384, a size that is not a power of
  two (the magic-number index split, a re-chunk 384 -> 768, past 2^31 at 768);
  `cst2_reclaim_validation` runs at dyn as well and reclaims across a re-chunk;
  `compile_all.sh` builds `omp-llvm-check-sv-indexed`
  (`CHUNK_SECOND_VALUE_INDEXED`, CHECK_OPTIM, so with its harnesses; Chunk2A
  only), also in the `multi_launch_stress.py` build lists.
- CMake option `CHUNK_VARIANTS` (default `chunk;chunk2;chunk2a`): the variants
  built. The libraries, examples, benchmarks, harnesses and tests of a variant
  left out are not built nor registered.

### Fixed

- Fast allocator: `trim_reuse_pools` (hence `shrink_to_fit()` and
  `compress_now_and_trim_pools()`) was a no-op. It now returns the parked
  buffers to their slabs and gives the emptied slabs back to the system, the
  fast allocator's `malloc_trim`: the memory a compression frees no longer stays
  resident until the next re-chunk. shrink_bench calls it at its checkpoints
  ("after init", "end") with `malloc_trim` (`SHRINK_BENCH_KEEP_POOLS=1`: not).
  `shrink_bench_chunk2a_int64_1024 --multiply 1`, 16 threads, current RSS after
  init: 3039 MB -> 567 MB (std allocator: 568 MB).

### Changed

- fast_allocators 2.1.10 (the reuse budget and the real `trim_reuse_pools` above);
  `CHUNK_FAST_ALLOCATORS_VERSION` follows.

## 0.1.1 -- 2026-10-12

### Added

- `ArrayChunk2A<T>::reclaim_second_values()`: at a sequential point, frees the second values
  no chunk of any `ArrayChunk2A<T>` refers to any more; the registry reuses their identifiers
  before carving new ones, so a workload whose constants drift no longer runs out of them
  (`CHUNK_CST_VAL2_MAX_IDS`). The benchmark calls it every N iterations under `CHUNK_CST2_RECLAIM=N`;
  harness `cst2_reclaim_validation`.
- `shrink_array::parallel_phase([n,] body)` (`chunk/manage_ompt.h`): a parallel region with
  `begin_parallel_phase()` on every thread and `finalize_parallel_phase()` after it, both left
  out under OMPT. Without OMPT, nothing left for the program to forget.
- Without OMPT, a `begin_parallel_phase()` with no `finalize_parallel_phase()` since the
  previous region stops the program, in every build (one comparison per thread and per region).
  It was not caught before (the message of the deferred-write check claimed it was); with a
  team size changing between regions it replays a freed deferred op. Check builds (Debug,
  `CHECK_OPTIM`) also stop on `release_chunk_pools()` and `destroy_block_chunk()` called inside
  a parallel region. Harness `phase_protocol_validation`.
- Chunk sizes may be multiples of 64 as well as powers of two (`CHUNK_SIZE`, `CHUNK_STATIC_SIZES`,
  `set_chunk_size`, `rechunk_to`): 192, 384, 576... `ParamChunk::check_chunk_size()` tells a valid
  size. `rechunk_to` moves between sizes that do not divide each other (256 -> 384).
- `ChunkSizeAdvisor` evaluates multiples of 64 as well (`Options::grid_bits`, set by
  `CHUNK_ADVISOR_GRID_BITS`, 2 by default: every C whose C / 64 has at most 2 significant bits --
  192, 384, 768... -- between S / 4 and S * 16; 3 adds 320, 448, 640...). A multiple of the current size (S * 3) is exact, like S * 2; the others are
  read from the sampled data across chunk boundaries. `advisor_demo` checks them against arrays
  built at those sizes.

### Changed

- The index split is a division (`SizePolicy::chunk_of` / `offset_of`): an unsigned division by
  the constant in static builds (a shift and a mask for a power of two, as before), a
  magic-number multiplication in `_dyn` ones (a power of two keeps the shift; about +1% on
  `shrink_bench_chunk2a_dyn`'s compute loop).
- fast_allocators: `free_elt_pow2` shifts only when the slab's element size is a power of two.
- fast_allocators: the macro `FAST_ALLOC_MAX_CONST_BLOCK_SIZE` is now `StaticConstArray::max_const_block_size`, a
  `static constexpr int` checked against the ladder's top bucket;
  `internal/static_const_array_define.h` is removed.
- A large shrink (`resize()` down) releases its chunks on a team, as `clear()` does, instead
  of one thread.
- Chunk2A: reading a chunk at its second value turns the slot pointer into the value's
  identifier with a shift (`region_stride` is a constant), not a 64-bit division.
- fast_allocators 2.1.9 (its two changes above); `CHUNK_FAST_ALLOCATORS_VERSION` follows.

### Deprecated

- `ParamChunk::check_pow2()` (use `check_chunk_size()`), `ArrayChunkBase::chunk_decalage()` and
  `ParamChunk::get_decalage_chunk()` (a shift means nothing for 384: use `i / chunk_size()`).

### Removed

- The A/B switches CHUNK_RECLAIM_COALESCE (sweeps always merge adjacent slabs) and
  CHUNK_RECHUNK_ADVISE_EACH_SLICE (the recycled slabs a v1 refill leaves are advised once, at
  its end), with their code paths.
- The CMake options CHUNK_PERF (the Chunk2 audit scan `compress()` now always runs when called)
  and CHUNK_DEBUG_SET_SIZE, and the old spelling HAVE_AGRESSIVE_COMPRESSION.
- `docs/environment_variables.md` keeps the user settings only (`CHUNK_THREAD_CAPACITY`,
  `CHUNK_REQUIRE_OMPT`, `CHUNK_RECHUNK_DRY_RUN`, and eight CMake options); every other switch
  moves to `docs/developer_settings.md`, outside the versioning policy. There,
  `CHUNK_RECHUNK_RECYCLE`, `CHUNK_RECHUNK_REUSE_LIST`, `CHUNK_THP`, `CHUNK_RECLAIM_EMPTY_SLABS`
  and the `CHUNK2A_COMPRESS_LEVEL` levels 1 to 3 carry a removal date (2026-12-31).

## 0.1.0 -- 2026-10-11

The first public release. The numbering starts again here: the earlier versions, up to 2.2.8,
were internal.

### Added
- A Spack recipe (Spack 1.x), in the repository: `spack/spack_repo/shrink_array`
  (`spack repo add` it, then `spack install shrink-array`). Variants `openmp`, `sizes`, `dyn`,
  `fast_alloc`, `stats`, `checks`, `second_value_indexed`, `examples`; versions `main`,
  `cpp23` and `develop`, from the branches. Checked: installed with GCC 16 and
  with Clang 23 (OpenMP, OMPT), then used by a `find_package(chunk)` project.

- `copy_range_mt(a, first, last, src_first)` and `transform_range_mt(a, first, last, src_first, op)`
  (`array_chunk_range_ops.h`, and plain-container overloads in `vector_range_ops.h`): the bulk
  copy and `std::transform`, callable by several threads at once on disjoint ranges, with one
  write session per chunk span like `fill_range_mt`. The three share one engine
  (`internal::store_range_mt`); a span's values are computed into a per-thread buffer before its
  session, so the caller's iterator or operation never runs inside it.
  `bits::store_bit_range_atomic` for `ArrayChunkBits`. Measured in `fill_range_mt_validation N
  perf` (Release, 2 cores): copy x6 to x12 at 1 thread, x4 to x7 at 2, over the element loop.
- `shrink_array::for_each_span(a, [first, last,] f)` (`array_chunk_range_ops.h`): the elements
  as `std::span<const T>` blocks, so the loop over them can be vectorised; a compressed chunk
  is passed as `f(v, count)` in O(1) when `f` accepts it. On a contiguous container
  (`std::vector`), one span.
- `element_ref_validation_<variant>` and `element_ref_misuse_<1..8>` (ctest, wherever the validation harnesses are built):
  every `std::vector`-style use of `a[i]` compiles and holds, and each of eight uses of a
  named element proxy fails to compile with `ElementRef`'s message.
- Every build: the non-const `operator[]`, `at()`, `front()` and `back()` return
  `ElementRef<proxy_type, T>` (`internal/element_ref.h`), the write proxy usable as a temporary
  only. `auto v = a[i];` then any use of `v` (conversion, assignment, compound operator,
  comparison, arithmetic) does not compile, with a message pointing to `T v = a[i];`. Its
  operations are force-inlined: the optimised code is the bare proxy's (clang 23 and GCC 16 at
  -O3 on `shrink_bench`; without the forced inlining GCC kept a complex `*=` out of line).
  `-DCHUNK_LOOSE_ELEMENT_REF` returns the bare proxy, for code not yet fixed.
- `chunk_hardening` (linked PUBLIC by every variant, exported) adds `-Werror=conditionally-supported`
  for GCC: `std::printf("%f", a[i])` passed the write proxy through `...` and printed garbage
  (`9223372036854775808.000000` for 1.5) with only a `-Wformat` warning; it is now an error, as
  clang already made it. `element_ref_misuse_9` (ctest) checks it. `ArrayChunkBase::element_proxy(i)` returns
  the proxy in every build, for code that keeps it on purpose.
- Usable as a subproject (`add_subdirectory`, `FetchContent`): `SHRINK_ARRAY_BUILD_EXAMPLES`
  and `SHRINK_ARRAY_BUILD_TESTS`, ON at the top level and OFF otherwise, so a consuming
  project builds the libraries only; the `chunk::` names exist in the build tree too
  (ALIAS targets), as after an install.
- Every variant library is installed and exported under `chunk::`: `chunk::chunk_v1_<size>`,
  `chunk::chunk_v2_<size>`, `chunk::chunk_v2a_<size>`, the `_dyn` ones, the bare
  `chunk::chunk_v1` / `chunk::chunk_v2` / `chunk::chunk_v2a` (default size) and
  `chunk::chunk_vector`. Before, `find_package(chunk)` provided `chunk::chunk` alone, with no
  variant.
- `find_package(chunk)` sets `chunk_STATIC_SIZES`, `chunk_DEFAULT_SIZE`, `chunk_HAS_DYN`,
  `chunk_OPENMP`, `chunk_OMPT` and `chunk_STD_ALLOC`, and finds Threads and OpenMP itself.
- `examples/getting_started`: a first program, built in the tree (ctest `getting_started`) and
  against an install.
- `docs/getting_started.md` (and its French version): install, link from CMake, first program,
  OpenMP rules, pitfalls.
- English versions of every design document, and a bilingual docs index (`docs/README.md`).
- `docs/synchronisation_dekker.md`: the Dekker handshake, symmetric and asymmetric
  (`membarrier`), and its three uses in the library.
- `scripts/check_docs.py` (ctest `check_docs`): links, code names cited in the documents,
  French/English document pairs, history markers in the comments of the sources, scripts
  and CMake files, and the files those comments cite.
- `docs/api.md`: the API by task, on one page; `docs/contributing.md` and `CONTRIBUTING.md`:
  build, tests, code rules, measurements, docs (both with a French version).
- `scripts/check_doxygen.py` (ctest `check_doxygen`, when Doxygen is found): the
  documentation builds with no warning. The HTML draws the mermaid diagrams.
- `compile_all.sh` / `compile_all_gnu.sh`: `--with-ledger`.
- `compile_all.sh`: `--with-token-sanitizer`.
- `scripts/check_headers.py` (ctest `check_headers`): every C++ file opens with the Apache
  license header, its years up to date, and carries no IDE `Created by` stamp; the scripts and
  build files carry `# Copyright ... CEA` / `# SPDX-License-Identifier: Apache-2.0`, the vendored
  headers the SPDX line of their upstream license; `--fix` repairs.

### Changed

- Fatal checks of the library report through `CHUNK_INVARIANT_FAILED` (location, message,
  backtrace) instead of a message on `stderr` / `std::cerr` and `std::abort()`: chunk size 0 at
  `create`, a manager registered before `init_indexes`, clearing an unwritten chunk, the
  `use_mm_protect` and second-value region `mmap` failures (with `strerror(errno)`), second-value
  identifiers exhausted, `[SLAB MISALIGN]`, `[LEDGER_BADPTR]`, `[CHUNK2]` missing candidate list,
  NaN (`CHUNK_DO_CHECK`), and the bare `std::abort()` of the bool / non-bool and build-mode
  branches that cannot be reached. Three messages that went on now stop, as broken invariants:
  v1's debug clear of an unwritten chunk (ChunkBase's same check already aborted), a failed
  identity swap in `rechunk_to` (check builds), and, in check builds, deferred writes about to be
  discarded by `flush_all_deferred` (`[DRAIN] ... LOST`; release builds still only print).
- Deferred operations: `AllocatorRegistry::get_or_create<T>()` caches its answer per thread
  and per type instead of scanning the registry at every allocation and release of an op or
  a context (`reset()` invalidates the cache); the virtual `slab_addr()` is no longer called
  when the pool ledger is off. In v1, the table number of a deferred write is no longer
  looked up in the registry (a linear scan over the live arrays) at enqueue and again at
  replay: the proxy's armed `num_tab` is captured in the context, and the replay reads it
  back (`Proxy::get_num_tab_cached`, `get_num_tab_async`); check builds compare it with the
  registry.
- `chunk_list_` (the chunks of an array) no longer has its new chunks value-initialised by
  `std::vector::resize` on the calling thread: its allocator (`NoInitAllocator`,
  `internal/array_chunk_core.h`) leaves them unconstructed, and the init loops of `create`
  and `resize` construct each chunk (`construct_chunk`) on the thread that initialises it.
  One serial pass less at each creation and re-chunk (the pages were already faulted in by
  a team), and a growing `resize()` no longer writes its new chunks from one thread.
  `getChunkList()` returns `const chunk_list_type&` (a `std::vector` with that allocator).
- Benchmark baseline (`shrink_bench_vector_*`): the arrays are a `std::vector` with an
  allocator that does not zero them (`examples/shrink_bench/baseline_vector.h`), zeroed by a
  parallel loop instead: the creation is parallel, and each page lands on the NUMA node of
  the thread that works on it. Creation times of the baseline are not comparable with
  earlier runs.
- CMake 3.20 is required (the documented minimum; the files said 3.12). The top-level
  project is `shrink_array`, and carries the version (`project(shrink_array VERSION ...)`),
  from which the chunk library takes its own. Consumed by another project, the build no
  longer writes the build type or the per-configuration flags into that project's cache.
- The variant libraries carry C++20 and OpenMP (when built with it) to their consumers
  (PUBLIC). An OMPT build links its consumers with `-rdynamic`, so the OpenMP runtime
  finds the library's OMPT tool in the executable.
- HAVE_AGRESSIVE_COMPRESSION is renamed `HAVE_AGGRESSIVE_COMPRESSION` (option,
  `chunk_config::have_aggressive_compression`, build directory names). CMake still accepts the
  old option name, with a deprecation message.
- The `cmake-build-omp-gnu-debug-ledger` build is no longer part of the default
  `compile_all.sh` run (`--with-ledger`, or a `--target` that selects it).
- The `cmake-build-omp-llvm-debug-std-alloc-token-sanitizer` build is no longer part of the
  default `compile_all.sh` run (`--with-token-sanitizer`, or a `--target` that selects it).
- The `[RECHUNK-POOL]` trace labels key 0 `(shared pool)`; it said `never swept`, which was
  wrong.
- Source comments rewritten throughout: the development history is gone, the rules it taught
  are kept. Comments that contradicted the code are fixed.
- `docs/`: refreshed; the variables, options and build-script options that were missing are
  documented.
- Vendored ankerl::unordered_dense updated from 5.0.1 to 5.3.1, its two local patches (nvc++)
  carried over: faster insert / try_emplace hits, lookups in an empty table without a test, a
  64-byte map instead of 80.
- The vendored hash tables install under `include/chunk/vendor/` instead of the root of
  `include/`, where they overwrote, or were shadowed by, a user's own copy of the same
  library. In the tree they moved to `third_party/chunk/vendor/` (for instance
  `third_party/chunk/vendor/ankerl/unordered_dense.h`), and chunk's headers include them as
  `"chunk/vendor/..."`.
- `NOTICE` (new) lists the third-party code and its licenses; it is installed with `LICENSE` and
  the license texts under `share/doc/chunk/`. `third_party/README.md` gives each vendored
  file's upstream, version and local patches.
- `ParamChunk::init_indexes()` is optional: the first array of the program runs
  `init_indexes(true)` when it was not called. `release_chunk_pools()` and
  `destroy_block_chunk()` are optional too, and safe with arrays still alive: they then only
  empty the free lists.
- Global and `static` arrays work, for every variant, with OpenMP or not, fast or standard
  allocator, `MM_PROTECT` or not. The library's static state that an array reaches
  (per-type registries, pools, maps, the allocator ladder) is built at its first use or
  constant-initialised, and never destroyed (`chunk/internal/immortal.h`): a global array used
  to read it before its dynamic initialisation and after its destruction.
- No limit on the number of (chunk template, element type) pairs: the manager registry grows
  (it aborted past 256). Registering a manager no longer uses RTTI (dynamic_cast).
- **The build options are recorded, not passed as macros.** CMake generates
  `chunk/build_options.h` and `fast_allocators/build_options.h` (`CHUNK_OPT_*`,
  `FAST_ALLOC_OPT_*`), installed with the libraries; the headers read them there, never from the
  command line of the file that includes them. An installed consumer used to compile the headers
  with its own value of every option the targets did not carry (MM_PROTECT,
  `CHUNK_SECOND_VALUE_INDEXED`, CHUNK_NO_RECLAIM_EMPTY_SLABS, DEBUG, the test hooks...): two
  definitions of the same templates in one program, silently. A file compiled with OpenMP
  against a library built without it, or the reverse, is refused with an `#error`. The
  libraries no longer export HAVE_OMPT, `CHECK_OPTIM`, `CHUNK_STATS`, `CHUNK_STD_ALLOC`,
  `CHUNK_POOL_NO_REUSE`, `CHUNK_ALIGN_CHECK`, `HAVE_AGGRESSIVE_COMPRESSION`, `CHUNK_FORCE_LEDGER`,
  `CHUNK_DEFERRED_DRAIN_THRESHOLD`, `CHUNK_FORCE_DEFER_EVERY` as definitions.
- **A program compiled with other per-library settings than the library it links does not link.**
  The variant, `CHUNK_SIZE` and `CHUNK_DYNAMIC` are spelled into the name of one function each
  variant library defines (`chunk/internal/link_check.h`); the undefined symbol names the
  settings the program was compiled with.
- Renamed, without the old names: the variant macros CHUNK, CHUNK2, CHUNK2A are
  `CHUNK_VARIANT_V1`, `CHUNK_VARIANT_V2`, `CHUNK_VARIANT_V2A`. The bare `-D` switches DEBUG,
  PERF, DO_CHECK, DEBUG_SET_SIZE, RECHUNK_LEDGERTRACE, RING_LOG_DEBUG, RING_LOG_OP are
  CMake options `CHUNK_DEBUG` (on with a Debug build), CHUNK_PERF, `CHUNK_DO_CHECK`,
  CHUNK_DEBUG_SET_SIZE, `CHUNK_RECHUNK_LEDGERTRACE`, `CHUNK_RING_LOG_DEBUG`,
  `CHUNK_RING_LOG_OP`; MM_PROTECT is the option `CHUNK_MM_PROTECT` alone. fast_allocators:
  STD_ALLOC and ALLOC_ALIGN are `FAST_ALLOC_STD_ALLOC` and `FAST_ALLOC_ALIGN`; the platform
  macros MIC, KNL, ARM, ATOS_7, BSD are gone (no build defined them; `MAP_ANON` is used
  where `MAP_ANONYMOUS` is missing). chunk/chunk_define.h and
  chunk/internal/define_mm_protect.h are removed, and build_config::has_bzip2 moved to the
  benchmark (`have_bzip2`).
- **No name in the global namespace.** fast_allocators is in namespace `fast_alloc`
  (`fast_alloc::Singleton`, `fast_alloc::StaticConstArray`, `fast_alloc::TCTypeAllocator`,
  `fast_alloc::SIZE_BLOCK`, `fast_alloc::alloc_config`, the `sv*` functions...); the chunk
  library's last global names are in `shrink_array`: `shrink_array::build_config`,
  `shrink_array::chunk_config`, `shrink_array::g_ompt_suspended`, `type_name`, the term colours,
  `get_thr_rank_fast`, the chunk definitions (`Chunk2Def`...). A program that wrote
  build_config:: or chunk_config:: without `using namespace shrink_array` adds the namespace
  (or a namespace alias, as the benchmark does). complex_double is no longer defined by
  chunk/chunk_std.h (nothing used it; the benchmark has its own).
- Renamed, without the old names, the macros a header defines: `CHUNK_FORCE_INLINE`,
  `CHUNK_FLATTEN`, `CHUNK_ASSUME`, `CHUNK_CPU_PAUSE`, `CHUNK_INVARIANT_FAILED`,
  `CHUNK_CRTP_USE_DEDUCING_THIS`, `CHUNK_CRTP_FORCE_DEDUCING_THIS`, `CHUNK_INHERIT_CTOR_TYPENAME`, `CHUNK_RING_LOG_ANY`,
  `CHUNK_TUNING_LEVEL` (was FORCE_INLINE, SA_FLATTEN, SA_ASSUME, CPU_PAUSE, INVARIANT_FAILED,
  CRTP_USE_DEDUCING_THIS, CRTP_FORCE_DEDUCING_THIS, SA_INHERIT_CTOR_TYPENAME, RING_LOG_ANY, SHRINK_LEVEL);
  fast_allocators: `FAST_ALLOC_DBG_ASSERT`, `FAST_ALLOC_LSAN_IGNORE`, `FAST_ALLOC_SL_LIST_CHECK`,
  `FAST_ALLOC_SIMD_SZ`, `FAST_ALLOC_MAX_CONST_BLOCK_SIZE`, `FAST_ALLOC_PMP_THREAD_RANK`,
  `FAST_ALLOC_PMP_MAX_THREADS`, `FAST_ALLOC_PMP_IN_PARALLEL_REGION` (was DBG_ASSERT,
  SA_LSAN_IGNORE, SL_LIST_CHECK, SIMD_SZ, MAX_CONST_BLOCK_SIZE, PMP_THREAD_RANK,
  PMP_MAX_THREADS, PMP_IN_PARALLEL_REGION). The fallback definitions of the membarrier(2)
  commands are constants of `shrink_array`, no longer macros. is_power_of_tow is
  `is_power_of_two`.
- Element write path (OpenMP builds): three acquire loads of the chunk header per write
  instead of five. Check #1 reuses the gate probe's value (reloaded only after waiting out a
  compressor), and the WAW guard reloads `pending_ops_` only when the entry read found
  something pending; check #2, the writer half of the Dekker handshake after
  `announce_write`, stays a fresh load. Landed in commit 083a0e54, whose message does not
  mention it.

### Fixed

- Deferred writes LOST at a phase end when the region that queued them had more threads than
  `omp_get_max_threads()` (`#pragma omp parallel num_threads(n)` above `OMP_NUM_THREADS`, or a
  team that shrank since): the serial `flush_all_deferred` drained only the ranks of its own
  default-sized team, then `storage.destroy()` discarded the others' ops
  (`nested_region_validation_*_1thr` under `CHUNK_FORCE_DEFER_EVERY`). It now sweeps the ranks
  beyond its team serially, as the compression passes do. Same mop-up added to v1's
  `Chunk::compress_chunk_to_compress`, whose candidates of those ranks were never swept (and
  which now keeps to its own rank inside a region, as Chunk2A's does).
- `a[i] = b[j]` compiles in every variant and copies the value (gated read of `b[j]`, then the
  full write path): v1's `Proxy::operator=(const Proxy&)` took `&from` past the deleted
  `operator&`, and v2 / v2A deleted the assignment.
- Chunk2, serial builds: `x *= 0` (or `/=`) on an element holding the second value left it
  counted as one, so a later second-value write could fold the chunk to that constant with the
  element still different, and the element was lost. `%=` did not count a zero result as the
  first value (a missed compression, no value lost).
- `ParamChunk::init_indexes<Types>()` compiles: it called a private member of `AllTypeChunk`.
- `scripts/check_includes.py` works outside a git checkout (a source archive, a Spack
  build) and checks files not yet added to git.
- Comments naming headers that moved to `internal/`, or a script that no longer exists.
- License headers: 29 files had none, others had it truncated, below `#pragma once` or with
  stale years; the IDE `Created by` stamps are gone. The 61 scripts and build files without a
  license (`.py`, `.sh`, `.cmake`, the CMake config templates, `CMakeLists.txt`) carry SPDX lines; the three
  vendored headers, installed with chunk, the SPDX line of their own license (MIT, BSL-1.0).

### Deprecated

- The CMake option HAVE_AGRESSIVE_COMPRESSION: use `HAVE_AGGRESSIVE_COMPRESSION`.

## Before 0.1.0

Internal versions, up to 2.2.8: see the history of the repository.

