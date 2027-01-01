# Contributing to shrink-array

> French version: [contributing_fr.md](contributing_fr.md).

> November 2026. How to build, test, measure and document a change. Read
> [algo_zero_or_value.md](algo_zero_or_value.md) first: most of the library is the machinery it describes.

***

## 1. Build

A development build of one configuration:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCHUNK_OPENMP=ON
cmake --build build
```

A Debug build builds one static size, 256, instead of two (`CHUNK_STATIC_SIZES=auto`), which
saves much of the build time; `-DCHUNK_VARIANTS=zero_any` builds one variant instead of three, with its examples and
harnesses only. A Debug build, `-DCHUNK_CHECK_OPTIM=ON` or a sanitizer also builds the validation harnesses
(`examples/validation`).

The whole matrix (GNU, LLVM, oneAPI, AOCC, NVHPC, sanitizers, statistics, std-alloc...) is
`scripts/compile_all.sh`. Its options are in [developer_settings.md](developer_settings.md)
§7. The ones used every day:

| option | use |
|---|---|
| `--target=<glob>` | build only some configurations (a shell glob, quoted) |
| `--exec=<glob>` | build only some executables in each configuration |
| `--fresh-cache` | after a change to a `CMakeLists.txt` or to an option, so no stale cached value is used |
| `--jobs=<n>` | fewer configurations at once when the node runs out of memory (`CHUNK_MEM_PER_JOB_MB` sets the memory per compiler) |
| `--tmp[=<dir>]` | on a node whose sources and build trees are on NFS or Lustre (GH200: compilers waiting on the disks): sources and builds in `<dir>` (`/tmp/shrink-array-$USER` by default), no ccache, the logs copied back |
| `--with-ledger` | add the Debug build with the block ledger (`CHUNK_FORCE_LEDGER=ON`), for allocator work |

## 2. Test

`ctest` in a build directory runs the harnesses and the source checks; `ctest -L validation`
leaves out `check_doxygen`, the examples and the formal models, and with `-E '^check_'` runs the
harnesses only. `python/bench_and_test.py` runs them over a set of builds, with the benchmark in
check mode and the performance sweep (see `docs/example_bench_test.txt`).

This library's defects are mostly **rare races**. A change to a concurrent path is not
tested until it has run under ThreadSanitizer, at several thread counts, and many times: use
`python/multi_launch_stress.py` (see `docs/example_multi_launch_stress.txt`).

**Run ThreadSanitizer on the std backend** (`-DCHUNK_THREADS=std`, `compile_all_gnu.sh`'s
`cmake-build-std-gnu-relwithdebinfo-thread-sanitizer`): it must report nothing. A TSan build on
OpenMP with GCC is a known failure, not a defect: libgomp is not instrumented, so TSan does not see
a team start, a barrier or a team end, and reports every value the main thread writes before a
region and a worker reads in it, in the `cmake-build-omp-gnu-*-thread-sanitizer` builds (279 of the
482 tests fail; 136 000 reports on a Turin node before 0.5.0, all with one side before a region or
on a team that ended, none in the std build of the same sources). Its reports tell nothing: do not
read them as races. TSan on OpenMP needs an instrumented runtime, LLVM's libomp with Archer
(`libarcher.so`, shipped with LLVM): a Clang build (`-DCHUNK_OPENMP=ON -DCHUNK_SANITIZER=thread`), run with
`OMP_TOOL_LIBRARIES=/usr/lib/llvm-23/lib/libarcher.so` (Ubuntu's libomp does not find it alone, and
says nothing) and `TSAN_OPTIONS=ignore_noninstrumented_modules=1`. `ARCHER_OPTIONS=verbose=1` prints a line
when Archer is there: without that line, do not read the reports. `.github/archer_check.sh clang++-23`
checks it, and the nightly job `x86-openmp-tsan` runs the harnesses that way.

The harnesses run at 1, 4 or 8 threads: on a big machine the library takes paths that such a
run hardly ever reaches -- a compression `start()` giving up past its yield budget, writes
deferred past the writer's wait, the per-rank tables beyond 64 ranks. Configure with
`-DCHUNK_VALIDATION_STRESS=ON` for the `stress` tests, which `ctest` does not have otherwise:
every harness registered with thread counts also runs at each count of
`CHUNK_VALIDATION_STRESS_THREADS` (`32;64` by default), and at 8 threads with one write in 5
deferred and one `start()` in 3 given up (`CHUNK_TEST_FORCE_DEFER_EVERY`,
`CHUNK_TEST_START_GIVEUP_EVERY`; the harness prints how often each fired). `ctest -L stress`
runs them.

Before a release, on a whole node of each architecture -- a Grace node (72 cores) and a Turin
node -- in a check build (`CHUNK_CHECK_OPTIM` or Debug, OpenMP):

```shell
cmake -B build-stress -DCHUNK_OPENMP=ON -DCHUNK_CHECK_OPTIM=ON -DCHUNK_VALIDATION_STRESS=ON \
      -DCHUNK_VALIDATION_STRESS_THREADS="8;<the node's cores>"
cmake --build build-stress -j && ctest --test-dir build-stress -L "validation|stress"
python/multi_launch_stress.py --builds <that build> --regen-ref --runs 500 --max_threads <the node's cores>
```

What to run, depending on what the change touches:

| change | run at least |
|---|---|
| write engine, Dekker handshake, compression manager, deferred writes | `deferred_path_validation`, `read_reclaim_validation` (also with `CHUNK_TEST_READ_DELAY_EVERY`, and under ASan in a std-alloc build), the TSan builds, `multi_launch_stress.py` |
| compression marking, the passes | `mark_path_validation`, `compress_roundtrip_validation`, the benchmark in check mode |
| allocators, reuse lists, slabs | `pool_accounting_validation`, `slab_geometry_validation`, `blk_allocator_validation`, the ledger build (`--with-ledger`), ASan in a std-alloc build |
| re-chunk, dynamic geometry | `rechunk_validation`, `dyn_geometry_validation`, the benchmark with `--force_rechunk <size> --force_rechunk_toggle` |
| range operations | `fill_range_mt_validation`, `fill_range_mt_zero_and_zero_or_value_validation`, `range_counters_validation`, `transform_ranges_validation` |
| thread ranks, regions | `thread_growth_validation`, `nested_region_validation` |
| container interface | `iterator_validation`, `swap_move_validation`, `differential_validation`, `stale_proxy_validation`, `open_types_validation`, `index64_validation` |
| documentation | `check_docs` |

The source checks run with the others (`ctest -R check_`):

| test | rule |
|---|---|
| `check_includes` | every `#include` says why it is there; system and project headers are not mixed in one block |
| `check_int64` | no `long` in `chunk/` and `fast_allocators/`, whose size depends on the platform: `std::int64_t`, or a `long: <why>` comment naming the interface that imposes it. The CI also runs `scripts/check_int64.py --compile <build directory>`, which compiles the library and the harnesses as where `std::int64_t` is `long long` (Windows, macOS): a mix of the two types, which Linux accepts, fails there |
| `check_naming` | the naming convention of section 3, as far as a line shows it: snake_case constants, enumerators, functions and variables, PascalCase types, aliases and template parameters, no reserved `__` name |
| `check_inline_bodies` | no member function body longer than 5 lines inside a class of `chunk/` or `fast_allocators/`: the body is in the header's `<header>_inline.h` companion; a header without one may keep one or two such bodies |
| `check_headers` | every C++ file opens with the Apache license header (years up to date) and carries no IDE `Created by` stamp; scripts and build files (`.py`, `.sh`, `.cmake`, `CMakeLists.txt`) carry `# Copyright ... CEA` and `# SPDX-License-Identifier: Apache-2.0`; the vendored headers, their upstream SPDX line; `scripts/check_headers.py --fix` repairs |
| `check_raw_reads` | every raw read of a chunk buffer in the library says why it is safe |
| `check_tracked` | every file the sources name (a quoted `#include`, a relative Python import, a CMake source or harness, a Markdown link) is tracked by git, not only present on disk |
| `check_public_api` | the public headers and names are those `scripts/public_api.txt` lists, and `docs/api.md` names them all: fails when one is added, moved, removed or renamed |
| `check_format` | every C++ file of `chunk/`, `fast_allocators/` and `examples/` is as clang-format 23 leaves it (`scripts/check_format.py --fix` rewrites them); registered only when CMake finds that version |
| `check_doxygen` | the Doxygen documentation builds without a warning; registered only when CMake finds Doxygen, skipped before 1.9.8 |
| `check_docs` | links, code names cited in the documents, English/French pairs, no history markers in comments, the files cited in comments exist |

## 3. Code rules

- **C++20.** The `cpp23` branch carries the same code with C++23 required. The `cpp26` branch
  tries out C++26 (reflection, contracts, perhaps modules) and uses only what GCC 16
  implements: it is built and tested with GCC 16 alone.
- **English** for code, comments and commit messages.
- **No fixup commit is pushed.** A `fixup!`, `squash!` or `amend!` commit is squashed into its
  target before the push (`git rebase -i --autosquash origin/<branch>`): once published it can
  only stay. The CI refuses a push that brings one.
- **clang-format** with the repository's `.clang-format`, on the whole file: `check_format` wants every
  file as clang-format 23 leaves it.
- **Names.** One convention, the standard library's for what it names and PascalCase for the
  types:

  | what | case | example |
  |---|---|---|
  | functions, methods, variables, parameters, namespaces | snake_case | `get_chunk_list`, `array_id` |
  | private and protected data members | snake_case ending in `_` | `chunk_list_`, `elem_offset_` |
  | constants (`constexpr`) and enumerators | snake_case | `const_buffer_size`, `ev_flush_begin` |
  | classes, structs, concepts, type aliases, template parameters | PascalCase | `zero_any::Array`, `AllocT`, `ChunkT` |
  | macros | UPPER_CASE | `CHUNK_SIZE` |

  UPPER_CASE is for macros only: a constant or an enumerator spelled like one reads as one, and
  may collide with one. The standard library's shapes keep their spelling: the member types of its
  protocols (`value_type`, `size_type`, ...; our own member types are PascalCase, `ChunkType`),
  the traits and tags (`is_cplx`, `rebind`). So do the public `md::` types of `chunk/mdspan.h`
  and `chunk/mdspan_tile_ops.h`, spelt as `std::mdspan` spells its own (`layout_tiled`,
  `accessor`, `constant_boundary`): a view written against `std::mdspan` reads the same with them
  (`STD_STYLE_API` in `scripts/check_naming.py`); their `detail::` helpers are PascalCase. Inside a snake_case name the variant is `zero_any`, as in the file names (`zero_any_array.h`).
  Globals take a `g_` prefix; no name starts with `__` (reserved). A public name
  that changes keeps its former spelling as a `[[deprecated]]` alias for as long as the
  versioning policy of [CHANGELOG.md](../CHANGELOG.md) says.
  `check_naming` enforces what a line shows; clang-tidy's `readability-identifier-naming`
  checks the rest (the member suffix, the parameters) with `scripts/clang_tidy_naming.yaml`.
- **The public interface is frozen.** `scripts/public_api.txt` lists the public headers and
  names; `check_public_api` fails when one is added, moved, removed or renamed. A change there
  is an interface change: update the list and record it in CHANGELOG.md (versioning policy).
  A new header that a program does not include goes under `internal/`.
- **Long bodies go to the `<header>_inline.h` companion.** A member function whose body exceeds 5
  lines is declared in the class and defined in `internal/<header>_inline.h`, included at the
  end of the header; the Doxygen comment stays on the declaration. Accessors of a few lines
  stay in the class. `check_inline_bodies` enforces it;
  `scripts/check_inline_bodies.py --apply` moves what it lists (then clang-format the files).
- **No preprocessor where `if constexpr` works.** The rules that decide which `#ifdef` can go,
  and the ones that must stay, are written at the top of `examples/shrink_bench/bench_config.h`.
- **Comments state the rule, not the story.** Write why the code is the way it is, and what
  breaks if it changes. Do not write how the bug was found, which version had it, run counts,
  dates or ticket names: that belongs in the commit message. `check_docs` rejects the usual
  markers (`fwNN`, `SEGV hunt`, `BUG FIX`, `FIX (`, a date like `Sept '26` or `2026-09-14`), in
  the C++ sources, the scripts and the CMake files.
- **Doxygen** (`@brief`, `@param`, `@return`, `@warning`) on everything a user calls: the
  classes and functions of [api.md](api.md). `cmake --build build --target doc` must stay
  free of warnings (`ctest -R check_doxygen` when Doxygen is installed).
- **Lock-free code**: follow the rules of [synchronisation_dekker.md](synchronisation_dekker.md)
  §6, and write the ordering argument next to every atomic that needs one.
  When the change touches a handshake, run `formal/run_genmc.sh` too
  ([formal_models.md](formal_models.md)).

## 4. Performance claims

A change made for speed or memory comes with a measurement taken the way
[performance_measurement.md](performance_measurement.md) describes: memory with the exact
counter, time on the same binary, the modes alternated, at least three rounds, and only a gap
well above the noise (10% on the 64-thread dynamic benchmarks) is a result.

## 5. Documentation and changelog

- A user-visible change updates the documents it touches, **in both languages**. English is the
  reference; the French version follows. `check_docs` fails when the two drift apart in
  structure.
- Add an entry under _Unreleased_ in `CHANGELOG.md` (Added, Changed, Deprecated, Removed,
  Fixed). The versioning policy at the top of that file says which number the next release
  bumps.
- A new environment variable, macro or CMake option goes into
  [environment_variables.md](environment_variables.md) if a user of the library has to set it,
  into [developer_settings.md](developer_settings.md) otherwise. A switch that keeps an old
  behaviour for an A/B comparison gets its removal date there when it is added.
