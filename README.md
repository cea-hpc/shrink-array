# shrink-array: your `std::vector`, minus the repeated values

> Version française : [README_fr.md](README_fr.md).

[![CI](https://github.com/cea-hpc/shrink-array/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![C++26](https://img.shields.io/badge/C%2B%2B-26-00599C.svg)](docs/getting_started.md)
[![Spack](https://img.shields.io/badge/Spack-package-0f6cbd.svg)](docs/getting_started.md)
[![Checked with GenMC](https://img.shields.io/badge/checked%20with-GenMC-8a2be2.svg)](docs/formal_models.md)

**shrink-array** gives C++ HPC codes arrays that read and write like a `std::vector` -- same
`[]`, same loops, same OpenMP threads (or `std::thread`s, TBB) -- but stop paying for the parts that hold the same value.
On the reference benchmark, a billion-element workload that needs **125.9 GB** with
`std::vector` ends in **6 to 7.3 GB** with `zero_any`, the variant that compresses most: up to 20
times less memory ([in numbers](#in-numbers)), with no change to the loops.

- **Drop-in**: `a[i] = v`, `a[i] += x`, `resize`, `push_back`, range-for. No new indexing, no
  rebuild step, no loss: an element reads back the bits written, `-0.0` and NaN payloads
  included (a structure of your own keeps the sign of a zero member with one line,
  [`CHUNK_VALUE_IDENTITY`](docs/getting_started.md)).
- **Compresses while the program runs**: a chunk that becomes uniform gives its buffer back;
  one that is written again gets a new one.
- **Any repeated value**, not only zero (`zero_any`), for any trivially copyable type: `double`,
  `std::complex`, your own structures.
- **Built for many threads**: no lock on the write path, arrays of 10⁹ elements, a few hundred
  threads -- OpenMP's, or the program's own `std::thread`s and TBB tasks with the std backend
  (`CHUNK_THREADS=std`, no OpenMP needed). C++26 (GCC 16), Linux, CMake, Spack.

*The project is `shrink-array` (repository, Spack package); the C++ namespace and the CMake
package are `shrink_array` (`find_package(shrink_array)`, targets `shrink_array::…`).*

## At a glance

The loops of a code written for `std::vector` stay as they are; only the array type changes:

```diff
-#include <vector>
+#include "chunk/zero_any_array.h"

-std::vector<double> a(n);
+shrink_array::zero_any::Array<double> a(n);

 #pragma omp parallel for
 for (int i = 0; i < n; ++i)
     a[i] = field(i);
```

(The bare `#pragma omp parallel for` needs an OMPT build, or, with GCC's `libgomp`, a library built with
`CHUNK_PHASES=auto` or `between`; otherwise open the region with `parallel_phase()`, see [A first program, parallel and multi-threaded](#a-first-program-parallel-and-multi-threaded).)

![Process memory of the reference benchmark: std::vector 125.9 GB, zero 40.2 GB, zero_or_value 17.3 GB, zero_any 7.26 GB](docs/images/memory_bench.png)

*Reference benchmark ([`shrink_bench`](examples/shrink_bench)): about 10⁹ elements of a dozen
types, static chunks of 256, whole-process memory at the end. The price is access time, see
[In numbers](#in-numbers).*

## A first program, parallel and multi-threaded

```cpp
#include <cstdio>
#include "chunk/zero_any_array.h"   // shrink_array::zero_any::Array
#include "chunk/phases.h"     // parallel_phase
#include "chunk/runtime.h"     // Runtime::init, release_chunk_pools, Runtime::shutdown

namespace sa = shrink_array;

int main()
{
    sa::Runtime::init(true);       // optional: the first array runs it otherwise
    {
        const int                n = 1 << 24;
        sa::zero_any::Array<double> a(n);        // every element 0.0, no buffer yet

        // parallel_phase opens the `omp parallel` region and runs the lambda in it, on every
        // thread; the `omp for` shares the loop over that team (see below)
        sa::parallel_phase([&] {
#pragma omp for
            for (int i = 0; i < n / 2; ++i)
                a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;   // the 3.5 run compresses
        });

        a.shrink_to_fit();                    // fold the chunks that became constant
        std::printf("chunks holding a buffer: %.1f %%\n", a.stats());
    }                                         // the array releases its chunks here
    sa::release_chunk_pools();                // optional: give the pools back before the end
    sa::Runtime::shutdown();
}
```

`parallel_phase()` takes the body of the parallel region as a lambda. The `#pragma omp
parallel` is inside it, so the `#pragma omp for` of the lambda is an orphaned worksharing
directive: it binds to the team `parallel_phase()` opened. Around the region it also marks
the phase boundaries the library defers its work to (the writes queued on compressed chunks,
the compression of the chunks that became uniform). The example needs no OMPT: by default
`parallel_phase()` makes those calls itself, and in an OMPT build (`CHUNK_OPT_OMPT`) the
OpenMP runtime makes them and `parallel_phase()` is a plain parallel region. Written by hand,
without OMPT, it is:

```cpp
#pragma omp parallel
{
    sa::begin_parallel_phase();      // every thread, before its first write
#pragma omp for
    for (int i = 0; i < n / 2; ++i)
        a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
}
sa::finalize_parallel_phase();       // outside the region: flush the queued writes, compress
```

The `#pragma omp for` shares the loop in an OpenMP build only; in a serial build the lambda runs
once. With the std backend (`CHUNK_THREADS=std`, no OpenMP) the lambda runs on every rank of
the library's team and the pragma is gone: every rank would run the whole loop and write every
element at the same time as the others. Share the loop with the team itself, which every
backend splits (an `omp for` under OpenMP):

```cpp
sa::parallel_phase([&] {
    sa::pmp::current_team().for_static(0, n / 2, [&](int i) {
        a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
    });
});
```

**Parallel multi-threaded loops with OMPT: no library calls around them.** In an OMPT build (Clang, oneAPI: the
library carries an OMPT tool, `CHUNK_OPT_OMPT`), the OpenMP runtime tells the library where
each region begins and ends, so the loop is written as for a `std::vector` -- the same
function fills both:

```cpp
template <typename Array>
void fill(Array& t, int n)
{
#pragma omp parallel for
    for (int i = 0; i < n / 2; ++i)
        t[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
}

std::vector<double>      v(n);
sa::zero_any::Array<double> a(n);
fill(v, n);                          // the reference
fill(a, n);                          // the same loop: no parallel_phase(), no phase calls
```

[examples/getting_started/getting_started_ompt.cpp](examples/getting_started/getting_started_ompt.cpp)
is that program, which then compares the two arrays element by element. It runs with
**Clang or oneAPI** (OMPT), and with **GCC** if the library is built with `CHUNK_PHASES=auto`:
libgomp has no OMPT, so the library then puts itself in front of libgomp's entry points, which carries
[some risks](docs/getting_started.md#gcc-as-with-ompt). Against any other OpenMP build it does not compile: the
phases would never be marked.

**With TBB: `shrink_array::tbb::parallel_for`.** Built with the std backend
(`-DCHUNK_THREADS=std`, Spack `threads=std`), the library takes writes from TBB's threads.
`chunk/tbb_adaptor.h` is `oneapi::tbb::parallel_for` with the same arguments and the phase
marked for you: `begin_parallel_phase()` before every piece a thread runs,
`finalize_parallel_phase()` once every task is done (also when the body throws):

```cpp
#include <oneapi/tbb/blocked_range.h>
#include "chunk/tbb_adaptor.h"       // shrink_array::tbb::parallel_for

const long                  n = 1L << 24;
sa::zero_any::Array<double> a(n);

sa::tbb::parallel_for(oneapi::tbb::blocked_range<long>(0, n / 2),
                      [&](const oneapi::tbb::blocked_range<long>& r) {
                          for (long i = r.begin(); i != r.end(); ++i)
                              a[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
                      });
sa::tbb::parallel_for(n / 2, n, [&](long i) { a[i] = 2.0; });   // the index form

a.shrink_to_fit();                   // the phase is closed: a serial point
```

Partitioners and `task_arena`s work as with TBB itself; an arena of more threads than both 256
and the core count needs `CHUNK_THREAD_CAPACITY`. A `oneapi::tbb::parallel_for` nested in the body
takes `sa::tbb::phase_body(inner)`. The header comes with the library, which does not depend on TBB:
the program links it.

```cmake
find_package(shrink_array 0.5 REQUIRED)
find_package(TBB REQUIRED)
target_link_libraries(my_app PRIVATE shrink_array::zero_any TBB::tbb)
```

An OpenMP build refuses the adaptor at compile time: OpenMP numbers only its own threads.
`std::thread`s and thread pools of your own:
[docs/getting_started.md](docs/getting_started.md#5-threads-the-rules).

Link it with `shrink_array::zero_any` (see [Install](#install)). The complete version, which checks
what it reads back, is [examples/getting_started](examples/getting_started/getting_started.cpp);
[docs/getting_started.md](docs/getting_started.md) walks through it, then through the rules
below.

## How it works

```mermaid
flowchart LR
    subgraph arr["one zero_any::Array, cut into chunks"]
        c0["chunk 0<br/>varied values<br/>own buffer"]
        c1["chunk 1<br/>all 3.5"]
        c2["chunk 2<br/>all 3.5"]
        c3["chunk 3<br/>all 0.0"]
        c4["chunk 4<br/>varied values<br/>own buffer"]
    end
    k35[("shared buffer<br/>of 3.5")]
    k0[("shared buffer<br/>of 0.0")]
    c1 --> k35
    c2 --> k35
    c3 --> k0
```

An array is cut into **chunks** of `S` consecutive elements (`S` a power of two or a multiple
of 64). A chunk whose elements all hold one constant keeps no buffer: it points to a shared
buffer of that constant and costs a few bytes of metadata. Three variants decide which
constants count:

| variant | class | a chunk is compressed when all its elements equal… |
|---|---|---|
| `zero` | `zero::Array<T>` | `T{}` (zero) only |
| `zero_or_value` | `zero_or_value::Array<T>` | `T{}`, or **one** second value per array, declared with `set_second_value()` |
| `zero_any` | `zero_any::Array<T>` | `T{}`, or **any** value, chunk by chunk, with nothing to declare -- **start here** |

The variant and the chunk size (256, 1024, or dynamic and adaptive: `_dyn`) are chosen by the
library you link: `shrink_array::zero_any_256`, `shrink_array::zero_any_dyn`, ...
[docs/variants.md](docs/variants.md) says what each one costs;
[docs/algo_zero_or_value.md](docs/algo_zero_or_value.md) how reads, writes and compression run side by side.

**Integers that repeat with a shift: `pattern::Array`.** A mesh connectivity is never uniform,
yet cell `c + 1` holds the node numbers of cell `c` plus one. `pattern::Array<T>`, for integer
types, comes with the `zero_any` libraries: it does everything `zero_any::Array` does, and also
compresses such a chunk to a **motif plus an offset**. Element `j` reads `motif[j] + offset`;
the motif is shared by every chunk of that shape, and the offset sits in the chunk's metadata:

```cpp
#include "chunk/pattern_array.h"   // shrink_array::pattern::Array

const int nx = 4096, ny = 1024;           // nx x ny quad cells, (nx + 1) x (ny + 1) nodes
sa::pattern::Array<int> conn(4 * nx * ny);   // the 4 nodes of each cell, cell after cell

for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
        const int c = j * nx + i;             // the cell
        const int n = j * (nx + 1) + i;       // its first node
        conn[4 * c + 0] = n;
        conn[4 * c + 1] = n + 1;
        conn[4 * c + 2] = n + nx + 2;
        conn[4 * c + 3] = n + nx + 1;
    }
conn.shrink_to_fit();

std::printf("chunks holding a buffer: %.1f %%\n", conn.stats());   // 0.0 %: one motif for 16.8 M ints
```

With chunks of 256 elements (64 cells, `nx` a multiple of 64), every chunk is the same motif
with an offset of its own: one motif is registered for the whole array, and every chunk but one
keeps no buffer (a motif is admitted the second time it is seen, by another chunk). A chunk is
examined when its first or last element is written, so a connectivity filled in order
compresses as it is written; a write into a motif chunk gives it a buffer again.
[docs/algo_pattern.md](docs/algo_pattern.md) explains the motif registry, the compression and
the reads.

**Lock-free, and checked rather than only tested.** Reading or writing an element takes no
lock; only rare steps do, such as registering a constant seen for the first time. Writers, the
compression pass that takes a chunk's buffer back, the flush of deferred writes and the readers
coordinate through atomics and fences only: Dekker-style handshakes
([docs/synchronisation_dekker.md](docs/synchronisation_dekker.md)). That is where the scaling
comes from, and it is also where most of the library's complexity lies. Each handshake is correct
only with the exact memory order of a handful of loads and stores. On a weakly ordered processor
such as Grace, a wrong one shows up as a lost write or a use-after-free once in thousands of runs,
and the library's history has several of those. Tests alone cannot settle that.

The three handshakes -- element writers against the
compression pass, the pass against the deferred-write flush, pure readers against buffer
reclamation -- are model-checked: reduced models of them ([formal/](formal/)) are explored
exhaustively by [GenMC](https://github.com/MPI-SWS/genmc) under the C11 memory model (RC11 and
IMM), with no lost write, no use-after-free, no data race and no unbounded wait, and the models
refuse every faulty variant fed to them, past bugs of the library included. The optimistic reads,
the default, rest on an ordering that C++ does not guarantee and the processors do: their model
is checked under ARMv8 and TSO (x86), and is not correct under C11 alone. The `membarrier()` shape
rests on the argument of [docs/synchronisation_dekker.md](docs/synchronisation_dekker.md)
section 4.2; everything else is the checker's ([docs/formal_models.md](docs/formal_models.md)).
What that covers, precisely: every execution the memory model allows, for small configurations
(up to 5 writers or 3 readers, one chunk, one or two passes). It is not a proof for any number of
threads, and a model is a hand-written reduction of the source, kept honest by the mutations it
must refuse.

## In numbers

`shrink_bench` ([examples/shrink_bench](examples/shrink_bench), `--mode perf`): arrays of about
10⁹ elements of a dozen types, mostly zero or a few repeated values, rewritten piece by piece
over 2,000 iterations. Whole-process memory at the end, on Grace, 64 threads, September 2026
([how it is measured](docs/performance_measurement.md)):

| | static chunks of 256 (`_256`) | dynamic chunks (`_dyn`) |
|---|---|---|
| `zero_any` | **7.26 GB** | **6.0 GB** |
| `zero_or_value` | 17.3 GB | 16.3 GB |
| `zero` | 40.2 GB | 40.3 GB |
| `std::vector` | 125.9 GB | — |

To run it again (here `zero_any`, static chunks):

```shell
OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores shrink_bench_omp_zero_any_256 --mode perf --no_io
```

To size a node, look at the peak, not at the end: a `_dyn` run starts with small chunks and comes
down as they grow (`zero_any`: 11.6 GB after its initialisation, 6.0 GB at the end). The peaks of
the static builds, measured on Turin, are in
[performance_measurement.md](docs/performance_measurement.md), section 2.6.

The price is access time. In loops that do nothing but access (the worst case,
[examples/access_cost](examples/access_cost)), a read costs about 1.9 times a vector's, a
rewrite 7 to 16 times depending on the variant; in a real code the computation around the
accesses absorbs part of it. These ratios are an order of magnitude: they date from before 0.4.1,
which made the reads faster, and their machine was not recorded. `python3 python/access_cost.py
--build <build dir>` gives those of yours.

Thread scaling, at three times the size (`--multiply 3`, 3·10⁹ elements: the 64-bit index
builds `shrink_bench_*_int64_*`), clang/libomp, Grace (288 cores), compute time relative to 1
thread ([python/thread_speedup.py](python/thread_speedup.py)): every variant follows the ideal line
up to 16 threads (a speedup of 14 there, 26 to 28 at 32), reaches 48 to 70 at 128 threads and
stays between 43 and 66 up to 288, where `std::vector` drops to about 26.

![OpenMP speedup of the int64 builds on Grace, omp-llvm, --multiply 3](docs/images/speedup_grace_omp-llvm_int64_x3.png)

The same int64 builds at `--multiply 3` on x86, AMD EPYC 9845 (Turin, 2 sockets × 160 cores),
Intel oneAPI with OpenMP: every variant stays close to the ideal line up to 16 threads (13 to 16
there), reaches 60 to 89 at 128 threads and keeps rising up to 320, to 80 to 109 (154 for
`zero` at size 1024), while `std::vector` peaks near 50 at 128 threads and drops to about 36
at 320.

![OpenMP speedup of the int64 builds on AMD EPYC 9845 (Turin, 2 × 160 cores), omp-oneapi, --multiply 3](docs/images/speedup_turin_omp-oneapi_int64_x3.png)

On x86, AMD EPYC 7763 (Milan, 2 sockets × 64 cores), Intel oneAPI with the std::thread backend
(`CHUNK_THREADS=std`), at the reference size (`--multiply 1`): every variant stays close to
the ideal line up to 16 threads (12 to 15 there) and reaches 29 to 46 at 128, while
`std::vector`, below them from 4 threads on, peaks near 23 at 64 threads and drops to
about 17 at 128.

![Speedup of the std::thread backend on AMD EPYC 7763 (Milan, 2 × 64 cores), std-oneapi, --multiply 1](docs/images/speedup_milan_std-oneapi_x1.png)

The same build with the bench's loops as TBB tasks (`shrink_bench_tbb_*`, linear scale): the
arrays are written from TBB's threads, as a TBB program would write them through
`shrink_array::tbb::parallel_for`. The variants follow the ideal line up to 16 threads, reach
19 to 26 at 32 and 28 to 52 at 128 (the static sizes 256 and 1024 at 40 to 52, `_dyn` at 28
to 37), while `std::vector` peaks near 22 at 64 threads and drops to about 12 at 128.

![Speedup of the TBB bench on AMD EPYC 7763 (Milan, 2 × 64 cores), std-oneapi](docs/images/speedup_milan_std-oneapi_tbb.png)

**A fair baseline.** The `std::vector` of these runs (`shrink_bench_<backend>_vector_*`) is a real
`std::vector` whose zeroing is parallel
([examples/common/baseline_vector.h](examples/common/baseline_vector.h)). A plain
`std::vector<T> v(n)` value-initialises its `n` elements on the one thread that constructs it:
the creation is serial, and on a multi-socket node every page lands on that thread's NUMA node
(first touch), so every parallel loop afterwards reads remote memory. The chunked arrays
allocate nothing at creation and pay neither cost. Against an unmodified `std::vector`, the
OpenMP runs of `shrink_bench` would come out faster than the vector over runs of a few thousand
iterations, for a reason that has nothing to do with compression. The baseline therefore
allocates without writing and zeroes its elements in a parallel loop with the bench's static
schedule, each page first touched by the thread that works on it; its elements read `T{}`
exactly as a `std::vector`'s do. Only who writes the zeros changes.

**Use it** on data that is mostly zero or made of runs of a few values: sparse fields, material
masks, multi-material quantities, flags. **Don't** use it on data where every chunk holds varied
values: there it costs a little more memory than a `std::vector`, and is slower. Sparse
formats, hash tables, zfp / Blosc2 or OpenVDB may fit better:
[docs/alternatives.md](docs/alternatives.md) compares them.

## Install

Requirements: **Linux** (x86-64 or aarch64), a **C++26** compiler -- on this `cpp26` branch,
**GCC 16 only** (no other compiler has C++26 static reflection and contracts yet) --,
**CMake 3.20**, and optionally **OpenMP**.
The benchmark, built by default with the examples, needs the **bzip2** headers (`libbz2-dev`,
`bzip2-devel`); `-DSHRINK_ARRAY_BUILD_EXAMPLES=OFF` builds the libraries alone, without them.

With `-DCHUNK_MODULES=ON` (experimental, off by default) the `shrink_array` module
(`import shrink_array;`) is built too, through `import std`: **GCC 16**, **CMake 4.2 or 4.3** and the
**Ninja** generator (`-G Ninja`).

```shell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCHUNK_OPENMP=ON -DCMAKE_INSTALL_PREFIX=$HOME/opt/shrink-array
cmake --build build
ctest --test-dir build          # examples, benchmark, protocol models, source checks
cmake --install build
```

The [validation harnesses](examples/validation) are not in that build: they run in a build with the
library's internal checks, slower, in a directory of its own:

```shell
cmake -S . -B build-check -DCHUNK_CHECK_OPTIM=ON -DCHUNK_OPENMP=ON -DCHUNK_STATIC_SIZES=256
cmake --build build-check --target check      # builds them, then runs them
```

A build of the repository itself is tuned for the machine that compiles it (`-march=native`): on an
older processor it stops with an illegal instruction. To install for other machines, a cluster's
compute nodes for example, add `-DCHUNK_NATIVE_TUNING=OFF`, with your own `-march=` in
`CMAKE_CXX_FLAGS` if you want one. The optimised builds are at `-O3 -g1 -DNDEBUG`, unless you give
`CMAKE_CXX_FLAGS_RELEASE` (or that of another build type): yours are then used as they are.

Then, in your project:

```cmake
find_package(shrink_array 0.5 REQUIRED)            # -DCMAKE_PREFIX_PATH=<install prefix>
target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

`add_subdirectory(shrink-array)` works too, and so does `FetchContent`, with nothing to
install (libraries only, your build type and flags untouched):

```cmake
include(FetchContent)
FetchContent_Declare(shrink_array
  GIT_REPOSITORY https://github.com/cea-hpc/shrink-array.git
  GIT_TAG        main)                 # or a commit, to pin the version
set(CHUNK_OPENMP ON)                            # build the OpenMP libraries
FetchContent_MakeAvailable(shrink_array)

target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

With CMake 3.28 or later, add `EXCLUDE_FROM_ALL` to `FetchContent_Declare`: only the libraries
you link are built, and your own `cmake --install` installs nothing of shrink-array.
[`examples/fetch_content`](examples/fetch_content/CMakeLists.txt) is such a project, built by
the CI.

With Spack, the recipe is in the repository:

```shell
spack repo add <clone>/spack/spack_repo/shrink_array
spack install shrink-array threads=openmp sizes=256,1024 %gcc@15   # threads=std: written from std::threads or TBB
```

The CMake options (`CHUNK_OPENMP`, `CHUNK_THREADS`, `CHUNK_STATIC_SIZES`, `CHUNK_VARIANTS`, `CHUNK_BUILD_DYN`,
`CHUNK_PHASES`, `CHUNK_STD_ALLOC`...) and the environment variables:
[docs/environment_variables.md](docs/environment_variables.md).

## Good to know

- **`T v = a[i];`, not `auto`**: the non-const `[]` returns a write proxy, not a `T&`; pass
  `double(a[i])` to `printf`, `std::format` or `std::max`.
- **Threads**: different elements need no synchronisation, even in the same chunk; anything that
  rebuilds the storage (`resize`, `shrink_to_fit`, `assign`, a re-chunk) is a sequential point.
  Write the arrays from OpenMP threads, or, with the std backend (`CHUNK_THREADS=std`), from your
  own `std::thread`s or TBB tasks; more threads than both 256 and the core count need
  `CHUNK_THREAD_CAPACITY` set before the first array. With OpenMP but
  without OMPT (GCC's `libgomp`), open the regions with `parallel_phase()`, or, if they cannot be
  edited, build with `CHUNK_PHASES=auto` or `between`
  ([getting_started.md](docs/getting_started.md), section 5, compares the options).
- **One per process**: the library's state -- type registries, allocators, per-thread
  structures, the phase -- is the process's, shared by every part of the program that uses it:
  one top-level team writing arrays at a time (nested regions are fine), the shutdown calls made once
  at the end ([docs/getting_started.md](docs/getting_started.md), section 5).
- **Not there, by construction**: `data()` (a compressed chunk has no buffer), `T&` and mutable
  iterators, `insert` / `erase` in the middle.
- **Faster bulk writes**: `fill_range`, `copy_range` and their `_mt` versions decide once per
  chunk instead of once per element.
- **Messages**: warnings and errors, plus one line per re-chunk the advisor applies, on stderr,
  one line each (the default, `CHUNK_LOG=warn,rechunk=info`); `CHUNK_LOG=info` shows more,
  `CHUNK_LOG_FILE` writes them to a file, `shrink_array::logging::set_sink()` hands
  them to your own logger ([docs/api.md](docs/api.md), section 9).

Every call, by task: [docs/api.md](docs/api.md).

## In progress

Two development branches, not in a release yet, and what comes next:

- **`cpp23` -- C++23 and `mdspan`.** A multidimensional view on any array: `f[i, j]` goes
  through the same write proxy, and a tiled layout (16 x 16 tiles for 256-element chunks) makes
  a uniform 2D or 3D region compress regardless of its width. Needs GCC 14 or Clang 18, and
  for the views an `mdspan`: the standard library's (libstdc++ 16, libc++ 17) or kokkos/mdspan
  on the include path. Without either the views are compiled out and their tests skipped.
  [docs/mdspan.md](https://github.com/cea-hpc/shrink-array/blob/cpp23/docs/mdspan.md).

- **`cpp26` -- trying out C++26.** Started from `cpp23`, to measure what the new standard
  brings to the library: static reflection, contracts (`pre` / `post` / `contract_assert` on
  the containers' operations, their semantic set by `CHUNK_CONTRACTS`), perhaps modules. It
  compiles with **GCC 16 only**: no other compiler has C++26 reflection or contracts yet
  (Clang 23 has neither, and oneAPI, AOCC and NVHPC follow Clang or lag behind it); CMake
  refuses a compiler without contracts. `compile_all.sh` builds the gnu configurations only
  there (`CHUNK_CXX_STANDARD=26`, the branch's default). An experiment: the codes the library
  is meant for stay in C++20.

- **GPU -- coming soon.** A backend for NVIDIA and AMD GPUs is being designed: phases rather
  than handshakes, a device-side chunk format, a staged plan
  ([docs/gpu_design.md](docs/gpu_design.md)).

`develop` is merged into `cpp23` as it moves, and `cpp23` into `cpp26`; `cpp23` is also a
Spack version (`spack install shrink-array@cpp23`).

## Going further

| I want to… | read |
|---|---|
| install, link, write a first program, follow the threading rules | [docs/getting_started.md](docs/getting_started.md) |
| find a call | [docs/api.md](docs/api.md) |
| understand how it is built: parts, decisions, concurrency model | [docs/design.md](docs/design.md) |
| choose a variant | [docs/variants.md](docs/variants.md) |
| compare with sparse formats, compressors, sparse grids | [docs/alternatives.md](docs/alternatives.md) |
| understand reads, writes, in-flight compression, deferred writes | [docs/algo_zero_or_value.md](docs/algo_zero_or_value.md) |
| know why the write path needs no lock | [docs/synchronisation_dekker.md](docs/synchronisation_dekker.md) |
| check a handshake with a model checker | [docs/formal_models.md](docs/formal_models.md) |
| use dynamic chunk sizes | [docs/adaptive_rechunk.md](docs/adaptive_rechunk.md) |
| index an array in 2D or 3D (`mdspan`), in tiles that compress | [docs/mdspan.md](docs/mdspan.md) |
| compress a mesh connectivity (`pattern::Array`) | [docs/algo_pattern.md](docs/algo_pattern.md) |
| measure memory and time reliably | [docs/performance_measurement.md](docs/performance_measurement.md) |
| submit and follow runs on the cluster from a window | [docs/shrink_gui.md](docs/shrink_gui.md) |
| contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

Examples: [simple_array](examples/simple_array) (the same computation on a `std::vector` and on
an array), [multi_mat](examples/multi_mat) (multi-material fields, loops written once for both; `multi_mat_md`, the
same in 2D through `mdspan`),
[validation](examples/validation) (one harness per property, [run apart](#install)). Every document
exists in French ([docs/README.md](docs/README.md)); the changes from one version to the next:
[CHANGELOG.md](CHANGELOG.md).

## Status and contributing

shrink-array is at version 0.5.0: before 1.0, a minor release may change the interface
([versioning policy](CHANGELOG.md)). Every push runs the source checks, the GCC 14 builds
(OpenMP, serial and std threads with oneTBB), the validation harnesses, the std backend under
ThreadSanitizer, the OpenMP build on x86-64 and on AArch64, the models of the handshakes as native
programs, a project that consumes the library with `FetchContent`
([CI](.github/workflows/ci.yml)); every night, the
AArch64 builds too slow for a push -- the std backend under ThreadSanitizer, the `_dyn` build --
and, on x86-64, AddressSanitizer, UndefinedBehaviorSanitizer, Clang 23, the oldest compilers
supported (GCC 13, Clang 18) and the Spack recipe installed from the checkout
([nightly](.github/workflows/nightly.yml)). That is `develop`'s CI, and the nightly runs
on `develop`. On this branch, `cpp26`, a push runs the source checks and GCC 16 builds only:
OpenMP, serial at the run-time geometry ([CI](.github/workflows/ci.yml)) and the module
([modules](.github/workflows/modules.yml)). The CI also checks the models
under GenMC itself (`formal/run_genmc.sh`).

Trying it on your own data is the most useful feedback: if it saves memory in your code -- or
does not -- [open an issue](https://github.com/cea-hpc/shrink-array/issues) with the type, the
size and what the array holds. Bug reports and pull requests follow
[CONTRIBUTING.md](CONTRIBUTING.md). If the library is useful to you, a star on the repository
helps others find it.

## Citing

If shrink-array is part of work you publish, cite the repository and the release you used:
[CITATION.cff](CITATION.cff) has the reference, which GitHub shows under "Cite this
repository".

## License

Apache License 2.0, see [LICENSE](LICENSE). Copyright CEA.
