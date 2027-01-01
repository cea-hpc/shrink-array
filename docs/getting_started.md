# Getting started with shrink-array

> November 2026. This guide is about **using** the library. How it works inside is described
> in the design documents, indexed in [README.md](README.md). A French version of
> this guide is [getting_started_fr.md](getting_started_fr.md).

***

## 1. What it is

shrink-array provides arrays that behave like a `std::vector` and take less memory when
large parts of them hold the same value. An array is cut into **chunks** of `S` consecutive
elements (`S` a power of two or a multiple of 64, 256 by default). A chunk whose elements all hold one constant
keeps no buffer of its own. It points to a shared buffer of that constant and costs only a
few bytes of metadata. Writing another value into it gives it a buffer again. While the
program runs, chunks that have become uniform are compressed again, and their buffers go
back to the allocator.

It pays off on data that is mostly zero, or mostly made of runs of a few values: sparse
fields, material masks, multi-material quantities, flags. It does not on data where every
chunk holds varied values. There it costs a little more memory than a `std::vector`, and
every access is slower.

Three variants, chosen when you link:

| variant | class | a chunk is compressed when all its elements equal… |
|---|---|---|
| `zero` | `zero::Array<T>` | `T{}` (zero) only |
| `zero_or_value` | `zero_or_value::Array<T>` | `T{}`, or **one** second value per array, declared with `set_second_value()` |
| `zero_any` | `zero_any::Array<T>` | `T{}`, or **any** value, chunk by chunk, with nothing to declare |

`zero_any` compresses the most and is the one to try first. `zero_or_value` has lighter metadata when
the data has a single dominant non-zero value, and `zero` is the simplest when only zeros
matter. [variants.md](variants.md) compares them on a real workload.

## 2. Install

With Spack, the recipe is in the repository: see [the README](../README.md#install)
(`spack install shrink-array`). From the sources, with a C++26 compiler (this `cpp26` branch:
**GCC 16 only**: no other compiler has C++26 static reflection and contracts yet. `develop`
stays in C++20, from GCC 13; the `cpp23` branch needs GCC 14 or Clang 18) and CMake ≥ 3.20 (and the bzip2 headers,
`libbz2-dev` or `bzip2-devel`, for the benchmark, unless `-DSHRINK_ARRAY_BUILD_EXAMPLES=OFF`):

```sh
cmake -S shrink-array -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCHUNK_OPENMP=ON \
      -DCMAKE_INSTALL_PREFIX=$HOME/opt/shrink-array
cmake --build build
cmake --install build
```

The options that matter to a user:

| option | default | effect |
|---|---|---|
| `CHUNK_OPENMP` | `OFF` | build with OpenMP. A program that uses the arrays from OpenMP regions needs a library built with it |
| `CHUNK_THREADS` | empty | threading backend of the library: `openmp`, `std` (`std::jthread` workers of its own, no OpenMP) or `serial`; empty: `openmp` with `CHUNK_OPENMP=ON`, `serial` otherwise. Set, it sets `CHUNK_OPENMP` to match |
| `CHUNK_STATIC_SIZES` | `auto` | the compile-time chunk sizes built, one library per size and variant; `auto`: `256;1024`, but `256` alone in a Debug or sanitizer build of this project (not of a project that includes it) |
| `CHUNK_BUILD_DYN` | `ON` | also build the libraries whose chunk size is chosen at run time, and can change (`_dyn`) |
| `CHUNK_VARIANTS` | `zero;zero_or_value;zero_any` | the variants built |
| `CHUNK_PHASES` | `manual` | who marks the phases of the OpenMP regions, and when the library compresses: `manual`, `auto` or `between` (§5) |
| `CHUNK_NATIVE_TUNING` | `ON` | tune for the machine that compiles (`-march=native`). `OFF` to install for other processors: your own flags apply. `OFF` by default in a project that includes this one |
| `CHUNK_STD_ALLOC` | `OFF` | allocate the chunk buffers with the standard allocator instead of the bundled `fast_allocators` (useful under AddressSanitizer) |

The first build compiles the examples and the benchmark too, which takes a while. To build
only the libraries, configure with `-DSHRINK_ARRAY_BUILD_EXAMPLES=OFF`, or give
`cmake --build` their targets (`--target chunk_zero_any_256 ...`) before `cmake --install`. Pulled
into another project with `add_subdirectory` or `FetchContent`, it builds only the libraries.

With Clang or oneAPI, an OpenMP build also uses the runtime's **OMPT** interface, which spares
your program the phase calls of §5. The configure step checks that the OpenMP runtime loads the
library's tool, which the executable carries; a runtime that does not (Ubuntu 24.04's
`libomp5-18`) gets a library built without it, as with GCC, and a CMake warning says so.

## 3. Link it from CMake

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES CXX)

find_package(shrink_array 0.5 REQUIRED)        # -DCMAKE_PREFIX_PATH=<install prefix>

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

A library built with `-DCHUNK_MODULES=ON` (experimental: CMake 4.2 or 4.3, the Ninja generator, GCC 16)
also installs the `shrink_array` module: a program can then `import shrink_array;` instead of
including the headers. It links the variant's module, `shrink_array::zero_any_module` (one per
default-size variant library, installed with it), and is built with CMake 4.2 or 4.3 and `-G Ninja`:

```cmake
cmake_minimum_required(VERSION 3.20)
# import std: the experimental gate, before project() (this value is CMake 4.3's; CMake 4.2's is
# d0edc3af-4c50-42ea-a356-e2862fe7a444).
set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")
project(my_app LANGUAGES CXX)

find_package(shrink_array 0.3 REQUIRED)

add_executable(my_app main.cpp)
set_target_properties(my_app PROPERTIES CXX_SCAN_FOR_MODULES ON CXX_MODULE_STD ON)
target_compile_features(my_app PRIVATE cxx_std_23)
target_link_libraries(my_app PRIVATE shrink_array::zero_any_module)
```

Macros do not cross an import: a program that needs `CHUNK_LOG` still includes `chunk/log.h`.

The library you link **chooses the variant and the chunk size**. The headers are the same
for all of them, and the library brings the compile definitions that select its own
(`CHUNK_VARIANT_ZERO_ANY=1`, `CHUNK_SIZE=256` or `CHUNK_DYNAMIC`), together with C++26,
`-fopenmp` when it was built with OpenMP, and its dependencies. The other options it was built
with are in the installed `chunk/build_options.h`, which the headers read: a program compiles them
as the library did.

| target | variant | chunk size |
|---|---|---|
| `shrink_array::zero`, `shrink_array::zero_or_value`, `shrink_array::zero_any` | `zero`, `zero_or_value`, `zero_any` | the first of `CHUNK_STATIC_SIZES` (256) |
| `shrink_array::zero_any_1024`, … | | that compile-time size |
| `shrink_array::zero_any_dyn`, … | | chosen at run time, per array (can be changed with `rechunk_to()` or by the adaptive decider) |
| `shrink_array::vector` | none: the arrays are `std::vector` | — |

Link **one** variant library per program, and write **that variant's class**:
`zero_any::Array<T>` with `shrink_array::zero_any`. The class you write is what you get -- a program
naming `zero_any::Array` keeps it regardless of what it links -- and an array of a variant other than the
library's is not supported: depending on the calls, it does not compile or it crashes.
To let the link choose, write the arrays through an alias for the variant the library
defines (`examples/shrink_bench` and `examples/simple_array` do so):

```cpp
#include <type_traits>
#include <vector>
#include "chunk/zero_array.h"
#include "chunk/zero_or_value_array.h"
#include "chunk/zero_any_array.h"
#include "chunk/config.h"

namespace sa = shrink_array;
template <typename T>
using Array = std::conditional_t<sa::chunk_config::use_zero_any, sa::zero_any::Array<T>,
              std::conditional_t<sa::chunk_config::use_zero_or_value, sa::zero_or_value::Array<T>,
              std::conditional_t<sa::chunk_config::use_zero, sa::zero::Array<T>, std::vector<T>>>>;
```

With it, `shrink_array::vector` builds the same program on plain `std::vector`s, which is the
easiest way to compare memory and time.

`find_package(shrink_array)` also sets `shrink_array_STATIC_SIZES`, `shrink_array_DEFAULT_SIZE`, `shrink_array_HAS_DYN`,
`shrink_array_OPENMP`, `shrink_array_THREADS`, `shrink_array_OMPT`,
`shrink_array_AUTOMATIC_PHASES` and `shrink_array_STD_ALLOC`, for a project that wants to check
what the installation holds.

## 4. A first program, parallel and multi-threaded

This is [`examples/getting_started/getting_started.cpp`](../examples/getting_started/getting_started.cpp),
shortened. The directory also has the `CMakeLists.txt` of §3: it builds against an install as
well as inside the tree (with `-DCHUNK_MODULES=ON`, through `import shrink_array;`).

```cpp
#include <cstdio>
#include <utility>                 // std::as_const

#include "chunk/zero_any_array.h"   // shrink_array::zero_any::Array
#include "chunk/phases.h"     // parallel_phase
#include "chunk/runtime.h"     // Runtime::init, release_chunk_pools, Runtime::shutdown

namespace sa = shrink_array;

int main()
{
    sa::Runtime::init(true);          // (1) once, before the first array

    {
        const int n = 1 << 24;                   // 16 M doubles: 128 MiB as a std::vector
        sa::zero_any::Array<double> a(n);           // (2) all 0.0, nothing allocated yet

        sa::parallel_phase([&] {                 // (3) a parallel region, phases marked
#pragma omp for
            for (int i = 0; i < n / 2; ++i)
                a[i] = i < n / 8 ? 1.0 + i % 7   //     varied values: these chunks keep a buffer
                                 : 3.5;          //     one constant: these chunks compress
        });

        const auto& ca = std::as_const(a);       // (4) read through a const reference
        double sum = 0.0;
#pragma omp parallel for reduction(+ : sum)
        for (int i = 0; i < n; ++i)
            sum += ca[i];

        a.shrink_to_fit();                       // (5) fold every chunk that became constant
        std::printf("sum = %.1f, chunks with a buffer: %.1f %%\n", sum, a.stats());
    }                                            // (6) the array releases its chunks

    sa::release_chunk_pools();                   // (7) shut the library down
    sa::Runtime::shutdown();
}
```

1. **`init(true)`**, once, before the first array: it sets up the allocation blocks
   (`true`: large blocks, the usual choice). Optional: without it, the first array of the
   program runs `init(true)` itself. Element types need no declaration: each one is
   registered the first time an array of it is built.
2. **A new array** reads `T{}` everywhere and allocates no buffer.
3. **`parallel_phase()`** opens a parallel region and runs the lambda on every thread. Without
   OMPT (§5) it also marks the phase for the library: `begin_parallel_phase()` on every thread
   before the lambda, `finalize_parallel_phase()` after the region. With OMPT those two calls
   compile to nothing. The `#pragma omp for` shares the loop in an OpenMP build only: a serial
   build runs the lambda once, and the std backend (`CHUNK_THREADS=std`) runs it on every rank
   of its team with the pragma gone, so that every rank would write every element. For a loop
   that every backend shares out (an `omp for` under OpenMP), write it with the team:
   `sa::pmp::current_team().for_static(0, n / 2, [&](int i) { a[i] = ...; });`, as
   [examples/getting_started/getting_started.cpp](../examples/getting_started/getting_started.cpp) does.
4. **Reading**: through a `const` array, `operator[]` returns a `T`. On a non-const array it
   returns a *proxy* (§6).
5. **`shrink_to_fit()`** runs a full compression pass, at a sequential point (§5). You do not
   need to call it: chunks are compressed as the program runs. It is there for when you want
   the memory back at a specific point.
6. **Destroying the array** gives its buffers back. With `CHUNK_LOG=compress=info` the library
   logs one line per array at that point, with its compression ratio; by default it writes
   nothing.
7. **The shutdown pair**, at the end of the program, after the last array. Optional too: the
   process can simply exit. With an array still alive (a global or `static` one, destroyed
   after `main` returns), the pair keeps what that array will need and only empties the free
   lists.

Expected output: about 12 % of the chunks hold a buffer. A `std::vector` would hold all of
them.

## 5. Threads: the rules

**What you can do without synchronisation.** As with a `std::vector`, different threads can
read and write **different elements** at the same time, even elements of the same chunk:
compression and materialisation are the library's business. Two accesses to the **same
element** from different threads must be ordered by your program (a barrier, a `critical`
section, a lock, release/acquire atomics), exactly as on a `std::vector`.

**With OMPT, the `std::vector` loop as it is.** With a library built with OMPT (Clang, oneAPI),
the same OpenMP loop fills a `std::vector` and a compressed array: no `parallel_phase()`, no
phase call. Linked as in §3, with `OpenMP::OpenMP_CXX` too:

```cpp
#include <cstdio>
#include <utility>                 // std::as_const
#include <vector>

#include "chunk/zero_any_array.h"   // shrink_array::zero_any::Array

namespace sa = shrink_array;

template <typename Array>
void fill(Array& t, int n)
{
#pragma omp parallel for
    for (int i = 0; i < n / 2; ++i)
        t[i] = (i < n / 8) ? 1.0 + i % 7 : 3.5;
}

int main()
{
    const int n = 1 << 24;

    std::vector<double>      v(n);
    sa::zero_any::Array<double> a(n);
    fill(v, n);                          // the reference
    fill(a, n);                          // the same loop: no parallel_phase(), no phase calls

    // Read through a const view: on a non-const array, a[i] is a write proxy.
    const auto& ca  = std::as_const(a);
    long        bad = 0;
    for (int i = 0; i < n; ++i)
        bad += (ca[i] != v[i]);

    std::printf("%s: %ld element(s) differ out of %d\n", bad == 0 ? "OK" : "FAIL", bad, n);
    return bad == 0 ? 0 : 1;
}
```

**Three ways with GCC.** Clang and oneAPI have OMPT: nothing to choose. GCC's libgomp has not; the
build of the library decides who marks the phases and when the memory is given back:

| CMake option of the library | the program's regions | compression | memory during a region |
|---|---|---|---|
| `-DCHUNK_PHASES=manual` (default) | phase calls, or `parallel_phase()` | during the regions, and between them | given back as chunks become uniform |
| `-DCHUNK_PHASES=auto` | unchanged | the same, as with OMPT | the same |
| `-DCHUNK_PHASES=between` | unchanged | at the end of the regions only | grows until the region ends |

For a large program whose regions cannot be edited, take the second one: it keeps the memory of the
default. The third makes each access cheaper, at the price of that memory: a region that fills whole
arrays holds them uncompressed until it ends. `rechunk_to()` works in the three, outside any region
as always. Each is described below. Measured: [performance_measurement.md](performance_measurement.md), section 2.6.

**Phases, without OMPT.** When a writer meets a compression in progress on its chunk, the
library **defers** its write and replays it later. It also compresses between parallel regions.
With OMPT (Clang, oneAPI builds) the OpenMP runtime tells the library where regions begin and
end. Without it (GCC's libgomp), your program does:

```cpp
#pragma omp parallel
{
    if constexpr (sa::build_config::needs_explicit_phases)
        sa::begin_parallel_phase();           // every thread, before its first access
    // ... omp for loops on the arrays ...
}
if constexpr (sa::build_config::needs_explicit_phases)
    sa::finalize_parallel_phase();            // once, after the region
```

Forget them and the values never come out wrong without a message. As long as no write is
deferred, they stay right, but the compression passes between regions do not run: memory stays
higher than it should. The program stops, in every build, release included, at the first
write deferred by a thread that skipped `begin_parallel_phase()` -- a bare `#pragma omp
parallel` stops there -- and on a `begin_parallel_phase()` with no `finalize_parallel_phase()`
since the previous region. Before these checks, a team size changing from one region to the
next replayed a freed deferred write (finalize forgotten) or left values wrong (both
forgotten). Deferrals are rare, so a run can pass without one and stop on a larger input or
thread count: run the program once in a check build (Debug, `CHUNK_CHECK_OPTIM`), or use
`parallel_phase()` below.
The `if constexpr (sa::build_config::needs_explicit_phases)` keeps one source for both runtimes:
under OMPT the calls are left out, the runtime's callbacks make them.

`shrink_array::parallel_phase()` writes the region and both calls for you, and leaves them out
under OMPT:

```cpp
shrink_array::parallel_phase([&] {            // or parallel_phase(n_threads, [&] { ... })
#pragma omp for
    for (int i = 0; i < n; ++i)
        a[i] = f(i);
});
```

With OMPT, if the runtime did not load the library's tool (`OMP_TOOL=disabled`, another tool
found first), the phases never happen. The library prints a warning on stderr, and the program
stops at the first write it would have had to replay at a phase end, rather than read wrong
values; `CHUNK_REQUIRE_OMPT=1` stops it at its first array. A program that makes the two calls
itself around every region runs without the tool.

With OMPT you may also write no phase at all: plain `#pragma omp parallel for` loops, the same
code as on a `std::vector`.
[`examples/getting_started/getting_started_ompt.cpp`](../examples/getting_started/getting_started_ompt.cpp)
is the program of §4 written that way: one function fills a `std::vector<double>` and a
`zero_any::Array<double>`, and the program checks that they read back the same. CMake builds it
only against a library that sees the regions: with the OMPT tool, or, with GCC, built with
`-DCHUNK_PHASES=auto` (below). Its source refuses to compile against another OpenMP library
(a serial build compiles it: the pragmas are then ignored); its test runs with
`CHUNK_REQUIRE_OMPT=1`.

**Without OMPT, compressing between the regions only.** A large program compiled with GCC may have
hundreds of `#pragma omp parallel` regions that cannot be edited. Build the library with
`-DCHUNK_PHASES=between`: no compression runs inside a region any more, so the regions
stay as they are, with no phase call. With GCC's libgomp the library compresses by itself at the
end of the regions: GCC turns each region into a call to `GOMP_parallel()`, which the library
defines in front of libgomp's. The program calls nothing.

- The pass runs after an outermost region opened by the program's main thread, once enough chunks
  wait for it. `CHUNK_COMPRESS_AT_REGION_END=0` in the environment turns it off for a run.
- Where the library cannot see the regions' ends -- regions opened by another thread, another
  library's `GOMP_parallel` found first (a warning at the first array) -- the program compresses
  itself, outside any region, for instance once per time step: `shrink_array::compress_all();`
  (`chunk/phases.h`, every array). libgomp linked statically is refused: the program stops, with
  a message.
- During a region the memory only grows: a chunk that became uniform keeps its buffer until the
  next pass.
- `a.compress()` outside a region compresses every array's queued chunks too. Inside a region,
  `compress_all()` and `a.compress()` do nothing: the chunks wait for the next pass.
- Accesses are faster, writes above all: nothing has to be checked against a compression in
  progress ([performance_measurement.md](performance_measurement.md)).
- It is an option of the library's build, not a macro of the program: the library and the
  program must agree on it. The program reads it in `chunk_config::embedded_compression`.
- The other rules hold: one top-level team at a time, and the sequential points below.

<a id="gcc-as-with-ompt"></a>
**Without OMPT, compressing during the regions: GCC as with OMPT.** `-DCHUNK_PHASES=auto`,
with embedded compression left on, does with GCC's libgomp what OMPT does with Clang: the regions stay
as they are, and memory is given back while they run. `getting_started_ompt.cpp` then compiles and
runs with GCC, unchanged. The library defines libgomp's entry points for the regions and the barriers
in front of the runtime's, and makes the phase calls there. The program needs no phase call of its own
(`build_config::needs_explicit_phases` is false), and may keep those it has.

OMPT is a standard interface; this is not. What it rests on, and what happens when it fails:

- **The names of libgomp's entry points**, which GCC may change or add to. A new form of region would
  not be seen: a write deferred there stops the program, in every build, with a message. A new form of
  barrier would not be seen either, and that has **no message**: a thread may then read, after that
  barrier, the value from before another thread's write. After a change of GCC, run
  `automatic_phases_validation`, which crosses the common forms of region and
  barrier.
- **The library's `GOMP_parallel` found first.** If another library defines it too (a profiler, an
  OpenMP shim), the program is stopped at its first array. libgomp linked statically is refused too.
- **GCC for every region that uses the arrays.** Code compiled by Clang or Intel enters its regions
  through another runtime, which the library does not see.
- **One top-level team at a time**, as with OMPT, whether or not the second one uses the arrays.

Where Clang or oneAPI is possible, prefer OMPT.

**Sequential points.** Everything that rebuilds an array's storage is a sequential point:
`resize()`, `reserve()`, `push_back()` beyond the capacity, `clear()`, `assign()`, `swap()`,
copy construction and assignment, `shrink_to_fit()`, `compress()`, `rechunk_to()`, and, for
`zero_or_value`, `set_second_value()`. So is the destruction of an array that several threads
have written (a work array of one thread is not concerned, see below). One drains the deferred writes and runs a compression
pass over lists that every array of the element type shares. Call it outside any parallel
region, or inside one from a single thread while the rest of the team leaves the arrays alone:
under `omp single` or `omp masked`, or behind a lock of the program's that every other thread
waits on. Two threads of a region never run sequential points at the same time, and no thread
writes or reads an array meanwhile, another array included: `omp single nowait` around the
destruction of a shared array corrupts memory if the team goes on writing arrays of that element
type. Check builds stop when they see it happen. An explicit `make_block_compression()`, `shrink_to_fit()`
and `rechunk_to()` are the exceptions: inside a region they are refused, under `omp single` too.
For the first two, check builds stop, the others print an error and skip the pass -- there the
writers' own passes compress, and `shrink_to_fit()` comes after the region. `rechunk_to()`, and
the adaptive decider that calls it, leave the array as it is, with a warning.

**Work arrays inside a region.** A thread of a region may build arrays of its own
(`zero_any::Array<double> work(n);`), write and read them, and let them be destroyed, while
the other threads do the same and the team writes shared arrays. Construction and destruction
take a lock of the library, one array at a time for the whole process; the element accesses
take none. Such an array is its thread's: only that thread writes it, and the sequential
points above are still sequential points for it -- but `resize()`, which its thread may call
there: the pass it runs first covers that array's chunks only, not the shared arrays' the
thread has also written. Its destruction costs one `membarrier()`, and skips the final
compression pass that a destruction outside a region runs.

**Threads.** The per-thread structures are sized once for `max(omp_get_max_threads(), number
of cores, 256)` threads (in a std build, the team size -- `CHUNK_NUM_THREADS`, else
`OMP_NUM_THREADS` -- stands for `omp_get_max_threads()`; about 1 KiB per element type and per
thread). A program that runs
more threads than that sets `CHUNK_THREAD_CAPACITY=<n>`; a thread beyond the capacity stops the
program with a message.

**Next to other components.** The library keeps its state per process, not per array: the
element-type registries, the allocators, `zero_any`'s second-value registry, the per-thread
structures and their capacity, the log settings, and the phase. Two parts of a program that use
it without knowing about each other -- your code and a library built on shrink-array, say -- share
all of it. What that asks of them:

- **One phase at a time.** The per-thread queues are indexed by the rank in the team, and the
  end of a phase drains every rank's queue. Two top-level OpenMP teams writing arrays at the
  same time -- opened by two host threads, two components each on its own `std::thread` --
  share ranks 0 to n-1, and one team's phase end replays the other's writes in the middle of
  its region. Once an array exists, the second team stops the program with a message (OMPT:
  when it begins; without OMPT: at its `begin_parallel_phase()`). Run such parts one after the
  other, or in one team.
- **Nested regions are fine.** A solver or a BLAS call that opens its own region inside a
  phase, a component that calls `parallel_phase()` inside yours: only the outermost region's
  end is a phase boundary, and `finalize_parallel_phase()` does nothing inside an active
  region. The arrays may be written in a nested region while it is serialised
  (`OMP_MAX_ACTIVE_LEVELS=1`, the default); with two active levels a write stops the program.
- **A region that has nothing to do with the arrays**, opened by another thread of the program
  while one thread uses the arrays outside any region -- a threaded BLAS on a `std::thread` of
  your own -- is left alone where the library sees the regions (OMPT, `CHUNK_PHASES=auto`): it
  becomes a phase only when one of its threads uses an array. This holds for a thread that has
  used the arrays outside a region since the last phase boundary; do not count on it elsewhere,
  and never let such a region run while a team writes the arrays (the case above).
- **The first array fixes the thread capacity** (above): at least 256 threads, or the cores, or
  `OMP_NUM_THREADS`; a component that opens larger teams needs `CHUNK_THREAD_CAPACITY` set
  before the first array.
- **Process-wide calls.** `Runtime::init()` sets the allocation block size of the
  whole process: one call, at the start, by the program (a later one that asks for
  another size is ignored, with a warning). `release_chunk_pools()` and `Runtime::shutdown()`
  empty everyone's free lists (an array still alive keeps what it needs): once, at the end of the
  program, or not at all. `reclaim_second_values()` covers every array of a type; `CHUNK_LOG` and
  `logging::set_sink()` are one setting for all.

**Without OpenMP: your own threads, TBB.** A library built with `CHUNK_THREADS=std` runs its own
work on a pool of `std::jthread`s and takes writes from any thread of the program: `std::thread`,
TBB, a thread pool of your own. The phases are then always explicit: every thread that writes
calls `begin_parallel_phase()` before its first write, and **one** thread calls
`finalize_parallel_phase()` once every writer has stopped (after the `join()`):

```cpp
std::vector<std::thread> workers;
for (int t = 0; t < nt; ++t)
    workers.emplace_back([&, t] {
        sa::begin_parallel_phase();               // every thread that writes
        for (long i = t; i < n; i += nt)
            a[i] = f(i);
    });
for (auto& w : workers)
    w.join();
sa::finalize_parallel_phase();                    // once, after the join
```

A TBB program uses `shrink_array::tbb::parallel_for` (`chunk/tbb_adaptor.h`): the arguments of
`oneapi::tbb::parallel_for`, both calls made for you. The header comes with the library; the
program links TBB itself (`TBB::tbb`), the library does not:

```cpp
#include "chunk/tbb_adaptor.h"
sa::tbb::parallel_for(oneapi::tbb::blocked_range<long>(0, n), [&](const auto& r) {
    for (long i = r.begin(); i != r.end(); ++i)
        a[i] = f(i);
});
```

Between `begin` and `finalize` the library counts the program's threads as a parallel region
(the sequential points above follow the same rule there as inside an OpenMP region), and each of them
holds one of the per-thread slots while it is alive. An OpenMP build numbers only OpenMP's
threads: for the others, use the std backend.

## 6. Pitfalls

- **`auto` keeps a proxy.** On a non-const array, `arr[i]` returns a write proxy. `T v = arr[i];`
  takes the value; `auto v = arr[i];` keeps the proxy, which follows the element if it changes
  later. In code ported from `std::vector`, replace `auto` with the element type. Every build
  refuses to compile a use of such a `v`, and says so.
- **Convert an element before handing it on.** `std::printf("%f", arr[i])` would pass the proxy,
  not the value: clang refuses it, GCC accepts it and prints garbage (add
  `-Werror=conditionally-supported` to your GCC flags to have it refused). `std::format("{}", arr[i])`, `std::max(arr[i], 2.0)` and a generic function
  that takes `arr[i]` by value are refused too. Write `double(arr[i])`, or `T(arr[i])`.
- **No `T&` on an element.** `arr[i].x = 1` does not compile; read the element, change it,
  write it back. `data()`, mutable iterators and an in-place `std::sort` do not exist either:
  sort a `std::vector` copy and `assign()` it back.
- **A proxy must not outlive the storage.** Any of the sequential operations of §5 invalidates
  the proxies of that array. Keep proxies short-lived.
- **Global and `static` arrays work**: built before `main`, destroyed after it returns. The
  library's own state is built at its first use and never destroyed, so the order of the
  static initialisations does not matter.
- **Indices are `int` by default.** For more than 2³¹ elements, use the second template
  parameter: `zero_any::Array<double, long>`.
- **Element types**: anything trivially copyable, `==`-comparable and default-constructible
  (arithmetic types, `bool`, `std::complex`, enums, `std::array` and aggregates of those). A
  type that owns a resource (`std::string`) is refused at compile time. `zero_or_value` also needs an
  order on the second value: a struct of doubles declares `auto operator<=>(const T&) const =
  default;`, or uses `CHUNK_VALUE_IDENTITY` (below). An element reads back the bits written: the
  library tells `-0.0` from `+0.0` (bit comparison for `float`, `double`, `std::complex`,
  `std::array`), in the members of an aggregate too when its `==` is the defaulted one. A type with
  a hand-written `==` is compared with it: if that `==` merges the two zeros, specialise
  `shrink_array::ValueIdentity<T>` (`chunk/value_identity.h`), or write
  `CHUNK_VALUE_IDENTITY(Point3, x, y, z);` after the type, with every member
  in order. With `zero_or_value`, a specialisation written by hand must also define `less()`, or
  the array does not compile; the macro writes it. On a `bool` element, `a[i] += 1` and the other
  arithmetic assignments (`-= *= /= %= <<= >>=`) do not compile: write `=`, `&=`, `|=` or `^=`.
- **`zero_or_value` compresses only to its declared second value.** Without `set_second_value()`, a
  `zero_or_value` array compresses to zero only.
- **No `fork()` without `exec`.** A child created by `fork()` once the parent has created its
  first array must not use the library: it gets one thread only, and a lock that another thread of
  the parent held at that moment (allocator, log) stays taken, so its first allocation or log line
  can block for good; with the std backend, its first team waits on workers that no longer exist.
  `fork()` followed by `exec` (`system()`, `popen()`, `posix_spawn()`) is fine. With Python's
  `multiprocessing`, use the `spawn` or `forkserver` start method.
- **Measure memory with the right tool.** `VmRSS` lags behind on many threads; see
  [performance_measurement.md](performance_measurement.md).

## 7. Going further

| for… | read |
|---|---|
| the full container interface | the main [README.md](../README.md), and the Doxygen documentation (`cmake --build build --target doc`) |
| choosing a variant on your data | [variants.md](variants.md), and `examples/variant_compare` |
| letting the chunk size adapt at run time | [adaptive_rechunk.md](adaptive_rechunk.md) (`_dyn` libraries) |
| every tuning variable and build option | [environment_variables.md](environment_variables.md) |
| how it works inside | [algo_zero_or_value.md](algo_zero_or_value.md), [synchronisation_dekker.md](synchronisation_dekker.md) |
| a larger example: multi-material fields, loops written once for both containers | `examples/multi_mat` |
