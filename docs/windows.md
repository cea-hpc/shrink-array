# shrink-array on Windows

> January 2027. How to build the library with Visual Studio, use it from a program, and what
> differs from Linux. Everything else is in [getting_started.md](getting_started.md). A French
> version of this page is [windows_fr.md](windows_fr.md).

***

## 1. What works

The port is recent. It was developed with Visual Studio 2026 (MSVC 19.52, x64). The CI builds it
with the newest Visual Studio of GitHub's `windows-2025` machines: on every push the std backend,
the examples and an installed library used from a program, every night the validation harnesses.

| | on Windows |
|---|---|
| the variants `zero`, `zero_or_value`, `zero_any`, `pattern::Array`, static and `_dyn` sizes | yes |
| `CHUNK_THREADS=serial` (the default), `CHUNK_THREADS=std` | yes |
| OpenMP (`CHUNK_OPENMP=ON`), and the automatic phases that need it | no: the configure step stops |
| `cmake --install`, then `find_package(shrink_array)` | yes, one prefix per configuration (§3) |
| the examples, `shrink_bench`, the validation harnesses | yes, except `log_validation` |
| `scripts/compile_all.sh`, the sanitizers, the formal models | no: use Linux, or WSL |

Only static libraries have been built. MinGW, `clang-cl` and ARM64 have not been tried.

## 2. Build and install

You need the "Desktop development with C++" workload of Visual Studio, which brings CMake. From a
"Developer PowerShell for VS":

```bat
cmake -S shrink-array -B build -G "Visual Studio 18 2026" -A x64 -DCHUNK_THREADS=std -DSHRINK_ARRAY_BUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=C:/opt/shrink-array
cmake --build build --config Release
cmake --install build --config Release
```

- **Another Visual Studio**: without `-G`, CMake takes the newest one it finds.
- **The configuration is chosen at build time**, by `--config`, not by `CMAKE_BUILD_TYPE`.
  Without it `cmake --build` takes Debug.
- **The optimised builds need AVX2** (`/arch:AVX2`). For an older processor, add
  `-DCHUNK_NATIVE_TUNING=OFF`.
- **Do not add `/openmp`**: for threads, take `CHUNK_THREADS=std` (§4).
- BZip2 is optional. Without it `shrink_bench` writes its reference files uncompressed.

## 3. Use it from a program

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES CXX)
find_package(shrink_array 0.5 REQUIRED)
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE shrink_array::zero_any)
```

```bat
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DCMAKE_PREFIX_PATH=C:/opt/shrink-array
cmake --build build --config Release
```

- **Install Debug and Release in two prefixes.** The libraries have the same names in both, and
  MSVC does not link a Debug program with a Release library.
- **In Debug, the checked iterators are off.** The library is built with
  `_ITERATOR_DEBUG_LEVEL=0`, and a program that links its target is too. Another C++ library of
  the program built with the default level is refused by the linker (LNK2038): build it with the
  same definition.

## 4. What to watch in the code

- **Threads: your own.** With `CHUNK_THREADS=std`, write the arrays from `std::thread`, or from
  any other thread: each one calls `begin_parallel_phase()` before its first write, and one thread
  calls `finalize_parallel_phase()` after the join
  ([getting_started.md](getting_started.md), section 5).
- **`long` has 32 bits.** For more than 2³¹ elements write `zero_any::Array<double, std::int64_t>`:
  `Array<double, long>`, which works on Linux, overflows here. A constant such as `1UL << 40` has
  the same problem: write `std::size_t{1} << 40`.
- **An element type aligned on more than 64 bytes does not compile** (C2719): MSVC refuses such a
  parameter by value.
- **No parallel region in the destructor of a `thread_local` object**: Windows starts no thread
  while another one exits, and the region would wait for ever.

## 5. Memory and speed

- **Reserved memory counts at once.** Windows charges memory to the process (its "commit size")
  when it is reserved for writing, Linux when it is first written. The library opens its large
  tables as they fill, but the commit size still is above what the arrays use. To compare with a
  `std::vector`, read the working set.
- **Reads cost more.** The optimistic reads of the Linux build
  ([synchronisation_dekker.md](synchronisation_dekker.md)) are off: they need released pages that
  can still be read, which Windows does not give. Each read announces itself instead.
- **No careful measurement exists yet.** A first one, on a busy machine, put the compressed arrays
  29 to 44 % behind GCC 14 under WSL on one thread, and 7 to 27 % on eight. Take it as an order of
  magnitude.

## 6. Run the tests

The harnesses are in a build with the library's internal checks, in a directory of its own:

```bat
cmake -S . -B build-check -G "Visual Studio 18 2026" -A x64 -DCHUNK_THREADS=std -DCHUNK_CHECK_OPTIM=ON -DCHUNK_STATIC_SIZES=256 -DCHUNK_BUILD_DYN=OFF -DCHUNK_VALIDATION_UNITY_BATCH=2
cmake --build build-check --config Release -j 2
cmake --build build-check --config Release -j 2 --target check_build
ctest --test-dir build-check -C Release -j 3
```

`ctest` marks some tests as skipped: those that need OpenMP or an option this build does not have.
The compiler warns about operations on `bool` (C4804, C4805) in
`examples/validation/operators_validation_cases.h`, which tests them on purpose.

The system calls are in `fast_allocators/public/fast_allocators/internal/`:
`os_memory_windows.h`, `os_process_windows.h` and `os_windows.h`.
