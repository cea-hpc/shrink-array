# The API at a glance

> French version: [api_fr.md](api_fr.md).

> November 2026. One page for what a program calls, grouped by task. The details (parameters, preconditions, complexity) are in the Doxygen reference
> (`cmake --build build --target doc`), searchable by these names. Usage in context:
> [getting_started.md](getting_started.md).

***

All names are in namespace `shrink_array`, `build_config` and `chunk_config` included; the allocator library's are in `fast_alloc`. The macros start with CHUNK_ or FAST_ALLOC_.

## 1. Starting and stopping the library

| call | header | when |
|---|---|---|
| `Runtime::init(true)` | `chunk/runtime.h` | optional, once, before the first array, to choose the blocks (`true`: large allocation blocks); without it the first array runs `init(true)` |
| `release_chunk_pools()` | `chunk/runtime.h` | optional, once, at the end; while an array is alive (a global or `static` one) it only empties the free lists |
| `Runtime::shutdown()` | `chunk/runtime.h` | optional, right after `release_chunk_pools()`; does nothing while an array is alive |
| `Runtime::force_compression()` | `chunk/runtime.h` | to compress the calling thread's pending candidates now, for a measurement or a checkpoint; **(S)**: no other thread writes meanwhile (each thread of a quiet team calls it for its own list); with `CHUNK_PHASES=between`, does nothing inside a region |
| `Runtime::chunk_stats()` | `chunk/runtime.h` | prints the `CHUNK_STATS` counters (no-op in other builds) |

## 2. The containers

| class | header | compresses chunks uniform at… |
|---|---|---|
| `zero::Array<T, IntType = int>` | `chunk/zero_array.h` | `T{}` |
| `zero_or_value::Array<T, IntType = int>` | `chunk/zero_or_value_array.h` | `T{}` or the array's second value |
| `zero_any::Array<T, IntType = int>` | `chunk/zero_any_array.h` | `T{}` or any value, per chunk |
| `pattern::Array<T, IntType = int>` | `chunk/pattern_array.h` | as `zero_any`, and a chunk that is a shared motif plus an offset (a connectivity; `zero_any` builds, element types of at most 4 bytes with `CHUNK_SECOND_VALUE_INDEXED`) |
| `BitArray` | `chunk/bit_array.h` | `bool`, stored one bit per element (`zero_or_value` builds) |

`IntType` is the index type: `long` for more than 2³¹ elements. The variant compiled in is
that of the linked library (`shrink_array::zero_any`, ...); `chunk_config::use_zero`,
`chunk_config::use_zero_or_value` and `chunk_config::use_zero_any` tell which, at compile time.

An element reads back the bits written: values compare with `same_value()`, bit by bit for
`float`, `double`, `std::complex` and `std::array` (`-0.0` is not `+0.0`), with `==` for the
members of an aggregate. `ValueIdentity<T>` (`chunk/value_identity.h`) is the customisation
point that changes this for a type: specialise it (with a `less()` too for `zero_or_value`), or
write `CHUNK_VALUE_IDENTITY(Point3, x, y, z);` after the type, every member in order, to keep the
sign of a zero member ([getting started](getting_started.md)).

## 3. Container operations

What a `std::vector` has, with the differences that matter. **(S)** marks a sequential point:
outside any parallel region, or inside one from a single thread while the others leave the arrays
alone ([getting started, §5](getting_started.md)); it invalidates the array's proxies.

| operation | members | notes |
|---|---|---|
| construct | `(n)`, `(first, last)`, `{a, b, c}`, copy (deep), move; `(n, CompressOnly{...})` (`zero_any`) | a new array reads `T{}` and allocates nothing |
| size | `size()`, `empty()`, `capacity()` | |
| read | `operator[](i) const`, `at(i) const`, `front()`, `back()`, `operator()(i) const` | return a `T` |
| write | `operator[](i)`, `at(i)` | return a write proxy (§4) |
| raw reference | `operator()(i)` (non-const) | a `T&` into the buffer: **only on a materialised chunk**, bypasses the library |
| preallocate | `alloc_chunk(i)`, `alloc_chunk(i, rank)` | materialises the chunk holding element `i` if it is compressed, keeping what it reads (`T{}`, or the second value it was compressed to); the loop that follows can then store through `operator()(i)`. Without this call, `a(i) = v` on a compressed chunk is outside the contract: check builds (Debug, `CHUNK_CHECK_OPTIM`) stop there; in a release build it faults, except on a motif chunk of `pattern::Array`, where it silently changes every chunk with the same motif. Callable from a parallel region, each thread on chunks of its own (`rank`: the calling thread's, its buffer pool) |
| grow, shrink **(S)** | `resize(n)`, `reserve(n)`, `clear()`, `shrink_to_fit()` | `shrink_to_fit()` also folds every chunk that became constant; a negative `n` (here and in the constructor) throws `std::length_error`, as `std::vector` |
| capacity | `reserve(n)` then `push_back(v)` | the room lasts until the next `resize()`, `assign()` or `clear()`, which bring the storage to the size they are given (`std::vector` keeps its capacity): reserve after them |
| append | `push_back(v)`, `emplace_back(...)`, `pop_back()` | **(S)** only past the capacity, which then doubles |
| destroy | `~Array()` | **(S)** for an array several threads have written; a thread may destroy a work array of its own inside a region |
| replace **(S)** | `assign(n, v)`, `assign(first, last)`, `swap(other)`, `operator=` | |
| iterate | `begin()`, `end()`, `cbegin()`, `rbegin()`, `rend()` | const random-access iterators, by value |
| compress **(S)** | `compress()` | a full compression pass now: the queued chunks, then a scan of the whole array for the constant chunks no write had queued. Inside a parallel region, `zero::Array` and `zero_any::Array` (each thread on its own array): no scan, the chunks that thread queued. `zero_or_value::Array`: the whole team calls it on the same array, shares the scan, and leaves the queued chunks to the next pass; no other thread may write the array until the whole team has returned. With `CHUNK_PHASES=between` it does nothing inside a region. `make_block_compression()` takes the queued chunks without the scan, and is refused inside a region. `compress_all()` ([phases.h](../chunk/public/chunk/phases.h)) takes the queued chunks of every array, without the scan |
| free second values **(S)** | `reclaim_second_values()` (static) | frees the second values no chunk of any `zero_any::Array<T>` or `pattern::Array<T>` uses any more, so that their identifiers are reused; returns how many (`zero_any::Array`; `pattern::Array`, whose unused motifs are freed too); a sequential point over **every** array of the type, see below |
| statistics | `stats()`, `written_chunk_count()`, `written(i)`; `second_value_stats()` (static, `zero_any`) | percentage and number of chunks holding a buffer (with `CHUNK_LOG=compress=info`, each array also logs one line when it is destroyed); `written(i)`: whether the chunk holding element `i` holds one; `second_value_stats()`: the second-value identifiers of the element type, see the example below |
| geometry | `chunk_size()`, `rechunk_to(n)` **(S)** | `rechunk_to()` only in the `_dyn` libraries (a no-op in static ones); outside any region only: refused inside one, with a warning |

`zero_or_value` only: `set_second_value(v)` **(S)**, best before the writes, and `second_value()`.
On a written array, the chunks compressed to the former second value get their buffers back;
`set_second_value(T{})` returns to no second value.

`zero_any` only: `Array(n, CompressOnly{v1, v2, ...})` -- or `CompressOnly(values)` from a
`std::vector`, a `std::span` -- restricts the values a chunk may be compressed to: `T{}` and those
of the list. A chunk uniform at another value stays materialised, as when the second-value
identifiers run out, and registers nothing. Between `zero_or_value` (one second value per array)
and plain `zero_any` (any value), for an array whose constants are known: a few physical
constants, a boundary value, and none of the transient uniform values a computation passes
through. An empty list is plain `zero_any`. Values compare with `same_value()` (`-0.0` is not
`+0.0`). The list goes with the array's contents: a copy, a copy-assignment, a move, `swap()`
and a re-chunk take it; `resize()`, `assign()` and `clear()` keep it; `import_array()` and
`import_chunk()` apply the target's (an unlisted constant is imported as elements).
`compress_only_values()` returns it (empty: no restriction).

**Example: a temperature field (`array_temp` in shrink_bench).** The benchmark's `array_temp`
([bench_array.h](../examples/shrink_bench/bench_array.h)) is the case `CompressOnly` is made for.
The field is mostly at the ambient temperature, with bands at 0 (no material), preheated bands and
a melt zone. Each iteration, a front sweeps part of it at a uniform value that changes from one
iteration to the next. Plain `zero_any` would register each front value as a new second value,
held by the chunks the front left uniform, and materialise those chunks again at the next sweep:
one identifier per iteration, until the type's capacity is reached. With the three known
constants listed, those chunks stay materialised and register nothing:

```cpp
using shrink_array::CompressOnly;
using shrink_array::zero_any::Array;

Array<double> temp(n, CompressOnly{293.15, 773.15, 1673.15}); // ambient, preheat, melt

const auto before = Array<double>::second_value_stats().handed_out;
// ... the time loop writes temp[i] ...
long materialised = 0;
for (long i = 0; i < static_cast<long>(temp.size()); i += temp.chunk_size())
{
    materialised += temp.written(i); // false: compressed, to 0 or to a listed value
}
const auto registered = Array<double>::second_value_stats().handed_out - before;
```

`written(i)` tells whether the chunk holding element `i` holds a buffer. `second_value_stats()`
returns a `SecondValueStats`, which counts per element type, over every `zero_any::Array<double>` and `pattern::Array<double>` of the
program: `handed_out` is the number of identifiers handed out so far, `in_use()` those some chunk
may still hold, `capacity` the limit, and `exhausted` the new values refused for lack of an
identifier (their chunks stayed materialised). The benchmark prints both at the end of the run
(`print_temp_report()` in [shrink_bench.cpp](../examples/shrink_bench/shrink_bench.cpp));
`CHUNK_BENCH_COMPRESS_ONLY=0` builds `array_temp` without the list, on the same data, to compare
([developer settings](developer_settings.md)).

**`reclaim_second_values()`: a precondition over the whole type.** The other **(S)** operations
concern one array; this one is static and frees second values for every `zero_any::Array<T>` and
`pattern::Array<T>` of the program, which share them, regardless of their index type. While it
runs, **no thread may write to or compress any `zero_any::Array<T>` or `pattern::Array<T>`**, not
only the arrays the caller owns: in a program where several modules keep
their own `zero_any::Array<double>`, the sequential point must hold for all of them.

- *Outside the contract, the error is silent*: a chunk compressed while the reclaim runs can keep an
  identifier that the reclaim frees and then hands to another value; that chunk then reads the
  other value, with no crash and no message.
- *What is refused, in every build*: a call inside a parallel region of the calling thread,
  during a re-chunk, or while the second-value index is degraded (it returns 0). Threads the
  call cannot see are not detected: a `std::thread` or TBB pool outside the phase contract, or
  an OpenMP team started by another host thread. Under the std backend the application's
  threads are seen between `begin_parallel_phase()` and `finalize_parallel_phase()`: the call is
  refused there.
- *What detects it*: check builds (Debug, `CHUNK_CHECK_OPTIM`) stop on any second-value lookup or
  registration that overlaps a reclaim. Run the application once in a check build with its
  reclaim calls in place; release builds pay nothing and check nothing.
- *Watching the identifiers*: `zero_any::Array<T>::second_value_stats()` (static, any time, any
  thread) returns the identifiers in use against the capacity -- past it, chunks at a new
  constant stay materialised, counted in `exhausted` --,
  the free ones, the reclaims run and what they freed, the reclaims refused by cause (a refused
  call returns 0 as one with nothing to free does) and whether the index is degraded (then every
  reclaim is refused and the identifiers only grow). Sampled at the application's checkpoints,
  `in_use()` / `capacity` is the early warning.

Not provided: `data()`, mutable iterators, `insert` / `erase` in the middle, an in-place sort.

**Errors.** `at()` past the end, `front()` and `back()` on an empty array throw
`std::out_of_range`, a negative size `std::length_error`; the array is unchanged. **Running out of
memory is fatal**: a write to a compressed chunk may need a buffer, and when the system refuses
one the program stops with a message, whatever the thread, with no exception to catch. That
includes the end of a phase, where the deferred writes are replayed and may need buffers too. A
compression that runs out of memory stops it too, except where `compress()` throws `std::bad_alloc`:
the elements are then unchanged. `reclaim_second_values()` throws it, with nothing freed.
`resize()`, `reserve()`, `push_back()` and the constructors throw `std::bad_alloc` when the array's
own per-chunk tables cannot be allocated; the array then keeps its elements, its size and its
capacity. Shrinking does not throw. `rechunk_to()` throws it too, the array keeping its elements,
its size and its chunk size (an empty array may lose its reserved capacity); a re-chunk decided by
`RechunkDecider` is given up instead, with a warning. **An exception must not leave the body of a
parallel region**, `parallel_phase()` included: the program stops, with any number of threads, one
included, as OpenMP does; catch it inside the body. In a serial build it reaches the caller. The
body of `shrink_array::tbb::parallel_for()` may throw: oneTBB hands the exception to the caller.

## 4. The write proxy

`operator[](i)` on a non-const array returns a proxy, not a `T&`:

| use | effect |
|---|---|
| `T v = a[i];` | reads the value |
| `a[i] = v;` | writes it (may materialise the chunk, or be deferred while a compressor holds it) |
| `a[i] = b[j];` | copies the value: reads `b[j]`, then writes `a[i]` as above |
| `a[i] = {x, y, z};` | a braced list initialises the element, for a class type (an aggregate, `std::array`, `std::complex`) |
| `a[i] += v;` `-=` `*=` `/=` `%=` `&=` `|=` `^=` `<<=` `>>=` | compound operations, for the types that have them; return a proxy |
| `++a[i]`, `--a[i]` | return a proxy; `a[i]++` returns the old value as a `T` |
| `a[i] == v`, `a[i] != v` | compare the current value; other comparisons go through the conversion to `T` |
| `std::printf("%f", a[i])` | `...` would get the proxy, not the value: clang refuses it; GCC accepts it and prints garbage, unless the program adds `-Werror=conditionally-supported` (the library's own builds do; it is not exported, as it also refuses a `dlsym` cast). Write `double(a[i])` |

`auto x = a[i];` keeps the proxy, which follows the element. A proxy must not outlive the
array's storage: every **(S)** operation invalidates it. In every build,
`operator[]`, `at()`, `front()` and `back()` return the proxy wrapped in an `ElementRef`
(`internal/element_ref.h`) that only a temporary may use: `auto x = a[i];` then any use of `x`
does not compile, with a message. A proxy kept on purpose: `std::move(x) = v;`, or
`a.element_proxy(i)`. The wrapper costs nothing at run time (force-inlined).
`-DCHUNK_LOOSE_ELEMENT_REF` turns the check off. `ElementRef` and that macro are the
library's machinery, not part of the versioned interface: a program names neither.

An operand of another type than the element: a plain `T` computes in the common type, and so does
the proxy for the *clean* operands -- the same type, an integer into a floating or complex `T`, the
scalar of a complex `T`, an `int` into `short`, `char` or `unsigned char`. Any other operand is
converted to `T` first, with an `HPC WARNING` (`[[deprecated]]`), the same in every variant and
build, deferred or not: an `int` element `*= 1.5` is multiplied by 1, `/= 0.5` divided by 0.

## 5. Range operations

`chunk/range_ops.h`. One decision per chunk instead of one per element.

What a write through `a[i] = v` costs is its path, not memory: the phase guard, the chunk's
state, the slot, and in `zero_any` the rule that finds the chunks worth compressing. On a Turin
core (gcc 16.1, one thread, December 2026), a store into a materialised chunk is 166 instructions
in `zero` (about 9 ns), 202 in `zero_or_value` (10 ns) and 276 in `zero_any` (12 ns), at 5 to 6
instructions a cycle; a read is 25 to 30 (1.1 ns). `copy_range` stores at 0.26 ns an element,
`transform_ranges_mt` at 0.5 to 0.8 ns, the speed of a `std::vector`. A loop that writes many
neighbouring elements belongs here: 2000 arrays of 65536 elements, a third of each written,
took 0.42 to 0.60 s element by element and 0.018 to 0.022 s through `copy_range` (0.03 s into
`std::vector`s). `a[i] = v` stays for scattered writes.

| call | context |
|---|---|
| `fill_range(a, first, last, v)` | sequential: `[first, last)` set to `v`; a last argument `assume_drained` (`copy_range` too) skips the flush of the array's deferred writes, for a caller that has already done it |
| `copy_range(a, first, last, src_first)` | sequential: `[first, last)` copied from an iterator, which must not read `a` (no overlap handling: an iterator into `a` reads elements already overwritten) |
| `fill_range_mt(a, first, last, v)` | callable by several threads at once, on disjoint ranges (a chunk may be shared) |
| `copy_range_mt(a, first, last, src_first)` | `copy_range`, callable as `fill_range_mt` is; the source must not read `a` either |
| `transform_range_mt(a, first, last, src_first, op)` | element `i` gets `op(*(src_first + (i - first)))`, callable as `fill_range_mt` is; neither the source nor `op` may touch `a` |
| `transform_ranges_mt(a, first, last, op, b, c, ...)` | element `i` gets `op(b[i], c[i], ...)`, computed chunk by chunk: the sources (chunked arrays or contiguous containers) are read by blocks, `op` runs in a loop the compiler can vectorise, and on a span where every source is compressed `op` runs once and its result fills the span as `fill_range_mt` would: no write when the target chunk already holds that constant, else the chunk takes a buffer and is folded back by the next compression pass; callable as `fill_range_mt` is. No source may be `a`, nor be written meanwhile |
| `for_each_value(a, first, last, f)` | read: `f(v)` on each element, one read section per block |
| `for_each_span(a, first, last, f)` | read: `f(std::span<const T>)` per block (a vectorisable loop); a compressed chunk as `f(v, count)` when `f` accepts it. A `std::vector` is one span |
| `read_range(a, first, last, out)` | read: `[first, last)` copied to `out` |

### 5.1 Chunk states: export and import

`chunk/chunk_exchange.h`. An array read and rebuilt chunk by chunk without decompressing it --
the base of a transfer (host to device) or a compressed checkpoint. A `ChunkState<T>` says what a
chunk holds, its `kind` (a `ChunkKind`): `first_value` or `second_value` (`value`, no buffer), `motif` (pattern: element `k`
is `data[k] + value`), or `materialised` (`data`, its `chunk_size()` elements). It does not
depend on how the library encodes the chunk inside.

| call | context |
|---|---|
| `export_chunk(a, c)` | sequential: chunk `c`'s state; `data` points into `a`, valid until `a` is written |
| `import_chunk(a, c, state)` | sequential: chunk `c` takes `state`, a constant without a buffer; `false` if the chunk was written |
| `export_array(a)` | sequential: an `ArrayState<T>`: size, `chunk_size()`, zero_or_value's second value, every chunk's state |
| `import_array(a, state)` | sequential: `a` becomes the array `state` describes, whatever it held; `false` (and `a` unchanged) at another chunk size; the chunks past `state`'s size (a `reserve()`) are not imported |

Every variant and element type. `Bit` (BitArray): a materialised chunk's `data` is its buffer,
`chunk_size() / 8` bytes of 64-bit words (element `k` at bit `k % 64` of word `k / 64`), the
bytes a `DeviceBitArray` takes and gives back. Call them after the phase, as `fill_range`.

## 6. Parallel phases

`chunk/phases.h`. Needed when `build_config::needs_explicit_phases` (no OMPT tool: GCC's libgomp,
the std backend, the serial one); no-ops with the OMPT tool, and not needed with GCC's libgomp in a
library built with `CHUNK_PHASES=auto`, which makes them, or `between`, which compresses outside
the regions only (`needs_explicit_phases` stays true there: the calls are allowed, not needed). In
a serial build `begin_parallel_phase()` does nothing, but `finalize_parallel_phase()` drains the
compression backlog of `zero_any` and `pattern`: call it after the writes, or chunks made constant
stay materialised.

| call | where |
|---|---|
| `begin_parallel_phase()` | inside a parallel region, by every thread, before its first access |
| `finalize_parallel_phase()` | after the region, once |
| `compress_all()` | outside any region, while no thread writes: compresses every array's queued chunks. The only call a build with `CHUNK_PHASES=between` may need, where the library does not see the regions' ends; the same as `finalize_parallel_phase()` |
| `replay_deferred_writes()` | outside any region, while no thread writes: replays the writes still deferred on every thread's queue, the flush of `finalize_parallel_phase()` alone (no phase ended, no compression pass). `compress()` of `zero_any::Array` and `pattern::Array` calls it before its pass; does nothing inside a region |
| `finalize_parallel_phase_only_flush()` + `finalize_parallel_phase_after_flush()` | the same, split: the first inside the region (it emits a barrier), the second after it. OpenMP backend only: with the std backend, `finalize_parallel_phase()` |
| `finalize_barrier_phase()` | inside a region, after an explicit `omp barrier`: makes the writes before it visible after it. OpenMP backend only |
| `parallel_phase([n,] body)` | instead of the first two: a parallel region (`n` threads, or the runtime's) running `body` on every thread, with `begin_parallel_phase()` before it and `finalize_parallel_phase()` after the region; the worksharing goes in `body`: `pmp::current_team().for_static(first, last, f)`, or `for_static_chunks(first, last, chunk, f)` for round-robin blocks, on every backend, or an `omp for` in an OpenMP build only (the std backend runs `body` on every rank with the pragma gone) |
| `tbb::parallel_for(...)` | a TBB program, std or serial backend (`chunk/tbb_adaptor.h`): the arguments of `oneapi::tbb::parallel_for`, with `begin_parallel_phase()` before every piece and `finalize_parallel_phase()` after the call; `tbb::phase_body(body)` (a `tbb::PhaseBody`) is the piece wrapper alone, for a `oneapi::tbb::parallel_for` nested in the body |

A `begin_parallel_phase()` with no `finalize_parallel_phase()` since the previous region stops
the program, in every build where the program makes these calls, and so does a deferred write in a
region by a thread that did not call `begin_parallel_phase()` (a bare `#pragma omp parallel`): the
values never come out wrong without a message.

The application's own threads (`std::thread`, TBB) need the std backend (`CHUNK_THREADS=std`):
every thread that writes calls `begin_parallel_phase()` before its first write, and one thread
calls `finalize_parallel_phase()` once they have stopped. Outside a phase one thread at a time
writes: a second one, before a phase boundary or the first one's exit, stops the program, in every
build. `shrink_array::tbb::parallel_for`
makes both calls for a TBB loop; the header is installed with the others, and the program links
TBB itself (the library does not). Its first call also gives the library's own teams (the flush
and compression pass of `finalize_parallel_phase()`, a re-chunk, a parallel initialisation) to
TBB's threads instead of the std backend's pool, so that the two do not compete for the cores;
a TBB program that writes the arrays without the adaptor calls
`shrink_array::tbb::use_tbb_for_library_teams()` itself, once. Those teams run in the arena of
the thread that opens them, the one its TBB algorithms run in; a program whose regions run in a
`task_arena` of its own while it calls `finalize_parallel_phase()` outside it passes that arena:
`use_tbb_for_library_teams(arena)`. Otherwise TBB's threads change arena twice per region.

In an OpenMP build, out of any parallel region, every thread is rank 0 and the library is
serial: a single host thread may use the arrays there at a time. Another thread taking a rank
there before a phase boundary (`begin_parallel_phase()`, `finalize_parallel_phase()`, a parallel
region of the first one) or the first thread's exit stops the program, in every build: an
application's `std::thread` in an OpenMP build is refused, it needs the std backend.

The threads, whatever the backend (`chunk/threads.h`): size per-thread data and number the
threads with these rather than with `omp_get_*`, so that the program builds with every backend.

| call | OpenMP | std backend | serial |
|---|---|---|---|
| `shrink_array::max_threads()` | `omp_get_max_threads()` | the team size of the next region | 1 |
| `shrink_array::team_size()` | `omp_get_num_threads()` | the size of the innermost team | 1 |
| `shrink_array::thread_rank()` | `omp_get_thread_num()` | the rank in the innermost team (the registered rank outside one) | 0 |

## 7. Adaptive chunk size (`_dyn` libraries)

| call | header | what it does |
|---|---|---|
| `ChunkSizeAdvisor<T>::analyze(a)` | `chunk/chunk_size_advisor.h` | estimates the array's memory at each candidate size: a `ChunkSizeReport`, its `table` one `ChunkSizeEstimate` per size, `best` and `cur` the rows of the best size and of the present one; read-only, at a quiescent point |
| `RechunkDecider` with `RechunkPolicy` | `chunk/rechunk_decider.h` | decides, tick after tick, whether a re-chunk is worth it |
| `decider.consider<T>(a, tick, iter, "name")` | | analyses the array and applies the re-chunk if the policy agrees **(S)**, outside any region; `RechunkPolicy::dry_run` is `true` by default: only the verdict is logged until the program sets it to `false` |
| `decider.print_rechunk_log()` | | the table of the re-chunks performed |
| `a.rechunk_to(n)` **(S)** | | re-chunk one array to `n` elements per chunk, outside any region |
| `a.set_chunk_size(n)` | | the geometry of an EMPTY array, before its first `resize()`; refused (warning) on an array that has chunks -- `rechunk_to()` moves the elements; a size no array has used yet is refused (warning) inside a parallel region; this array only: those built later are born at `set_active_chunk_size()`; a no-op in a static build |
| `set_active_chunk_size(n)` | `chunk/chunk_size_advisor.h` | the process-wide chunk size, before `Runtime::init()`: the first geometry |
| `set_thread_chunk_size(n)` | `chunk/chunk_size_advisor.h` | the size the calling thread's next chunk allocations are routed to; the library sets it before each allocation. Not a new array's geometry: arrays are born at `set_active_chunk_size()`, `a.set_chunk_size(n)` sets an empty one's |
| `sizeof(zero_any::Chunk<T>)` | `chunk/zero_any_array.h` | the metadata of one chunk, for the advisor's options |

The members of `RechunkPolicy` (their defaults are at the declaration, `chunk/rechunk_decider.h`):

| members | what they set |
|---|---|
| `dry_run` | `true`: log the verdict, change nothing |
| `stability_ticks`, `cooldown_ticks`, `anti_reversal_ticks` | how many ticks the best size must hold, the wait between two re-chunks of an array, and before it returns to a size it left |
| `min_gain_bytes`, `min_gain_frac` | the smallest gain worth a re-chunk, in bytes and as a fraction of the present memory |
| `max_coarsen_factor`, `coarsen_gain_multiple`, `coarsen_min_meta_gain_bytes`, `coarsen_min_meta_rate`, `coarsen_trust_ratio` | larger chunks only: the largest step, the gain required against that of smaller chunks, the metadata it must save (in bytes, and per second of rebuild), and the measured share of the forecast gain below which the array's chunks grow no more |
| `max_backoff_ticks` | an array with nothing to gain is analysed less and less often, every that many ticks at most |
| `advisor_grid_bits` | the candidate sizes between the powers of two |
| `trace_array` | the only array whose analyses are traced (empty: all) |
| `force_size`, `force_at`, `force_toggle`, `force_alt` | tests: re-chunks whatever the analysis says, ignored under `dry_run` |

The policy, its defaults and the measured results: [adaptive_rechunk.md](adaptive_rechunk.md).

## 8. Compile-time configuration

| name | meaning |
|---|---|
| `build_config::use_openmp` | built with OpenMP |
| `build_config::threaded` | the library runs threads (`CHUNK_THREADS` `openmp` or `std`) |
| `build_config::has_ompt` | built with the OMPT tool |
| `build_config::automatic_phases` | the library makes the phase calls from libgomp's regions and barriers (`CHUNK_PHASES=auto`) |
| `build_config::needs_explicit_phases` | the program makes the phase calls: neither of the two above (true as well with `CHUNK_PHASES=between`, where an OpenMP program can leave them out) |
| `build_config::chunk_dynamic` | dynamic geometry (`_dyn` library) |
| `chunk_config::use_zero`, `chunk_config::use_zero_or_value`, `chunk_config::use_zero_any` | the variant |
| `chunk_config::use_second_value` | `zero_or_value` or `zero_any`: the arrays have a second value |
| `chunk_config::embedded_compression` | chunks are compressed during the parallel regions; false with `CHUNK_PHASES=between` (a serial build: always true) |
| `chunk_config::compress_at_region_end` | `CHUNK_PHASES=between` with GCC's libgomp: the library compresses at the end of the regions |
| `chunk_config::stats` | `CHUNK_STATS` build |

Environment variables and build options: [environment_variables.md](environment_variables.md).

## 9. The log

Every message of both libraries goes through one log (`chunk/log.h`, namespace
`shrink_array::logging`): a level (`error`, `warn`, `info`, `debug`, `trace`) and a channel
(`general`, `env`, `alloc`, `arena`, `pool`, `rechunk`, `drain`, `compress`, `recycle`, `ledger`,
`ompt`, `affinity`, `advisor`, `memory`). By default (`warn,rechunk=info`) the warnings and errors are
written, one line each, to stderr, and the `rechunk` channel adds one line per re-chunk the
advisor applies:

```
[shrink_array][rechunk][W][12345] rechunk_to(48) refused: a chunk size must be a power of two or a multiple of 64
```

| call or variable | what it does |
|---|---|
| `CHUNK_LOG=warn,rechunk=info` | the levels: a bare level for every channel, `channel=level` for one, left to right; `off` writes nothing but the fatal failures |
| `CHUNK_LOG_FILE=path` | the file the lines are appended to instead of stderr (`%p`: the process id) |
| `logging::configure("warn,rechunk=debug")` | the same specification from the code, on top of `CHUNK_LOG`; returns the number of items not understood |
| `logging::set_sink(fn, user)` | hands every record (level, channel, message, source location) to `fn` -- the program's own logger -- instead of stderr; `nullptr` restores the default (stderr, or `CHUNK_LOG_FILE`). A record can arrive at exit: the sink must outlive it, or be removed first |

What a program asks for explicitly -- the diagnostics `print_all_reuse_pool_breakdown()` and
`gc_mark_report()`, outside the versioned interface (their output and names can change) -- is
written regardless of what `CHUNK_LOG` says, through the same sink. The library's reports are levels of
their channels: `arena=info` (the buffer arena), `ledger=info` (the block registry, at exit),
`ompt=info` (the synchronisation regions, at exit). A broken invariant or a fatal allocator failure always stops the program: a block on
stderr headed `[CRITICAL_FAILURE]` (`[DEBUG_INVARIANT_FAILURE]` in a debug build), the
backtrace, then the record (level fatal) to the sink or `CHUNK_LOG_FILE`. The channels'
contents: [developer_settings.md](developer_settings.md), section 2.

## 10. Printing

`chunk/print.h`: `shrink_array::print` and `println`, the C++23 `std::print` / `std::println` in
every build -- the standard ones where the library has them, the same signatures over
`std::format` otherwise. `println("{} chunks", n)` to stdout, `println(stderr, ...)` to a stream.
The examples print through them.

## 11. GPU arrays (`chunk/device/`, experimental)

One device implementation, `device::Array<T, S, Variant>` (`chunk/device/array.h`), under the
names of the host variants. Header-only, compiled by the program's CUDA or HIP compiler; the
CMake target `shrink_array::device` gives the include path and C++20, the program enables its
device language and links its runtime (`CUDA::cudart`, `hip::host`). Design and measurements:
[gpu_design.md](gpu_design.md), [gpu_assign.md](gpu_assign.md).

| header | names | folds a chunk back to |
|---|---|---|
| `chunk/device/zero_array.h` | `zero::DeviceArray<T, S = 1024>`, `zero::DeviceView`, `zero::DeviceWriter` | `T{}` |
| `chunk/device/zero_any_array.h` | `zero_any::DeviceArray`, `DeviceView`, `DeviceWriter` | any value |
| `chunk/device/zero_or_value_array.h` | `zero_or_value::DeviceArray`, `DeviceView`, `DeviceWriter` | `T{}` or `set_second_value(v)` |
| `chunk/device/pattern_array.h` | `pattern::DeviceArray`, `DeviceView`, `DeviceWriter` (integers) | any value, or a shared motif plus an offset (experimental) |
| `chunk/device/kokkos_adaptor.h` | `zero::KokkosArray`, `zero_any::KokkosArray`, `zero_or_value::KokkosArray`, `pattern::KokkosArray` | as above, for Kokkos codes |
| `chunk/device/arcane_adaptor.h` | `zero::ArcaneArray`, `zero_any::ArcaneArray`, `zero_or_value::ArcaneArray`, `pattern::ArcaneArray` | as above, for Arcane codes (experimental) |

S = 1024 is the GPU geometry (section 13 of gpu_design.md). What the host arrays share with the
device ones: `DeviceArray(n)` (a first arena of one buffer per chunk: no phase can exhaust it, no write is lost; it reserves the flat array's memory, `DeviceArray(n, arena_buffers, ...)` starts smaller),
`size()`, `chunk_size()`, `stats()` and `written_chunk_count()` (the chunks holding a buffer),
`compress()`. The phases: a write kernel takes `writer()` (`w.assign(i, v)`), then `finish()`;
`parallel_for_chunks(lo, hi, f)` is the library's own write loop, a phase by itself; a read
kernel takes `view()` (`v(i)`), between write phases. To and from a host array, without
decompressing: `DeviceArray(export_array(host))` or `assign(state)`, and `image()`, whose
`state` `import_array()` takes (`chunk/chunk_exchange.h`, in a host translation unit: the device
headers do not include the host arrays'). The sizing of the host arrays, from the host between
phases: `resize(n, v)` (the new elements read `v`, as `std::vector`; past `n` the chunks give
their buffers back), `reserve(n)`, `clear()`, `shrink_to_fit()` (`compress()`, the buffers in use
moved together and the free memory back to the device, the chunk tables fitted), `capacity()`, `empty()`; each invalidates the views and
writers taken before, and an array made by `DeviceArray(n)` keeps its arena of a buffer per chunk
as it grows. Not on the device: `push_back` (one `resize` per element: a phase each), iterators,
element access from the host (`to_host()` copies every element). `KokkosArray` has the same
members besides its phases (`write()` ... `end_write()`, `read()`, `parallel_for_chunks`,
`compress()`), the conversion and `to_host()` included; those that run on the device fence
Kokkos first. `bytes()` is what the chunks use, `footprint()` what the device holds for the
array, the arena's free buffers included. An array made by `DeviceArray(n)` holds about the flat size
after `compress()`, which leaves it its buffer per chunk. `shrink_to_fit()`
moves the buffers in use to the start of the arena's virtual range and gives back the rest but an
eighth of them; with no virtual range (a small array, or a device without virtual memory), only
the arenas with no buffer in use. The next `writer()` of such an array grows the arena back to a
buffer per chunk, as after a `rechunk_to()`: no phase loses a write (`fill_range` and the other range
operations do without).
`DeviceArray(n, arena_buffers, ...)` with a small first arena grows from it. A Kokkos program from creation to reads: [examples/kokkos/kokkos_getting_started.cu](../examples/kokkos/kokkos_getting_started.cu).
`ArcaneArray` is the same facade for Arcane's accelerator API: `write(queue)` and `read(queue)`
give the accesses a `RUNCOMMAND_LOOP1` captures, `end_write(queue)`, `compress(queue)`,
`resize(queue, n, v)`, `reserve(queue, n)`, `clear(queue)`, `shrink_to_fit(queue)`,
`parallel_for_chunks(queue, ...)` and the conversion wait for the `RunQueue` first and for their
own kernels after; the queue must be a CUDA or HIP one (`-A,AcceleratorRuntime=cuda`). Example:
[examples/arcane/arcane_getting_started.cc](../examples/arcane/arcane_getting_started.cc)
(`-DCHUNK_DEVICE_ARCANE=ON -DArcane_ROOT=...`).

**A fixed cost per array.** Besides its chunks, a device array holds its descriptor and bitmap
tables, a first arena with its 128 shards and its bookkeeping, the append-buffer (1024 to 4096
entries for a small array, 1% of the first arena's elements for a large one), the spare slots
(twice the chunks, 64 to 16384) and a pinned host block for its counters; its construction launches two kernels
and waits for the device, its destruction frees about fifteen allocations. On a T1000 (CUDA
13.1), `zero_any::DeviceArray<double>`: 49 KiB of device memory and 70 to 100 µs (50 to 80 to build,
22 to destroy) per array up to a chunk, 220 KiB and 105 µs at 16384 elements (128 KiB flat).
Thousands of small arrays of a few KiB, made and destroyed in a loop, cost more than they save:
the library is meant for arrays of a few hundred KiB flat and more, made once. Keep the small or
short-lived ones flat (a `Kokkos::View`, a device buffer).

The range operations of `chunk/range_ops.h` exist on the device (`chunk/device/range_ops.h`), for
every variant, each a phase of its own that waits:

| call | what it does |
|---|---|
| `fill_range(a, first, last, v)` | `[first, last)` set to `v`; a chunk it covers whole folds to `v` with no buffer where the variant can hold `v` |
| `copy_range(a, first, last, src)` | element `i` gets `src[i - first]`: a device pointer, or a contiguous container of device-accessible elements (`data()`, `size()`: a `Kokkos::View`, an Arcane `Span`, its size checked) |
| `copy_range(a, first, last, b.view(), b_first)` | from another device array, of any variant and chunk size (the copy between geometries); `a`'s own view only at the same offset |
| `transform_range(a, first, last, src, op)` | element `i` gets `op(src[i - first])`, `op` a device functor |
| `transform_ranges(a, first, last, op, b, c, ...)` | element `i` gets `op(b(i), c(i), ...)`: the sources device arrays' views (`a`'s own allowed: element `i` reads element `i`), pointers or containers |
| `read_range(a, first, last, out)` | `[first, last)` copied to device-accessible `out` |

There is no `_mt` form (they are parallel) and no drain argument (no deferred queue on the
device). The facades have them as free functions: `fill_range(a, ...)` on a `KokkosArray` (a
Kokkos fence first), `fill_range(queue, a, ...)` on an `ArcaneArray` (the queue waited for first);
a facade array is a source as is.

A chunk size chosen at run time (`chunk/device/dyn_array.h`, the `_dyn` arrays' geometry):
`zero::DeviceDynArray<T>` (and `zero_any::`, `zero_or_value::`, `pattern::`; `KokkosDynArray`,
`ArcaneDynArray` for the facades) takes a chunk size among 256, 512, 1024, 2048
(`device::DynArray<T, V, Sizes...>` for other sets). `DynArray(n, s)`, `DynArray(state)` (the
state's chunk size), `chunk_size()`, `set_chunk_size(s)` (an empty array; `false` with elements),
`rechunk_to(s)` (the elements copied into chunks of `s`: the peak is both arrays),
`analyze()` (`ChunkSizeAdvisor::analyze`, `chunk/device/rechunk.h`: the materialised windows and
model memory at S/4 .. 4S, exact), `adapt(min_gain_frac, min_gain_bytes)` (re-chunks to the least
memory past both deadbands), the sizing, `compress()`, the conversion and the range operations.
A kernel of the caller's takes the array of the moment through `visit(f)`, `f` called with the
`Array<T, S, V>&` (the facade's Array in `KokkosDynArray`, `ArcaneDynArray`); a `KOKKOS_LAMBDA` or
a `RUNCOMMAND_LOOP` lambda goes in a named functor's templated `operator()`, not in a lambda
(nvcc refuses an extended lambda inside another).

The hybrid mode (gpu_design.md 11, stage 6): `DeviceArray(n, Memory::shared)` (and the facades',
`DynArray(n, s, Memory::shared)`) keeps the descriptors and buffers in managed memory, which the
host reads and writes in place between phases -- no copy, on the GH200 and the MI300A without
migration: `host_view()` (a `View` read on the host), `host_writer()` (`w.assign(i, v)` from any
host thread, distinct elements; `w.load(i)`), then `end_host_write()` before the next kernel.
Never the host and a kernel on one array at once. `memory()` says where the array is; an array in
device memory refuses the host accesses (`std::logic_error`).

`pattern::DeviceArray` (and its facades) finds its motifs in `compress()`: a shape two whole
chunks share is admitted (64 motifs at most), and every chunk of that shape then reads
`motif[j] + offset` with no buffer of its own; `motif_count()` and `motif_bytes()` give the table.
A host `pattern::Array`'s export keeps its motif chunks both ways: `DeviceArray(state)` puts
their motifs in the table, `image()` exports them as motif chunks. A write into a motif chunk
gives it a buffer, filled from its motif (gpu_design.md 8.4).

Multidimensional views (`chunk/device/kokkos_mdspan.h`, `chunk/device/kokkos_mdspan_tile_ops.h`,
Kokkos only, experimental): the GPU counterpart of the cpp23 branch's host views (its mdspan.h), in C++20 over
`Kokkos::mdspan`. `md::view(acc, nx, ny)` (row-major) and `md::tiled_view<32, 32>(acc, nx, ny)`
(`md::layout_tiled`: tile k is chunk k when the tile has S cells, 32 x 32 at 1024, 8 x 8 x 16 in
3D) over `a.read()` (the element a value) or `a.write()` (the element a `Ref`: `f(i, j) = v`,
`f(i, j) += v`), captured by value in a `KOKKOS_LAMBDA`; `f(i, j)`, not `f[i, j]` (nvcc has no
C++23). `md::tiled_size<32, 32>(nx, ny)` is the size to give the array (the last tiles padded).
The tiles, a phase each (a Kokkos fence first), over a tiled view `g` of `a` whose tile has S
cells:

| call | what it does |
|---|---|
| `md::fill_box(a, g, {lo...}, {hi...}, v)` | the box `[lo, hi)`, clipped, set to `v`: a tile it covers comes out uniform (a constant, no buffer, where the variant holds `v`), a tile it crosses keeps its other cells, the others are not touched |
| `md::update_tiles(a, g, op)` | `v = op(v, i, j, ...)` on every cell inside the extents; a tile that comes out uniform folds |
| `md::update_tiles(a, g, op, on_uniform)` | a compressed tile first: `on_uniform(v)` true, the tile stays uniform at the new `v`, no `op` call, no buffer |
| `md::reduce_tiles(r, on_elem, on_uniform)` | a sum, one Kokkos team a tile: `on_uniform(v, cells)` once for a compressed tile, `on_elem(v, i, j, ...)` over a materialised one's cells |

The functions are device functors, named types or `KOKKOS_LAMBDA`s defined outside a function that
launches extended lambdas (nvcc refuses a local lambda type there). Sub-views:
`md::submdspan(f, slices...)` (`Kokkos::submdspan`): a row-major view takes any slices, a tiled
view `md::full_extent` or pairs `(first, last)` that start on a tile and end on one or at the
extent (else `Kokkos::abort`), and stays tiled in its parent's grid -- the tile operations take it
and touch nothing outside it. A `DynArray`'s chunk size is chosen at run time, and its kernels
take the array of the moment in `visit()`, where S is a constant: `md::chunk_tiled_view(acc, nx,
ny)` tiles it with one chunk a tile (`md::tile_shape<Rank>(S)`: 16 x 16 at 256, 16 x 32 at 512,
32 x 32 at 1024, 32 x 64 at 2048, 8 x 8 x 16 at 1024 in 3D), `md::chunk_tiled_size(s, nx, ny)`
sizes the array at run time. After `rechunk_to()` the data stays laid out for the old tile.


## Names changed in 0.3

The former names compiled until 0.3, deprecated; 0.4 removed them. A program written against
0.2 replaces them as follows (the `pmp::` spellings of the three thread functions remain).

| former name | name |
|---|---|
| `chunk/manage_ompt.h` | `chunk/phases.h` |
| `chunk/param_chunk.h` | `chunk/runtime.h` |
| `chunk/array_chunk_bits.h` | `chunk/bit_array.h` |
| `chunk/array_chunk_range_ops.h` | `chunk/range_ops.h` |
| `ParamChunk` | `Runtime` |
| `ParamChunk::init_indexes()` | `Runtime::init()` |
| `destroy_block_chunk()` | `Runtime::shutdown()` |
| `build_config::has_not_ompt` | `build_config::needs_explicit_phases` |
| `ArrayChunkBits<>` | `BitArray<>` |
| `get_second_value()` | `second_value()` |
| `get_nb_chunk_written()` | `written_chunk_count()` |
| `pmp::max_threads()`, `pmp::team_size()`, `pmp::thread_rank()` | `max_threads()`, `team_size()`, `thread_rank()` |
| `zero_one_value::Array`, `chunk/zero_one_value_array.h` | `zero_or_value::Array`, `chunk/zero_or_value_array.h` |
| `chunk_config::use_zero_one_value`, `CHUNK_VARIANT_ZERO_ONE_VALUE` | `chunk_config::use_zero_or_value`, `CHUNK_VARIANT_ZERO_OR_VALUE` |
