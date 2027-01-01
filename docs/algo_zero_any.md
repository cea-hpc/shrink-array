# The zero_any::Array algorithm

> French version: [algo_zero_any_fr.md](algo_zero_any_fr.md).

> Status: end of September 2026. This document describes what `zero_any` does **differently** from `zero_or_value`;
> the common machinery (proxies, deferred writes, read barrier, in-flight compression,
> range operations) is described in [algo_zero_or_value.md](algo_zero_or_value.md), and the
> dynamic geometry in [adaptive_rechunk.md](adaptive_rechunk.md). When in
> doubt, the code is the reference.
>
> Figures given without a machine or a date were measured during the development, before 0.3.0, and
> their conditions were not recorded: read them as orders of magnitude.

***

## 1. What `zero_any` compresses

`zero_or_value` compresses to zero or to **one** second value, declared for the whole array. `zero_any`
compresses to zero or to **any value**, chosen **chunk by chunk**: a chunk
uniform at 3.5 and its neighbour uniform at −1 are both compressed, without declaring anything.

| state | type (1 byte per chunk) | `values` points to |
|---|---|---|
| compressed to zero | 0 | the shared constant buffer `first_value_buffer_` |
| compressed to a second value | 1 | the **identifier** of this value in the registry (§3) |
| materialised | — | a buffer owned by the chunk |

A chunk compressed to a second value therefore owns no buffer: it points to an
identifier, shared by **all** the chunks, of all the arrays of the same type,
that have this value. Nothing is stored there: a read tests whether `values` lies in the registry's
region and, if so, takes the value from the registry's table. The other variants have no such test.
`bool` is the exception: its only second value, `true`, has one real shared array.

The library: `shrink_array::zero_any` (it defines `CHUNK_VARIANT_ZERO_ANY`). Code: `chunk/internal/zero_any_chunk.h`, `chunk/zero_any_array.h`,
`internal/zero_any_chunk_inline.h`, `internal/zero_any_array_inline.h`, `internal/zero_any_proxy.h`,
`internal/zero_any_proxy_inline.h`, `internal/second_value_registry.h`.

## 2. Per-chunk metadata

Each array has, indexed by its number (`array_id`), three rows with one entry per chunk:

| row | size per chunk | content |
|---|---|---|
| `const_slots` | 1 byte | the constant type (0 or 1) |
| `array_second_value` | `sizeof(T)` bytes by default | the chunk's second value |
| `candidate_flags` | 1 byte | "already in compression list" |

With the CMake option **`CHUNK_SECOND_VALUE_INDEXED`** (disabled by default), the second-value
slot of types larger than 4 bytes holds the value's **identifier** in the registry
(4 bytes) instead of the value (8 for a `double`, 16 for a complex): −3.8% memory
on the reference run of 50 million chunks, but +3% write time (one more dependent
read on each write to a materialised chunk). Reserve it for workloads limited
by memory rather than by write throughput.

These rows make `zero_any` the variant with the most expensive metadata per chunk (16 bytes
of object, plus 2 bytes and `sizeof(T)`), and therefore the one that gains the most from growing its chunks:
see [adaptive_rechunk.md](adaptive_rechunk.md).

When a storage is destroyed (the array's end of life, or the old storage of a rechunk), its
three rows are **freed** (`zero_any::Proxy::clear_chunk_tables`), not just emptied. Until
September 2026, `clear()` kept their capacity, and each rechunk left the rows of
the old storage behind: 3.5 GB on the benchmark, with 15 rechunked arrays.

## 3. The second-value registry

`second_value_registry.h`. For each element type, a registry **unique to the process**
(`GlobalVecHolder`) gives an identifier to each distinct second value encountered.

- It is organised as chained **segments of 64 slots**, rather than as a resizable
  array: registering a new value never invalidates a pointer that another
  thread holds.
- Finding a value that is **already known** (the case for every chunk after the first one for each
  value) is a **lock-free** lookup in a hashed index. Only a truly
  new value takes the insertion lock (`insert_mutex`).
- A value is **written in the table before its identifier is published** (write with *release*
  semantics): a chunk adopts it only by installing the identifier as its `values` pointer.
- To know whether a chunk is compressed to a second value, it is enough to test whether its
  pointer falls within the registry **region** (`region_contains`).
- Nothing is stored in the region: a slot is an **identifier**, and the value is read from
  the **value table** (`value_by_id`, one `T` per identifier). The region and the table are
  two `mmap(MAP_NORESERVE)` reservations made at the type's first array: address space only.
  The region is never backed (an access to it faults); the table's pages are backed as identifiers
  are handed out and given back at the last clear, and the table is
  sized by `CHUNK_SECOND_VALUE_ID_LIMIT` when it is set. Until November 2026 the table was a static
  array of 4 Mi values per element type (32 MiB of bss for a `double`, 332 MiB in all in the
  benchmark): free while untouched for a trivial type, but a type whose default constructor is
  not `constexpr` touched all of it at startup, and every type counted against `RLIMIT_AS` and,
  under strict overcommit, the commit charge. The price is one more load (the table's
  pointer) on reading a second value back.
- A value, once registered, stays until the last array of the type is destroyed, **or**
  until `reclaim_second_values()` runs at a sequential point: it marks the values still
  referenced (chunks compressed to them, per-chunk second-value slots) over every array of
  the type and frees the others, whose identifiers are then reused. Without it, a workload
  that produces a very large number of distinct values makes the registry grow until its
  identifiers run out; past that, a chunk at a new constant stays materialised (its values
  right, its buffer kept; `second_value_stats().exhausted` counts the refusals; a warning
  says it when it happens, and their count when the last array of the type goes). In the benchmark, `CHUNK_BENCH_ULONG_BANDS`
  limits the number of distinct values of the `unsigned long` array, `CHUNK_LOG=compress=info`
  prints the state of the registry and `CHUNK_SECOND_VALUE_RECLAIM=N` reclaims every N iterations.

`find_or_register_second_value(value, slot)` registers the value if needed, writes it into the
chunk's second-value slot, and returns the identifier to install, as a pointer.

## 4. When a chunk becomes a compression candidate

In addition to the criterion common to the two-constant variants (a write of one of the
chunk's constants over something else), `zero_any` puts a chunk in the list in cases of
its own:

- **discovery**: a write of a non-zero value into a chunk that does not yet have a
  second value; this is how it discovers one;
- **change**: in a chunk that has a second value, a write of a value other than this
  second value, different from the value it replaces. The chunk may be becoming uniform at
  a third value, regardless of what the last write replaced: a region painted over another one ends
  with writes over values that are neither constant. Do not narrow it to writes that leave
  the second value: a chunk compressed once at V, then made uniform at W over other values,
  would never be put back in the list (`mark_path_validation`, scenario D);
- **elsewhere** (the types the filter below can read: the scalars, and part by part
  `std::complex`, `std::array` and the aggregates declared with `CHUNK_VALUE_IDENTITY`): a write of a value that is
  neither zero nor the chunk's second value, over any value, including the value it replaces. A rule limited to writes that leave V missed a chunk
  compressed at V, then rewritten with varied data, then uniformly at W: no write left V, and
  the chunk stayed materialised until a `compress()` (`shrink_to_fit()` only drains the lists). The pass
  compresses it at W (it scans against the chunk's first element, not the registered value).

All these cases are filtered by a **necessary condition** (`may_become_uniform`): two
other elements of the chunk (the first and the last, or their neighbours if one of them is
the written element) already hold the written value. Without this filter, a chunk of varied data
was put in the list, re-read, found non-uniform, removed, then put back in the list by the next
write: ~3 µs per write on `shrink_bench_omp_zero_any_256` at 64 threads.

**A known limit, left alone on purpose.** The filter is asked before the store. Two threads that
complete a chunk at the same moment, one on its first element and one on its last, can each miss the
other's store: neither queues the chunk, which stays materialised although uniform. The values are
right, and `compress()` called outside a region folds it. A fix was measured on 2026-12-22 (the write
of one of these two elements asks again after its store, behind a full fence) and not kept:

- *what is lost without it*: on Turin, filling 65,536 chunks with one value, at most 2 stayed
  materialised (4 KiB out of 128 MiB) and the median was 0, over six loop schedules at 32, 160 and 320
  threads and with 64 threads on 32 cores; only `schedule(dynamic, 100)`, which cuts across the chunks,
  lost any. `shrink_bench_omp_zero_any_256` ends with the same memory with and without the fix, and no
  gain shows on its peak (12 runs of each at 32 and 160 threads);
- *what the fix costs*: `a[i] += x` 4 to 7 % slower on Turin (32 and 160 threads), about 7 % on Grace
  (144 threads), on `access_cost_zero_any_256`.

## 5. The compression pass

Same sequence as for the other variants (reservation of the candidates, compression window,
re-read), with two lists at the end of the re-read (`classify_candidate`, which compares
each element with the first element of the chunk):

- chunks **uniform at zero** are compressed to type 0: `values` goes back to `first_value_buffer_`;
- chunks **uniform at another value** are compressed to type 1:
  `find_or_register_second_value` registers the value and returns its identifier, which
  `compress_to_constant` installs by CAS as the chunk's `values` pointer.

The freed buffer joins the thread's reuse list after the read sections' grace period. The
trigger threshold is
`total_chunk_create / (50 × number of threads)`, with a floor of 500 candidates (constants of
`zero_any_chunk_def.h`).

An array built with a `CompressOnly` list ([api.md](api.md), section 3) is compressed only to zero and
to the listed values: the pass leaves a chunk uniform at another value materialised, and registers
nothing. `compress()`, outside a region, drains the lists, then compresses the uniform chunks that no
write had queued; inside one, it only takes the calling thread's candidates (nothing with
`CHUNK_PHASES=between`).

The course of the pass, in the style of §8.4 of [algo_zero_or_value.md](algo_zero_or_value.md):

```mermaid
flowchart TD
    A["perform_compression: flush_deferred,<br/>then make_block_compression"] --> B{"flush in progress?<br/>(block_pass_yields_to_flush)"}
    B -->|yes| B1["give up, nothing marked"]
    B -->|no| C["steal_mark every candidate"]
    C --> D{"CompressionManager::start"}
    D -->|declined| D1["steal_unmark all, give up"]
    D -->|accepted| E["classify_candidate at the entry's size:<br/>scan_constants against 0 and element 0"]
    E -->|"all = 0"| F["list compressible_to_first"]
    E -->|"all = element 0"| G["list compressible_to_second"]
    E -->|"otherwise"| N["steal_unmark at once"]
    F --> F1["compress_to_constant, type 0: slot reset,<br/>type slot 0, CAS values -> first_value_buffer_"]
    G --> G1["find_or_register_second_value: value registered,<br/>written in the slot, then compress_to_constant, type 1:<br/>CAS values -> the value's identifier"]
    F1 --> R["free_block_to_pool after a grace period,<br/>steal_unmark"]
    G1 --> R
    R --> K["queue flags: hand_back after the scan, release at the end,<br/>written meanwhile -> queued again,<br/>trigger's chunk queued again, finish()"]
    N --> K
```

What differs from `zero_or_value`: one candidate list per rank
(`get_zero_any_candidates`), not one per second value; the second constant is the
chunk's element 0, registered only now; the chunk's metadata (slot, type) is written **before**
the CAS (`block_clear_common`). Sequential builds run the same pass, without the marks and
without `start` / `finish`.

## 6. The write

The write path is that of `zero_or_value` (§6 of [algo_zero_or_value.md](algo_zero_or_value.md)), with
these differences:

- the second value to compare against is **the chunk's**, read from its metadata row, and not
  the array's;
- no second-value shortcut before the engine: writing the chunk's second value is a no-op inside
  the write body, when the chunk is compressed to it (`handle_no_bool_assignment`) or the element
  already holds it (`perform_core_assignment`);
- the chunk is marked **before** the store (`mark_for_compression_before_store`), with the
  criteria of §4;
- writing a value different from its constant into a compressed chunk materialises it,
  pre-filled with **this constant**, behind `wait_before_materialise`;
- in sequential builds, the engine calls `perform_compression` after every write; it does
  nothing below half the trigger threshold. The candidates left wait for
  `finalize_parallel_phase()`, `compress_all()` or `compress()`, in a sequential build too.

The proxy finds the chunk's metadata rows through the array number. An
"armed" variant, where the write `operator[]` gave the proxy the row addresses directly,
was removed: its gain (~0.4% on `shrink_bench_omp_zero_any_256` at 64 threads) did not justify
the resynchronisation invariant it imposed on each reallocation of the rows.

The course of a write in a threaded build (OpenMP or std): the engine steps are those of §7.2 of
[algo_zero_or_value.md](algo_zero_or_value.md), compressed here; the rest is where `zero_any`
differs (for `bool`, `handle_bool_assignment` plays the same part, with `true` as the second
value).

```mermaid
flowchart TD
    A["zero_any::ProxyImpl::assign_impl"] --> B{"0 on a first_value_buffer_ chunk,<br/>no deferred operation pending?<br/>(is_first_value_equal_to)"}
    B -->|yes| B1["nothing to do"]
    B -->|no| C["engine of 7.2 (write_with_optional_lock_with_set_ptr):<br/>deferred operations, wait_out_compressor,<br/>announce_write"]
    C --> D{"re-check:<br/>compressor?"}
    D -->|yes| D1["end_write + DEFERRED write<br/>(lbd_equal_asynch)"]
    D -->|no| E["body handle_no_bool_assignment:<br/>load values, arm the chunk's second-value slot"]
    E --> F{"chunk at its second value<br/>and value = that value?"}
    F -->|yes| F1["nothing to do"]
    F -->|no| G{"BEFORE the store: a constant written<br/>over something else, or discovery / departure /<br/>elsewhere passing may_become_uniform?"}
    G -->|yes| G1["queue_as_candidate"]
    G -->|no| H
    G1 --> H{"perform_core_assignment:<br/>state of the chunk?"}
    H -->|"element already = value = second value"| K
    H -->|"first_value_buffer_"| H1["create_value: pre-filled with 0,<br/>CAS against first_value_buffer_"]
    H -->|"second value"| H2["create_value: pre-filled with the<br/>chunk's second value, CAS against it"]
    H -->|"materialised"| I
    H1 --> I["store_value_at"]
    H2 --> I
    I --> K["end_write + housekeeping of 7.2<br/>(trigger_compression_if_needed)"]
```

`wait_before_materialise` returns at once on this path (the writer's own flag is on the chunk),
and a lost CAS in `create_value` recycles the buffer.

## 7. What `zero_any` does differently during a rechunk

The general sequence is the one in [adaptive_rechunk.md](adaptive_rechunk.md) §4, with
three differences:

- **the advisor counts as compressible** any uniform sub-block, at any value,
  since each chunk can register its own. With the rule of the other variants
  (only zero or the array's second value), its predictions towards finer sizes
  were off by +80%;
- **direct installation of constants**: a new chunk whose sources are all at
  the **same** second value receives it directly (registration in the registry, type 1,
  second-value slot), with no buffer and no copy. The fill phase goes from 35 to
  5 ms, and up to 640 MB of touched pages per array are avoided;
- **lazy affinity** by default: an array gets its own slabs only at its first
  rechunk, which makes a dynamic run start exactly like the static one at the same size.

## 8. Results

On `shrink_bench` (64 threads), dynamic `zero_any`, with all arrays handed to the
decider, ends at **6.0 GB**, compared with 7.3 GB for static 256 and 12.7 GB for static
64, whose memory it has at the start. It is the variant that benefits the most from the dynamic
geometry: its per-chunk metadata is the heaviest, and its chunks compressed to
varied values make the fine sizes useful at the start.
