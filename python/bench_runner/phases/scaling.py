# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Phase 4: scalability guard (omp-llvm, omp-gnu)."""
import sys

from .. import killinfo, share
from ..builds import (
    _run_dir, int64_variant, resolve_exe, short_config_label, skip_variant_on_config,
)
from ..parsing import parse_compute_time_s
from ..progress import CONFIG_W, VARIANT_W
from ..runs import _append_error_now, effective_timeout, run_cmd
from ..settings import (
    SCALING_CONFIGS, SCALING_FALLBACK_DIVISOR, SCALING_FALLBACK_ITER_MAX, SCALING_ITER_MAX,
    SCALING_MAX_SLOWDOWN, SCALING_MULTIPLY, SCALING_NUMA_INTERLEAVE, SCALING_REFERENCE_VARIANT,
    SCALING_THREADS, SCALING_TIMEOUT,
)
from ..term import _hms, bold, cyan, dim, green, red, yellow


def run_scaling_phase(args, extra_ldpath, errors):
    """Scalability guard: one perf run per thread count and per variant, on
    omp-llvm and omp-gnu (SCALING_CONFIGS).

    The averaged perf phase answers "how fast", this one answers "does it
    still scale". It runs EVERY perf binary of the sweep (--variants x --sizes,
    as the perf phase does, plus vector as the reference curve even when
    --variants leaves it out) over SCALING_THREADS (4..320) with a shrunk
    workload, prints each curve with the speedup against its first point, and
    FAILS when a point is slower than the BEST point of the same variant so far
    by more than SCALING_MAX_SLOWDOWN (1.25: a single run has spread, the top
    of the curve legitimately plateaus, and on a hybrid machine the points past
    the performance cores are genuinely slower -- a serialised pass shows up as
    1.5x and beyond). Each variant is its own curve: a regression confined to
    one container (a lock only zero_or_value takes, a pass only zero runs) is
    exactly what a single-variant guard would miss.

    A point is the run's computation time (shrink_bench's "Elapsed time
    computation", the timed iterations), its wall time beside it: the fill and
    initialisation before them are first-touch work the runtime and the kernel
    dominate. On GH200 (job 1244209, 2026-12-09) llvm zero_any@dyn went from
    8.07 s to 10.35 s wall between 128 and 256 threads, x1.28, while its
    computation went 4.36 s -> 4.60 s, as gnu's (4.34 -> 4.54): the 2.3 s were
    the init loops under libomp, and the guard failed on them. A curve one of
    whose points does not print the computation time is read on the wall time
    from that point on, against the best wall time, never one against the other.

    Everything it needs is a constant at the top of this file, deliberately:
    seven knobs for a guard that either says "still scales" or names the point
    where it stopped would be seven ways to make its verdict unreadable.
    --skip-scaling turns it off, and it runs in EVERY mode -- most of all in
    --mode fast, whose perf sweep is the 64-thread point alone. The mode sets
    its configs, threads and sizes (MODE_PRESETS "scaling"): fast keeps a short
    curve (llvm, dyn, 16/64/128 threads).

    Why these two configs: LLVM is the fastest of the matrix, hence the one
    whose curves are worth believing; GNU is the one without OMPT, whose
    phase-end path differs (see SCALING_CONFIGS). The allocator, aggressive-
    compression and stats configs would add runs, not information.
    The binaries are the int64 ones at --multiply 2 (past INT_MAX elements) and
    --iter_max 500 (see SCALING_MULTIPLY): a REGRESSION signal on the 64-bit
    path at full scale, not a measurement campaign. A config built without
    the int64 binaries falls back to its 32-bit ones at --divisor 50
    --iter_max 200 (SCALING_FALLBACK_*). The thread counts
    the machine cannot honour (more than CHUNK_PMP_MAX_THREADS / the CPUs
    present) are dropped with a note rather than measured against an
    oversubscribed run. The runs never go through numactl --interleave
    (SCALING_NUMA_INTERLEAVE): the guard measures the library, not a memory
    placement imposed from outside.

    An OOM kill ends its curve: the arrays are the same size at every thread
    count, so the next points would be killed the same way, each one reported
    -- four lines for one fact. A shrink variant killed so is one error (its
    memory is the library's business); the reference, vector, is not an error
    at all: it holds the uncompressed arrays, so it is the first not to fit a
    job sized for the compressed ones. Its curve is reported missing and the
    others are still guarded, each against its own best point.
    """
    print(cyan(bold("\n📈 Scalability guard — "
                    + ", ".join(short_config_label(c) for c in SCALING_CONFIGS))))

    # Oversubscription measures the scheduler, not the library: drop the
    # points the machine cannot run one thread per CPU.
    ncpu = args.max_threads
    wanted  = getattr(args, "scaling_threads", None) or SCALING_THREADS
    threads = [t for t in wanted if t <= ncpu]
    dropped = [t for t in wanted if t > ncpu]
    if dropped:
        print(dim(f"   {ncpu} CPUs: thread count(s) {dropped} dropped (would oversubscribe)"))
    if len(threads) < 2:
        print(dim("   (fewer than two usable thread counts -- skipped)"))
        return 0, 0

    args_int64 = ["--mode", "perf", "--no_io",
                  "--multiply", str(SCALING_MULTIPLY),
                  "--iter_max", str(SCALING_ITER_MAX)]
    args_32bit = ["--mode", "perf", "--no_io",
                  "--divisor", str(SCALING_FALLBACK_DIVISOR),
                  "--iter_max", str(SCALING_FALLBACK_ITER_MAX)]

    # vector first: the reference every other curve is read against. The
    # mode may keep only some sizes (args.scaling_sizes, None = all).
    sizes = getattr(args, "scaling_sizes", None)
    scaling_vars = [SCALING_REFERENCE_VARIANT] + [
        v for v in args.variants
        if v != SCALING_REFERENCE_VARIANT and (sizes is None or v.rsplit("@", 1)[-1] in sizes)]

    n_pass = n_total = 0
    n_curves = 0
    failed_vars = []
    oom_reference = []  # labels of the configs whose reference curve did not fit
    for config in getattr(args, "scaling_configs", None) or SCALING_CONFIGS:
        label = short_config_label(config)
        if config not in args.configs:
            print(dim(f"   ({label} not in --configs -- skipped)"))
            continue
        # --pool: the unit is scaling/<config>, all its curves (each one is
        # read against its own best point, nothing crosses configurations).
        if not share.take("scaling", config, label):
            continue

        candidates = [v for v in scaling_vars if not skip_variant_on_config(v, config)]
        variants   = []
        missing    = []
        for var in candidates:
            exe = resolve_exe(args.build_root, config, int64_variant(var), "perf")
            if exe:
                variants.append((var, exe))
            else:
                missing.append(var)

        if variants:
            bench_args = args_int64
            if missing:
                print(dim(f"   (no int64 binary in {label} for {', '.join(missing)} -- skipped)"))
        else:
            # No int64 binary at all in this config: fall back to its 32-bit
            # ones, on the shrunk workload (SCALING_FALLBACK_*).
            bench_args = args_32bit
            for var in candidates:
                exe = resolve_exe(args.build_root, config, var, "perf")
                if exe:
                    variants.append((var, exe))
                else:
                    print(dim(f"   (no {var} perf binary in {label} -- skipped)"))
            if not variants:
                print(dim(f"   (no perf binary in {label} -- skipped)"))
                continue
            print(yellow(f"   {label}: no int64 binary (built without -DSHRINK_BENCH_INT64=ON) -- "
                         f"32-bit fallback, {' '.join(bench_args[3:])}"))
        is_int64 = bench_args is args_int64
        n_curves += len(variants)

        for var, exe in variants:
            rdir = _run_dir(args.output_dir, "scaling", label, var)
            v_pass = v_total = 0
            # Per metric: the best point and the first one. The curve is read
            # on the computation time while every point prints it, on the wall
            # time of the whole run otherwise (see the docstring).
            best = {"compute": None, "wall": None}      # metric -> (threads, seconds)
            first = {"compute": None, "wall": None}
            use_compute = True
            for tc in threads:
                v_total += 1
                lead = (f"{dim(_hms())} {label[:CONFIG_W]:<{CONFIG_W}} | "
                        f"{var[:VARIANT_W]:<{VARIANT_W}} | {tc:3}th | ")
                sys.stdout.write("\r" + lead + "running…       ")
                sys.stdout.flush()

                printed = {}
                ok, dur, code, err_tail, _ = run_cmd(
                    [exe] + bench_args, {"OMP_NUM_THREADS": str(tc)},
                    (max(SCALING_TIMEOUT, effective_timeout(args.timeout, args.timeout_per_thread, tc))
                     if is_int64 else effective_timeout(args.timeout, args.timeout_per_thread, tc)),
                    extra_ld_library_path=extra_ldpath, cwd=rdir, numa_mode=SCALING_NUMA_INTERLEAVE,
                    on_stdout=lambda s, p=printed: p.__setitem__("compute", parse_compute_time_s(s)))

                if not ok:
                    oom = killinfo.OOM_KILL_MARK in (err_tail or "")
                    rest = threads[threads.index(tc) + 1:]
                    if oom and var == SCALING_REFERENCE_VARIANT:
                        # The reference does not fit the job: not the library's
                        # failure, and every later point would be killed too.
                        v_total -= 1
                        oom_reference.append(label)
                        sys.stdout.write("\r" + lead + yellow(
                            "killed by the OOM killer: the uncompressed reference does not fit the job's "
                            "memory -- curve skipped" + (f" ({', '.join(map(str, rest))}th not run)" if rest else ""))
                            + "\n")
                        sys.stdout.flush()
                        break
                    sys.stdout.write("\r" + lead + red("FAIL") + f" (code {code})\n")
                    _entry = (f"SCALING_RUN_FAIL: {exe} {' '.join(bench_args)} threads={tc} code={code}\n"
                              f"  stderr_tail:\n    " + err_tail.replace('\n', '\n    '))
                    if oom and rest:
                        _entry += (f"\n  the arrays are the same size at every thread count: "
                                   f"{', '.join(map(str, rest))} threads not run")
                    errors.append(_entry)
                    _append_error_now(args.errors_log, _entry)
                    sys.stdout.flush()
                    if oom:
                        break
                    continue

                comp = printed.get("compute")
                if comp is None or comp <= 0:
                    use_compute = False          # this point has no computation time: wall from here on
                metric = "compute" if use_compute else "wall"
                val = comp if use_compute else dur
                values = {"wall": dur, "compute": comp}
                for m, v in values.items():
                    if v is not None and v > 0 and first[m] is None:
                        first[m] = v

                best_t, best_val = best[metric] if best[metric] else (None, None)
                speedup = first[metric] / val if val > 0 else 0.0
                ratio   = (val / best_val) if best_val else 1.0
                regress = best_val is not None and ratio > SCALING_MAX_SLOWDOWN

                note = f" x{speedup:5.2f} vs {threads[0]}th"
                if best_val is not None:
                    note += f", {ratio:4.2f}x the best ({best_t}th)"
                note += f" (wall {dur:.2f}s)" if use_compute else " (wall: no computation time)"
                if regress:
                    sys.stdout.write("\r" + lead + red(f"{val:7.2f}s") + red(note) + "\n")
                    wall_best = best["wall"]
                    _entry = (f"SCALING_REGRESSION: {label} "
                              f"{var} {metric} best {best_t}th {best_val:.2f}s -> {tc}th {val:.2f}s "
                              f"({ratio:.2f}x, limit {SCALING_MAX_SLOWDOWN})"
                              + (f"; wall {wall_best[1]:.2f}s ({wall_best[0]}th) -> {dur:.2f}s"
                                 if use_compute and wall_best else "")
                              + f"\n  ({' '.join(bench_args)})\n")
                    errors.append(_entry)
                    _append_error_now(args.errors_log, _entry)
                else:
                    v_pass += 1
                    sys.stdout.write("\r" + lead + bold(f"{val:7.2f}s") + dim(note) + "\n")
                sys.stdout.flush()
                for m, v in values.items():
                    if v is not None and v > 0 and (best[m] is None or v < best[m][1]):
                        best[m] = (tc, v)
            n_pass  += v_pass
            n_total += v_total
            if v_pass != v_total:
                failed_vars.append(f"{label}/{var}")

    if oom_reference:
        print(yellow(f"   {SCALING_REFERENCE_VARIANT} (reference) did not fit the job's memory on "
                     f"{', '.join(oom_reference)}: no reference curve there (more memory for the job: "
                     "#MSUB -M / --mem)"))
    if n_total == 0:
        tag = yellow("nothing to run")
    elif n_pass == n_total:
        tag = green(f"{n_pass}/{n_total} points scale ({n_curves} curves)")
    else:
        tag = red(f"{n_pass}/{n_total} points scale ({n_curves} curves; "
                  f"failing: {', '.join(failed_vars)})")
    print(f"   Scalability: {tag}")
    return n_pass, n_total
