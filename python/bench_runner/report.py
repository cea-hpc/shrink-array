# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""End-of-run summary: CSV, error log, memory guards."""
import csv
import os
import shutil

from .builds import _variant_base, is_compression_only_config, short_config_label, virtual_base
from .settings import DEFAULT_BASELINE, SHRINK_VARIANTS
from .term import blue, bold, green, red, yellow


def _baseline_of(base, cfg, tc):
    """The baseline's entry of @p base ((cfg, tc) -> value) for @p cfg, or None. A
    compression-only config (-have-aggressive-compression) does not time the
    baseline again, its binary is the base config's: that one's entry, as the
    console does (phases/perf.py)."""
    if (cfg, tc) not in base and is_compression_only_config(cfg):
        cfg = virtual_base(cfg) or cfg
    return base.get((cfg, tc))


def _memory_guard_errors(norm, baseline_variant,
                         zero_any_vs_zero_or_value_max, vs_baseline_max):
    """Turn the memory figures flush_summary already computes into verdicts.

    norm maps (cfg, var, tc) -> (avg_time_s, peak_mem_mo_or_None, compute_s_or_None).

    Two guards, both on the same (cfg, tc) and same size declination so the
    runs processed identical data:

    1. zero_any vs zero_or_value: by design zero_any must never cost MORE memory than
       zero_or_value (it is zero_or_value plus a second constant). A ratio above
       `zero_any_vs_zero_or_value_max` is the exact signature of the Sept-2026
       regression (x2.7 at 64 threads), reported as an error.
    2. any chunk variant vs the baseline (default `vector`): a chunk build
       that uses more than `vs_baseline_max` x the plain-vector memory has lost
       its reason to exist. Off when `vs_baseline_max` is None.

    Returns a list of error strings (possibly empty)."""
    errs = []
    if not norm:
        return errs

    def _size_of(var):
        return var.split("@", 1)[1] if "@" in var else ""

    # (cfg, tc, size) -> mem, per bare variant
    by_key = {}
    for (cfg, var, tc), point in norm.items():
        mem = point[1]
        if mem is None or mem <= 0:
            continue
        by_key[(cfg, tc, _size_of(var), _variant_base(var))] = mem

    if zero_any_vs_zero_or_value_max is not None:
        for (cfg, tc, sz, base), mem in by_key.items():
            if base != "zero_any":
                continue
            ref = by_key.get((cfg, tc, sz, "zero_or_value"))
            if ref is None:
                continue
            ratio = mem / ref
            if ratio > zero_any_vs_zero_or_value_max:
                errs.append(
                    f"MEMORY REGRESSION [zero_any vs zero_or_value] "
                    f"cfg={short_config_label(cfg)} threads={tc} size={sz or '-'}: "
                    f"zero_any={mem:.0f} Mo, zero_or_value={ref:.0f} Mo, "
                    f"ratio={ratio:.2f} > {zero_any_vs_zero_or_value_max}"
                )

    if vs_baseline_max is not None:
        # The baseline (vector) has no size declination: matched on (cfg, tc)
        # with any size.
        base_mem = {}
        for (cfg, tc, _sz, base), mem in by_key.items():
            if base == baseline_variant:
                base_mem.setdefault((cfg, tc), mem)
        for (cfg, tc, sz, base), mem in by_key.items():
            if base == baseline_variant or base not in SHRINK_VARIANTS:
                continue
            ref = _baseline_of(base_mem, cfg, tc)
            if ref is None:
                continue
            ratio = mem / ref
            if ratio > vs_baseline_max:
                errs.append(
                    f"MEMORY REGRESSION [{base} vs {baseline_variant}] "
                    f"cfg={short_config_label(cfg)} threads={tc} size={sz or '-'}: "
                    f"{base}={mem:.0f} Mo, {baseline_variant}={ref:.0f} Mo, "
                    f"ratio={ratio:.2f} > {vs_baseline_max}"
                )
    return errs


def _normalise(results):
    """@p results ((cfg, var, tc) -> (avg, mem, compute), (avg, mem) or avg alone)
    with every value a triple."""
    return {k: ((v if isinstance(v, tuple) else (v,)) + (None, None))[:3] for k, v in results.items()}


def time_speedup(ref, point):
    """(speedup, on_compute) of @p point over the baseline's @p ref, both (wall,
    compute or None) in seconds: on the computation time (the timed iterations)
    when both have it, else on the wall time, never one against the other. The
    wall time holds the fill and the process's start and exit, the same for every
    variant: they pull its ratio towards 1. None without a positive time."""
    on_compute = ref[1] is not None and point[1] is not None
    a, b = (ref[1], point[1]) if on_compute else (ref[0], point[0])
    return (a / b if b > 0 else None), on_compute


def write_summary_csv(results, summary_csv, baseline_variant=DEFAULT_BASELINE):
    """Write the CSV of @p results, whole or not at all: to a file beside it,
    then renamed (the job can be killed at any moment, see save_partial)."""
    norm = _normalise(results)
    base = {(cfg, tc): v for (cfg, var, tc), v in norm.items() if var == baseline_variant}
    tmp = summary_csv + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Config", "Variant", "Threads", "AvgTime_s", "PeakMem_Mo",
                    "Speedup_vs_baseline", "MemRatio_vs_baseline",
                    "MemSaved_Mo_vs_baseline", "AvgCompute_s"])
        for (cfg, var, tc), (avg, mem, compute) in sorted(norm.items()):
            mem_str = f"{mem:.1f}" if mem is not None else ""
            speedup_str = mem_ratio_str = mem_saved_str = ""
            ref = _baseline_of(base, cfg, tc) if var != baseline_variant else None
            if ref is not None:
                base_time, base_mem, base_compute = ref
                # Time speedup (>1 = faster than baseline).
                speedup, _ = time_speedup((base_time, base_compute), (avg, compute))
                if speedup is not None:
                    speedup_str = f"{speedup:.3f}"
                # Memory ratio (>1 = uses less memory than baseline) + absolute saving.
                if mem is not None and base_mem is not None and mem > 0:
                    mem_ratio_str = f"{base_mem / mem:.3f}"
                    mem_saved_str = f"{base_mem - mem:.1f}"
            w.writerow([short_config_label(cfg), var, tc, f"{avg:.6f}", mem_str,
                        speedup_str, mem_ratio_str, mem_saved_str,
                        f"{compute:.6f}" if compute is not None else ""])
    os.replace(tmp, summary_csv)


def save_partial(results, summary_csv, errors_log, baseline_variant=DEFAULT_BASELINE):
    """The results so far on disk, after each measured point: a SIGKILL (a job
    past its grace period, the OOM killer) leaves no time for flush_summary.
    Best effort: never stops the campaign."""
    try:
        write_summary_csv(results, summary_csv, baseline_variant)
    except OSError:
        return
    keep_run_outputs(summary_csv, errors_log)


def flush_summary(results, errors, summary_csv, errors_log, elapsed_min,
                  interrupted, baseline_variant=DEFAULT_BASELINE,
                  mem_zero_any_vs_zero_or_value_max=None, mem_vs_baseline_max=None):
    """Write CSV + log — called even when interrupted.

    results maps (cfg, var, tc) -> (avg_time_s, peak_mem_mo_or_None, compute_s_or_None).
    The CSV also carries, for non-baseline variants, the time speedup (see
    time_speedup) and the memory ratio vs the baseline variant (same cfg +
    thread count).

    Memory guards (see _memory_guard_errors) are evaluated here, once every
    run is in, and appended to `errors` so they count as real failures.
    """
    label = "interrupted" if interrupted else "finished"
    done_dot = blue("🔵") if not interrupted else yellow("🟡")
    print(bold(f"\n{done_dot} Test {label} in {elapsed_min:.2f} minutes."))

    # Memory verdicts: computed from the same figures the CSV reports, but a
    # bad ratio is a FAIL, not a column in a spreadsheet.
    mem_errs = _memory_guard_errors(_normalise(results), baseline_variant,
                                    mem_zero_any_vs_zero_or_value_max, mem_vs_baseline_max)
    if mem_errs:
        for e in mem_errs:
            print(red("⚠️  " + e))
        errors.extend(mem_errs)

    if errors:
        print(red(f"⚠️  {len(errors)} error(s) detected — see {errors_log}"))
        with open(errors_log, "w") as f:
            f.write("\n\n".join(errors))
    else:
        print(green("✅ No crash or error detected."))

    write_summary_csv(results, summary_csv, baseline_variant)
    print(f"📄 Summary written to {summary_csv}")
    keep_run_outputs(summary_csv, errors_log)


def keep_run_outputs(summary_csv, errors_log):
    """Copy this run's CSV, errors log and failure list to $CHUNK_BENCH_KEEP_DIR
    (shrink_gui: the run's own directory). The output directory is shared by
    every run of an architecture and each one rewrites these files: the copy
    is what lets the window show, or compare, a run after the next one."""
    keep = os.environ.get("CHUNK_BENCH_KEEP_DIR")
    if not keep:
        return
    cases = os.path.join(os.path.dirname(os.path.abspath(errors_log)), "failed_cases.jsonl")
    for p in (summary_csv, errors_log, cases):
        try:
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(keep, os.path.basename(p)))
        except OSError:
            pass
