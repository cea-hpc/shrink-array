# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Phase 2: the timed sweep -- every perf binary over its thread counts."""
import sys

from .. import share
from ..builds import is_compression_only_config, is_threaded_config, short_config_label, skip_variant_on_config
from ..parsing import parse_compute_time_s
from ..progress import _prog, get_progress_bar
from ..report import save_partial, time_speedup
from ..runs import _append_error_now, effective_timeout, run_with_rebuild_retry
from ..settings import PERF_TIMEOUT_BASELINE_FACTOR, config_env
from ..term import bold, cyan, dim, green, red, yellow


def run_perf_phase(args, plan, counter, errors, results):
    """Time every (config, variant, thread count), --reps_perf runs where the
    policy says so, and record (average wall time, peak memory, average
    computation time) in results, the summary CSV rewritten at each point."""
    print(cyan(bold(f"\n🚀 Performance — threads {args.threads}")))
    baseline_times = {}
    baseline_computes = {}
    baseline_mems  = {}
    unit = None
    for cfg in args.configs:
        # Baseline per (variant, tc): time of the baseline_variant for
        # this tc, on this config. A compression-only config (e.g.
        # -have-aggressive-compression) does NOT re-run vector — its
        # binary is identical to the base config — so it inherits the
        # baseline captured on the preceding base config instead of
        # resetting it.
        if not is_compression_only_config(cfg):
            baseline_times = {}
            baseline_computes = {}
            baseline_mems  = {}
        # --pool: the unit is perf/<base config>, the compression-only
        # configs that follow it (the ones inheriting its baseline above)
        # included -- done by the job that claimed the base, which has the
        # baseline. One before any base config has none to inherit: a unit
        # of its own.
        if unit is None or not is_compression_only_config(cfg):
            unit = cfg
        if not share.take("perf", unit, short_config_label(cfg) if cfg == unit
                          else f"{short_config_label(cfg)} (with {short_config_label(unit)})"):
            counter.skip(_perf_runs(plan, cfg))
            continue
        for var in args.variants:
            if skip_variant_on_config(var, cfg):
                continue
            exe = plan.perf_exes.get((cfg, var))
            if not exe:
                continue

            for tc in plan.threads_for(var, cfg):
                run_times = []
                run_mems  = []
                run_computes = []
                _reps = plan.reps_perf_for(var, tc, cfg)
                _timeout = effective_timeout(
                    args.timeout, args.timeout_per_thread, tc)
                # Never shorter than a multiple of the baseline's time at this
                # thread count (run first, on this config): a serial build's
                # vector takes 90-120 s at --mode perf on aarch64, its zero_any
                # 2.4x that, and its _dyn runs went past the flat 300 s --
                # "no valid run", a timeout reported as a missing point.
                if var != args.baseline_variant and tc in baseline_times:
                    _timeout = max(_timeout, int(PERF_TIMEOUT_BASELINE_FACTOR * baseline_times[tc]) + 1)
                # A serial build ignores OMP_NUM_THREADS: it is timed once, under
                # the reference thread count so that its rows line up with the
                # threaded configs' (Plan.threads_for), but it runs ONE thread --
                # and the live line says so.
                _th_shown = tc if is_threaded_config(cfg) else 1
                for r in range(_reps):
                    counter.idx += 1

                    eta_min = counter.eta_s() / 60
                    sys.stdout.write(
                        f"\r{get_progress_bar(counter.idx, counter.total)} "
                        + _prog("PERF", yellow, cfg, var,
                                th=_th_shown, run=r + 1, reps=_reps,
                                extra=dim(f"ETA:{eta_min:5.1f}min") + "  ")
                    )
                    sys.stdout.flush()

                    out = []
                    ok, dur, code, err_tail, mem_mo, exe = run_with_rebuild_retry(
                        args.build_root, cfg, var, "perf", exe,
                        {"OMP_NUM_THREADS": str(tc), **config_env(cfg)}, _timeout,
                        plan.extra_ldpath,
                        args.rebuild_retries, args.rebuild_wait,
                        cwd=args.output_dir, on_stdout=out.append
                    )
                    if ok:
                        run_times.append(dur)
                        comp = parse_compute_time_s(out[-1]) if out else None
                        if comp is not None:
                            run_computes.append(comp)
                        if mem_mo is not None:
                            run_mems.append(mem_mo)
                    else:
                        _entry = (
                            f"PERF_ERR: {exe} @ {tc}th run={r+1} code={code}\n"
                            f"  stderr_tail:\n    "
                            + err_tail.replace('\n', '\n    ')
                        )
                        errors.append(_entry)
                        _append_error_now(args.errors_log, _entry)

                if run_times:
                    avg = sum(run_times) / len(run_times)
                    peak_mem = max(run_mems) if run_mems else None
                    # Of the same runs as avg, or none: see time_speedup.
                    compute = (sum(run_computes) / len(run_computes)
                               if len(run_computes) == len(run_times) else None)
                    results[(cfg, var, tc)] = (avg, peak_mem, compute)
                    save_partial(results, args.summary_csv, args.errors_log, args.baseline_variant)
                    mem_str = (f" | {peak_mem:7.0f} Mo"
                               if peak_mem is not None else " |          ")

                    if var == args.baseline_variant:
                        baseline_times[tc] = avg
                        baseline_computes[tc] = compute
                        if peak_mem is not None:
                            baseline_mems[tc] = peak_mem
                        sys.stdout.write(
                            f" -> Avg: {avg:8.3f}s{mem_str} (baseline)\n")
                    else:
                        # Time speedup vs vector (>1 = faster).
                        speedup = None
                        if tc in baseline_times:
                            speedup, on_compute = time_speedup(
                                (baseline_times[tc], baseline_computes[tc]), (avg, compute))
                        if speedup is not None:
                            _sp = f"speedup{'' if on_compute else ' (wall time)'}: {speedup:.2f}x"
                            speed_str = green(_sp) if speedup >= 1.0 else red(_sp)
                        else:
                            speed_str = None
                        # Memory ratio vs vector (>1 = uses LESS memory =
                        # compression gain). Also show the absolute saving.
                        if peak_mem is not None and tc in baseline_mems \
                                and peak_mem > 0:
                            base_mem = baseline_mems[tc]
                            mem_ratio = base_mem / peak_mem
                            mem_saved = base_mem - peak_mem
                            # Wording matters here: mem_ratio is
                            # base/peak, so 2.89x means the variant uses
                            # 2.89x LESS memory. The old label read
                            # "mem: 2.89x (+56772 Mo vs vector)", whose
                            # "x" and leading "+" both suggest the exact
                            # opposite. Say less/more explicitly and sign
                            # the delta by what actually happened.
                            if mem_ratio >= 1.0:
                                _mem = (
                                    f"mem: {mem_ratio:.2f}x less "
                                    f"(-{mem_saved:.0f} Mo vs {args.baseline_variant})"
                                )
                            else:
                                _mem = (
                                    f"mem: {1.0 / mem_ratio:.2f}x more "
                                    f"(+{-mem_saved:.0f} Mo vs {args.baseline_variant})"
                                )
                            mem_gain_str = green(_mem) if mem_ratio >= 1.0 else yellow(_mem)
                        else:
                            mem_gain_str = None

                        parts = [p for p in (speed_str, mem_gain_str) if p]
                        suffix = f" ({' | '.join(parts)})" if parts else ""
                        sys.stdout.write(
                            f" -> Avg: {bold(f'{avg:8.3f}s')}{mem_str}{suffix}\n")
                    sys.stdout.flush()
                else:
                    sys.stdout.write(f" -> {red(f'⚠️  no valid run out of {_reps}')}\n")
                    sys.stdout.flush()


def _perf_runs(plan, cfg):
    """The perf runs of @p cfg the run counter counts (Plan.count_runs)."""
    return sum(plan.reps_perf_for(var, tc, cfg)
               for (c, var) in plan.perf_exes if c == cfg and not skip_variant_on_config(var, cfg)
               for tc in plan.threads_for(var, cfg))
