# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Phase 3: adaptive re-chunk feature test (dyn)."""
import sys

from .. import share
from ..builds import (
    _run_dir, _variant_base, oracle_complete, oracle_dir, resolve_exe, short_config_label,
    skip_variant_on_config,
)
from ..progress import CONFIG_W, VARIANT_W
from ..runs import _append_error_now, effective_timeout, repro_line, run_cmd
from ..settings import SHRINK_VARIANTS, config_env, sanitizer_env_for
from ..term import _hms, bold, cyan, dim, green, red, yellow


def run_rechunk_phase(args, extra_ldpath, errors):
    """Feature test for the runtime adaptive re-chunk (dynamic builds).

    For every chunk-family variant it runs the _dyn binary of BOTH stages
    (perf and check) with the advisor enabled and asserts that a re-chunk is
    actually applied ([APPLIED]) with no crash / sanitizer hit — i.e. the
    advisor -> decider -> rechunk_to pipeline works end to end in the live loop.

      * no --compress            : quiescent between-phase path (no in-loop compr).
      * --advisor_period 4       : tick often so a verdict lands within the run.
      * --rechunk_coarsen_min_meta_mb 0 : the floor of a coarsening's metadata
                                    gain, off so the move fires on the shrunk
                                    arrays this test uses.
      * --rechunk_coarsen_min_meta_rate 0 : its other gate, MB per second of
                                    estimated rebuild; scale-free, so it would
                                    pass anyway, but 0 keeps the test about
                                    the pipeline, not the policy.
      * --rechunk_min_gain_mb 0  : the absolute deadband (8 MB by policy), off
                                    for the same reason -- at --divisor 200
                                    the 64 -> 128 metadata gain is ~0.7 MB, and
                                    the deadband alone refused every tick.
        (shrink_bench options, not environment variables: the library reads
        none of these from the environment.)
      * check stage              : --mode check reads the oracle (data_<array>_<k>
                                   .bin, written once by the baseline run of
                                   the correctness phase in output_dir), so it
                                   runs THERE, read-only, and is skipped with a
                                   notice when the oracle is absent (--skip-check,
                                   or a failed baseline). Not a directory of
                                   its own: there the binary would abort on the
                                   first missing file.
      * perf stage               : its own cwd (nothing read, nothing kept);
                                   --divisor/--iter_max shrink the huge perf data
                                   so the feature test stays quick (it validates
                                   the feature under -DPERF, not perf numbers).
    """
    print(cyan(bold("\n🔁 Adaptive re-chunk feature test — dyn binaries (perf + check)")))

    bases = []
    for v in args.variants:
        b = _variant_base(v)
        if b in SHRINK_VARIANTS and b not in bases:
            bases.append(b)
    if not bases:
        print(dim("   (no chunk-family variants selected — skipped)"))
        return 0, 0

    # The advisor's period, and the gates of a coarsening off: the metadata
    # floor and rate, and the absolute deadband of the data branch (the
    # ~0.7 MB gain of the arrays --divisor leaves must fire).
    rechunk_args = ["--advisor_period", "4",
                    "--rechunk_coarsen_min_meta_mb", "0",
                    "--rechunk_coarsen_min_meta_rate", "0",
                    "--rechunk_min_gain_mb", "0"]
    stage_extra_args = {
        "check": ["--mode", "check"] + rechunk_args,
        "perf":  ["--mode", "perf", "--divisor", "200", "--iter_max", "40"] + rechunk_args,
    }
    env_common = {
        "OMP_NUM_THREADS":      str(args.check_threads),
        # The applied moves this phase looks for ("[APPLIED]") are log
        # messages of level info, not written by default.
        "CHUNK_LOG":            "warn,rechunk=info",
    }

    oracle_seen = {}

    def _oracle_ok(cfg):
        # --pool: another job may be generating it (share.wait_oracle), once
        # per configuration; a wait that gives up is an error, the check
        # stage then skipped as when the oracle is absent.
        if cfg not in oracle_seen:
            ready = share.wait_oracle(cfg, short_config_label(cfg))
            if not ready:
                _entry = share.oracle_timeout_entry(cfg, short_config_label(cfg))
                errors.append(_entry)
                _append_error_now(args.errors_log, _entry)
            oracle_seen[cfg] = ready and oracle_complete(share.oracle_root(args), cfg)
        return oracle_seen[cfg]

    n_pass = n_total = 0
    for cfg in args.configs:
        # --pool: the unit is rechunk/<config>, its _dyn binaries (both
        # stages). Claimed only where there is one, else every job would
        # report someone else doing nothing (without --pool, such a config
        # goes through the loop below as it always did).
        if share.active() and not any(
                resolve_exe(args.build_root, cfg, f"{b}@dyn", st)
                for b in bases if not skip_variant_on_config(f"{b}@dyn", cfg) for st in ("check", "perf")):
            continue
        if not share.take("rechunk", cfg, short_config_label(cfg)):
            continue
        san = {**sanitizer_env_for(cfg), **config_env(cfg)}
        to  = effective_timeout(args.timeout, args.timeout_per_thread, args.check_threads)
        if not _oracle_ok(cfg):
            print(yellow(f"   {short_config_label(cfg)}: no complete oracle in "
                         f"{oracle_dir(share.oracle_root(args), cfg)}: check stage skipped, perf only"))
        for base in bases:
            var = f"{base}@dyn"
            if skip_variant_on_config(var, cfg):
                continue
            for stage in ("check", "perf"):
                if stage == "check" and not _oracle_ok(cfg):
                    continue
                exe = resolve_exe(args.build_root, cfg, var, stage)
                if not exe:
                    continue
                n_total += 1
                lead = (f"{dim(_hms())} {short_config_label(cfg)[:CONFIG_W]:<{CONFIG_W}} | "
                        f"{var[:VARIANT_W]:<{VARIANT_W}} | {stage:5} | ")
                sys.stdout.write("\r" + lead + "running…       ")
                sys.stdout.flush()
                # check reads the config's oracle where the correctness phase
                # wrote it (a shrink binary never writes reference files:
                # io_res is 2, read-only, in every chunk build); perf touches
                # no file and gets a directory of its own.
                rdir = (oracle_dir(share.oracle_root(args), cfg) if stage == "check"
                        else _run_dir(args.output_dir, "rechunk", short_config_label(cfg), var, stage))
                run_env = {**env_common, **san}
                ok, dur, code, err_tail, _ = run_cmd(
                    [exe] + stage_extra_args[stage],
                    run_env, to,
                    extra_ld_library_path=extra_ldpath, cwd=rdir,
                    # "[APPLIED]", not "[RECHUNK-APPLY]": the library logs
                    # "decide <array>: re-chunk S=.. -> S'=.. (...) [APPLIED]" (rechunk=info).
                    # The old marker existed nowhere in the tree, so this test
                    # reported FAIL on a process that had exited 0.
                    must_contain="[APPLIED]",
                )
                if ok:
                    n_pass += 1
                    sys.stdout.write("\r" + lead + green("re-chunk applied ✓") +
                                     f" ({dur:.1f}s)\n")
                else:
                    sys.stdout.write("\r" + lead + red("FAIL") + f" (code {code})\n")
                    _entry = (
                        f"RECHUNK_FEATURE_FAIL: {exe} "
                        f"{' '.join(stage_extra_args[stage])} stage={stage} code={code}\n"
                        f"  (expected '[APPLIED]')\n"
                        f"  reproduce: {repro_line([exe] + stage_extra_args[stage], run_env, rdir)}\n"
                        f"  stderr_tail:\n    " + err_tail.replace('\n', '\n    ')
                    )
                    errors.append(_entry)
                    _append_error_now(args.errors_log, _entry)
                sys.stdout.flush()

    if n_total == 0:
        tag = yellow("no _dyn binaries found")
    elif n_pass == n_total:
        tag = green(f"{n_pass}/{n_total} passed")
    else:
        tag = red(f"{n_pass}/{n_total} passed")
    print(f"   Adaptive re-chunk feature: {tag}")
    return n_pass, n_total
