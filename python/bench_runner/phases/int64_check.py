# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Phase 3b: 64-bit index checks against the 32-bit oracles."""
import sys

from .. import share
from ..builds import int64_variant, oracle_complete, oracle_dir, resolve_exe, short_config_label
from ..progress import CONFIG_W, VARIANT_W
from ..runs import _append_error_now, effective_timeout, repro_line, run_cmd
from ..settings import INT64_CHECK_VARIANTS, config_env, sanitizer_env_for
from ..term import _hms, bold, cyan, dim, green, red, yellow


def run_int64_check_phase(args, extra_ldpath, errors):
    """64-bit index checks: a few --mode check runs of the int64 binaries.

    INT64_CHECK_VARIANTS, once each, at --check-threads, in every config that
    has both int64 binaries (the release OpenMP and stats ones) and a complete oracle.
    They run in that oracle, read-only, as the 32-bit checks do: the reference
    files are the 32-bit vector_check's, element values that do not depend on
    the index type, so an int64 binary must reproduce them. A failure is a
    32/64-bit divergence -- in the library's index path, or an index
    expression of the bench that overflows at 32 bits.
    """
    print(cyan(bold("\n🔢 64-bit index checks — int64 binaries against the 32-bit oracle")))

    env = {"OMP_NUM_THREADS": str(args.check_threads)}
    to  = effective_timeout(args.timeout, args.timeout_per_thread, args.check_threads)

    n_pass = n_total = 0
    for cfg in args.configs:
        label = short_config_label(cfg)
        exes  = [(var, resolve_exe(args.build_root, cfg, int64_variant(var), "check"))
                 for var in INT64_CHECK_VARIANTS]
        exes  = [(var, exe) for var, exe in exes if exe]
        if not exes:
            continue  # not an int64 config: nothing to say
        # --pool: the unit is int64_check/<config>; its oracle may still be
        # in the making in another job (share.wait_oracle).
        if not share.take("int64_check", cfg, label):
            continue
        if not share.wait_oracle(cfg, label):
            _entry = share.oracle_timeout_entry(cfg, label)
            print(yellow(f"   {label}: " + _entry.splitlines()[0]))
            errors.append(_entry)
            _append_error_now(args.errors_log, _entry)
            continue
        if not oracle_complete(share.oracle_root(args), cfg):
            print(yellow(f"   {label}: no complete oracle in {oracle_dir(share.oracle_root(args), cfg)} -- skipped"))
            continue
        for var, exe in exes:
            n_total += 1
            shown = int64_variant(var)
            lead  = (f"{dim(_hms())} {label[:CONFIG_W]:<{CONFIG_W}} | "
                     f"{shown[:VARIANT_W + 6]:<{VARIANT_W + 6}} | ")
            sys.stdout.write("\r" + lead + "running…       ")
            sys.stdout.flush()
            run_env = {**env, **sanitizer_env_for(cfg), **config_env(cfg)}
            run_cwd = oracle_dir(share.oracle_root(args), cfg)
            ok, dur, code, err_tail, _ = run_cmd(
                [exe, "--mode", "check"], run_env, to,
                extra_ld_library_path=extra_ldpath, cwd=run_cwd)
            if ok:
                n_pass += 1
                sys.stdout.write("\r" + lead + green("check OK ✓") + f" ({dur:.1f}s)\n")
            else:
                sys.stdout.write("\r" + lead + red("FAIL") + f" (code {code})\n")
                _entry = (f"INT64_CHECK_FAIL: {exe} --mode check threads={args.check_threads} code={code}\n"
                          f"  (int64 build against the 32-bit oracle of {label})\n"
                          f"  reproduce: {repro_line([exe, '--mode', 'check'], run_env, run_cwd)}\n"
                          f"  stderr_tail:\n    " + err_tail.replace('\n', '\n    '))
                errors.append(_entry)
                _append_error_now(args.errors_log, _entry)
            sys.stdout.flush()

    if n_total == 0:
        tag = yellow("no int64 binaries found")
    elif n_pass == n_total:
        tag = green(f"{n_pass}/{n_total} passed")
    else:
        tag = red(f"{n_pass}/{n_total} passed")
    print(f"   64-bit index checks: {tag}")
    return n_pass, n_total
