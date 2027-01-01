#!/usr/bin/env python3
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""
bench_and_test.py — Benchmark + correctness stress runner for shrink-array.

Supported layout (the CEA cluster one):
    $build_root/{config}/$arch/examples/shrink_bench/shrink_bench_<backend>_{var}_{stage}
(<backend> omp, std or serial, the one {config} was built with: each is tried,
see bench_runner/settings.py's bench_exe_names.)

Example:
    $CCCWORKDIR/shrink-array/
      ├── cmake-build-omp-gnu/RHEL_9__aarch64/examples/shrink_bench/shrink_bench_omp_zero_or_value_dyn
      ├── cmake-build-omp-gnu-have-aggressive-compression/.../shrink_bench_omp_zero_or_value_dyn
      ├── cmake-build-omp-gnu-std-alloc/...
      ├── cmake-build-omp-llvm/...
      └── ...

Typical usage — perf comparison release vs aggressive:
    python3 bench_and_test.py --skip-check \\
        --build-root $CCCWORKDIR/shrink-array \\
        --configs cmake-build-omp-gnu \\
                  cmake-build-omp-gnu-have-aggressive-compression \\
                  cmake-build-omp-gnu-std-alloc

Or more simply, if you are already INSIDE $build_root:
    python3 bench_and_test.py --skip-check

Notable features:
  * Auto-resolution via glob {config}/*/examples/shrink_bench/... ($arch is
    discovered). Also supports flat executables (the old layout).
  * Explicit warning per missing binary — never a silent skip.
  * Only the current machine's arch is run (aarch64 vs x86_64), so a build_root
    holding both architectures does not trigger "Exec format error".
  * One reference oracle PER CONFIG (output_dir/oracle/<config>/data_*.bin.zst,
    .bz2 in a build without libzstd), generated once by that config's own
    vector binary with --compress and kept across runs: the reference is not
    portable across compilers (see oracle_dir()).
  * Per-run timeout + capture of stderr from crashing runs.
  * Validation harnesses first (ctest -L validation in each build dir):
    rechunk_validation, dyn_geometry_validation, compress_roundtrip_validation,
    pool_accounting_validation, deferred_path_validation, open_types_validation,
    operators_validation -- and,
    in the std-backend CHECK_OPTIM builds (cmake-build-std-*-check),
    std_thread_validation and tbb_validation.
    --skip-ctest to bypass.
  * The std threading backend (CHUNK_THREADS=std, no OpenMP) is part of the
    defaults: cmake-build-std-gnu / cmake-build-std-llvm for the bench, the
    -check builds for the validations, and the TBB bench -- the tbb_zero,
    tbb_zero_or_value, tbb_zero_any variants, shrink_bench_tbb_<variant>_<size> -- in
    the std builds made with oneTBB (a std build without it is noted once, its
    tbb_* variants skipped).
  * Correctness before timings: check runs, then the seq-vs-OMP
    `still compressed (at exit)` compare, then the perf sweep. The two
    CHUNK_STATS checks (that compare, and the mark/create guard applied to
    every run) need a -stats config in the run -- the defaults include
    cmake-build-omp-gnu-stats / cmake-build-gnu-stats, checked and never
    timed; a run without any prints a warning up front.
  * Clean Ctrl+C: the CSV and the error log are written even on interruption.
  * --pool ID (shrink_gui's "Nœuds"): several batch jobs share the campaign,
    each (phase, configuration) unit done by the first job that claims it,
    each oracle generated once (bench_runner/share.py); each job writes to
    its own <output-dir>/<arch>/pool_ID/<job>, oracle/ staying shared.

The code lives in the bench_runner package next to this script (one module
per concern, one per phase under bench_runner/phases/): copy the package
along with this file, and numa_launch.py for --numa-interleave.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
try:
    from bench_runner.cli import main  # noqa: E402
except ImportError:
    # Only a missing package gets the message below. Anything else -- a module
    # of the package missing or broken (`cannot import name 'killinfo'`) --
    # goes out as is: hiding it behind "not next to this script" sent the
    # search to the wrong place.
    if os.path.isfile(os.path.join(_HERE, "bench_runner", "cli.py")):
        raise
    sys.exit(f"{os.path.basename(__file__)}: the bench_runner package is not next to this script "
             f"({_HERE}). Run it from python/, or copy "
             "python/bench_runner/ along with it.")

if __name__ == "__main__":
    main()
