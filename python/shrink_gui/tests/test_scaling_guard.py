# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""The scalability guard reads each curve on the computation time the bench
prints, its wall time beside it; on the wall time only when a point does not
print it."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench_runner.parsing import parse_compute_time_s  # noqa: E402
from bench_runner.phases.scaling import run_scaling_phase  # noqa: E402


def test_parse_compute_time():
    assert parse_compute_time_s("x\nElapsed time computation : 4.32134s\n\n") == 4.32134
    assert parse_compute_time_s("Elapsed time computation : 1e-3s") == 0.001
    assert parse_compute_time_s("Elapsed time computation : 2s\nElapsed time computation : 3.5s") == 3.5
    assert parse_compute_time_s("Elapsed time distribution : 1s") is None
    assert parse_compute_time_s("") is None and parse_compute_time_s(None) is None


def _fake(d, name, body):
    exe = d / name
    exe.write_text("#!/bin/bash\nt=${OMP_NUM_THREADS:-1}\n" + body + "\n")
    exe.chmod(0o755)


def test_guard_reads_the_computation_time(tmp_path):
    build = tmp_path / "root" / "cmake-build-omp-llvm"
    build.mkdir(parents=True)
    slow_init = 'sleep $(awk -v t=$t "BEGIN{print 0.1*t/4}")'          # wall x2 per thread doubling
    _fake(build, "shrink_bench_omp_vector_int64_perf", 'echo "Elapsed time computation : 1.0s"')
    # GH200, llvm zero_any@dyn: the init grows with the threads, the computation does not.
    _fake(build, "shrink_bench_omp_zero_any_int64_dyn", slow_init + '; echo "Elapsed time computation : 1.0s"')
    # A real regression: the computation doubles at 16 threads, the wall does not show it.
    _fake(build, "shrink_bench_omp_zero_int64_dyn",
          'if [ $t -ge 16 ]; then c=2.0; else c=1.0; fi; echo "Elapsed time computation : ${c}s"')
    # No computation line: read on the wall time.
    _fake(build, "shrink_bench_omp_zero_or_value_int64_dyn", slow_init + "; echo done")

    (tmp_path / "out").mkdir()
    args = types.SimpleNamespace(
        max_threads=64, scaling_threads=[4, 8, 16], scaling_sizes=None,
        variants=["zero_any@dyn", "zero@dyn", "zero_or_value@dyn"],
        scaling_configs=["cmake-build-omp-llvm"], configs=["cmake-build-omp-llvm"],
        build_root=str(tmp_path / "root"), output_dir=str(tmp_path / "out"),
        timeout=60, timeout_per_thread=0, errors_log=str(tmp_path / "out" / "errors.log"))
    errors = []
    n_pass, n_total = run_scaling_phase(args, None, errors)

    assert n_total == 12
    text = "".join(errors)
    assert "zero_any@dyn" not in text                                   # init growth: not a regression
    assert "llvm zero@dyn compute best 4th 1.00s -> 16th 2.00s (2.00x" in text
    assert "llvm zero_or_value@dyn wall best 4th" in text
    assert n_pass == 9
