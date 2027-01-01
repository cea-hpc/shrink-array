# Copyright 2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""A speedup divides two times of the same kind, against the thread count its
label names: thread_speedup.py (one run, --merge) and bench_and_test.py."""
import csv
import json
import subprocess
import sys

from conftest import PYDIR

sys.path.insert(0, str(PYDIR))
import thread_speedup  # noqa: E402
from bench_runner import report  # noqa: E402

SCRIPT = PYDIR / "thread_speedup.py"


def run(exe, threads, wall, compute, rc=0):
    return {"exe": exe, "threads": threads, "rep": 1, "wall_s": wall, "compute_s": compute, "mem_mo": None, "rc": rc}


def speedups(rows, metric="compute_s"):
    return {(r[0], r[1]): r[8] for r in thread_speedup.summarize(rows, metric, 1)}


def test_a_curve_keeps_one_time():
    rows = [run("a", 1, 12.0, 8.0), run("a", 2, 6.0, None),        # printed at 1 thread only
            run("b", 1, 12.0, 8.0), run("b", 2, 6.0, 2.0)]
    assert thread_speedup.wall_only(rows, "compute_s") == {"a"}
    sp = speedups(rows)
    assert sp[("a", 2)] == 2.0                                     # 12 / 6, not 8 / 6
    assert sp[("b", 2)] == 4.0                                     # the other curve stays on the computation
    assert thread_speedup.wall_only(rows, "wall_s") == set()
    assert speedups(rows, "wall_s")[("b", 2)] == 2.0


def test_a_failed_run_does_not_change_the_time():
    rows = [run("a", 1, 12.0, 8.0), run("a", 2, 1.0, None, rc=-11), run("a", 2, 6.0, 2.0)]
    assert thread_speedup.wall_only(rows, "compute_s") == set()
    assert speedups(rows)[("a", 2)] == 4.0


def write_run(d, exe, points):
    """An output directory: @p points {threads: best seconds}, the speedups
    against the first of them, as a run writes them."""
    d.mkdir()
    first = min(points)
    with open(str(d / "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(thread_speedup.SUMMARY_HEADER)
        for t, v in sorted(points.items()):
            s = points[first] / v
            w.writerow(["omp-gnu", exe, t, 1] + ["%.4f" % v] * 4 + ["", "%.3f" % s, "%.3f" % (s * first / t)])
    return d


def merge(out, *dirs):
    p = subprocess.run([sys.executable, str(SCRIPT), "--merge"] + [str(d) for d in dirs] + ["--out", str(out)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert p.returncode == 0, p.stderr
    with open(str(out / "summary.csv")) as f:
        sp = {(r["exe"], int(r["threads"])): (r["speedup"], r["efficiency"]) for r in csv.DictReader(f)}
    return sp, p.stderr, (out / "plot.gp").read_text(), json.loads((out / "meta.json").read_text())


def test_merge_rebases_on_a_common_thread_count(tmp_path):
    a = write_run(tmp_path / "a", "x", {1: 8.0, 4: 4.0, 8: 2.0})
    b = write_run(tmp_path / "b", "y", {4: 6.0, 8: 3.0})
    sp, err, gp, meta = merge(tmp_path / "m", a, b)
    assert "recomputed against 4 thread(s)" in err
    assert sp == {("x", 1): ("0.500", "2.000"), ("x", 4): ("1.000", "1.000"), ("x", 8): ("2.000", "1.000"),
                  ("y", 4): ("1.000", "1.000"), ("y", 8): ("2.000", "1.000")}
    assert "speedup vs 4 thread(s)" in gp and "x/4 title" in gp and meta["speedup_ref"] == 4


def test_merge_without_a_common_thread_count(tmp_path):
    a = write_run(tmp_path / "a", "x", {1: 8.0, 2: 4.0})
    b = write_run(tmp_path / "b", "y", {4: 6.0, 8: 3.0})
    sp, err, gp, meta = merge(tmp_path / "m", a, b)
    assert "share none" in err and sp[("x", 2)] == ("2.000", "1.000") and sp[("y", 8)] == ("2.000", "1.000")
    assert "speedup vs each curve's first point" in gp and "x/" not in gp and meta["speedup_ref"] is None


def test_merge_of_the_same_first_count_copies_the_rows(tmp_path):
    a = write_run(tmp_path / "a", "x", {2: 8.0, 4: 4.0})
    b = write_run(tmp_path / "b", "y", {2: 6.0, 4: 2.0})
    sp, err, gp, meta = merge(tmp_path / "m", a, b)
    assert "recomputed" not in err and sp[("y", 4)] == ("3.000", "1.500")
    assert "speedup vs 2 thread(s)" in gp and meta["speedup_ref"] == 2


def test_bench_speedup_is_on_the_computation(tmp_path):
    cfg = "cmake-build-omp-gnu"
    results = {(cfg, "vector", 4): (12.0, 100.0, 8.0),
               (cfg, "zero@256", 4): (6.0, 50.0, 2.0),             # both print it: 8 / 2
               (cfg, "zero_any@256", 4): (6.0, 50.0, None)}        # one does not: 12 / 6
    report.write_summary_csv(results, str(tmp_path / "s.csv"), "vector")
    with open(str(tmp_path / "s.csv")) as f:
        rows = {r["Variant"]: r for r in csv.DictReader(f)}
    assert rows["zero@256"]["Speedup_vs_baseline"] == "4.000"
    assert rows["zero_any@256"]["Speedup_vs_baseline"] == "2.000"
    assert rows["zero@256"]["AvgTime_s"] == "6.000000" and rows["zero@256"]["AvgCompute_s"] == "2.000000"
    assert rows["zero_any@256"]["AvgCompute_s"] == ""
