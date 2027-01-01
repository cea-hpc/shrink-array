# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""scripts/memory_gate.py: which compilers of a compile_all.sh run may run.
The decision alone, then the script on fake compilers: executables named
cc1plus, with gcc's command line, that take some memory and write their
object."""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from conftest import PYDIR

SCRIPT = PYDIR.parent / "scripts" / "memory_gate.py"
pytestmark = pytest.mark.skipif(not os.path.exists("/proc/self/environ"), reason="needs Linux's /proc")

spec = importlib.util.spec_from_file_location("memory_gate", str(SCRIPT))
mg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mg)
# The names of the peaks and the counts of 4 KB pages, on every machine; the
# tests of the 64 KB correction set these themselves.
mg.RSS_EXACT, mg.PEAKS_OF = False, ""
PEAKS_OF = os.uname().machine + ":" if os.sysconf("SC_PAGE_SIZE") > 4096 else ""   # the script's


def job(pid, rss=50, expected=1000, admitted=False):
    return {"pid": pid, "start": pid, "rss": rss, "expected": expected, "admitted": admitted}


def test_decide_counts_what_the_admitted_still_have_to_grow():
    # 5000 free, 1000 kept, 1900 for pid 1 to grow: room for two of 950
    jobs = [job(1, 100, 2000, True), job(2), job(3), job(4)]
    assert mg.decide(jobs, 5000, 1000) == ([2, 3], [4])


def test_decide_is_first_come_first_served():
    # pid 2 does not fit: pid 3, which would, waits behind it
    assert mg.decide([job(1, 900, 1000, True), job(3, 50, 100), job(2, 50, 9000)], 5000, 1000) == ([], [2, 3])


def test_decide_always_runs_one():
    assert mg.decide([job(1, 50, 90000), job(2)], 2000, 1000) == ([1], [2])


def test_decide_brake_stops_the_youngest_but_never_the_last():
    jobs = [job(1, 3000, 1000, True), job(2, 2000, 1000, True), job(3)]
    assert mg.decide(jobs, 100, 1000, brake=True) == ([], [2, 3])
    assert mg.decide([jobs[0]], 100, 1000, brake=True) == ([], [])


def test_decide_holds_a_share_of_the_growth():
    # half of the 1900 pid 1 has to grow, then 475 for each of the others
    jobs = [job(1, 100, 2000, True), job(2), job(3), job(4)]
    assert mg.decide(jobs, 3000, 1000, share=0.5) == ([2, 3], [4])
    assert mg.decide(jobs, 3000, 1000) == ([], [2, 3, 4])


def test_growth_share_and_reserve():
    assert [mg.growth_share(v) for v in ("", "50", "100", "5", "150", "x")] == [1, 0.5, 1, 1, 1, 1]
    assert mg.default_reserve(878000, 1.0) == 8192
    assert mg.default_reserve(878000, 0.5) == 65536
    assert mg.default_reserve(32000, 0.5) == 3200


def test_object_of():
    gcc = ["cc1plus", "-quiet", "-dumpdir", "a/b.dir/Unity/", "-dumpbase", "unity_0_cxx.cxx.cxx",
           "-dumpbase-ext", ".cxx", "-o", "-"]
    assert mg.object_of(gcc) == "a/b.dir/Unity/unity_0_cxx.cxx.o"
    assert mg.object_of(["clang++", "-c", "-o", "x/y.cpp.o", "y.cpp"]) == "x/y.cpp.o"
    assert mg.object_of(["cc1plus", "-E", "-quiet"]) is None
    assert mg.object_of(["cc1plus", "-quiet"]) == ""


def test_classes_and_budgets():
    assert mg.build_of("/d/cmake-build-omp-gnu-debug/UBUNTU_26.10__x86_64") == "omp-gnu-debug"
    asan = mg.class_of("omp-gnu-relwithdebinfo-std-alloc-address-sanitizer")
    assert asan == ("gnu", "relwithdebinfo", "address")
    assert mg.class_of("std-gnu-relwithdebinfo-thread-sanitizer") == mg.class_of(
        "omp-gnu-relwithdebinfo-check-thread-sanitizer")
    assert mg.class_of("omp-llvm") == ("llvm", "release", "")


def test_peaks_of_an_architecture_are_its_own(monkeypatch, tmp_path):
    monkeypatch.setattr(mg, "PEAKS_OF", "aarch64:")
    build = mg.build_of("/d/cmake-build-omp-gnu-debug-thread-sanitizer/RHEL_9.6__aarch64")
    assert build == "aarch64:omp-gnu-debug-thread-sanitizer"
    assert mg.class_of(build) == ("aarch64:gnu", "debug", "thread")
    h = mg.History(str(tmp_path / "none.json"))
    h.learn("omp-gnu", "a.o", 1000)
    assert h.expected("aarch64:omp-gnu", "a.o", 3072) == 3072 == h.expected("aarch64:std-gnu", "a.o", 3072)


def test_the_rss_count_is_corrected_by_the_pages(monkeypatch):
    pages = [1000.0]
    monkeypatch.setattr(mg, "exact_rss_mb", lambda pid: pages[0])
    one = {}
    assert mg.Gate.corrected("1", one, 600.0) == 1000
    pages[0] = 5000.0
    assert mg.Gate.corrected("1", one, 700.0) == 1100      # not counted again so soon
    one["recount"] = 0
    assert mg.Gate.corrected("1", one, 700.0) == 5000
    pages[0], one["recount"] = None, 0                     # unreadable: the last correction stays
    assert mg.Gate.corrected("1", one, 800.0) == 5100
    pages[0], one["recount"] = 300.0, 0
    assert mg.Gate.corrected("1", one, 800.0) == 800       # never below the count


def test_the_pages_of_this_process():
    mb = mg.exact_rss_mb("self")
    assert mb is None or 1 < mb < 10000


def test_expected_own_then_related_then_budget(tmp_path):
    f = tmp_path / "peaks.json"
    f.write_text(json.dumps({"omp-gnu|a.o": 2000, "std-gnu|b.o": 2000}))
    h = mg.History(str(f))
    assert h.expected("omp-gnu", "a.o", 3072) == pytest.approx(2328)
    assert h.expected("omp-gnu", "b.o", 3072) == pytest.approx(2756)
    assert h.expected("omp-gnu-debug", "a.o", 3072) == 3072    # another build type
    h.learn("omp-gnu", "c.o", 10)
    f.write_text(json.dumps({"omp-llvm|z.o": 5}))              # another run wrote meanwhile
    h.save()
    assert json.loads(f.read_text()) == {"omp-llvm|z.o": 5, "omp-gnu|c.o": 10}


def test_expected_from_the_other_variants_of_the_target(tmp_path):
    h = mg.History(str(tmp_path / "none.json"))
    h.learn("omp-gnu", "e/CMakeFiles/operators_validation_zero_256.dir/a.cpp.o", 1000)
    h.learn("omp-gnu", "e/CMakeFiles/operators_validation_zero_dyn.dir/a.cpp.o", 1100)
    assert h.expected("std-gnu", "e/CMakeFiles/operators_validation_zero_or_value_1024.dir/a.cpp.o", 3072) == 1796
    assert h.expected("omp-gnu", "e/CMakeFiles/operators_validation_pattern_256.dir/b.cpp.o", 3072) == 3072
    assert h.expected("omp-gnu", "e/CMakeFiles/validation_pattern_256.dir/a.cpp.o", 3072) == 3072


def test_pool_grows_when_none_waits_and_shrinks_when_several_do(tmp_path):
    fifo = str(tmp_path / "fifo")
    os.mkfifo(fifo)
    pool = mg.Pool(fifo, 2, 4)
    for _ in range(5):
        pool.next = 0
        pool.adjust(0)
        if pool.left():
            os.read(pool.fd, 1)                  # ninja takes it
    assert (pool.added, pool.left()) == (2, 0)   # 2 + 2: the most
    pool.adjust(3)
    assert pool.added == 2                       # none to take out
    os.write(pool.fd, b"+")                      # a job ended
    pool.adjust(1)
    assert pool.left() == 1
    assert mg.Pool(fifo, 2, 4).added == 2        # started again
    pool.adjust(3)
    assert (pool.added, pool.left()) == (1, 0)


def test_a_broken_history_is_an_empty_one(tmp_path):
    f = tmp_path / "peaks.json"
    for text in ("{", "[1]", '{"a|b": "x"}'):
        f.write_text(text)
        assert mg.History(str(f)).peaks == {}


FAKE = """#!%s
import os, sys, time
mb, seconds = int(os.environ["FAKE_MB"]), float(os.environ["FAKE_S"])
a = sys.argv
open("log.%%d" %% os.getpid(), "w").write("%%f " %% time.time())
block = bytearray(mb << 20)
for k in range(0, len(block), 4096):
    block[k] = 1
time.sleep(seconds)
open("log.%%d" %% os.getpid(), "a").write("%%f" %% time.time())
if "FAKE_FAIL" not in os.environ:
    open(a[a.index("-dumpdir") + 1] + a[a.index("-dumpbase") + 1][:-4] + ".o", "w").write("object")
"""


class Run:
    """A gate and the fake compilers of one build directory."""

    def __init__(self, tmp_path, budget):
        self.dir = tmp_path / "cmake-build-omp-gnu" / "arch"
        self.dir.mkdir(parents=True)
        self.cc = tmp_path / "cc1plus"
        self.cc.write_text(FAKE % sys.executable)
        self.cc.chmod(0o755)
        self.history = tmp_path / "peaks.json"
        self.env = dict(os.environ, CHUNK_MEM_GATE_ID="test.%d" % os.getpid(), CHUNK_MEM_PER_JOB_MB=str(budget))
        self.procs = []
        self.gate = None

    def start_gate(self):
        self.gate = subprocess.Popen(
            [sys.executable, str(SCRIPT), "--id", self.env["CHUNK_MEM_GATE_ID"], "--root", str(os.getpid()),
             "--history", str(self.history), "--reserve", "100", "--interval", "0.05"],
            env=self.env, stdout=subprocess.PIPE, universal_newlines=True)
        time.sleep(0.5)

    def compile(self, name, mb=60, seconds=1.0, **env):
        p = subprocess.Popen([str(self.cc), "-quiet", "-dumpdir", "./", "-dumpbase", name + ".cpp.cpp",
                              "-dumpbase-ext", ".cpp"],
                             cwd=str(self.dir), env=dict(self.env, FAKE_MB=str(mb), FAKE_S=str(seconds), **env))
        self.procs.append(p)
        return p

    def state(self, p):
        return mg.parse_stat(mg.read("/proc/%d/stat" % p.pid))[0]

    @staticmethod
    def wait_for(condition):
        end = time.time() + 10
        while not condition():
            assert time.time() < end, "waited 10 s"
            time.sleep(0.02)

    def stop_gate(self):
        self.gate.send_signal(signal.SIGTERM)
        out, _ = self.gate.communicate(timeout=10)
        return out

    def close(self):
        for p in self.procs + [self.gate]:
            if p and p.poll() is None:
                p.kill()
                p.wait()


@pytest.fixture
def run(tmp_path, request):
    r = Run(tmp_path, getattr(request, "param", 10 ** 7))
    yield r
    r.close()


def test_too_large_a_budget_runs_them_one_at_a_time(run):
    run.start_gate()
    procs = [run.compile("f%d" % k, seconds=1.0) for k in range(3)]
    run.wait_for(lambda: sorted(run.state(p) == "T" for p in procs) == [False, True, True])
    assert [p.wait(timeout=20) for p in procs] == [0, 0, 0]
    assert "up to 1 compiler(s) at once" in run.stop_gate()


def test_known_peaks_run_together_and_are_learned(run):
    run.history.write_text(json.dumps({"omp-gnu|./f%d.cpp.o" % k: 60 for k in range(3)}))
    run.start_gate()
    if mg.mem_available_mb() < 3000:
        pytest.skip("needs 3 GB free")
    procs = [run.compile("f%d" % k, seconds=2.0) for k in range(3)]
    time.sleep(0.5)                              # admitted before the unknown one comes, which then waits
    procs.append(run.compile("new", seconds=0.2))
    run.wait_for(lambda: run.state(procs[3]) == "T")
    assert [run.state(p) == "T" for p in procs] == [False, False, False, True]
    assert [p.wait(timeout=20) for p in procs] == [0] * 4
    time.sleep(mg.SETTLED_S + 0.5)
    run.stop_gate()
    assert 50 <= json.loads(run.history.read_text())["omp-gnu|./new.cpp.o"] <= 200


def test_a_failed_compiler_teaches_nothing(run):
    run.start_gate()
    run.compile("bad", seconds=0.2, FAKE_FAIL="1").wait(timeout=20)
    time.sleep(mg.SETTLED_S + 0.5)
    run.stop_gate()
    assert not run.history.exists()


def test_term_continues_the_stopped_ones(run):
    run.start_gate()
    procs = [run.compile("f%d" % k, seconds=1.5) for k in range(2)]
    run.wait_for(lambda: "T" in [run.state(p) for p in procs])
    run.stop_gate()
    assert "T" not in [run.state(p) for p in procs]


def test_started_again_after_a_crash_it_takes_the_stopped_ones_over(run):
    run.start_gate()
    procs = [run.compile("f%d" % k, seconds=1.0) for k in range(2)]
    run.wait_for(lambda: "T" in [run.state(p) for p in procs])
    run.gate.kill()
    run.gate.communicate()
    assert "T" in [run.state(p) for p in procs]
    run.start_gate()
    assert [p.wait(timeout=20) for p in procs] == [0, 0]
    run.stop_gate()


def test_another_run_is_left_alone(run):
    run.start_gate()
    run.env["CHUNK_MEM_GATE_ID"] = "another"
    procs = [run.compile("f%d" % k, seconds=0.6) for k in range(2)]
    time.sleep(0.4)
    assert "T" not in [run.state(p) for p in procs]
    assert [p.wait(timeout=20) for p in procs] == [0, 0]


def test_a_stop_that_lands_after_the_admission_is_undone(monkeypatch, tmp_path):
    # Stopped in the middle of its exec, a compiler is seen running at the next step, admitted
    # without a SIGCONT, and only then stops: a GH200 run waited for ever for five of them.
    child = subprocess.Popen(["sleep", "60"])
    try:
        os.kill(child.pid, signal.SIGSTOP)
        os.waitpid(child.pid, os.WUNTRACED)
        state, start, _ = mg.parse_stat(mg.read("/proc/%d/stat" % child.pid))
        assert state == "T"
        gate = mg.Gate("me", mg.History(str(tmp_path / "peaks.json")), 1000)
        gate.first = False
        compiler = dict(job(child.pid, admitted=True), start=start, stopped=True, mine=True,
                        build="omp-gnu", object="a.o", path="a.o")
        gate.jobs = {(str(child.pid), start): compiler}
        monkeypatch.setattr(gate, "scan", lambda: None)    # as the scan above found it
        monkeypatch.setattr(mg, "mem_available_mb", lambda: 100000.0)
        gate.step()
        end = time.time() + 5
        while mg.parse_stat(mg.read("/proc/%d/stat" % child.pid))[0] == "T" and time.time() < end:
            time.sleep(0.01)
        assert mg.parse_stat(mg.read("/proc/%d/stat" % child.pid))[0] != "T"
    finally:
        child.kill()
        child.wait()
