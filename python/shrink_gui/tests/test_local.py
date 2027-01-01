# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""The local mode ("cette machine"): launch.sh runs run.sh in the background,
without a scheduler -- the helper side, without Qt."""
import base64
import json
import os

from conftest import FAKE_PROGRAM
from shrink_gui.runscripts import make_local_launch_sh, make_run_sh


def _spec(command, time_s=0, launcher="", after=None, delay_s=0):
    return {"mode": "local",
            "run.sh": make_run_sh("~/shrink-array", FAKE_PROGRAM["cwd"], command),
            "msub": "", "launcher": "", "name": "t", "time_s": time_s, "after": after, "delay_s": delay_s,
            "launch.sh": make_local_launch_sh(launcher, time_s, after, delay_s),
            "meta": dict({k: FAKE_PROGRAM[k] for k in ("out_re", "out_files", "progress_re", "eta_re",
                                                       "summary", "summary_file")},
                         program="fake_stress.py", partition="local", mode="local", repo="~/shrink-array",
                         command=command, launcher=launcher, after=after, delay_s=delay_s)}


def _launch(site, rid, spec):
    blob = base64.b64encode(json.dumps(spec).encode()).decode()
    return site.helper("launch", "~/shrink_runs", rid, blob)


def _run(site, rid):
    return {r["id"]: r for r in site.helper("list", "~/shrink_runs")["runs"]}.get(rid)


def _log(site, rid):
    return site.helper("tail", "~/shrink_runs", rid, 0)["data"]


def test_check_describes_the_machine(site):
    r = site.helper("check", "~/shrink-array")
    assert r["machine"] == os.uname()[4] and r["cpus"] == os.cpu_count()
    assert r["mem_gb"] is None or r["mem_gb"] > 0


def test_local_lifecycle(site):
    r = _launch(site, "l1", _spec("python3 fake_stress.py --runs 5 --step 0.01", time_s=600))
    assert r["pid"] and "jobid" not in r
    assert site.wait(lambda: _run(site, "l1")["status"] == "fini")
    run = _run(site, "l1")
    assert run["code"] == 0 and run["jobid"] == "" and run["progress"][:2] == [5, 5]
    log = _log(site, "l1")
    assert "[gui] on this machine (at most 600 s)" in log and "exit code 0" in log
    assert site.helper("summary", "~/shrink_runs", "l1")["rows"][-1][0] == "TOTAL"


def test_local_failure_code(site):
    _launch(site, "l2", _spec("python3 fake_stress.py --runs 2 --rc 3"))
    assert site.wait(lambda: _run(site, "l2")["status"] == "fini")
    assert _run(site, "l2")["code"] == 3


def test_local_time_limit(site):
    _launch(site, "l3", _spec("sleep 30", time_s=1))
    assert site.wait(lambda: _run(site, "l3")["status"] == "fini", 20)
    assert _run(site, "l3")["code"] == 124 and "time limit reached (1 s)" in _log(site, "l3")


def test_local_stop_reaches_the_command(site):
    # timeout puts the command in a process group of its own: "Arrêter" must
    # still end it, and what it started.
    pidfile = site.root / "child.pid"
    _launch(site, "l4", _spec(f"sleep 300 & echo $! > {pidfile}; wait", time_s=600))
    assert site.wait(lambda: pidfile.exists() and pidfile.read_text().strip(), 10)
    assert site.wait(lambda: _run(site, "l4")["status"] == "en cours", 10)
    assert site.helper("stop", "~/shrink_runs", "l4")["ok"]
    assert site.wait(lambda: _run(site, "l4")["status"] == "arrêté", 20)
    child = int(pidfile.read_text())

    def gone():
        try:
            os.kill(child, 0)
            return False
        except OSError:
            return True
    assert site.wait(gone, 10)


def test_local_launcher_prefix(site):
    _launch(site, "l5", _spec('echo "mark=$SHRINK_MARK"', launcher="env SHRINK_MARK=42"))
    assert site.wait(lambda: _run(site, "l5")["status"] == "fini")
    log = _log(site, "l5")
    assert "mark=42" in log and "env SHRINK_MARK=42 bash run.sh" in log


def test_local_waits_for_a_local_compile(site):
    site.env["SHRINK_GUI_POLL"] = "0.2"
    _launch(site, "c1", _spec("sleep 2; exit 0"))
    _launch(site, "l6", _spec("echo STARTED", after={"run": "c1", "cond": "ok"}))
    assert site.wait(lambda: _run(site, "l6")["status"] == "en attente", 5)
    assert site.wait(lambda: _run(site, "l6")["status"] == "fini", 30)
    assert _run(site, "l6")["code"] == 0 and "STARTED" in _log(site, "l6")


def test_local_start_and_end_times(site):
    _launch(site, "l9", _spec("sleep 2"))
    assert site.wait(lambda: (_run(site, "l9")["times"] or [None])[0] is not None)
    started, ended = _run(site, "l9")["times"]
    assert ended is None and abs(site.helper("list", "~/shrink_runs")["now"] - started) < 60
    assert site.wait(lambda: _run(site, "l9")["status"] == "fini")
    started2, ended = _run(site, "l9")["times"]
    assert started2 == started and ended - started >= 2


def test_times_of_a_run_older_than_start_time(site):
    """No start_time file: the start line of out.log; no exit code (time
    limit): the last write to out.log once the job left the queue."""
    import time
    d = site.runs / "old1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"program": "omp_speedup.py", "mode": "local"}))
    (d / "out.log").write_text("[gui] node node0000  start 2026-10-15 14:30:53  job 9891915\n...\n")
    (d / "pid").write_text("999999")
    (d / "host").write_text(os.uname()[1])
    end = time.mktime((2026, 10, 15, 18, 30, 46, 0, 0, -1))
    os.utime(d / "out.log", (end, end))
    run = _run(site, "old1")
    assert run["status"] == "interrompu"
    started, ended = run["times"]
    assert ended - started == 4 * 3600 - 7


def test_local_launcher_default_caps_memory_where_systemd_run_works(monkeypatch):
    # The default launcher of "cette machine": the memory cap when
    # systemd-run --user works, nothing where it does not.
    import shutil
    import subprocess

    from shrink_gui import config
    monkeypatch.setattr(config, "_local_launcher", None)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert config.local_launcher_default() == ""
    monkeypatch.setattr(config, "_local_launcher", None)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/systemd-run")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    assert config.local_launcher_default() == config.LOCAL_MEMORY_CAP
    assert "MemoryMax=" in config.LOCAL_MEMORY_CAP and "MemorySwapMax=0" in config.LOCAL_MEMORY_CAP


def _foreign_process():
    import subprocess
    return subprocess.Popen(["sleep", "60"], start_new_session=True)


def test_stop_leaves_an_ended_run_and_its_old_pid_alone(site):
    # "Arrêter" on a run that ended: its PID is by now another process's (here
    # a sleep of ours, a group leader as launch.sh was).
    import time
    p = _foreign_process()
    try:
        d = site.runs / "old"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"mode": "local"}))
        (d / "pid").write_text(str(p.pid))
        (d / "host").write_text(os.uname()[1])
        (d / "exit_code").write_text("0\n")
        assert "déjà terminé" in site.helper("stop", "~/shrink_runs", "old")["error"]
        time.sleep(0.3)
        assert p.poll() is None
        assert _run(site, "old")["status"] == "fini"
    finally:
        p.kill()


def test_a_reused_pid_is_not_the_run(site):
    # The machine went down mid-run (no exit_code); the PID lives again, as
    # another process: the run is "interrompu", not "en cours", "Arrêter"
    # signals nobody and "Supprimer" is not refused for ever.
    import time
    _launch(site, "l5", _spec("sleep 0.2"))
    assert site.wait(lambda: _run(site, "l5")["status"] == "fini", 20)
    d = site.runs / "l5"
    boot, start = (d / "pid_start").read_text().split()     # written at launch
    assert len(boot) == 36 and start.isdigit()
    p = _foreign_process()
    try:
        (d / "exit_code").unlink()
        (d / "pid").write_text(str(p.pid))
        assert _run(site, "l5")["status"] == "interrompu"
        assert "n'existe plus" in site.helper("stop", "~/shrink_runs", "l5")["error"]
        time.sleep(0.3)
        assert p.poll() is None
        assert site.helper("delete", "~/shrink_runs", "l5", "")["ok"]
    finally:
        p.kill()
