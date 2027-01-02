# Copyright 2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""What a run, or the window, must not do to something it does not own or no
longer knows: another run's files, a merge in progress, a run whose state
squeue did not give, the answer of a machine the window has left. And the
values typed or read that were lost on the way."""
import base64
import io
import json
import os
import tarfile
import time

import pytest

from conftest import BATCH_ARG, FAKE_PROGRAM
from shrink_gui import partitions, qos
from test_delete_outputs import BENCH, _delete, _fake_run
from test_remote_helper import _git, _origin_and_clone, _push
from test_remote_helper import _launch as _launch_fake
from test_start_conditions import _compile, _launch, _run, _spec

H = 3600


# ------------------------------------------------------------ the helper
@pytest.mark.parametrize("mode", ["merge", "rebase"])
def test_git_pull_keeps_a_merge_in_progress(site, tmp_path, mode):
    env, up, c = _origin_and_clone(site, tmp_path)
    _push(env, up, "f", "remote\n", "remote")
    (c / "f").write_text("local\n")
    _git(env, c, "commit", "-qam", "local")
    _git(env, c, "fetch", "-q")
    import subprocess
    assert subprocess.run(["git", "merge", "origin/dev"], cwd=c, env=env, capture_output=True).returncode
    (c / "f").write_text("resolved by hand\n")
    r = site.helper("git_pull", "~/c", mode)
    assert "merge en cours" in r["error"]
    assert (c / "f").read_text() == "resolved by hand\n" and (c / ".git" / "MERGE_HEAD").exists()


def _bench_run(site, rid, od, created):
    return _fake_run(site, rid, f"📁 Run outputs → {od}  (arch: aarch64)", created, "bench_and_test.py")


def test_outputs_written_while_the_run_waited_are_kept(site):
    od = site.home / "bench_results" / "aarch64"
    (od / "run_logs").mkdir(parents=True)
    now = time.time()
    _bench_run(site, "a", od, "2026-10-08 08:00:00")
    b = _bench_run(site, "b", od, "2026-10-08 09:00:00")
    (b / "start_time").write_text("x")
    for name, t in (("a__rc1.log", now - 2 * H), ("b__rc1.log", now - 600)):
        (od / "run_logs" / name).write_text(name)
        os.utime(od / "run_logs" / name, (t, t))
    os.utime(b / "meta.json", (now - 3 * H, now - 3 * H))      # submitted, a still running
    os.utime(b / "start_time", (now - H, now - H))             # started once a was over
    r = _delete(site, "b", BENCH)
    assert r["ok"] and [os.path.basename(p) for p in r["removed"]] == ["b__rc1.log"]
    assert (od / "run_logs" / "a__rc1.log").exists()


@pytest.mark.parametrize("squeue_down", [False, True])
def test_outputs_of_a_run_maybe_active_are_kept(site, squeue_down):
    od = site.home / "bench_results" / "aarch64"
    od.mkdir(parents=True)
    a = _bench_run(site, "a", od, "2026-10-08 08:00:00")
    (a / "exit_code").unlink()
    job = _launch(site, "job", _spec("sleep 20"))["jobid"]     # a's job: alive in the queue
    (a / "jobid").write_text(f"{job}\n")
    _bench_run(site, "b", od, "2026-10-08 09:00:00")
    (od / "bench_errors.log").write_text("a is writing this")
    if squeue_down:
        (site.queue / "squeue_down").touch()
    r = _delete(site, "b", BENCH)
    (site.queue / "squeue_down").unlink(missing_ok=True)
    site.helper("stop", "~/shrink_runs", "job", BATCH_ARG)
    assert "a, plus récent ou actif" in r["error"] and (od / "bench_errors.log").exists()


def test_the_job_exits_as_the_run_did(site):
    job = _compile(site, "c", 0, 3)
    assert site.wait(lambda: (site.queue / f"rc_{job}").exists(), 20)
    assert (site.queue / f"rc_{job}").read_text().strip() == "3"      # what afterok looks at


def test_errors_are_not_settled_while_squeue_fails(site):
    _launch_fake(site, "r", "python3 fake_stress.py --runs 40 --step 0.1 --fail_every 15")
    assert site.wait(lambda: (_run(site, "r").get("errors") or [0])[0] == 1, 20)
    (site.queue / "squeue_down").touch()
    assert _run(site, "r")["status"].startswith("inconnu")
    (site.queue / "squeue_down").unlink()
    assert site.wait(lambda: _run(site, "r")["status"] == "fini", 20)
    assert _run(site, "r")["errors"][0] == 2


def test_pack_takes_the_outputs_of_every_node(site):
    d = site.runs / "j"
    for k in (1, 2):
        od = site.home / f"out{k}"
        od.mkdir()
        (od / "timings_summary.csv").write_text(f"node {k}")
        (d / f"n{k}").mkdir(parents=True)
        (d / f"n{k}" / "out.log").write_text(f"Outputs, CSV and log in {od}\n")
    (d / "out.log").write_text(f"Outputs, CSV and log in {site.home / 'out1'}\n")
    (d / "meta.json").write_text(json.dumps(dict(FAKE_PROGRAM, pool="j", nodes=2, layout="job")))
    data = base64.b64decode(site.helper("pack", "~/shrink_runs", "j", binary=True))
    tar = tarfile.open(fileobj=io.BytesIO(data))
    for k in (1, 2):
        assert tar.extractfile(f"outputs/n{k}/timings_summary.csv").read() == f"node {k}".encode()


# ------------------------------------------------------------ the tables
def test_qos_without_a_time_limit():
    rows = qos.parse_mqinfo("      Name   Priority     MaxWall MaxSubmitPU\n"
                            "---------- ---------- ----------- -----------\n"
                            "    normal          0                         \n"
                            "     debug         10    01:00:00           2\n")
    assert [(r["name"], r["max_time"]) for r in rows] == [("normal", None), ("debug", H)]
    assert qos.choose(rows, "cpu", 64, 5 * H)[0] == "normal"
    assert qos.choose(rows, "cpu", 64, 5 * H, "normal")[2] is None
    assert qos.choose(rows, "cpu", 64, H)[0] == "debug"
    assert "dépasse" in qos.choose(rows, "cpu", 64, 5 * H, "debug")[2]


def test_sinfo_columns_that_are_not_aligned():
    rows = partitions.parse("PARTITION CPUS NODES AVAIL\ncpu* 64 10 up\nshort 192 1500 up\na-long-partition-name 8 2 down\n")
    assert [(r["name"], r["cores"], r["status"]) for r in rows] == [
        ("cpu", 64, "up"), ("short", 192, "up"), ("a-long-partition-name", 8, "down")]


# ------------------------------------------------------------ the window
def _choose(w, pump, program, dest):
    w.program.setCurrentText(program)
    assert pump(lambda: w.form.schema is not None and dest in w.form.widgets, 60)


def test_options_taken_back_keep_the_duration(gui):
    w, pump = gui
    _choose(w, pump, "bench_and_test.py", "mode")
    w.reuse_run({"id": "r", "meta": {"program": "bench_and_test.py", "partition": "gh200-bxi", "mode": "msub",
                                     "time_s": 144000, "values": {"mode": "full"}}})
    assert w.form.values()["mode"] == "full" and w.time_s.value() == 144000


def test_an_answer_of_the_machine_left_is_dropped(gui, monkeypatch):
    w, pump = gui
    asked = []
    monkeypatch.setattr(w.remote, "check_master", lambda done: done(True))
    monkeypatch.setattr(w.remote, "helper", lambda action, args, done, **k: asked.append((action, done)))
    w.check()
    w.scan()
    w.build_info.clear()
    w.pick("exec")
    on_cluster, asked[:] = list(asked), []
    assert [a for a, _d in on_cluster] == ["check", "options", "build_targets"]
    w.local_cb.setChecked(True)
    schema = w.form.schema
    for action, done in on_cluster:
        done({"check": {"host": "login1", "python": "3.6", "machine": "aarch64", "git": None},
              "options": {"actions": [], "description": "other"},
              "build_targets": {"configs": [], "dirs": [], "build_root": "/x"}}[action])
    assert "login1" not in w.conn.text() and w.local_info is None
    assert w.form.schema is schema and not w.build_info


def test_machine_changed_between_two_jobs(gui, monkeypatch):
    w, _pump = gui
    sent = []
    monkeypatch.setattr(w.remote, "check_master", lambda done: None)
    monkeypatch.setattr(w.remote, "helper", lambda action, args, done, **k: sent.append((args[1], done)))
    w.submit("~/shrink_runs", [("p-n1", {}), ("p-n2", {})], "cmd", 2, None)
    (rid, done), = sent
    w.local_cb.setChecked(True)
    done({"run_dir": "x"})
    assert rid == "p-n1" and len(sent) == 1
    assert "1 job(s) soumis sur 2" in w.last_error and "p-n1" in w.last_error


def test_an_unclosed_quote_is_reported(gui):
    w, pump = gui
    _choose(w, pump, "fake_stress.py", "runs")
    w.last_error = None
    dest = next(d for d, (ac, _w, _l) in w.form.widgets.items()
                if ac["kind"] == "_StoreAction" and not ac.get("choices"))
    w.form.widgets[dest][0]["nargs"] = "+"              # a field of several values
    w.form.set_values({dest: "it's"})
    w.launch()
    assert "non fermé" in (w.last_error or "") and "it's" in w.preview.toPlainText()


def test_a_replay_leaves_the_programs_duration(gui, monkeypatch):
    w, pump = gui
    _choose(w, pump, "fake_bench.py", "rerun_failed")
    w.time_s.setValue(50000)
    monkeypatch.setattr(w, "rerun_dialog", lambda *a: (1, 3600))
    monkeypatch.setattr(w.remote, "helper", lambda *a, **k: None)
    run = {"id": "r", "status": "fini", "meta": {"program": "fake_bench.py", "partition": "gh200-bxi", "mode": "msub",
                                                 "time_s": 50000, "values": {}, "command": "python3 fake_bench.py"}}
    w.runs, w.current, w._err_result = [run], "r", {"cases": []}
    w.rerun_failed()
    assert w.time_s.value() == 50000 and int(w.settings.value("time_s/fake_bench.py")) == 50000


def test_squeue_failing_is_not_an_end(gui, monkeypatch):
    w, _pump = gui
    w.tray, shown = None, []
    monkeypatch.setattr(w.statusBar(), "showMessage", lambda m, *a: shown.append(m))
    w.prev_status, w.prev_errors = {"r": "en cours"}, {}
    for st in ("inconnu (pas de squeue)", "en cours"):
        w.runs = [{"id": "r", "status": st, "code": None, "meta": {}}]
        w.notify_changes()
    assert not shown
    w.runs = [{"id": "r", "status": "inconnu (pas de squeue)", "code": None, "meta": {}}]
    w.notify_changes()
    w.runs = [{"id": "r", "status": "fini", "code": 0, "meta": {}}]
    w.notify_changes()
    assert len(shown) == 1 and shown[0].startswith("r : ")      # the end itself is still told


def test_a_closed_window_makes_no_call(gui):
    w, pump = gui
    w.close()
    assert not w.t_fetch.isActive()
    w.watch_git()
    w.remote.helper("list", ["~/shrink_runs"], lambda r: pytest.fail("an answer after the end"))
    assert not w.remote.procs
    pump(lambda: False, 0.2)


def test_a_call_whose_window_is_destroyed(qapp, capfd):
    import shiboken6
    from PySide6.QtWidgets import QWidget

    from shrink_gui.remote import Remote
    parent, got = QWidget(), []
    r = Remote(parent, lambda: "x", got.append)
    r._run(["-c", "sleep 5"], None, got.append, program="bash")
    next(iter(r.procs)).waitForStarted()
    shiboken6.delete(parent)
    qapp.processEvents()
    assert not got and "already deleted" not in capfd.readouterr().err


def _answers(monkeypatch, *answers):
    """The questions asked from here on, answered in turn."""
    from PySide6.QtWidgets import QMessageBox
    asked, todo = [], list(answers)
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda _p, _title, text, *a, **k: (asked.append(text), todo.pop(0))[1]))
    return asked


def test_closing_during_a_submission_asks(gui, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    w, _pump = gui
    sent = []
    monkeypatch.setattr(w.remote, "helper", lambda action, args, done, **k: sent.append((action, args, done)))
    asked = _answers(monkeypatch, QMessageBox.No, QMessageBox.Yes)
    w.submit("~/shrink_runs", [("p-n1", {}), ("p-n2", {}), ("p-n3", {})], "cmd", 3, None)
    sent[0][2]({"run_dir": "x", "jobid": 1})
    w.close()
    assert len(asked) == 1 and "1 job(s) soumis sur 3" in asked[0] and "Fermer quand même" in asked[0]
    assert w.isVisible() and not w.remote.closed and w.t_list.isActive()      # refused: it goes on
    sent[1][2]({"run_dir": "x", "jobid": 2})
    assert sent[2][1][1] == "p-n3"
    w.close()
    assert "2 job(s) soumis sur 3" in asked[1] and w.remote.closed


def test_closing_after_a_submission_does_not_ask(gui, monkeypatch):
    w, _pump = gui
    sent = []
    monkeypatch.setattr(w.remote, "helper", lambda action, args, done, **k: sent.append((action, args, done)))
    asked = _answers(monkeypatch)
    w.submit("~/shrink_runs", [("p-n1", {}), ("p-n2", {})], "cmd", 2, None)
    sent[0][2]({"run_dir": "x", "jobid": 1})
    sent[1][2]({"run_dir": "x", "jobid": 2})
    w.submit("~/shrink_runs", [("q", {})], "cmd", 1, None)      # one job: nothing partial
    assert not w.unfinished
    w.close()
    assert not asked and w.remote.closed


def test_closing_while_a_partial_submission_is_stopped_asks(gui, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    w, _pump = gui
    sent = []
    monkeypatch.setattr(w.remote, "helper", lambda action, args, done, **k: sent.append((action, args, done)))
    asked = _answers(monkeypatch, QMessageBox.Yes, QMessageBox.No)      # stop them; do not close
    w.submit("~/shrink_runs", [("p-n1", {}), ("p-n2", {}), ("p-n3", {})], "cmd", 3, None)
    for answer in ({"run_dir": "x", "jobid": 1}, {"run_dir": "x", "jobid": 2}, None):
        [d for a, _, d in sent if a == "launch"][-1](answer)
    stops = [(args[1], done) for a, args, done in sent if a == "stop"]
    assert [rid for rid, _ in stops] == ["p-n1"]
    w.close()
    assert "p-n1, p-n2" in asked[1] and not w.remote.closed
    stops[0][1]({})
    [done for a, _, done in sent if a == "stop"][1]({})
    assert not w.unfinished and "2 job(s) arrêté(s)" in w.last_error


def test_the_closing_question_in_english():
    from shrink_gui import i18n
    i18n.set_lang("en")
    try:
        t = i18n.T("1 job(s) soumis sur 3, les suivants partent de cette fenêtre. Ceux-là feraient toute la campagne "
                   "dans la durée prévue pour leur part.")
        assert t.startswith("1 job(s) submitted out of 3") and "fenêtre" not in t
        assert i18n.T("arrêt des jobs d'une soumission incomplète, pas encore fait : a, b").endswith("yet: a, b")
        assert i18n.T("Fermer quand même ?") == "Close anyway?"
    finally:
        i18n.set_lang("fr")
