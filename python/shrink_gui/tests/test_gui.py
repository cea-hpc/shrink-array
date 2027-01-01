# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""The window, end to end, offscreen, against the fake inti."""
import base64
import json
import pathlib
import re
import subprocess
import sys
import time

import pytest

from conftest import PYDIR

pytest.importorskip("PySide6")


def _submit(w, pump, values, n_before):
    w.form.set_values(values)
    time.sleep(1.05)               # run ids are per second
    w.launch()
    assert pump(lambda: len(w.runs) == n_before + 1, 20)
    return w.runs[0]["id"]


def _wait_status(w, pump, rid, status, timeout=40):
    def ok():
        w.refresh()
        run = next((r for r in w.runs if r["id"] == rid), None)
        return run is not None and run["status"] == status
    return pump(ok, timeout)


def _choose_fake(w, pump):
    w.program.setCurrentText("fake_stress.py")
    assert pump(lambda: w.form.schema is not None and w.form.schema["description"] == "fake")


def test_options_and_defaults(gui):
    w, pump = gui
    w.program.setCurrentText("multi_launch_stress.py")
    assert pump(lambda: w.form.schema is not None and "regen_ref" in w.form.widgets)
    cmd = w.preview.toPlainText()
    assert "--builds build_arm.txt" in cmd and "--regen-ref" in cmd
    w.preset.setCurrentIndex(w.preset.findData("milan-bxi"))
    assert "--builds build_x86_64.txt" in w.preview.toPlainText()
    w.opt_filter.setText("regen")
    visible = [d for d, (_a, wd, _l) in w.form.widgets.items() if w.form.lay.isRowVisible(wd)]
    assert visible == ["regen_ref"]


def test_submit_follow_summary_fetch(gui, site):
    w, pump = gui
    _choose_fake(w, pump)
    rid = _submit(w, pump, {"runs": "30", "step": "0.01", "fail_every": "11"}, 0)
    # The commands, in the Log pane as soon as the job is submitted (the
    # job's own log starts with the job): the program's and the submission's.
    assert pump(lambda: "[gui] soumission : " in w.log.toPlainText(), 10)
    head = w.log.toPlainText()
    assert f"[gui] run " in head and f"/{rid}" in head
    assert "[gui] commande : " in head and "fake_stress.py" in head and "fail_every" in head
    assert "ccc_msub job.sh" in head and "Submitted Batch Session" in head
    assert (site.runs / rid / "submit.log").read_text().startswith("$ ccc_msub job.sh\n")
    assert _wait_status(w, pump, rid, "fini")
    w.table.selectRow(0)
    assert pump(lambda: "exit code 0" in w.log.toPlainText(), 10)
    w.tabs.setCurrentIndex(1)
    assert pump(lambda: w.sum_table.rowCount() == 4, 10)        # 3 builds + TOTAL
    w.tabs.setCurrentIndex(2)
    assert pump(lambda: len(w.pt_view.points) == 30, 10)
    w.tabs.setCurrentIndex(w.TAB_ERRORS)                         # runs 11 and 22 failed
    assert pump(lambda: w.err_note.text().startswith("2 erreur(s)"), 10)
    assert "run 22 failed: code 1" in w.err_view.toPlainText()
    assert w.tabs.tabBar().tabTextColor(w.TAB_ERRORS).name() == "#c0392b"
    w.fetch()
    assert pump(lambda: (site.local / rid / "outputs" / "timings_summary.csv").exists(), 10)


def test_environment_field(gui, site):
    """NAME=value words: shown before the command, refused when malformed,
    exported in run.sh, written to meta.json, kept per program, and taken
    back by "Reprendre ses options"."""
    w, pump = gui
    _choose_fake(w, pump)
    w.env.setText("CHUNK_LLVM_ROOT")
    assert w.preview.toPlainText().startswith("# environnement : ")
    n = len(w.runs)
    w.launch()
    pump(lambda: False, 1)
    assert len(w.runs) == n and "NOM=valeur" in w.statusBar().currentMessage()
    w.env.setText('CHUNK_LLVM_ROOT=~/llvm-22 CHUNK_X="a b"')
    assert w.preview.toPlainText().startswith("CHUNK_LLVM_ROOT='~/llvm-22' CHUNK_X='a b' python3 fake_stress.py")
    rid = _submit(w, pump, {"runs": "3", "step": "0.01"}, n)
    run_sh = (site.runs / rid / "run.sh").read_text()
    assert run_sh.count('export CHUNK_LLVM_ROOT="$HOME"/llvm-22\n') == 2 and "export CHUNK_X='a b'\n" in run_sh
    assert w.runs[0]["meta"]["env"] == 'CHUNK_LLVM_ROOT=~/llvm-22 CHUNK_X="a b"'
    assert _wait_status(w, pump, rid, "fini")
    assert "[gui] env: CHUNK_LLVM_ROOT='~/llvm-22' CHUNK_X='a b'" in (site.runs / rid / "out.log").read_text()
    # per program: another program has its own, this one finds its own again
    w.program.setCurrentText("compile_all.sh")
    assert w.env.text() == ""
    w.program.setCurrentText("fake_stress.py")
    assert w.env.text() == 'CHUNK_LLVM_ROOT=~/llvm-22 CHUNK_X="a b"'
    w.env.setText("")
    w.table.selectRow(0)
    w.reuse()
    assert w.env.text() == 'CHUNK_LLVM_ROOT=~/llvm-22 CHUNK_X="a b"'
    w.env.setText("")


def test_submit_stays_in_view(gui):
    """A window shorter than the left panel (a laptop screen): the two groups
    scroll, "Soumettre" stays below them, inside the window."""
    w, pump = gui
    _choose_fake(w, pump)
    size = w.size()
    try:
        for height in (860, 600, 480):
            w.resize(1400, height)
            pump(lambda: False, 0.3)
            bottom = w.blaunch.mapTo(w, w.blaunch.rect().bottomLeft()).y()
            assert w.blaunch.isVisibleTo(w) and 0 < bottom <= w.height(), (height, bottom)
            assert w.env.isVisibleTo(w) and w.preview.isVisibleTo(w)
            # ... and nothing of the panel is cut on the right
            assert w.left_scroll.viewport().width() >= w.left_scroll.widget().minimumSizeHint().width()
        assert w.left_scroll.verticalScrollBar().maximum() > 0          # at 480 the panel scrolls
        w.left_scroll.ensureWidgetVisible(w.env)
        assert not w.env.visibleRegion().isEmpty()
    finally:
        w.resize(size)


def test_compare_two_runs(gui):
    w, pump = gui
    _choose_fake(w, pump)
    a = _submit(w, pump, {"runs": "300", "step": "0.001"}, 0)
    assert _wait_status(w, pump, a, "fini")
    b = _submit(w, pump, {"runs": "300", "step": "0.001", "speed": "0.87"}, 1)
    assert _wait_status(w, pump, b, "fini")
    w.table.selectRow(1)                                        # a (older) as the base
    w.tabs.setCurrentIndex(2)
    assert pump(lambda: w.pt_view.points, 10)
    w.pt_cmp.setCurrentIndex(w.pt_cmp.findData(b))
    assert pump(lambda: "×0.870" in w.pt_note.text(), 10), w.pt_note.text()


def test_stop(gui):
    w, pump = gui
    _choose_fake(w, pump)
    rid = _submit(w, pump, {"runs": "500", "step": "0.5"}, 0)
    assert _wait_status(w, pump, rid, "en cours")
    w.table.selectRow(0)
    w.stop()
    assert _wait_status(w, pump, rid, "arrêté")


def _french_left(w):
    """The visible texts, entries and tooltips of the window still in French."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QGroupBox, QLabel, QLineEdit, QPushButton
    fr = re.compile(r"[éèêàùçôîœ«»]|\b(les|des|du|une|pas|aucun|tous|toutes|lire|relit|rafraîchir|"
                    r"arrêter|supprimer|récupérer|résumé|commande|défaut|reste|sur inti)\b", re.I)
    left = []
    for cls, get in ((QLabel, "text"), (QPushButton, "text"), (QCheckBox, "text"), (QGroupBox, "title")):
        for x in w.findChildren(cls):
            t = re.sub("<[^>]+>", "", getattr(x, get)())
            if x.isVisibleTo(w) and fr.search(t) and not t.startswith("--"):
                left.append(t)
    for x in w.findChildren(QLineEdit):
        if x.isVisibleTo(w) and fr.search(x.placeholderText()):
            left.append(x.placeholderText())
    for x in w.findChildren(QComboBox):
        left += [x.itemText(i) for i in range(x.count())
                 if fr.search(x.itemText(i)) and x.itemText(i) != "Français"]
    for x in w.findChildren(QPushButton) + w.findChildren(QComboBox):
        t = re.sub("<[^>]+>", "", x.toolTip())
        if fr.search(t):
            left.append("tooltip: " + t[:60])
    return left


def test_english_has_no_french_left(gui, qapp):
    w, pump = gui
    w.lang.setCurrentIndex(w.lang.findData("en"))
    w = qapp.main_window
    assert pump(lambda: "connected" in w.conn.text())
    assert _french_left(w) == []


def test_commit_column(gui, site):
    import subprocess
    w, pump = gui
    repo = site.home / "gitrepo"
    (repo / "python").mkdir(parents=True)
    env = dict(site.env, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env, check=True)
    (repo / "README").write_text("x")
    subprocess.run(["git", "add", "README"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "commit", "-qm", "x"], cwd=repo, env=env, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    # the fake program must be reachable from that repository too
    (repo / "python" / "shrink_gui").symlink_to(site.home / "shrink-array" / "python" / "shrink_gui")
    w.repo.setText("~/gitrepo")
    _choose_fake(w, pump)
    rid = _submit(w, pump, {"runs": "3"}, 0)
    assert _wait_status(w, pump, rid, "fini")
    assert pump(lambda: w.table.item(0, 3) is not None and w.table.item(0, 3).text() == head[:8], 10)
    w.local_repo.setText(str(repo))
    w.check()
    assert pump(lambda: "identique" in w.conn.text(), 10), w.conn.text()


def test_compile_all_is_batch_only(gui, site):
    w, pump = gui
    w.program.setCurrentText("compile_all.sh")
    assert pump(lambda: w.form.schema is not None and "dryrun" in w.form.widgets)
    w.mode.setCurrentIndex(w.mode.findData("mprun"))
    n = len(w.runs)
    w.launch()
    pump(lambda: False, 1)
    assert len(w.runs) == n and "ccc_msub" in w.statusBar().currentMessage()
    assert not site.runs.exists() or not any(site.runs.iterdir())


def test_qos_follows_the_duration(gui, site):
    w, pump = gui
    assert pump(lambda: qos_max(w, "test", "gh200-bxi") == 3 * 3600, 10)   # read from the fake ccc_mqinfo
    w.program.setCurrentText("compile_all.sh")
    assert w.time_s.value() == 5400 and "test" in w.qos_note.text()
    w.program.setCurrentText("multi_launch_stress.py")
    assert w.time_s.value() == 2 * 86400 and "<b>long</b>" in w.qos_note.text()
    w.time_s.setValue(4 * 86400)
    assert "aucune QoS" in w.qos_note.text()
    w.preset.setCurrentIndex(w.preset.findData("milan-bxi"))
    assert "<b>xlong</b>" in w.qos_note.text()
    w.time_s.setValue(2 * 86400)
    w.program.setCurrentText("compile_all.sh")
    w.program.setCurrentText("multi_launch_stress.py")
    assert w.time_s.value() == 2 * 86400                                     # remembered per program
    w.qos.setCurrentIndex(w.qos.findData("long"))
    assert "n'est pas ouverte" in w.qos_note.text()


def test_submit_adds_qos(gui, site):
    w, pump = gui
    _choose_fake(w, pump)
    w.time_s.setValue(2 * 86400)
    rid = _submit(w, pump, {"runs": "2"}, 0)
    assert "#MSUB -Q long" in (site.runs / rid / "job.sh").read_text()
    w.time_s.setValue(5 * 86400)
    n = len(w.runs)
    w.launch()
    pump(lambda: False, 1)
    assert len(w.runs) == n and "aucune QoS" in w.statusBar().currentMessage()


def qos_max(w, name, part):
    from shrink_gui import qos
    row = qos.limits(w.qos_rows, name, part)
    return row and row["max_time"]


def test_target_and_exec_pickers(gui, site, monkeypatch):
    from PySide6.QtCore import Qt
    from shrink_gui import app as app_mod
    from shrink_gui import widgets as widgets_mod
    from test_remote_helper import _fake_build_root
    _fake_build_root(site)
    from shrink_gui import launch_form
    monkeypatch.setattr(launch_form, "BUILD_ROOT", "~/br")       # read where the pickers are
    w, pump = gui
    w.program.setCurrentText("compile_all.sh")
    assert pump(lambda: w.form.schema is not None and "exec" in w.form.widgets)
    assert w.findChild(type(w.findChildren(app_mod.QPushButton)[0]), "pick_exec") is not None
    seen = {}

    def fake_exec(dlg, ticks):
        items = {dlg.list.item(i).data(Qt.UserRole): dlg.list.item(i) for i in range(dlg.list.count())}
        seen[dlg.windowTitle()] = items
        for t in ticks:
            items[t].setCheckState(Qt.Checked)
        return 1

    monkeypatch.setattr(widgets_mod.PickerDialog, "exec", lambda dlg: fake_exec(dlg, ["omp-llvm", "omp-gnu-debug"]))
    w.pick("target")
    assert pump(lambda: w.form.widgets["target"][1].text() != "", 20)
    multi = "comma" in w.form.widgets["target"][0]["help"].lower()
    got = w.form.widgets["target"][1].text().split(",")
    assert sorted(got) == (["omp-gnu-debug", "omp-llvm"] if multi else ["omp-gnu-debug"])   # one glob: the last ticked
    w.form.widgets["target"][1].setText("omp-llvm")
    monkeypatch.setattr(widgets_mod.PickerDialog, "exec",
                        lambda dlg: fake_exec(dlg, ["shrink_bench_omp_zero_64", "shrink_bench_omp_zero_dyn"]))
    w.pick("exec")
    exes = seen["--exec : exécutables"]
    assert set(exes) >= {"shrink_bench_omp_zero_64", "shrink_bench_omp_zero_dyn"}
    assert "shrink_bench_omp_zero_256" not in exes                     # x86_64 build: not on gh200
    assert ("--exec=" + w.form.widgets["exec"][1].text()) in w.preview.toPlainText().replace("'", "")


def test_start_after_a_compile_run(gui, site):
    import base64
    import json
    from test_start_conditions import _spec
    w, pump = gui
    blob = base64.b64encode(json.dumps(_spec("sleep 4", program="compile_all.sh")).encode()).decode()
    jc = site.helper("launch", "~/shrink_runs", "0-compile", blob)["jobid"]   # sorts after the new run
    w.refresh()
    assert pump(lambda: w.after.findData("0-compile") >= 0, 10)          # an active compile run is offered
    assert not w.after_cond.isEnabled()
    w.after.setCurrentIndex(w.after.findData("0-compile"))
    assert w.after_cond.isEnabled()
    _choose_fake(w, pump)
    w.delay_on.setChecked(True)
    w.delay.setValue(120)
    rid = _submit(w, pump, {"runs": "2"}, len(w.runs))
    job = (site.runs / rid / "job.sh").read_text()
    assert f'#MSUB -E "--dependency=afterok:{jc} --begin=now+120"' in job
    assert pump(lambda: (w.refresh() or True) and next(r for r in w.runs if r["id"] == rid)["status"] == "en attente", 10)
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == rid))
    w.delete()                                                    # still queued: refused
    assert (site.runs / rid).exists()


def test_compile_all_over_several_nodes(gui, site, monkeypatch):
    """"Nœuds" 3: three batch jobs, the same command plus --pool=<the
    submission>; then "Démarrage : après" waits for all three."""
    from shrink_gui import config
    w, pump = gui
    w.program.setCurrentText("compile_all.sh")
    assert pump(lambda: w.form.schema is not None and "pool" in w.form.widgets)   # read from its usage()
    w.mode.setCurrentIndex(w.mode.findData("mprun"))
    assert not w.where.isRowVisible(w.nodes_row)                    # batch only
    w.mode.setCurrentIndex(w.mode.findData("msub"))
    assert w.where.isRowVisible(w.nodes_row)
    assert w.nodes_layout.currentData() == "job"                 # the default: one job of N nodes
    w.nodes_layout.setCurrentIndex(w.nodes_layout.findData("jobs"))
    w.nodes.setValue(3)
    assert "--pool=<la soumission>" in w.preview.toPlainText() and "3 jobs" in w.preview.toPlainText()
    # The real compile_all.sh read the options; a stand-in runs in the jobs.
    stub = site.root / "stub"
    stub.mkdir()
    (stub / "compile_all.sh").write_text('echo "args: $*"; sleep 4; exit 0\n')
    monkeypatch.setitem(config.PROGRAMS["compile_all.sh"], "cwd", str(stub))
    w.extra.setText("--pool=mine")
    n = len(w.runs)
    w.launch()                                                   # a --pool of one's own: refused
    pump(lambda: False, 1)
    assert len(w.runs) == n and "Nœuds" in w.statusBar().currentMessage()
    w.extra.setText("")
    time.sleep(1.05)
    w.launch()
    assert pump(lambda: len(w.runs) == n + 3, 30)
    jobs = sorted((r for r in w.runs if r["meta"].get("pool")), key=lambda r: r["meta"]["node"])
    pool = jobs[0]["meta"]["pool"]
    assert [r["id"] for r in jobs] == [f"{pool}-n{k}" for k in (1, 2, 3)]
    assert all(r["meta"]["nodes"] == 3 and r["meta"]["command"].endswith(f" --pool={pool}") for r in jobs)
    assert "--pool" not in json.dumps(jobs[0]["meta"]["values"])  # "Reprendre ses options": a new pool
    row = next(i for i, r in enumerate(w.runs) if r["id"] == jobs[1]["id"])
    assert w.table.item(row, 1).text() == "compile_all.sh [2/3]"
    # One entry for the three jobs, while they run.
    assert pump(lambda: w.after.findData(pool) >= 0, 10)
    assert w.after.itemText(w.after.findData(pool)) == f"après {pool} (3 nœuds)"
    assert all(w.after.findData(r["id"]) < 0 for r in jobs)
    w.after.setCurrentIndex(w.after.findData(pool))
    jobids = [(site.runs / r["id"] / "jobid").read_text().strip() for r in jobs]
    _choose_fake(w, pump)
    assert not w.where.isRowVisible(w.nodes_row)                    # a program that cannot share its work
    rid = _submit(w, pump, {"runs": "1"}, len(w.runs))
    assert f'--dependency=afterok:{":".join(jobids)}' in (site.runs / rid / "job.sh").read_text()
    assert _wait_status(w, pump, rid, "fini", 60)
    for r in jobs:
        assert f"args: --pool={pool}" in (site.runs / r["id"] / "out.log").read_text()
    w.nodes.setValue(1)
    w.reuse_run(jobs[2])                                         # back to compile_all.sh over 3 nodes
    assert w.program.currentText() == "compile_all.sh" and w.nodes.value() == 3
    assert "--pool=<la soumission>" in w.preview.toPlainText()


def test_one_job_of_several_nodes(gui, site, monkeypatch):
    """"Nœuds" 2, "un job de N nœuds" (the default): one run, its job asks 2
    nodes, node.sh runs on each (the fake ccc_mprun starts -n 2 tasks). The
    duration follows "Nœuds" until typed; the QoS is checked on the job's
    cores; N jobs of one node under a per-user core cap are said to serialize."""
    from shrink_gui import config
    w, pump = gui
    assert pump(lambda: qos_max(w, "test", "gh200-bxi") == 3 * 3600, 10)
    from test_nodes_job import MQINFO
    from shrink_gui import qos
    w.qos_rows = qos.parse_mqinfo(MQINFO)            # xlong: 200 cores per user
    w.fill_qos("auto")
    w.program.setCurrentText("compile_all.sh")
    assert pump(lambda: w.form.schema is not None and "pool" in w.form.widgets)
    w.mode.setCurrentIndex(w.mode.findData("msub"))
    w.preset.setCurrentIndex(w.preset.findData("milan-bxi"))
    w.directives.setPlainText("#MSUB -q milan-bxi\n#MSUB -N 1\n#MSUB -n 1\n#MSUB -c 128\n")
    w.nodes.setValue(1)
    w.time_s.setValue(48 * 3600)
    w.program.setCurrentText("fake_stress.py")
    w.program.setCurrentText("compile_all.sh")            # its remembered duration: "Nœuds" may rescale it
    assert w.time_s.value() == 48 * 3600 and w.nodes_layout.currentData() == "job"
    w.nodes.setValue(4)
    assert w.time_s.value() == 12 * 3600 and w.nodes_hint.text() == "durée max par nœud ≈ total / 4"
    assert "<b>normal</b>" in w.qos_note.text()                # 4 × 128 cores, 12 h
    w.nodes.setValue(3)
    assert w.time_s.value() == 16 * 3600
    w.nodes.setValue(7)
    assert w.time_s.value() == 7 * 3600                        # 6 h 51 rounded up to the quarter hour
    w.nodes.setValue(3)
    w.time_s.setValue(48 * 3600)                               # typed: kept from now on
    assert "aucune QoS n'accepte 2 j 00 h sur milan-bxi pour 384 cœurs (au plus 1 j 00 h)" in w.qos_note.text()
    w.nodes.setValue(2)
    assert w.time_s.value() == 48 * 3600
    w.nodes_layout.setCurrentIndex(w.nodes_layout.findData("jobs"))
    assert "<b>xlong</b>" in w.qos_note.text() and "les 2 jobs passeront l'un après l'autre" in w.qos_note.text()
    w.nodes_layout.setCurrentIndex(w.nodes_layout.findData("job"))
    assert "un job de 2 nœuds" in w.preview.toPlainText()
    w.time_s.setValue(12 * 3600)
    stub = site.root / "stub"
    stub.mkdir()
    (stub / "compile_all.sh").write_text('echo "args: $*"; sleep 3; exit 0\n')
    monkeypatch.setitem(config.PROGRAMS["compile_all.sh"], "cwd", str(stub))
    n = len(w.runs)
    time.sleep(1.05)
    w.launch()
    assert pump(lambda: len(w.runs) == n + 1, 30)
    run = w.runs[0]
    rid, d = run["id"], site.runs / run["id"]
    assert run["meta"]["layout"] == "job" and run["meta"]["nodes"] == 2 and run["meta"]["pool"] == rid
    assert run["meta"]["command"].endswith(f" --pool={rid}") and "node" not in run["meta"]
    assert run["meta"]["launcher"] == "ccc_mprun -N 2 -n 2 -c 128"
    job = (d / "job.sh").read_text()
    assert "#MSUB -N 2\n#MSUB -n 2\n#MSUB -c 128\n" in job and "#MSUB -Q normal" in job
    assert w.table.item(0, 1).text() == "compile_all.sh [×2]"
    assert pump(lambda: w.after.findData(rid) >= 0, 10)           # one run to wait for
    assert w.after.itemText(w.after.findData(rid)) == f"après {rid} (2 nœuds)"
    w.after.setCurrentIndex(w.after.findData(rid))
    assert w.after_spec()["runs"] == [rid]
    w.after.setCurrentIndex(0)
    assert _wait_status(w, pump, rid, "fini", 60)
    for k in (1, 2):
        assert f"args: --pool={rid}" in (d / f"n{k}" / "out.log").read_text()
    log = (d / "out.log").read_text()
    assert "[gui] node n2: exit code 0" in log and log.count("[gui] build check") <= 1
    w.nodes_layout.setCurrentIndex(w.nodes_layout.findData("jobs"))
    w.nodes.setValue(1)
    w.reuse_run(next(r for r in w.runs if r["id"] == rid))
    assert w.nodes.value() == 2 and w.nodes_layout.currentData() == "job" and w.time_s.value() == 12 * 3600


def test_build_check_follows_the_options(gui):
    w, pump = gui
    w.program.setCurrentText("multi_launch_stress.py")
    assert pump(lambda: w.form.schema is not None and "builds" in w.form.widgets)
    assert w.check_builds.isEnabled()
    c = w.build_check()
    assert c["mode"] == "refuse" and c["builds_file"] == "build_arm.txt" and "shrink-array" in c["root"]
    w.form.set_values({"builds": "omp-gnu,omp-llvm"})
    assert w.build_check()["builds"] == ["omp-gnu", "omp-llvm"]
    w.check_builds.setCurrentIndex(w.check_builds.findData("off"))
    assert w.build_check() is None
    w.check_builds.setCurrentIndex(w.check_builds.findData("warn"))
    w.program.setCurrentText("bench_and_test.py")
    assert pump(lambda: w.form.schema is not None and "configs" in w.form.widgets, 60)
    c = w.build_check()
    assert c["mode"] == "warn" and "cmake-build-omp-gnu" in c["builds"]
    w.program.setCurrentText("compile_all.sh")
    assert not w.check_builds.isEnabled()


def test_delete_with_outputs_and_local_copy(gui, site, monkeypatch):
    import os
    w, pump = gui
    _choose_fake(w, pump)
    w.program.setCurrentText("fake_stress.py")
    monkeypatch.setitem(__import__("shrink_gui.config", fromlist=["x"]).PROGRAMS["fake_stress.py"],
                        "own_outputs", "dir")
    rid = _submit(w, pump, {"runs": "2"}, len(w.runs))
    assert _wait_status(w, pump, rid, "fini")
    log = site.helper("tail", "~/shrink_runs", rid, 0)["data"]
    od = log.split("Outputs, CSV and log in ")[1].split()[0]
    local = site.local / rid
    local.mkdir()
    seen = {}

    def fake_dialog(run, own, loc):
        seen.update(own=own, loc=loc)
        return True, True, True
    monkeypatch.setattr(w, "delete_dialog", fake_dialog)
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == rid))
    w.delete()
    assert pump(lambda: not (site.runs / rid).exists() and not local.exists(), 10)
    assert seen == {"own": "dir", "loc": str(local)} and not os.path.exists(od)


def test_log_view_rewrites_and_trims(qapp):
    from shrink_gui.widgets import LogView
    v = LogView()
    for c in ["start\n", "prog 1\r", "prog 2\rprog 3\n", "done\r\n", "a\rbb\rc\n", "x"]:
        v.append_raw(c)
    assert v.toPlainText().splitlines() == ["start", "prog 3", "done", "c", "x"]
    v = LogView()
    v.setMaximumBlockCount(50)
    v.append_raw("".join(f"{i}\n" for i in range(100000)))
    lines = v.toPlainText().splitlines()
    assert lines[-1] == "99999" and len(lines) < 50


def test_git_row_and_pull(gui, site, tmp_path):
    """The "Git (inti)" row shows the branch; "git pull" brings the commit."""
    import subprocess
    w, pump = gui
    env = dict(site.env, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")

    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True,
                              text=True).stdout.strip()

    origin, up = tmp_path / "o.git", tmp_path / "up"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(up))
    git(up, "checkout", "-q", "-b", "dev")
    (up / "f").write_text("1\n")
    git(up, "add", "f")
    git(up, "commit", "-qm", "one")
    git(up, "push", "-q", "origin", "dev")
    git(site.home, "clone", "-q", "-b", "dev", str(origin), "c")
    (up / "f").write_text("2\n")
    git(up, "commit", "-qam", "two")
    git(up, "push", "-q", "origin", "dev")

    w.repo.setText("~/c")
    w.check()
    assert pump(lambda: "branche <b>dev</b>" in w.git_state.text()), w.git_state.text()
    # enabled once the branch list's fetch is over: one git command at a time
    assert pump(lambda: w.bpull.isEnabled() and w.bpull_rebase.isEnabled())
    w.bpull.click()
    want = git(up, "rev-parse", "HEAD")
    assert pump(lambda: getattr(w, "inti_git", {}).get("commit") == want)
    assert pump(lambda: want[:8] in w.git_state.text())


def test_branch_list_and_switch(gui, site, tmp_path):
    """"Branche (inti)" lists the local and remote branches after a fetch;
    "Changer de branche" checks the chosen one out, then git pull acts on it."""
    import subprocess
    w, pump = gui
    env = dict(site.env, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")

    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True,
                              text=True).stdout.strip()

    origin, up = tmp_path / "o.git", tmp_path / "up"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(up))
    git(up, "checkout", "-q", "-b", "dev")
    (up / "f").write_text("1\n")
    git(up, "add", "f")
    git(up, "commit", "-qm", "one")
    git(up, "push", "-q", "origin", "dev")
    git(site.home, "clone", "-q", "-b", "dev", str(origin), "c")
    git(up, "checkout", "-q", "-b", "feature")
    (up / "f").write_text("feature\n")
    git(up, "commit", "-qam", "feature")
    git(up, "push", "-q", "origin", "feature")

    w.repo.setText("~/c")
    w.check()
    assert pump(lambda: w.branch.findData("origin/feature") >= 0), [w.branch.itemText(i) for i in range(w.branch.count())]
    assert w.branch.currentData() == "dev" and not w.bswitch.isEnabled()
    w.branch.setCurrentIndex(w.branch.findData("origin/feature"))
    assert w.bswitch.isEnabled()

    # the periodic fetch: a push, then a pull made in a terminal, show in the
    # row, and the branch being chosen in the list stays chosen
    git(up, "checkout", "-q", "dev")
    (up / "f").write_text("2\n")
    git(up, "commit", "-qam", "two")
    git(up, "push", "-q", "origin", "dev")
    assert pump(lambda: not w.git_busy)
    w.watch_git()
    assert pump(lambda: "<b>1</b> en retard" in w.git_state.text()), w.git_state.text()
    git(site.home / "c", "pull", "-q")
    assert pump(lambda: not w.git_busy)
    w.watch_git()
    assert pump(lambda: "en retard" not in w.git_state.text()), w.git_state.text()
    assert w.branch.currentData() == "origin/feature" and w.bswitch.isEnabled()
    w.bswitch.click()
    want = git(up, "rev-parse", "feature")
    assert pump(lambda: getattr(w, "inti_git", {}).get("branch") == "feature")
    assert w.inti_git["commit"] == want
    assert pump(lambda: "branche <b>feature</b>" in w.git_state.text())
    assert pump(lambda: w.branch.currentData() == "feature" and w.branch.findData("origin/feature") < 0)
    assert w.bpull.isEnabled() and not w.bswitch.isEnabled()


# ------------------------------------------------------------ this machine
def _to_local(w, pump, site):
    """Switch the window to this machine, its repository and runs in the test's directory."""
    w.settings.setValue("local/repo", str(site.home / "shrink-array"))
    w.settings.setValue("local/runs_dir", str(site.root / "local_runs"))
    w.local_cb.setChecked(True)
    assert pump(lambda: "cette machine —" in w.conn.text(), 20), w.conn.text()


def test_local_machine(gui, site):
    from shrink_gui.config import LOCAL
    w, pump = gui
    _to_local(w, pump, site)
    assert not w.host.isEnabled() and w.repo_label.text() == "Dépôt (cette machine)"
    assert [w.preset.itemData(i) for i in range(w.preset.count())] == [LOCAL]
    assert [w.mode.itemData(i) for i in range(w.mode.count())] == ["local"]
    assert "cœurs" in w.preset.itemText(0)
    assert not w.where.isRowVisible(w.qos_row) and not w.where.isRowVisible(w.directives)
    assert w.launcher.isVisibleTo(w)
    _choose_fake(w, pump)
    rid = _submit(w, pump, {"runs": "4", "step": "0.01"}, 0)
    assert rid.endswith("-" + LOCAL) and _wait_status(w, pump, rid, "fini")
    assert (site.root / "local_runs" / rid / "launch.sh").exists() and not (site.runs / rid).exists()
    w.table.selectRow(0)
    assert pump(lambda: "exit code 0" in w.log.toPlainText(), 10)
    w.fetch()
    assert pump(lambda: (site.local / rid / "run" / "out.log").exists(), 10)
    # back to the cluster: its own repository, partition, mode and runs
    w.local_cb.setChecked(False)
    assert pump(lambda: "connecté" in w.conn.text(), 20), w.conn.text()
    assert w.repo.text() == "~/shrink-array" and w.preset.currentData() == "gh200-bxi"
    assert w.mode.currentData() == "msub" and w.where.isRowVisible(w.qos_row)
    assert all(r["id"] != rid for r in w.runs)
    # and this machine's fields are remembered
    w.local_cb.setChecked(True)
    assert pump(lambda: "cette machine —" in w.conn.text(), 20)
    assert w.repo.text() == str(site.home / "shrink-array")
    assert pump(lambda: any(r["id"] == rid for r in w.runs), 10)


def test_compile_all_on_this_machine(gui, site, monkeypatch):
    w, pump = gui
    _to_local(w, pump, site)
    w.program.setCurrentText("compile_all.sh")
    assert pump(lambda: w.form.schema is not None and "dryrun" in w.form.widgets)
    calls = []
    monkeypatch.setattr(w.remote, "helper", lambda action, args, done, binary=False: calls.append((action, args)))
    w.launch()
    launches = [a for act, a in calls if act == "launch"]
    assert launches, w.statusBar().currentMessage()
    spec = json.loads(base64.b64decode(launches[-1][2]))
    assert spec["mode"] == "local" and "timeout -k 60" in spec["launch.sh"] and spec["meta"]["qos"] == ""


def test_local_machine_in_english(gui, site, qapp):
    w, pump = gui
    _to_local(w, pump, site)
    w.lang.setCurrentIndex(w.lang.findData("en"))
    w = qapp.main_window
    assert pump(lambda: "this machine —" in w.conn.text(), 20), w.conn.text()
    assert w.repo_label.text() == "Repository (this machine)" and w.preset.itemText(0).startswith("this machine")
    assert _french_left(w) == []


def test_errors_tab_failures_and_rerun(gui, site, monkeypatch):
    w, pump = gui
    w.program.setCurrentText("fake_bench.py")
    assert pump(lambda: w.form.schema is not None and w.form.schema["description"] == "fake bench")
    rid = _submit(w, pump, {}, len(w.runs))
    assert _wait_status(w, pump, rid, "fini")
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == rid))
    w.tabs.setCurrentIndex(w.TAB_ERRORS)
    assert pump(lambda: w.err_list.count() == 3, 10)        # the log + 2 failures
    assert "Segmentation fault" in w.err_view.toPlainText()
    assert w.err_rerun.isVisible() and w.err_rerun.isEnabled()
    w.err_list.setCurrentRow(1)                            # its complete output
    assert pump(lambda: "Segmentation fault at chunk 17" in w.err_view.toPlainText(), 10)
    assert "__rc-11.log" in w.err_view.toPlainText()
    seen = {}

    def dialog(run, replayable, other, newer):
        seen.update(replayable=replayable, other=other)
        return 2, 1800
    monkeypatch.setattr(w, "rerun_dialog", dialog)
    n = len(w.runs)
    time.sleep(1.05)                                       # run ids are per second
    w.rerun_failed()
    assert seen == {"replayable": 1, "other": 1}
    assert pump(lambda: len(w.runs) == n + 1, 20)
    again = w.runs[0]
    assert again["meta"]["rerun_of"] == rid and again["meta"]["time_s"] == 1800
    assert re.search(r"--rerun-failed --rerun-repeat 2 --full-log-dir run_logs/rerun-\d{8}-\d{6}$",
                     again["meta"]["command"])
    assert w.extra.text() == "" and w.time_s.value() != 1800      # the form is left as it was
    assert _wait_status(w, pump, again["id"], "fini")
    w.table.selectRow(0)
    assert pump(lambda: "rerun 2" in w.log.toPlainText(), 10)
    w.tabs.setCurrentIndex(0)
    w.tabs.setCurrentIndex(w.TAB_ERRORS)
    assert pump(lambda: "relance des échecs de " + rid in w.err_note.text(), 10)
    assert pump(lambda: w.err_list.count() == 2, 10)
    w.err_list.setCurrentRow(1)
    assert pump(lambda: "still crashing" in w.err_view.toPlainText(), 10)


def test_errors_column_and_first_error_notice(gui, site):
    w, pump = gui
    _choose_fake(w, pump)
    rid = _submit(w, pump, {"runs": "6", "fail_every": "3", "step": "0.01"}, len(w.runs))
    assert _wait_status(w, pump, rid, "fini")
    row = next(i for i, r in enumerate(w.runs) if r["id"] == rid)
    assert pump(lambda: w.table.item(row, w.COL_ERRORS) is not None
                and w.table.item(row, w.COL_ERRORS).text() == "2", 10)
    assert w.table.item(row, w.COL_ERRORS).font().bold()
    # the first error of an active run: once, not again for the next ones
    run = {"id": "r9", "status": "en cours", "code": None, "meta": {"program": "bench_and_test.py",
                                                                    "partition": "gh200-bxi"}}
    w.runs = [dict(run, errors=[0, None])]
    w.prev_status = None
    w.notify_changes()
    w.notify_changes()
    w.statusBar().clearMessage()
    w.runs = [dict(run, errors=[1, "CHECK_FAIL: zero_any t=4"])]
    w.notify_changes()
    assert w.statusBar().currentMessage() == "r9 : première erreur — CHECK_FAIL: zero_any t=4"
    w.statusBar().clearMessage()
    w.runs = [dict(run, errors=[3, "CHECK_FAIL: x"])]
    w.notify_changes()
    assert w.statusBar().currentMessage() == ""


def test_bench_chart_and_comparison(gui, site):
    w, pump = gui
    w.program.setCurrentText("fake_bench.py")
    assert pump(lambda: w.form.schema is not None and w.form.schema["description"] == "fake bench")
    a = _submit(w, pump, {}, len(w.runs))
    b = _submit(w, pump, {"speed": "1.1"}, len(w.runs))
    assert _wait_status(w, pump, a, "fini") and _wait_status(w, pump, b, "fini")
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == a))
    w.tabs.setCurrentIndex(w.TAB_CHART)
    assert pump(lambda: len(w.bc_view.points) == 12, 10)              # 3 variants x 4 thread counts
    assert w.pt_stack.currentIndex() == 1 and w.bc_config.count() == 2
    assert w.bc_note.text().startswith("12 point(s)")
    w.bc_cmp.setCurrentIndex(w.bc_cmp.findData(b))
    assert pump(lambda: "×1.100 (10.0 % plus lent)" in w.bc_note.text(), 10)
    assert "24 point(s) communs (toutes configs)" in w.bc_note.text()
    assert len(w.bc_view.points) == 24
    w.bc_metric.setCurrentIndex(w.bc_metric.findData("speedup"))
    assert len(w.bc_view.points) == 16 and "×1.000" in w.bc_note.text()
    # a multi_launch_stress.py run: back to its own page
    _choose_fake(w, pump)
    m = _submit(w, pump, {"runs": "6", "step": "0.01"}, len(w.runs))
    assert _wait_status(w, pump, m, "fini")
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == m))
    assert pump(lambda: w.pt_stack.currentIndex() == 0 and len(w.pt_view.points) == 6, 10)


def _fake_speedup_build(site):
    """A build root with fake shrink_bench binaries: vector and zero_any@dyn
    scale, zero@dyn always fails (an error line, rc 1). Next to them, stale
    binaries under the names without a backend (a build made before the
    executables carried it, rebuilt since), which fail: thread_speedup.py must
    never pick them."""
    import platform
    d = site.home / "br" / "cmake-build-omp-llvm" / f"Linux__{platform.machine()}" / "examples" / "shrink_bench"
    d.mkdir(parents=True)
    body = ('#!/bin/bash\nm=1; while [ $# -gt 0 ]; do [ "$1" = --multiply ] && m=$2; shift; done\n'
            'python3 -c "print(\'Memory consumption (peak): 10.0 Mo\'); '
            'print(\'Elapsed time computation : %%.4fs\' %% (%s * $m / $OMP_NUM_THREADS))"\n')
    for name, base in (("shrink_bench_omp_vector_perf", 2.0), ("shrink_bench_omp_zero_any_dyn", 1.5)):
        (d / name).write_text(body % base)
        (d / name).chmod(0o755)
    (d / "shrink_bench_omp_zero_dyn").write_text("#!/bin/bash\necho 'error: no chunk today' >&2\nexit 1\n")
    (d / "shrink_bench_omp_zero_dyn").chmod(0o755)
    for stale in ("shrink_bench_vector_perf", "shrink_bench_zero_any_dyn"):
        (d / stale).write_text("#!/bin/bash\necho 'error: stale binary run' >&2\nexit 3\n")
        (d / stale).chmod(0o755)
    return site.home / "br"


def test_thread_speedup_submitted_from_the_window(gui, site):
    w, pump = gui
    br = _fake_speedup_build(site)
    w.program.setCurrentText("thread_speedup.py")
    assert pump(lambda: w.form.schema is not None and "all_exec" in w.form.widgets)
    from PySide6.QtWidgets import QPushButton
    assert w.findChild(QPushButton, "pick_execs") is not None and w.findChild(QPushButton, "pick_target")
    vals = {"target": "omp-llvm", "execs": "vector,zero_any@dyn", "min_threads": "1", "max_threads": "2",
            "reps": "2", "build_root": str(br)}
    a = _submit(w, pump, vals, len(w.runs))
    assert _wait_status(w, pump, a, "fini")
    run = next(r for r in w.runs if r["id"] == a)
    assert run["code"] == 0 and run["errors"] == [0, None] and run["progress"][:2] == [8, 8]
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == a))
    assert pump(lambda: "Outputs in " in w.log.toPlainText(), 10)
    w.tabs.setCurrentIndex(w.TAB_SUMMARY)
    assert pump(lambda: w.sum_view.count() == 2, 10)              # Phases (events.jsonl), summary.csv
    assert w.sum_table.item(0, 0).text() == "speedup" and w.sum_table.item(0, 1).text() == "ok"
    w.sum_view.setCurrentIndex(1)
    assert w.sum_table.rowCount() == 4                             # 2 execs x 2 thread counts
    w.tabs.setCurrentIndex(w.TAB_CHART)
    assert pump(lambda: w.pt_stack.currentIndex() == 2 and len(w.sc_view.points) == 4, 10)
    assert w.sc_note.text().startswith("4 point(s)")
    # B: the same at --multiply 2, plus an executable that fails
    b = _submit(w, pump, dict(vals, execs="vector,zero_any@dyn,zero@dyn", multiply="2"), len(w.runs))
    assert _wait_status(w, pump, b, "fini")
    run = next(r for r in w.runs if r["id"] == b)
    assert run["code"] == 1 and run["errors"][0] == 4 and run["errors"][1].startswith("RUN_FAIL: shrink_bench_omp_zero_dyn")
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == a))
    w.sc_cmp.setCurrentIndex(w.sc_cmp.findData(b))
    assert pump(lambda: "B / A : ×1.000" in w.sc_note.text(), 10)  # the speedups match
    assert "tailles ou modes différents" in w.sc_note.text()
    w.sc_metric.setCurrentIndex(w.sc_metric.findData("temps"))
    assert "B / A : ×2.000" in w.sc_note.text()                     # twice the work
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == b))
    w.tabs.setCurrentIndex(w.TAB_ERRORS)
    assert pump(lambda: "error: no chunk today" in w.err_view.toPlainText(), 10)
    assert w.err_note.text().startswith("4 erreur(s)")


def test_thread_speedup_over_several_nodes(gui, site, monkeypatch, tmp_path):
    """"Nœuds" 2 on thread_speedup.py: two jobs share the executables
    (--pool=<the submission>), each measures those it claims first, in its own
    output directory; the Graphique and Résumé tabs of either show them all,
    « Enregistrer l'image… » saves the chart of them all, and
    thread_speedup.py --merge makes one output directory of the two."""
    w, pump = gui
    br = _fake_speedup_build(site)
    w.program.setCurrentText("thread_speedup.py")
    assert pump(lambda: w.form.schema is not None and "pool" in w.form.widgets)
    w.mode.setCurrentIndex(w.mode.findData("msub"))
    assert w.where.isRowVisible(w.nodes_row)
    w.nodes_layout.setCurrentIndex(w.nodes_layout.findData("jobs"))
    w.nodes.setValue(2)
    assert "--pool=<la soumission>" in w.preview.toPlainText() and "2 jobs" in w.preview.toPlainText()
    n = len(w.runs)
    w.form.set_values({"target": "omp-llvm", "execs": "vector,zero_any@dyn", "min_threads": "1",
                       "max_threads": "2", "reps": "1", "build_root": str(br)})
    time.sleep(1.05)
    w.launch()
    assert pump(lambda: len(w.runs) == n + 2, 30)
    jobs = sorted((r for r in w.runs if r["meta"].get("pool")), key=lambda r: r["meta"]["node"])
    pool = jobs[0]["meta"]["pool"]
    assert [r["id"] for r in jobs] == [f"{pool}-n{k}" for k in (1, 2)]
    for r in jobs:
        assert _wait_status(w, pump, r["id"], "fini", 60)
    logs = [(site.runs / r["id"] / "out.log").read_text() for r in jobs]
    claimed = [re.findall(r"\[pool\] (\S+): claimed by this run", t) for t in logs]
    claimed_all = ["shrink_bench_omp_vector_perf", "shrink_bench_omp_zero_any_dyn"]
    assert sorted(sum(claimed, [])) == claimed_all
    outs = [re.search(r"Outputs in (\S+)", t).group(1) for t in logs]
    assert outs[0] != outs[1]                                    # the same host, the same second
    row = next(i for i, r in enumerate(w.runs) if r["id"] == jobs[1]["id"])
    assert w.table.item(row, 1).text() == "thread_speedup.py [2/2]"
    w.table.selectRow(next(i for i, r in enumerate(w.runs) if r["id"] == jobs[0]["id"]))
    w.tabs.setCurrentIndex(w.TAB_CHART)
    assert pump(lambda: w.pt_stack.currentIndex() == 2 and len(w.sc_view.points) == 4, 10)
    assert w.sc_cmp.findData(jobs[1]["id"]) < 0                  # never compared with itself
    # « Enregistrer l'image… »: the chart as shown, the two jobs' curves, under
    # the submission's name
    from PySide6.QtWidgets import QFileDialog, QPushButton
    save = next(b for b in w.findChildren(QPushButton) if b.text() == "Enregistrer l'image…"
                and w.pt_stack.widget(2).isAncestorOf(b))
    assert save.isEnabled() and "SVG" in save.toolTip()
    asked = {}

    def dialog(parent, title, start, filters):
        asked.update(start=start, filters=filters)
        return str(tmp_path / "pool_chart"), filters.split(";;")[0]
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(dialog))
    save.click()
    png = tmp_path / "pool_chart.png"                             # no extension typed: the filter's
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 1000
    assert pathlib.Path(asked["start"]).name == f"{pool}_omp-llvm_speedup.png"
    assert w.statusBar().currentMessage() == f"Image enregistrée : {png}"
    if w.sc_view.svg_supported():
        assert "Image SVG (*.svg)" in asked["filters"]
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a: (str(tmp_path / "pool_chart.svg"), "")))
        save.click()
        assert "<svg" in (tmp_path / "pool_chart.svg").read_text()
        assert pathlib.Path(w.settings.value("chart_image_dir")) == tmp_path   # the next dialog starts there
    # the two output directories merged into one, as one run would have written it
    merged = tmp_path / "merged"
    p = subprocess.run([sys.executable, str(PYDIR / "thread_speedup.py"), "--merge", *outs, "--out", str(merged)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert p.returncode == 0, p.stderr
    rows = (merged / "summary.csv").read_text().splitlines()[1:]
    assert sorted({r.split(",")[1] for r in rows}) == claimed_all and len(rows) == 4
    assert (merged / "plot.gp").is_file() and "warning" not in p.stderr
    w.tabs.setCurrentIndex(w.TAB_SUMMARY)
    assert pump(lambda: w.sum_view.count() == 2, 10)
    w.sum_view.setCurrentIndex(1)
    assert w.sum_table.rowCount() == 4 and "2 nœuds sur 2" in w.sum_note.text()


def test_duration_column(gui, site):
    w, pump = gui
    assert w.fmt_elapsed(14390) == "3:59:50" and w.fmt_elapsed(90061) == "1 j 01:01:01"
    _choose_fake(w, pump)
    rid = _submit(w, pump, {"runs": "3", "step": "0.01"}, len(w.runs))
    assert _wait_status(w, pump, rid, "fini")
    row = next(i for i, r in enumerate(w.runs) if r["id"] == rid)
    assert pump(lambda: w.table.item(row, w.COL_DURATION) is not None
                and re.fullmatch(r"\d+:\d\d:\d\d", w.table.item(row, w.COL_DURATION).text()), 10)
    it = w.table.item(row, w.COL_DURATION)
    assert "démarré : " in it.toolTip() and "fini : " in it.toolTip() and not it.font().italic()
    # a running run counts on between two lists, from the cluster's clock
    import time
    w.clock_skew = 0.0
    run = {"id": "r8", "status": "en cours", "code": None, "times": [int(time.time()) - 125, None],
           "meta": {"program": "thread_speedup.py", "mode": "msub", "time_s": 14400}}
    assert w.duration_text(run) in ("0:02:05", "0:02:06")
    assert "en cours depuis" in w.duration_tip(run) and "4:00:00" in w.duration_tip(run)
    assert w.duration_text(dict(run, status="en attente", times=[None, None])) == ""


def test_runs_of_omp_speedup_read_as_thread_speedup():
    """omp_speedup.py was renamed thread_speedup.py: a run recorded under the
    old name is the new program's -- reused, its outputs, its chart."""
    from shrink_gui import remote_helper
    from shrink_gui.config import PROGRAMS, program_of
    from shrink_gui.tab_speedup_chart import is_speedup_chart
    old = {"program": "omp_speedup.py", "mode": "msub"}
    assert program_of(old) == "thread_speedup.py" and program_of(old) in PROGRAMS
    assert "omp_speedup.py" not in PROGRAMS
    assert is_speedup_chart(old) and remote_helper.is_speedup_chart(old)
    assert program_of({"program": "bench_and_test.py"}) == "bench_and_test.py"


def test_thread_speedup_refused_without_exec(gui, site):
    w, pump = gui
    w.program.setCurrentText("thread_speedup.py")
    assert pump(lambda: w.form.schema is not None and "all_exec" in w.form.widgets)
    w.form.set_values({"target": "omp-llvm", "min_threads": "1", "max_threads": "8",
                       "size": "dyn,1024", "int64": True})
    n = len(w.runs)
    w.launch()
    assert "--exec ou --all-exec" in w.last_error and "--size, --int64" in w.last_error
    assert len(w.runs) == n
    assert w.missing_options("thread_speedup.py")
    w.form.set_values({"target": "omp-llvm", "min_threads": "1", "max_threads": "8", "all_exec": True})
    assert w.missing_options("thread_speedup.py") is None
    w.form.set_values({"target": "omp-llvm", "min_threads": "1", "max_threads": "8"})
    w.extra.setText("--exec zero_any@dyn")
    assert w.missing_options("thread_speedup.py") is None
    w.extra.setText("")


def test_options_checked_by_the_script_before_submitting(gui, site):
    w, pump = gui
    w.program.setCurrentText("thread_speedup.py")
    assert pump(lambda: w.form.schema is not None and "all_exec" in w.form.widgets)
    w.form.set_values({"target": "omp-llvm", "execs": "*_dyn", "mode": "check", "multiply": "3",
                       "min_threads": "1", "max_threads": "8"})
    n = len(w.runs)
    w.last_error = None
    w.launch()
    assert pump(lambda: w.last_error and "refuse ces options" in w.last_error, 20)
    assert "--multiply must stay 1" in w.last_error and len(w.runs) == n
    w.last_error = None
    w.form.set_values({"target": "omp-llvm", "all_exec": True, "size": "dyn.1024",
                       "min_threads": "1", "max_threads": "8"})
    w.launch()
    assert pump(lambda: w.last_error and "--size: dyn.1024" in w.last_error, 20)
    assert len(w.runs) == n


def test_bad_value_refused_for_a_plain_argparse_script(gui, site):
    w, pump = gui
    _choose_fake(w, pump)
    n = len(w.runs)
    w.last_error = None
    w.extra.setText("--runs x")
    w.launch()
    assert pump(lambda: w.last_error and "invalid int value: 'x'" in w.last_error, 20)
    assert len(w.runs) == n
    w.extra.setText("")


def test_status_column_has_its_own_width(gui):
    w, pump = gui
    h = w.table.horizontalHeader()
    assert h.sectionResizeMode(w.COL_STATUS) == h.ResizeMode.Interactive
    long = "terminé sans code (limite de temps ? voir le log)"
    assert h.sectionSize(w.COL_STATUS) < w.table.fontMetrics().horizontalAdvance(long)
    h.resizeSection(w.COL_STATUS, 77)
    assert int(w.settings.value("col_width/status")) == 77 and w.status_col_width() == 77


def test_several_runs_selected_deleted_and_stopped_at_once(gui, site, monkeypatch):
    from PySide6.QtCore import QItemSelectionModel
    w, pump = gui
    _choose_fake(w, pump)
    a = _submit(w, pump, {"runs": "2", "step": "0.01"}, len(w.runs))
    b = _submit(w, pump, {"runs": "2", "step": "0.01"}, len(w.runs))
    assert _wait_status(w, pump, a, "fini") and _wait_status(w, pump, b, "fini")
    c = _submit(w, pump, {"runs": "500", "step": "0.5"}, len(w.runs))
    assert _wait_status(w, pump, c, "en cours")
    # the Sélection menu: the finished ones; the selection survives a refresh
    w.select_where(lambda r: r["status"] not in w.ACTIVE)
    assert {a, b} <= set(w.selected_ids()) and c not in w.selected_ids()
    w.refresh()
    assert pump(lambda: not w.list_busy, 10)
    assert {a, b} <= set(w.selected_ids()) and c not in w.selected_ids()
    # Supprimer on the selection + the running one: one dialog, the active one left
    w.table.selectionModel().select(w.table.model().index(next(i for i, r in enumerate(w.runs)
                                                                 if r["id"] == c), 0),
                                    QItemSelectionModel.Select | QItemSelectionModel.Rows)
    seen = {}

    def fake_dialog(runs, n_own, n_local):
        seen["ids"] = [r["id"] for r in runs]
        return True, False, False
    monkeypatch.setattr(w, "delete_many_dialog", fake_dialog)
    w.delete()
    assert c not in seen["ids"] and {a, b} <= set(seen["ids"])
    assert pump(lambda: not (site.runs / a).exists() and not (site.runs / b).exists(), 10)
    assert (site.runs / c).exists()
    assert pump(lambda: (w.refresh() or True) and a not in [r["id"] for r in w.runs]
                and b not in [r["id"] for r in w.runs], 10)
    # Arrêter on several: the active ones
    d = _submit(w, pump, {"runs": "500", "step": "0.5"}, len(w.runs))
    assert _wait_status(w, pump, d, "en cours")
    w.select_where(lambda r: r["id"] in (c, d))
    assert set(w.selected_ids()) == {c, d}
    w.stop()
    assert _wait_status(w, pump, c, "arrêté") and _wait_status(w, pump, d, "arrêté")


def test_connection_watch_popup_and_recovery(gui, site, monkeypatch):
    w, pump = gui
    from shrink_gui import remote
    assert w.conn_ok and w.conn_box is None
    # the network goes: ssh fails (a dead master, or no answer)
    dead = site.bin / "ssh_dead"
    dead.write_text("#!/bin/bash\nexit 255\n")
    dead.chmod(0o755)
    monkeypatch.setattr(remote, "SSH", str(dead))
    w.watch_connection()
    assert pump(lambda: w.conn_box is not None, 10)
    assert not w.conn_ok and "connexion perdue" in w.conn.text()
    box = w.conn_box
    w.watch_connection()                # still lost: no second window
    assert pump(lambda: not w.watch_busy, 10)
    assert w.conn_box is box
    # it comes back: the window closes, the full check runs again
    monkeypatch.setattr(remote, "SSH", str(site.bin / "ssh"))
    w.watch_connection()
    assert pump(lambda: w.conn_box is None and "connecté" in w.conn.text(), 20), w.conn.text()
    assert w.conn_ok


def test_connection_watch_times_out(gui, site, monkeypatch):
    """A master that answers -O check but whose link hangs: the ping is
    killed after its timeout and counts as lost."""
    w, pump = gui
    from shrink_gui import remote
    hang = site.bin / "ssh_hang"
    hang.write_text('#!/bin/bash\n[ "$1" = "-O" ] && exit 0\nexec sleep 60\n')
    hang.chmod(0o755)
    monkeypatch.setattr(remote, "SSH", str(hang))
    got = []
    w.remote.ping(got.append, timeout_ms=500)
    assert pump(lambda: got, 10) and got == [False]


def test_options_in_alphabetical_order(gui):
    """The options form lists the options by their shown name, dashes and case
    aside; the positional arguments come first, in the script's order (the
    command line keeps them in it)."""
    from PySide6.QtWidgets import QFormLayout

    from shrink_gui.widgets import OptionsForm

    w, pump = gui
    w.program.setCurrentText("multi_launch_stress.py")
    assert pump(lambda: w.form.schema is not None and "regen_ref" in w.form.widgets)
    lay = w.form.lay
    shown = [lay.itemAt(r, QFormLayout.LabelRole).widget().text() for r in range(lay.rowCount())]
    opts = [s for s in shown if s.startswith("-")]
    assert len(opts) > 3
    assert opts == sorted(opts, key=lambda s: (s.lstrip("-").lower(), s))

    acts = [{"flags": [], "dest": "b"}, {"flags": ["--Zed"], "dest": "z"}, {"flags": ["-a", "--alpha"], "dest": "a"},
            {"flags": [], "dest": "a_pos"}, {"flags": ["--no_io"], "dest": "n"}, {"flags": ["--mode"], "dest": "m"}]
    assert [ac["dest"] for ac in OptionsForm.display_order(acts)] == ["b", "a_pos", "a", "m", "n", "z"]


def test_a_call_that_never_returns_is_given_up(gui, site, monkeypatch):
    """A stalled "list": given up after a while, with a message, and the table
    is refreshed again; so it is when ssh cannot be started at all."""
    from shrink_gui import remote
    w, pump = gui
    assert pump(lambda: not w.list_busy)
    ssh = remote.SSH
    hang = site.bin / "ssh_hang"
    hang.write_text('#!/bin/bash\n[ "$1" = "-O" ] && exit 0\nexec sleep 60\n')
    hang.chmod(0o755)
    monkeypatch.setattr(remote, "ANSWER_MS", 1000)
    monkeypatch.setattr(remote, "SSH", str(hang))
    w.refresh()
    assert w.list_busy and pump(lambda: not w.list_busy, 10)
    assert "pas de réponse après 1 s" in w.last_error
    monkeypatch.setattr(remote, "SSH", str(site.bin / "no_such_ssh"))
    w.refresh()
    assert pump(lambda: not w.list_busy, 10) and "no_such_ssh" in w.last_error
    monkeypatch.setattr(remote, "ANSWER_MS", 60000)
    monkeypatch.setattr(remote, "SSH", ssh)
    assert pump(lambda: not w.remote.procs, 10)


def test_an_unreadable_run_is_shown(gui, site):
    w, pump = gui
    for rid, meta in (("u1", '{"program": "x'), ("u2", "{}")):
        (site.runs / rid).mkdir(parents=True)
        (site.runs / rid / "meta.json").write_text(meta)
    assert pump(lambda: not w.list_busy)
    w.refresh()
    assert pump(lambda: w.table.rowCount() == 2, 10)
    assert "illisible" in next(r for r in w.runs if r["id"] == "u1")["status"]
    for row in range(2):
        w.table.selectRow(row)
        pump(lambda: False, 0.3)


def test_a_partly_refused_submission_can_be_stopped(gui, site):
    """Three jobs of one node asked, the third refused: the two accepted ones
    would do the whole campaign in a third of its time -- stopped on demand."""
    w, pump = gui
    w.program.setCurrentText("compile_all.sh")
    assert pump(lambda: w.form.schema is not None and "pool" in w.form.widgets)
    w.mode.setCurrentIndex(w.mode.findData("msub"))
    w.nodes.setValue(3)
    w.nodes_layout.setCurrentIndex(w.nodes_layout.findData("jobs"))
    (site.queue / "max_jobs").write_text("2")
    w.delay_on.setChecked(True)
    w.delay.setValue(600)                      # pending: nothing is compiled
    w.launch(command="true")
    assert pump(lambda: "soumission incomplète, 2 job(s) arrêté(s)" in (w.last_error or ""), 30), w.last_error
    assert "QOSMaxSubmitJobPerUserLimit" in w.last_error
    runs = sorted(p.name for p in site.runs.iterdir())
    assert len(runs) == 3 and [(site.runs / r / "stopped").exists() for r in runs] == [True, True, False]


def test_the_form_edited_during_the_check(gui, monkeypatch):
    """The options are checked on the cluster first: what is submitted is the
    form as it was at the click, not as edited meanwhile."""
    from shrink_gui import config
    w, pump = gui
    _choose_fake(w, pump)
    monkeypatch.setitem(config.PROGRAMS, "fake_stress.py",
                        dict(config.PROGRAMS["fake_stress.py"], scan="argparse", validate=True))
    call, held = w.remote.helper, []

    def helper(action, args, done, **kw):
        if action == "validate":
            held.append(done)
        else:
            call(action, args, done, **kw)

    monkeypatch.setattr(w.remote, "helper", helper)
    w.form.set_values({"runs": "2"})
    seconds = w.time_s.value()
    w.launch()
    assert len(held) == 1
    w.form.set_values({"runs": "77"})
    w.time_s.setValue(seconds + 3600)
    held.pop()({"skipped": "test"})
    assert pump(lambda: len(w.runs) == 1, 20)
    meta = w.runs[0]["meta"]
    assert "77" not in meta["command"] and "77" not in json.dumps(meta["values"]) and meta["time_s"] == seconds
    w.launch()
    w.remote.host_fn = lambda: "elsewhere"
    held.pop()({"skipped": "test"})
    assert "rien soumis" in w.last_error
