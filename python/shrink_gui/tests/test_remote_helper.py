# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""remote_helper.py, run as on inti (through the fake ssh), without Qt."""
import ast
import base64
import json
import os
import subprocess
import tarfile
import io

import pytest

from conftest import BATCH, BATCH_ARG, FAKE_PROGRAM, PKG, REPO
from shrink_gui.runscripts import make_run_sh

HELPER = (PKG / "remote_helper.py").read_text()


def test_helper_is_python36():
    # The system python3 of a RHEL 8 login node.
    ast.parse(HELPER, feature_version=(3, 6))


def test_check(site):
    r = site.helper("check", "~/shrink-array", BATCH_ARG)
    assert r["host"] and r["python"]
    assert r["msub"] is True                      # the fake ccc_msub is on the PATH
    assert "git" in r


def test_options_multi_launch_stress(site):
    r = site.helper("options", "~/shrink-array", "python/multi_launch_stress.py", "argparse", "python3")
    dests = {a["dest"] for a in r["actions"]}
    assert {"regen_ref", "builds", "min_threads", "max_threads", "all_exec"} <= dests


def test_options_bench_and_test(site):
    r = site.helper("options", "~/shrink-array", "python/bench_and_test.py", "argparse", "python3")
    dests = {a["dest"] for a in r["actions"]}
    assert len(dests) > 40 and "output_dir" in dests


def test_options_compile_all_from_help(site):
    if not (REPO / "scripts/compile_all.sh").exists():
        pytest.skip("no scripts/compile_all.sh")
    r = site.helper("options", "~/shrink-array", "scripts/compile_all.sh", "help", "bash")
    by_flag = {a["flags"][0]: a for a in r["actions"]}
    assert "--dryrun" in by_flag and by_flag["--dryrun"]["kind"] == "_StoreTrueAction"
    assert by_flag["--jobs"]["eq"] is True       # --jobs=N


def test_shell_script_is_read_not_run(site):
    # The login node must not run the script: its usage() text is parsed.
    sh = site.home / "build.sh"
    sh.write_text('#!/bin/bash\ntouch "$HOME/EXECUTED"\nusage() {\n    cat >&2 <<EOF\n'
                  'Usage: $0 [--fast]\n\n  --fast        Go fast.\n  --jobs=N      N at once,\n'
                  '                continued here.\n  --tmp[=DIR]   On a local disk.\nEOF\n}\nusage\n')
    r = site.helper("options", "~", "build.sh", "help", "bash")
    flags = {a["flags"][0]: a for a in r["actions"]}
    assert set(flags) == {"--fast", "--jobs", "--tmp"} and flags["--jobs"]["eq"]
    assert flags["--tmp"]["kind"] == "_StoreTrueAction"
    assert "continued here" in flags["--jobs"]["help"]
    assert not (site.home / "EXECUTED").exists()
    (site.home / "nousage.sh").write_text("#!/bin/bash\necho hi\n")
    out = subprocess.run([str(site.bin / "ssh"), "inti", "python3 - options ~ nousage.sh help bash"],
                         input=HELPER.encode(), env=site.env, capture_output=True, timeout=60)
    assert "usage()" in json.loads(out.stdout)["error"]


def test_options_error_is_reported(site, tmp_path):
    bad = site.home / "bad.py"
    bad.write_text("import argparse\nraise RuntimeError('broken before parse_args')\n")
    out = subprocess.run([str(site.bin / "ssh"), "inti", "python3 - options ~ bad.py argparse python3"],
                         input=HELPER.encode(), env=site.env, capture_output=True, timeout=60)
    r = json.loads(out.stdout)
    assert "RuntimeError" in r["error"] and "bad.py" in r["error"]


def test_git_info(site, tmp_path):
    repo = site.home / "g"
    repo.mkdir()
    env = dict(site.env, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    for c in (["git", "init", "-q"], ["git", "checkout", "-q", "-b", "dev"]):
        subprocess.run(c, cwd=repo, env=env, check=True)
    (repo / "f").write_text("1")
    subprocess.run(["git", "add", "f"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "commit", "-qm", "x"], cwd=repo, env=env, check=True)
    g = site.helper("check", "~/g")["git"]
    assert len(g["commit"]) == 40 and g["branch"] == "dev" and g["dirty"] is False
    (repo / "f").write_text("2")
    assert site.helper("check", "~/g")["git"]["dirty"] is True


def _spec(command, mode="msub", repo="~/shrink-array"):
    return {"mode": mode, "run.sh": make_run_sh(repo, FAKE_PROGRAM["cwd"], command),
            "msub": "#MSUB -q fake\n", "launcher": "", "launch.sh": "", "name": "t", "time_s": 600,
            "batch": BATCH,
            "meta": dict({k: FAKE_PROGRAM[k] for k in ("out_re", "out_files", "progress_re", "eta_re",
                                                       "summary", "summary_file")},
                         program="fake_stress.py", partition="gh200-bxi", mode=mode, repo=repo,
                         command=command)}


def _launch(site, rid, command):
    blob = base64.b64encode(json.dumps(_spec(command)).encode()).decode()
    return site.helper("launch", "~/shrink_runs", rid, blob)


def _status(site, rid):
    runs = {r["id"]: r for r in site.helper("list", "~/shrink_runs")["runs"]}
    return runs.get(rid)


def test_msub_lifecycle(site):
    r = _launch(site, "r1", "python3 fake_stress.py --runs 12 --step 0.01")
    assert r["jobid"]
    assert site.wait(lambda: _status(site, "r1")["status"] == "fini")
    run = _status(site, "r1")
    assert run["code"] == 0
    assert run["progress"][:2] == [12, 12]
    log = site.helper("tail", "~/shrink_runs", "r1", 0)["data"]
    assert "Run 12/12" in log and "exit code 0" in log
    s = site.helper("summary", "~/shrink_runs", "r1")
    assert s["columns"][0] == "build" and s["rows"][-1][0] == "TOTAL" and s["rows"][-1][1] == "12"
    pts = site.helper("points", "~/shrink_runs", "r1")
    assert pts["total"] == 12 and len(pts["rows"]) == 12
    tar = tarfile.open(fileobj=io.BytesIO(base64.b64decode(site.helper("pack", "~/shrink_runs", "r1",
                                                                      binary=True))))
    names = set(tar.getnames())
    assert "run/out.log" in names and "outputs/timings_summary.csv" in names
    assert site.helper("delete", "~/shrink_runs", "r1")["ok"]
    assert _status(site, "r1") is None


def test_failure_code_and_stop(site):
    _launch(site, "bad", "python3 fake_stress.py --runs 2 --rc 3")
    assert site.wait(lambda: _status(site, "bad")["status"] == "fini")
    assert _status(site, "bad")["code"] == 3
    _launch(site, "long", "python3 fake_stress.py --runs 500 --step 0.5")
    assert site.wait(lambda: _status(site, "long")["status"] == "en cours")
    assert site.helper("stop", "~/shrink_runs", "long", BATCH_ARG)["ok"]
    assert site.wait(lambda: _status(site, "long")["status"] == "arrêté")


def test_events_progress_and_phases(site):
    d = site.runs / "b1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"program": "bench_and_test.py", "summary": "csv",
                                             "summary_file": "bench_summary.csv",
                                             "out_re": r"Run outputs \S+ (\S+)"}))
    (d / "exit_code").write_text("0")
    t = 1000.0
    ev = [{"t": t, "kind": "start", "total_runs": 40},
          {"t": t + 1, "kind": "phase_start", "phase": "ctest"},
          {"t": t + 5, "kind": "phase_end", "phase": "ctest", "status": "errors", "errors": 2, "seconds": 4},
          {"t": t + 5, "kind": "phase_start", "phase": "check"},
          {"t": t + 15, "kind": "progress", "phase": "check", "done": 10, "total": 40}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n{partial")
    run = _status(site, "b1")
    done, total, eta, phase = run["progress"]
    assert (done, total, phase) == (10, 40, "check") and round(eta) == 45
    s = site.helper("summary", "~/shrink_runs", "b1")
    phases = s["sections"][0]
    assert phases["title"] == "Phases"
    assert phases["rows"][0][:2] == ["ctest", "erreurs"] and phases["fail_rows"] == [0]
    assert phases["rows"][1][:2] == ["check", "en cours"]


def test_run_sh_is_valid_bash():
    sh = make_run_sh("~/shrink-array", "python", "python3 x.py --a 1")
    assert "CHUNK_BENCH_EVENTS" in sh and "git_start" in sh
    subprocess.run(["bash", "-n"], input=sh.encode(), check=True)


def test_env_field_parses_and_refuses():
    from shrink_gui.runscripts import env_exports, env_words, parse_env
    env = parse_env('CHUNK_LLVM_ROOT=~/llvm-22  A="b c" EMPTY= N=$HOME/x')
    assert env == [("CHUNK_LLVM_ROOT", "~/llvm-22"), ("A", "b c"), ("EMPTY", ""), ("N", "$HOME/x")]
    assert parse_env("") == [] and parse_env(None) == []
    assert env_words(env) == "CHUNK_LLVM_ROOT='~/llvm-22' A='b c' EMPTY='' N='$HOME/x'"
    # a leading ~/ is the home of the machine the run is on; nothing else expands
    assert env_exports(env).splitlines() == ['export CHUNK_LLVM_ROOT="$HOME"/llvm-22', "export A='b c'",
                                             "export EMPTY=''", "export N='$HOME/x'"]
    for bad, why in (("FOO", "NOM=valeur"), ("1A=2", "NOM=valeur"), ("=3", "NOM=valeur"), ("A-B=1", "NOM=valeur"),
                     ('A="b', "illisible"), ("RUN_DIR=/tmp", "réservé"), ("PY=python2", "réservé")):
        with pytest.raises(ValueError, match=why):
            parse_env(bad)


def test_run_sh_exports_the_env(tmp_path):
    """The variables reach the command, after site_env.sh (the run's value
    wins) and before it (site_env.sh may read them); node.sh has them too."""
    from shrink_gui.runscripts import make_node_sh, parse_env
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "site_env.sh").write_text('echo "site saw ${SEEN:-nothing}"\nexport WINS=site\n')
    env = parse_env("SEEN=yes WINS='the run' HOME_DIR=~/x")
    cmd = 'echo "cmd: $SEEN|$WINS|$HOME_DIR"'
    for name, sh in (("run.sh", make_run_sh(str(repo), ".", cmd, env=env)),
                     ("node.sh", make_node_sh(str(repo), ".", cmd, env))):
        subprocess.run(["bash", "-n"], input=sh.encode(), check=True)
        run = tmp_path / name.split(".")[0]
        run.mkdir()
        (run / name).write_text(sh)
        out = subprocess.run(["bash", str(run / name)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, env=dict(os.environ, HOME="/home/me")).stdout
        if name == "node.sh":
            out = (run / "n1" / "out.log").read_text()
        assert "site saw yes" in out and "cmd: yes|the run|/home/me/x" in out, out
        assert "[gui] env: SEEN=yes WINS='the run' HOME_DIR='~/x'" in out
    plain = make_run_sh(str(repo), ".", cmd)                    # no field, nothing added
    assert "[gui] env" not in plain and "Environnement" not in plain


def test_check_reads_mqinfo(site):
    from shrink_gui import qos
    rows = qos.parse_mqinfo(site.helper("check", "~/shrink-array", BATCH_ARG)["mqinfo"])
    assert qos.limits(rows, "test", "gh200-bxi")["max_time"] == 3 * 3600    # the fake's


def test_msub_qos_directive(site):
    spec = _spec("python3 fake_stress.py --runs 1")
    spec["qos"] = "long"
    blob = base64.b64encode(json.dumps(spec).encode()).decode()
    site.helper("launch", "~/shrink_runs", "q1", blob)
    assert "#MSUB -Q long\n" in (site.runs / "q1" / "job.sh").read_text()
    site.wait(lambda: _status(site, "q1")["status"] == "fini")


def _fake_build_root(site):
    br = site.home / "br"
    for name, arch, exes in (("omp-llvm", "RHEL_9.4__aarch64", ["shrink_bench_omp_zero_64", "shrink_bench_omp_zero_dyn"]),
                             ("omp-gnu-debug", "RHEL_9.4__aarch64", ["shrink_bench_omp_zero_64"]),
                             ("omp-llvm", "RHEL_8.10__x86_64", ["shrink_bench_omp_zero_256"])):
        d = br / f"cmake-build-{name}" / arch
        d.mkdir(parents=True)
        rules = "".join(f"build bin/{e}: CXX_EXECUTABLE_LINKER__{e}_Release obj.o\n" for e in exes)
        (d / "build.ninja").write_text(rules + "build lib.a: CXX_STATIC_LIBRARY_LINKER__chunk_Release x.o\n")
    (br / "cmake-build-omp-aocc" / "RHEL_9.4__aarch64").mkdir(parents=True)      # never configured
    return br


def test_build_targets(site):
    _fake_build_root(site)
    r = site.helper("build_targets", "~/shrink-array", "~/br", "aarch64")
    if (REPO / "scripts/compile_all.sh").exists():
        assert "omp-llvm" in r["configs"] and not any("$" in c for c in r["configs"])
    dirs = {d["name"]: d for d in r["dirs"]}
    assert set(dirs) == {"omp-llvm", "omp-gnu-debug", "omp-aocc"}            # x86_64 left out
    assert dirs["omp-llvm"]["execs"] == ["shrink_bench_omp_zero_64", "shrink_bench_omp_zero_dyn"]
    assert dirs["omp-aocc"]["configured"] is False


def test_helper_reads_utf8_in_c_locale(site):
    # The login shell may be in the C locale: Python 3.6 then reads ASCII.
    sh = site.home / "u.sh"
    sh.write_text("#!/bin/bash\n# ── é →\nusage() {\n    cat <<EOF\n  --fast   Go → fast.\nEOF\n}\n")
    env = dict(site.env, LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    out = subprocess.run([str(site.bin / "ssh"), "inti", "python3 - options ~ u.sh help bash"],
                         input=HELPER.encode(), env=env, capture_output=True, timeout=60)
    assert json.loads(out.stdout)["actions"][0]["flags"] == ["--fast"], out.stderr


def test_tail_starts_at_the_end_of_a_long_log(site):
    _launch(site, "big", "true")
    assert site.wait(lambda: _status(site, "big")["status"] == "fini")
    log = site.runs / "big" / "out.log"
    with open(log, "a") as f:
        for i in range(100000):
            f.write(f"line {i:06d} " + "x" * 40 + "\n")
    size = log.stat().st_size
    r = site.helper("tail", "~/shrink_runs", "big", -1)
    assert 0 < r["skipped"] < size and r["offset"] == size and not r["more"]
    assert r["data"].startswith("line ") and r["data"].endswith("line 099999 " + "x" * 40 + "\n")
    assert size - r["skipped"] <= 2 * 1024 * 1024
    r0 = site.helper("tail", "~/shrink_runs", "big", 0)          # from the start: by blocks
    assert r0["skipped"] == 0 and r0["more"] and r0["data"].startswith("[gui]")


def _git_env(site):
    return dict(site.env, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                GIT_COMMITTER_EMAIL="t@t")


def _git(env, cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True,
                          text=True).stdout.strip()


def _origin_and_clone(site, tmp_path):
    """A bare origin with one commit on `dev`, a second clone to push from, and
    ~/c on inti tracking origin/dev."""
    env = _git_env(site)
    origin = tmp_path / "origin.git"
    _git(env, tmp_path, "init", "-q", "--bare", str(origin))
    up = tmp_path / "up"
    _git(env, tmp_path, "clone", "-q", str(origin), str(up))
    _git(env, up, "checkout", "-q", "-b", "dev")
    (up / "f").write_text("1\n")
    _git(env, up, "add", "f")
    _git(env, up, "commit", "-qm", "one")
    _git(env, up, "push", "-q", "origin", "dev")
    _git(env, site.home, "clone", "-q", "-b", "dev", str(origin), "c")
    c = site.home / "c"
    # The identity a merge or a rebase commits under, as inti's clone has one.
    _git(env, c, "config", "user.name", "t")
    _git(env, c, "config", "user.email", "t@t")
    return env, up, c


def _push(env, up, name, text, msg):
    (up / name).write_text(text)
    _git(env, up, "add", name)
    _git(env, up, "commit", "-qm", msg)
    _git(env, up, "push", "-q", "origin", "dev")


def test_git_info_upstream(site, tmp_path):
    env, up, c = _origin_and_clone(site, tmp_path)
    g = site.helper("check", "~/c")["git"]
    assert g["branch"] == "dev" and g["upstream"] == "origin/dev" and (g["ahead"], g["behind"]) == (0, 0)
    _push(env, up, "g", "x\n", "two")
    _git(env, c, "fetch", "-q")
    assert site.helper("check", "~/c")["git"]["behind"] == 1


def test_git_pull_fast_forward(site, tmp_path):
    env, up, c = _origin_and_clone(site, tmp_path)
    _push(env, up, "g", "x\n", "two")
    r = site.helper("git_pull", "~/c", "merge")
    assert r["ok"] and r["aborted"] is None
    assert r["git"]["commit"] == _git(env, up, "rev-parse", "HEAD") != r["before"]


def test_git_pull_rebase_over_a_local_commit(site, tmp_path):
    env, up, c = _origin_and_clone(site, tmp_path)
    _push(env, up, "g", "x\n", "remote")
    (c / "h").write_text("local\n")
    _git(env, c, "add", "h")
    _git(env, c, "commit", "-qm", "local")
    r = site.helper("git_pull", "~/c", "rebase")
    assert r["ok"], r["output"]
    # the local commit replayed on top of the remote one: linear history
    assert _git(env, c, "rev-parse", "HEAD~1") == _git(env, up, "rev-parse", "HEAD")
    assert r["git"]["ahead"] == 1 and r["git"]["behind"] == 0


@pytest.mark.parametrize("mode", ["merge", "rebase"])
def test_git_pull_conflict_is_aborted(site, tmp_path, mode):
    env, up, c = _origin_and_clone(site, tmp_path)
    _push(env, up, "f", "remote\n", "remote")
    (c / "f").write_text("local\n")
    _git(env, c, "commit", "-qam", "local")
    head = _git(env, c, "rev-parse", "HEAD")
    r = site.helper("git_pull", "~/c", mode)
    assert not r["ok"] and r["aborted"] == mode
    # back as it was: same commit, clean tree, no merge or rebase in progress
    assert _git(env, c, "rev-parse", "HEAD") == head
    assert _git(env, c, "status", "--porcelain") == ""
    assert not (c / ".git" / "MERGE_HEAD").exists() and not (c / ".git" / "rebase-merge").exists()


def test_git_branches_and_switch(site, tmp_path):
    env, up, c = _origin_and_clone(site, tmp_path)
    # a remote-only branch, pushed after ~/c was cloned: the fetch finds it
    _git(env, up, "checkout", "-q", "-b", "feature")
    _push(env, up, "g", "feat\n", "feature work")  # pushes dev: nothing new there
    _git(env, up, "push", "-q", "origin", "feature")
    r = site.helper("git_branches", "~/c")
    assert r["fetch_error"] is None
    assert r["local"] == ["dev"] and r["remote"] == ["origin/feature"]
    # switch to the remote branch: a local tracking branch is created
    r = site.helper("git_switch", "~/c", "origin/feature")
    assert r["ok"], r["output"]
    assert r["before"] == "dev" and r["git"]["branch"] == "feature" and r["git"]["upstream"] == "origin/feature"
    assert r["git"]["commit"] == _git(env, up, "rev-parse", "feature")
    r = site.helper("git_branches", "~/c")
    assert sorted(r["local"]) == ["dev", "feature"] and r["remote"] == []
    # back to a local branch
    r = site.helper("git_switch", "~/c", "dev")
    assert r["ok"] and r["git"]["branch"] == "dev"


def test_git_switch_refused(site, tmp_path):
    env, up, c = _origin_and_clone(site, tmp_path)
    _git(env, up, "checkout", "-q", "-b", "other")
    _git(env, up, "push", "-q", "origin", "other")
    site.helper("git_branches", "~/c")
    (c / "f").write_text("changed\n")  # uncommitted change: refused, nothing moves
    r = site.helper("git_switch", "~/c", "origin/other")
    assert not r["ok"] and "git stash" in r["output"] and r["git"]["branch"] == "dev"
    assert (c / "f").read_text() == "changed\n"
    _git(env, c, "checkout", "-q", "--", "f")
    for bad in ("nope", "--orphan"):
        r = site.helper("git_switch", "~/c", bad)
        assert not r["ok"] and "branche inconnue" in r["output"]


def test_git_pull_without_repository(site):
    res = subprocess.run([str(site.bin / "ssh"), "inti", "python3 - git_pull ~/nothing merge"],
                         input=HELPER.encode(), env=site.env, capture_output=True, timeout=60)
    assert "error" in json.loads(res.stdout)


def _bench_run(site, rid, created, od):
    """A bench_and_test.py run whose log announces @p od."""
    d = site.runs / rid
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"program": "bench_and_test.py", "created": created,
                                             "out_re": r"Run outputs \S+ (\S+)", "summary": "csv",
                                             "summary_file": "bench_summary.csv"}))
    (d / "out.log").write_text("📁 Run outputs → %s  (arch: aarch64)\n" % od)
    (d / "exit_code").write_text("1")


def _files(*names):
    return base64.b64encode(json.dumps({"files": list(names)}).encode()).decode()


def test_errors_log(site):
    od = site.home / "bench_results" / "aarch64"
    od.mkdir(parents=True)
    _bench_run(site, "b1", "2026-10-13 10:00:00", od)
    r = site.helper("errors", "~/shrink_runs", "b1", _files("bench_errors.log"))
    assert r["files"] == [] and r["note"].startswith("aucun fichier bench_errors.log")
    (od / "bench_errors.log").write_text(
        "CHECK_FAIL: zero_any t=4 code=-11\n  stderr_tail:\n    Segmentation fault\n"
        "PERF_FAIL: chunk t=8 timeout\n  stderr_tail:\n    \n")
    r = site.helper("errors", "~/shrink_runs", "b1", _files("bench_errors.log"))
    assert r["count"] == 2 and r["newer"] is None
    assert r["files"][0]["name"] == "bench_errors.log" and "Segmentation fault" in r["files"][0]["data"]
    # bench_results/<arch> is shared: a newer run rewrites the file
    _bench_run(site, "b2", "2026-10-13 11:00:00", od)
    assert site.helper("errors", "~/shrink_runs", "b1", _files("bench_errors.log"))["newer"] == "b2"
    assert site.helper("errors", "~/shrink_runs", "b2", _files("bench_errors.log"))["newer"] is None


def test_errors_tail_patterns_and_no_dir(site):
    od = site.home / "out"
    od.mkdir()
    _bench_run(site, "m1", "2026-10-13 10:00:00", od)
    (od / "error_1_a.txt").write_text("x" * 10 + "\n" + "y" * (2 * 1024 * 1024) + "\nEND\n")
    (od / "error_2_a.txt").write_text("")
    (od / "output_1_a.txt").write_text("not an error")
    r = site.helper("errors", "~/shrink_runs", "m1", _files("error_*.txt", "../etc"))
    assert sorted(f["name"] for f in r["files"]) == ["error_1_a.txt", "error_2_a.txt"]
    big = next(f for f in r["files"] if f["name"] == "error_1_a.txt")
    assert big["skipped"] > 0 and big["data"].endswith("END\n") and not big["data"].startswith("x")
    assert r["count"] == 1                        # the empty file is no error
    assert site.helper("errors", "~/shrink_runs", "m1", _files())["note"] == \
        "pas de log d'erreurs pour ce programme"
    d = site.runs / "m2"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"out_re": r"Run outputs \S+ (\S+)"}))
    assert "pas encore de dossier" in site.helper("errors", "~/shrink_runs", "m2",
                                                  _files("bench_errors.log"))["note"]


def test_errors_failures_and_their_logs(site):
    od = site.home / "bench_results" / "aarch64"
    logs = od / "run_logs"
    logs.mkdir(parents=True)
    _bench_run(site, "f1", "2026-10-13 10:00:00", od)
    crash = logs / "shrink_bench_omp_zero_any__omp4__00003__ok.log"     # a sanitizer hit exits 0
    crash.write_text("ERROR: AddressSanitizer\n")
    (logs / "shrink_bench_omp_zero__omp4__00001__ok.log").write_text("fine\n")
    (od / "failed_cases.jsonl").write_text(
        json.dumps({"kind": "CHECK_FAIL", "summary": "CHECK_FAIL: zero_any", "runs": [{"log": str(crash)}]}) + "\n"
        + json.dumps({"kind": "MEM_GUARD", "summary": "MEM_GUARD: x", "runs": []}) + "\n"
        + json.dumps({"kind": "X", "summary": "outside", "runs": [{"log": "/etc/passwd"}]}) + "\n{partial")
    opts = base64.b64encode(json.dumps({"files": ["bench_errors.log"], "cases": "failed_cases.jsonl",
                                        "full_logs": "run_logs"}).encode()).decode()
    r = site.helper("errors", "~/shrink_runs", "f1", opts)
    assert [(c["kind"], c["replayable"], c["logs"]) for c in r["cases"]] == [
        ("CHECK_FAIL", True, ["run_logs/shrink_bench_omp_zero_any__omp4__00003__ok.log"]),
        ("MEM_GUARD", False, []), ("X", True, [])]
    # the failed executions of the run, for an older bench_runner: never __ok
    (logs / "shrink_bench_omp_zero_or_value__omp8__00002__timeout.log").write_text("hung\n")
    assert site.helper("errors", "~/shrink_runs", "f1", opts)["logs"] == [
        "run_logs/shrink_bench_omp_zero_or_value__omp8__00002__timeout.log"]
    f = site.helper("errfile", "~/shrink_runs", "f1", base64.b64encode(json.dumps(
        {"paths": r["cases"][0]["logs"] + ["../../../../etc/passwd"]}).encode()).decode())["files"]
    assert "AddressSanitizer" in f[0]["data"] and f[1].get("missing") and f[1]["data"] == ""


def test_rerun_command():
    from shrink_gui.config import PROGRAMS
    from shrink_gui.runscripts import rerun_command
    spec = PROGRAMS["bench_and_test.py"]["rerun"]
    cmd = 'python3 bench_and_test.py --mode fast --output-dir "/scratch/$USER/b" --no-full-log'
    once = rerun_command(cmd, spec, 3, "run_logs/rerun-1")
    assert once == ('python3 bench_and_test.py --mode fast --output-dir "/scratch/$USER/b" '
                    "--rerun-failed --rerun-repeat 3 --full-log-dir run_logs/rerun-1")
    # a replay of a replay: the options are replaced, not repeated
    assert rerun_command(once, spec, 1, "run_logs/rerun-2").endswith(
        '"/scratch/$USER/b" --rerun-failed --rerun-repeat 1 --full-log-dir run_logs/rerun-2')
    assert rerun_command("", spec, 1, "d") == "--rerun-failed --rerun-repeat 1 --full-log-dir d"


def test_errors_column(site):
    # bench_and_test.py: the "error" records while a phase runs, the end record once over
    d = site.runs / "e1"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"program": "bench_and_test.py", "summary": "csv"}))
    ev = [{"t": 1, "kind": "start"}, {"t": 2, "kind": "phase_start", "phase": "ctest"},
          {"t": 3, "kind": "phase_end", "phase": "ctest", "errors": 1},
          {"t": 4, "kind": "phase_start", "phase": "check"},
          {"t": 5, "kind": "error", "phase": "check", "summary": "CHECK_FAIL: a"},
          {"t": 6, "kind": "error", "phase": "check", "summary": "CHECK_FAIL: b"}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n")
    assert _status(site, "e1")["errors"] == [2, "CHECK_FAIL: b"]
    with open(d / "events.jsonl", "a") as f:
        f.write(json.dumps({"t": 9, "kind": "end", "errors": 4}) + "\n")
    assert _status(site, "e1")["errors"] == [4, "CHECK_FAIL: b"]       # + the memory guards
    # multi_launch_stress.py: its failed runs, kept once the run is over
    _launch(site, "m1", "python3 fake_stress.py --runs 6 --fail_every 3")
    assert site.wait(lambda: _status(site, "m1")["status"] == "fini")
    assert _status(site, "m1")["errors"] == [2, None]
    assert json.loads((site.runs / "m1" / "errors_count.json").read_text()) == [2, None]
    assert _status(site, "b0") is None


def test_old_variant_labels_read_as_the_new_ones():
    import shrink_gui.remote_helper as rh
    from shrink_gui.config import exe_parts
    assert [rh.normalize_variant(v) for v in ("chunk", "chunk2", "chunk2a@256", "chunk_int64@dyn",
                                              "tbb_chunk2a", "zero_any", "vector", "std_alloc@1024")] == [
        "zero", "zero_or_value", "zero_any@256", "zero_int64@dyn", "tbb_zero_any", "zero_any", "vector",
        "std_alloc@1024"]
    assert exe_parts("shrink_bench_chunk2a_dyn") == exe_parts("shrink_bench_zero_any_dyn") == ("zero_any", "dyn")
    assert exe_parts("./shrink_bench_zero_1024") == ("zero", "1024")
    assert exe_parts("shrink_bench_zero_or_value") == ("zero_or_value", "default")


def test_exe_names_carry_the_backend():
    # shrink_bench_<backend>_<variant>_<size> (and the TBB bench's tbb_) parse as
    # the old names did; bench_runner looks an executable up under the three
    # backend names, never under the old one.
    from shrink_gui.config import exe_parts
    assert exe_parts("shrink_bench_omp_zero_any_dyn") == ("zero_any", "dyn")
    assert exe_parts("./shrink_bench_std_zero_1024") == ("zero", "1024")
    assert exe_parts("shrink_bench_serial_zero_or_value_256") == ("zero_or_value", "256")
    assert exe_parts("shrink_bench_tbb_zero_any_256") == ("zero_any", "256")
    import sys
    sys.path.insert(0, str(REPO / "python"))
    from bench_runner.settings import bench_exe_names
    assert bench_exe_names("zero_any_256") == ["shrink_bench_omp_zero_any_256", "shrink_bench_std_zero_any_256",
                                               "shrink_bench_serial_zero_any_256"]
    assert bench_exe_names("tbb_zero_any_dyn") == ["shrink_bench_tbb_zero_any_dyn"]


def test_own_copies_win_over_the_shared_directory(site):
    od = site.home / "bench_results" / "aarch64"
    od.mkdir(parents=True)
    head = "Config,Variant,Threads,AvgTime_s,PeakMem_Mo,Speedup_vs_baseline\n"
    (od / "bench_summary.csv").write_text(head + "omp-gnu,chunk,4,9.0,100,\n")      # a later run's, old label
    (od / "bench_errors.log").write_text("CHECK_FAIL: later\n")
    _bench_run(site, "k1", "2026-10-13 10:00:00", od)
    _bench_run(site, "k2", "2026-10-13 11:00:00", od)
    p = site.helper("points", "~/shrink_runs", "k1")
    assert p["own"] is False and p["rows"] == [["omp-gnu", "zero", 4, 9.0, 100.0, None]]
    d = site.runs / "k1"
    (d / "bench_summary.csv").write_text(head + "omp-gnu,zero,4,2.0,100,\nomp-gnu,chunk2a,4,1.0,,2.000\n")
    (d / "bench_errors.log").write_text("CHECK_FAIL: mine\n")
    p = site.helper("points", "~/shrink_runs", "k1")
    assert p["own"] is True and p["configs"] == ["omp-gnu"] and p["variants"] == ["zero", "zero_any"]
    assert p["rows"][1] == ["omp-gnu", "zero_any", 4, 1.0, None, 2.0]
    s = site.helper("summary", "~/shrink_runs", "k1")
    assert [r[3] for r in s["rows"]] == ["2.0", "1.0"]
    e = site.helper("errors", "~/shrink_runs", "k1", _files("bench_errors.log"))
    assert "mine" in e["files"][0]["data"] and e["newer"] is None      # k2 cannot have rewritten it
    assert e["newer"] is None and e["dir"] == str(d)


def test_status_submission_refused(tmp_path):
    # submit.log without a jobid: the batch system refused the job (bad QoS...)
    from shrink_gui import remote_helper
    (tmp_path / "submit.log").write_text("error: Batch job submission failed: Invalid qos specification\n")
    assert remote_helper.status(str(tmp_path), {}) == (
        "soumission refusée : error: Batch job submission failed: Invalid qos specification", None)


def test_errors_of_failed_builds(tmp_path, capsys):
    # compile_all.sh has no error file: the Erreurs tab shows the log of each
    # "[FAIL] ... → <log>" line of the run's output.
    from shrink_gui import remote_helper
    from shrink_gui.config import PROGRAMS
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "gnu-stats.log").write_text("FAILED: a.o\nerror: cannot convert\n")
    run = tmp_path / "runs" / "c1"
    run.mkdir(parents=True)
    (run / "out.log").write_text("[ OK ] gnu  10s\n[FAIL] gnu-stats   181s  rc=1  → %s\n"
                                 "       ── first error (line 1) ──\n" % (logs / "gnu-stats.log"))
    opts = {"files": [], "fail_re": PROGRAMS["compile_all.sh"]["fail_re"]}
    blob = base64.b64encode(json.dumps(opts).encode()).decode()
    remote_helper.act_errors([str(tmp_path / "runs"), "c1", blob])
    r = json.loads(capsys.readouterr().out)
    assert [f["name"] for f in r["files"]] == ["gnu-stats.log"] and r["count"] == 1
    assert "cannot convert" in r["files"][0]["data"]


def test_stop_marks_a_batch_run_only_once_cancelled(site):
    import base64
    import json
    # ended with its code: "Arrêter" does not turn "fini / 0" into "arrêté"
    _launch(site, "done", "python3 fake_stress.py --runs 1")
    assert site.wait(lambda: _status(site, "done")["status"] == "fini")
    assert "déjà terminé" in site.helper("stop", "~/shrink_runs", "done", BATCH_ARG)["error"]
    assert not (site.runs / "done" / "stopped").exists() and _status(site, "done")["status"] == "fini"
    # the cancel command fails: the job runs on, and is not shown "arrêté"
    _launch(site, "long", "python3 fake_stress.py --runs 500 --step 0.5")
    assert site.wait(lambda: _status(site, "long")["status"] == "en cours")
    failing = base64.b64encode(json.dumps({"cancel": ["false"]}).encode()).decode()
    assert "n'a pas pu être annulé" in site.helper("stop", "~/shrink_runs", "long", failing)["error"]
    assert not (site.runs / "long" / "stopped").exists() and _status(site, "long")["status"] == "en cours"
    assert site.helper("stop", "~/shrink_runs", "long", BATCH_ARG)["ok"]
    assert site.wait(lambda: _status(site, "long")["status"] == "arrêté")


def test_eta_follows_a_slower_end_of_campaign():
    """2000 runs of 2 s, then serial perf runs of 300 s: at 1990 / 2000 the
    whole run's mean says ~20 s left, the recent pace ~50 min; the larger wins.
    A uniform campaign keeps the mean's estimate."""
    from shrink_gui import remote_helper as rh
    start = {"kind": "start", "t": 0.0}
    progs = [{"kind": "progress", "t": 2.0 * i, "done": i, "total": 2000} for i in range(1, 1981)]
    t = progs[-1]["t"]
    for i in range(1981, 1991):
        t += 300.0
        progs.append({"kind": "progress", "t": t, "done": i, "total": 2000})
    eta = rh.eta_from_progress(progs, start)
    assert 9 * 300 <= eta <= 11 * 300
    mean_only = (progs[-1]["t"] - start["t"]) / 1990 * 10
    assert eta > 10 * mean_only
    uniform = [{"kind": "progress", "t": 2.0 * i, "done": i, "total": 2000} for i in range(1, 1001)]
    assert rh.eta_from_progress(uniform, start) == pytest.approx(2.0 * 1000)
    ev = [dict(start, total_runs=2000)] + progs
    assert rh.progress_from_events(ev)[2] == pytest.approx(eta)


def test_current_run_of():
    """thread_speedup.py's run_progress records: the last one until a run or
    the script ends after it."""
    from shrink_gui import remote_helper as rh
    rp = lambda t, k: {"t": t, "kind": "run_progress", "exe": "shrink_bench_omp_zero_dyn", "threads": 4,
                       "rep": 1, "k": k, "iters": 2000, "elapsed": t - 10}
    assert rh.current_run_of([]) is None
    ev = [{"t": 1, "kind": "start", "total_runs": 3}, {"t": 5, "kind": "progress", "done": 1, "total": 3},
          rp(10, None), rp(40, 839)]
    cur = rh.current_run_of(ev)
    assert (cur["k"], cur["iters"], cur["threads"], cur["elapsed"]) == (839, 2000, 4, 30)
    assert rh.current_run_of(ev + [{"t": 41, "kind": "progress", "done": 2, "total": 3}]) is None
    assert rh.current_run_of(ev + [{"t": 41, "kind": "end"}]) is None


def test_one_unreadable_run_does_not_hide_the_others(site):
    """A meta.json cut short (full quota), a pid file that is no number: that
    run is listed as it is, the others as usual, and it can be deleted."""
    for rid, meta in (("r1", "{}"), ("r2", '{"program": "x'), ("r3", ""), ("r4", "[1]"), ("r5", "{}")):
        (site.runs / rid).mkdir(parents=True)
        (site.runs / rid / "meta.json").write_text(meta)
    (site.runs / "r5" / "pid").write_text("12x")
    (site.runs / "r5" / "host").write_text(__import__("socket").gethostname())
    runs = {r["id"]: r for r in site.helper("list", "~/shrink_runs")["runs"]}
    assert sorted(runs) == ["r1", "r2", "r3", "r4", "r5"]
    assert runs["r1"]["status"] == "inconnu" and runs["r5"]["status"] == "interrompu"
    for rid in ("r2", "r3", "r4"):
        assert runs[rid]["status"].startswith("illisible") and runs[rid]["meta"] == {}
    assert site.helper("delete", "~/shrink_runs", "r2").get("ok") and not (site.runs / "r2").exists()


def test_a_scheduler_command_that_hangs(site):
    """squeue without an end: the list comes back all the same."""
    import time
    (site.bin / "squeue").write_text("#!/bin/bash\nexec sleep 60\n")
    (site.runs / "q1").mkdir(parents=True)
    (site.runs / "q1" / "meta.json").write_text("{}")
    (site.runs / "q1" / "jobid").write_text("123")
    site.env["SHRINK_GUI_CMD_TIMEOUT"] = "0.5"
    t0 = time.time()
    (run,) = site.helper("list", "~/shrink_runs")["runs"]
    assert run["status"] == "inconnu (pas de squeue)" and time.time() - t0 < 20
