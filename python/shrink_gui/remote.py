# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Helper calls: one QProcess each, the helper sent on stdin -- through ssh,
or on this machine (host LOCAL) through LOCAL_SHELL."""
import json
import pathlib
import shlex

import shiboken6
from PySide6.QtCore import QProcess, QTimer

from shrink_gui.config import LOCAL, LOCAL_SHELL, NEWEST_PY, SSH

# How long an action may take before its call is given up (ms): the window
# keeps no call of a kind already pending, and one that never returned (a
# stalled file system, a dead network) froze the table. Those that change
# something, or move much data, get longer; the others ANSWER_MS.
ANSWER_MS = 3 * 60 * 1000
LONG_MS = 30 * 60 * 1000
LONG_ACTIONS = ("launch", "stop", "delete", "delete_many", "pack", "git_pull", "git_switch", "git_branches",
                "clean_builds", "build_targets")

# The helper run on inti, sent on ssh's stdin (see remote_helper.py).
REMOTE_HELPER = pathlib.Path(__file__).with_name("remote_helper.py").read_text()


class Remote:
    """One call = one QProcess (asynchronous, never blocks the window). The
    host LOCAL is this machine: the same command line, run by LOCAL_SHELL
    instead of ssh's remote shell."""

    def __init__(self, parent, host_fn, on_error):
        self.parent = parent
        self.host_fn = host_fn
        self.on_error = on_error
        self.procs = set()
        self.closed = False          # the window is: no new call, no answer delivered

    def is_local(self):
        return self.host_fn() == LOCAL

    def _run(self, args, stdin_text, done, binary=False, program=None, timeout_ms=None, quiet=False):
        """quiet: a failure only gives done(None), not on_error. timeout_ms:
        the process is killed after that long (a dead network leaves ssh
        waiting), which counts as a failure."""
        if self.closed:
            return
        program = program or SSH
        p = QProcess(self.parent)
        self.procs.add(p)
        out = bytearray()
        late = []
        p.readyReadStandardOutput.connect(lambda: out.extend(bytes(p.readAllStandardOutput())))
        if timeout_ms:
            t = QTimer(p)            # dies with p
            t.setSingleShot(True)
            t.timeout.connect(lambda: (late.append(True), p.kill()))
            t.start(timeout_ms)

        def finished(code, status):
            if self.closed or not shiboken6.isValid(p):      # the window went, and p with it
                self.procs.discard(p)
                return
            out.extend(bytes(p.readAllStandardOutput()))
            err = bytes(p.readAllStandardError()).decode("utf-8", "replace").strip()
            self.procs.discard(p)
            p.deleteLater()
            if code != 0 or status != QProcess.NormalExit:
                if quiet:
                    done(None)
                    return
                where = "local" if self.is_local() else f"ssh {self.host_fn()}"
                self.on_error(f"{where} : pas de réponse après {timeout_ms // 1000} s" if late else
                              f"{where} : code {code}\n{err[-2000:]}")
                done(None)
                return
            done(bytes(out) if binary else bytes(out).decode("utf-8", "replace"))

        def failed(e):
            if self.closed or e != QProcess.FailedToStart:      # the others end in finished()
                return
            self.procs.discard(p)
            p.deleteLater()
            if not quiet:
                self.on_error(f"{program} : {e}")
            done(None)

        p.finished.connect(finished)
        p.errorOccurred.connect(failed)
        p.start(program, args)
        if stdin_text is not None and p in self.procs:
            p.write(stdin_text.encode())
            p.closeWriteChannel()

    def check_master(self, done):
        if self.is_local():          # no ssh, no master connection
            done(True)
            return
        self._run(["-O", "check", self.host_fn()], None, lambda o: done(o is not None))

    def ping(self, done, timeout_ms=20000):
        """done(True) when the host answers through the master connection
        within timeout_ms; no message on failure (the caller reports it).
        `ssh -O check` alone only sees the local master process, which
        outlives a dead network until ssh's own keepalive gives up."""
        if self.is_local():
            done(True)
            return

        def master(o):
            if o is None:
                done(False)
                return
            self._run(["-o", "BatchMode=yes", self.host_fn(), "true"], None,
                      lambda o2: done(o2 is not None), timeout_ms=timeout_ms, quiet=True)

        self._run(["-O", "check", self.host_fn()], None, master, timeout_ms=timeout_ms, quiet=True)

    def helper(self, action, args, done, binary=False):
        py = f'"{NEWEST_PY}"' if action in ("options", "validate") else "python3"
        remote_cmd = f"{py} - " + " ".join(shlex.quote(str(a)) for a in [action, *args])

        def parse(out):
            if out is None:
                done(None)
            elif binary:
                done(out)
            else:
                try:
                    r = json.loads(out)
                except ValueError:
                    self.on_error(f"réponse illisible de {action} :\n{out[-2000:]}")
                    done(None)
                    return
                if isinstance(r, dict) and "error" in r:
                    self.on_error(f"{action} : {r['error']}")
                    done(None)
                    return
                done(r)

        limit = LONG_MS if action in LONG_ACTIONS else ANSWER_MS
        if self.is_local():
            shell = LOCAL_SHELL
            self._run(shell[1:] + [remote_cmd], REMOTE_HELPER, parse, binary=binary, program=shell[0],
                      timeout_ms=limit)
        else:
            self._run(["-o", "BatchMode=yes", self.host_fn(), remote_cmd], REMOTE_HELPER, parse,
                      binary=binary, timeout_ms=limit)

