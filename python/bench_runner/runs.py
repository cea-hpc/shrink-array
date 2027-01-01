# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Launching one run: timeout, environment, NUMA prefix, logs, failure records."""
import subprocess
import os
import queue
import signal
import sys
import threading
import time
import json

from . import events, killinfo, state
from .builds import resolve_exe
from .parsing import detect_compression_collapse, detect_nonfinite_checksum, parse_peak_memory_mo
from .settings import SANITIZER_HIT_MARKERS
from .state import _numa
from .term import bold, cyan, dim, green, red


def _text(v):
    """TimeoutExpired.stdout/stderr: bytes even with text=True, or None."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v or ""


def _run_group(cmd, timeout, **kw):
    """subprocess.run(cmd, timeout=), its output captured, in a process group of
    its own that goes whole at the timeout and on an interrupt: killing ctest
    alone leaves the test it started, which holds the pipes open -- run() then
    waits for it without an end."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, **kw)
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException as e:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        out, err = proc.communicate()
        if isinstance(e, subprocess.TimeoutExpired):
            raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err) from None
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _take_full_log():
    """The full log the last run of this thread wrote, forgotten once read."""
    p = getattr(state._LAST_FULL_LOG, "path", None)
    state._LAST_FULL_LOG.path = None
    return p


def _why_failed(returncode, oom_before, stdout_text, err_tail):
    """The err_tail of a FAILED run, made readable: why it died when a signal
    killed it (killinfo: an OOM kill is told from the rest), the end of its
    stdout when stderr said nothing, and where its complete output is."""
    parts = []
    if returncode is not None and returncode < 0:
        why = killinfo.explain(returncode, oom_before, killinfo.oom_counts())
        if why:
            parts.append(why)
    if (err_tail or "").strip():
        parts.append(err_tail)
    else:
        out = [ln for ln in (stdout_text or "").splitlines() if ln.strip()][-8:]
        parts.append("(stderr empty)" + ("\n--- stdout tail ---\n" + "\n".join(out) if out else ""))
    log = getattr(state._LAST_FULL_LOG, "path", None)
    if log:
        parts.append(f"full output: {log}")
    return "\n".join(parts)


def _write_full_log(cmd, child_env, returncode, stdout_text, stderr_text, status=None):
    """When --full-log-dir is set, dump one child run's COMPLETE stdout+stderr to
    its own file. The name encodes binary, OMP thread count, a global run counter
    and the status, so each execution is identifiable (zero_or_value vs zero_any, which run
    re-chunked / crashed). No-op when off. Never raises: logging must not break the
    bench. The path is kept for _note_run (_take_full_log)."""
    state._LAST_FULL_LOG.path = None
    if not state._FULL_LOG_DIR:
        return
    try:
        binary = os.path.basename(cmd[0]) if isinstance(cmd, (list, tuple)) and cmd else "run"
        omp = str(child_env.get("OMP_NUM_THREADS", "?"))
        with state._FULL_LOG_LOCK:
            state._FULL_LOG_COUNTER += 1
            idx = state._FULL_LOG_COUNTER
        status = status or ("ok" if returncode == 0 else f"rc{returncode}")
        path = os.path.join(state._FULL_LOG_DIR, f"{binary}__omp{omp}__{idx:05d}__{status}.log")
        with open(path, "w") as fh:
            fh.write(f"# cmd: {' '.join(map(str, cmd))}\n")
            fh.write(f"# binding: {_numa.binding_line(child_env)}\n")
            fh.write(f"# returncode: {returncode}\n")
            fh.write("# ===== STDOUT =====\n")
            fh.write(stdout_text or "")
            if not (stdout_text or "").endswith("\n"):
                fh.write("\n")
            fh.write("# ===== STDERR =====\n")
            fh.write(stderr_text or "")
        state._LAST_FULL_LOG.path = path
    except Exception:
        pass  # logging must never break the run


def _run_cmd_impl(cmd, env_vars, timeout, extra_ld_library_path=None, cwd=None, must_contain=None,
                  numa_mode=None, on_stdout=None):
    """Run cmd. Returns (success, duration_s, returncode, stderr_tail, mem_mo).

    on_stdout: called with the run's whole stdout once it has exited (not on
    a timeout or a launch failure), for a caller that reads more of it than
    mem_mo -- the return shape every phase depends on stays as it is.

    extra_ld_library_path: path(s) to PREPEND to LD_LIBRARY_PATH for this run.
    Needed for llvm binaries linked with -stdlib=libc++ that look for
    libc++.so.1 in the llvm module's lib/ at runtime (or the gcc lib64 for
    libstdc++). Not needed once the binaries carry a proper RPATH.

    cwd: working directory for the child. The binaries read/write data_array_*
    and memory_mo.txt relative to their cwd, so pointing this at the shared
    output directory keeps every run's data together.

    mem_mo: peak memory in MB parsed from the binary's stdout, or None.
    """
    start = time.perf_counter()
    # NUMA binding: pin OpenMP threads to cores (local-socket memory).
    # Unbound threads on a multi-socket node migrate and hit remote RAM,
    # which dominates and hides real scaling. A policy the caller/outer env
    # names is kept; an unspecific `true` (a module's) is read as close
    # (numa_launch.pinned_env).
    child_env = _numa.pinned_env({**os.environ, **env_vars})
    if extra_ld_library_path:
        prev = child_env.get("LD_LIBRARY_PATH", "")
        child_env["LD_LIBRARY_PATH"] = (
            extra_ld_library_path + (":" + prev if prev else "")
        )
    cmd = _numa.interleave_prefix(child_env, numa_mode or state._NUMA_MODE) + list(cmd)  # --numa-interleave
    try:
        oom0 = killinfo.oom_counts()
        res = _run_group(cmd, timeout, env=child_env, cwd=cwd)
        err_tail = "\n".join(res.stderr.splitlines()[-30:]) if res.stderr else ""
        mem_mo = parse_peak_memory_mo(res.stdout)
        _write_full_log(cmd, child_env, res.returncode, res.stdout, res.stderr)
        if on_stdout is not None:
            on_stdout(res.stdout or "")
        # Sanitizer hit detection: ASan/TSan write their report to stderr (and
        # sometimes stdout). A report means FAIL even if the process exited 0
        # (ASan can continue past an error depending on options). We surface it
        # by making success False and prefixing err_tail, so existing callers
        # treat it exactly like any other failure with no signature change.
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        san_hit = any(m in combined for m in SANITIZER_HIT_MARKERS)
        success = (res.returncode == 0) and not san_hit
        if san_hit:
            # Keep the sanitizer report lines (the most relevant tail), not just
            # the last 30 stderr lines which may be past the SUMMARY.
            report_lines = [ln for ln in combined.splitlines()
                            if any(m in ln for m in SANITIZER_HIT_MARKERS)]
            err_tail = "SANITIZER HIT:\n" + "\n".join(report_lines[-30:]) + \
                       ("\n--- stderr tail ---\n" + err_tail if err_tail else "")
        # Optional required-output assertion: a run that exits cleanly but did NOT
        # print `must_contain` is a FAIL (used by the adaptive re-chunk feature
        # test to require an [APPLIED] line). Non-invasive: default None.
        if success and must_contain is not None and must_contain not in combined:
            success = False
            err_tail = (f"MISSING EXPECTED OUTPUT: {must_contain!r} not found in run output\n"
                        "--- output tail ---\n"
                        + "\n".join(combined.splitlines()[-30:]))
        # Final-checksum sanity: a run can exit 0 yet produce a corrupted result
        # (val_sum = nan / inf from a bad re-chunk, a race, an overflow). The perf
        # runs otherwise never check correctness, so this passed silently. Flag a
        # non-finite final checksum as a FAIL, like any other failure.
        if success:
            ck_bad = detect_nonfinite_checksum(res.stdout)
            if ck_bad is not None:
                success = False
                err_tail = ("CORRUPTED CHECKSUM: " + ck_bad + "\n"
                            "--- output tail ---\n"
                            + "\n".join(combined.splitlines()[-30:]))
        # Compression-health guard: a run can exit 0 with a perfect checksum and
        # still have stopped compressing in flight (memory then grows several-
        # fold). `still compressed (at exit)` cannot see it; mark/create can.
        # Same FAIL plumbing as the checks above, no signature change.
        if success:
            cc_bad = detect_compression_collapse(res.stdout)
            if cc_bad is not None:
                success = False
                err_tail = ("COMPRESSION COLLAPSE: " + cc_bad + "\n"
                            "--- output tail ---\n"
                            + "\n".join(combined.splitlines()[-30:]))
        if not success:
            err_tail = _why_failed(res.returncode, oom0, res.stdout, err_tail)
        return success, time.perf_counter() - start, res.returncode, err_tail, mem_mo
    except subprocess.TimeoutExpired as e:
        # What the run printed before the kill: often where it hung.
        _write_full_log(cmd, child_env, -9, _text(e.stdout), _text(e.stderr), status="timeout")
        return False, float(timeout), -9, f"TIMEOUT after {timeout}s", None
    except FileNotFoundError as e:
        # The binary vanished between resolution and launch — almost always a
        # concurrent rebuild replacing the file. Signalled with -2 so the caller
        # can wait and re-resolve instead of spamming the same error.
        return False, 0.0, -2, f"FileNotFoundError: {e}", None
    except OSError as e:
        # ETXTBSY (Errno 26, "Text file busy"): the binary is open for writing
        # by another process — a concurrent link/copy or `cmake --build` that
        # just regenerated it (the non-OMP configs are built last, so the bench
        # can reach them mid-write). Transient, exactly like a vanished binary,
        # so signal -2 to trigger the wait-and-retry path instead of a hard
        # FAIL. Other OSErrors keep the generic -1.
        if getattr(e, "errno", None) == 26:  # errno.ETXTBSY
            return False, 0.0, -2, f"ETXTBSY (text file busy): {e}", None
        return False, 0.0, -1, f"{type(e).__name__}: {e}", None
    except Exception as e:
        return False, 0.0, -1, f"{type(e).__name__}: {e}", None


_CTEST_FAILED_NAME_RE = __import__("re").compile(r"^\s*\d+\s+-\s+(\S+)\s+\(", __import__("re").M)


def _run_key(r):
    return (tuple(r["cmd"]), r.get("cwd"), tuple(sorted((r.get("env") or {}).items())))


def _note_run(executor, ok, cmd, env_vars, timeout, extra_ld_library_path, cwd, must_contain, stdout_text=None,
              numa_mode=None):
    rec = {"executor": executor, "cmd": [str(c) for c in cmd], "env": dict(env_vars or {}),
           "timeout": timeout, "ld": extra_ld_library_path, "cwd": cwd, "must_contain": must_contain}
    if numa_mode:
        rec["numa"] = numa_mode
    log = _take_full_log()
    if ok:
        k = _run_key(rec)
        state._PENDING_FAILED_RUNS[:] = [r for r in state._PENDING_FAILED_RUNS if _run_key(r) != k]
        return
    # ctest: replay only the tests that failed, not the whole label.
    if os.path.basename(rec["cmd"][0]) == "ctest" and stdout_text:
        tail = stdout_text.split("The following tests FAILED", 1)
        names = _CTEST_FAILED_NAME_RE.findall(tail[1]) if len(tail) == 2 else []
        if names:
            import re as _re2
            rec["cmd"] = [rec["cmd"][0], "-R", "^(" + "|".join(_re2.escape(n) for n in names) + ")$",
                          "--output-on-failure"]
            rec["ctest_tests"] = names
    if log:
        rec["log"] = log      # its complete output (shrink_gui opens it from the failure)
    state._PENDING_FAILED_RUNS.append(rec)


def repro_line(cmd, env_vars, cwd=None):
    """The shell line that replays one run by hand, for a failure record.

    The cwd is part of it, not a detail: a check run reads the seed and the
    reference files of the oracle directory it runs in, and a serial binary is
    deterministic for a given seed. Run elsewhere, the bench draws another
    seed -- other data, other re-chunk decisions -- and a failure looks like a
    rare race that will not reproduce."""
    import shlex
    env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env_vars.items())
    line = " ".join(shlex.quote(str(c)) for c in cmd)
    if env:
        line = f"{env} {line}"
    if cwd:
        line = f"cd {shlex.quote(str(cwd))} && {line}"
    return line


def run_cmd(cmd, env_vars, timeout, extra_ld_library_path=None, cwd=None, must_contain=None, numa_mode=None,
            on_stdout=None):
    """_run_cmd_impl(), recording a failed run for --rerun-failed. numa_mode
    ("auto" / "off") overrides --numa-interleave for this run only; on_stdout
    receives the run's stdout (see _run_cmd_impl)."""
    res = _run_cmd_impl(cmd, env_vars, timeout, extra_ld_library_path=extra_ld_library_path,
                        cwd=cwd, must_contain=must_contain, numa_mode=numa_mode, on_stdout=on_stdout)
    _note_run("run_cmd", res[0], cmd, env_vars, timeout, extra_ld_library_path, cwd, must_contain,
              numa_mode=numa_mode)
    return res


def run_capture_stdout(cmd, env_vars, timeout, extra_ld_library_path=None, cwd=None, merge_stderr=False):
    """_run_capture_stdout_impl(), recording a failed run for --rerun-failed."""
    res = _run_capture_stdout_impl(cmd, env_vars, timeout, extra_ld_library_path=extra_ld_library_path,
                                   cwd=cwd, merge_stderr=merge_stderr)
    _note_run("capture", res[0], cmd, env_vars, timeout, extra_ld_library_path, cwd, None,
              stdout_text=res[3])
    return res


def run_capture_stdout_streaming(cmd, env_vars, timeout, on_line=None, on_tick=None, tick_s=1.0,
                                 extra_ld_library_path=None, cwd=None):
    """run_capture_stdout() for a long child whose progress is in its stdout.

    Each stdout line goes to on_line(line) as it arrives, and on_tick() runs
    every tick_s seconds even when nothing arrives -- a test under a sanitizer
    can run for many minutes before ctest prints its line. Same return shape
    and same --rerun-failed record as run_capture_stdout() (the replay itself
    goes through the non-streaming capture). The callbacks only display:
    an exception in one is swallowed, never raised into the run.
    """
    res = _run_capture_stdout_streaming_impl(cmd, env_vars, timeout, on_line, on_tick, tick_s,
                                             extra_ld_library_path, cwd)
    _note_run("capture", res[0], cmd, env_vars, timeout, extra_ld_library_path, cwd, None,
              stdout_text=res[3])
    return res


def _run_capture_stdout_streaming_impl(cmd, env_vars, timeout, on_line, on_tick, tick_s,
                                       extra_ld_library_path, cwd):
    """_run_capture_stdout_impl() with stdout read line by line (see
    run_capture_stdout_streaming). stderr is drained by its own thread so a
    child that fills the stderr pipe cannot block on it."""
    start = time.perf_counter()
    child_env = _numa.pinned_env({**os.environ, **env_vars})  # see _run_cmd_impl
    if extra_ld_library_path:
        prev = child_env.get("LD_LIBRARY_PATH", "")
        child_env["LD_LIBRARY_PATH"] = (
            extra_ld_library_path + (":" + prev if prev else "")
        )
    cmd = _numa.interleave_prefix(child_env, state._NUMA_MODE) + list(cmd)  # --numa-interleave

    def _safe(fn, *a):
        if fn is None:
            return
        try:
            fn(*a)
        except Exception:
            pass

    try:
        # Own process group: on a timeout the whole tree goes (ctest AND the
        # tests it started). Killing ctest alone leaves the tests running and
        # holding the stdout pipe open.
        oom0 = killinfo.oom_counts()
        proc = subprocess.Popen(cmd, env=child_env, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1,
                                start_new_session=True)
    except FileNotFoundError as e:
        return False, 0.0, -2, "", f"FileNotFoundError: {e}"
    except OSError as e:
        if getattr(e, "errno", None) == 26:  # ETXTBSY
            return False, 0.0, -2, "", f"ETXTBSY (text file busy): {e}"
        return False, 0.0, -1, "", f"{type(e).__name__}: {e}"

    lines_q = queue.Queue()
    err_parts = []

    def _pump_out():
        try:
            for ln in proc.stdout:
                lines_q.put(ln)
        finally:
            lines_q.put(None)  # EOF

    def _pump_err():
        try:
            err_parts.append(proc.stderr.read())
        except Exception:
            pass

    def _kill_tree():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()

    t_out = threading.Thread(target=_pump_out, daemon=True)
    t_err = threading.Thread(target=_pump_err, daemon=True)
    t_out.start()
    t_err.start()

    out_lines = []
    timed_out = False
    next_tick = time.perf_counter() + tick_s
    try:
        while True:
            now = time.perf_counter()
            if timeout is not None and now - start > timeout:
                timed_out = True
                break
            try:
                ln = lines_q.get(timeout=max(0.05, min(tick_s, next_tick - now)))
            except queue.Empty:
                ln = ""
            if ln is None:
                break
            if ln:
                out_lines.append(ln)
                _safe(on_line, ln.rstrip("\n"))
            if time.perf_counter() >= next_tick:
                _safe(on_tick)
                next_tick = time.perf_counter() + tick_s

        if not timed_out:
            try:
                left = None if timeout is None else max(1.0, timeout - (time.perf_counter() - start))
                proc.wait(timeout=left)
            except subprocess.TimeoutExpired:
                timed_out = True
    except KeyboardInterrupt:
        # The group no longer gets the terminal's SIGINT: take it down here.
        _kill_tree()
        raise

    if timed_out:
        _kill_tree()
        t_out.join(timeout=5)
        while True:  # what the pump read before the kill
            try:
                ln = lines_q.get_nowait()
            except queue.Empty:
                break
            if ln:
                out_lines.append(ln)
        t_err.join(timeout=5)
        _write_full_log(cmd, child_env, -9, "".join(out_lines), "".join(err_parts), status="timeout")
        return False, float(timeout), -9, "".join(out_lines), f"TIMEOUT after {timeout}s"

    t_out.join(timeout=5)
    t_err.join(timeout=5)
    out_text = "".join(out_lines)
    err_text = "".join(err_parts)
    err_tail = "\n".join(err_text.splitlines()[-30:]) if err_text else ""
    _write_full_log(cmd, child_env, proc.returncode, out_text, err_text)
    if proc.returncode != 0:
        err_tail = _why_failed(proc.returncode, oom0, out_text, err_tail)
    return proc.returncode == 0, time.perf_counter() - start, proc.returncode, out_text, err_tail


def _failed_cases_path(errors_log):
    return os.path.join(os.path.dirname(os.path.abspath(errors_log)), "failed_cases.jsonl")


def _open_cases(path, mode):
    """The failure list opened for writing, this user's alone: its commands are
    run again as they are (--rerun-failed), so nobody else may write it."""
    f = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC), 0o600), mode)
    try:
        os.fchmod(f.fileno(), 0o600)         # one an earlier version made
    except OSError:
        pass
    return f


def _untrusted(path):
    """Why the commands of failure list @p path are not to be run, or None."""
    st = os.stat(path)
    if st.st_uid != os.getuid():
        return "it belongs to another user"
    if st.st_mode & 0o022:
        return "other users can write it (once read over: chmod go-w)"
    return None


def _append_error_now(errors_log, entry):
    """Append a single error entry to the log immediately, so failures are on
    disk the instant they happen — not only at the final flush_summary(). This
    is what lets you `tail -f` the log during a run and see the real stderr of a
    FAIL right away instead of waiting for the run to finish (or guessing when it
    is interrupted). Best-effort: never let logging raise into the run loop.

    Also appends the failed runs behind this entry to failed_cases.jsonl, the
    list --rerun-failed replays (none: the entry is recorded as not
    replayable -- a comparison across runs, a guard)."""
    try:
        with open(errors_log, "a") as f:
            f.write(entry.rstrip("\n") + "\n")
    except OSError:
        pass
    first = entry.strip().splitlines()[0] if entry.strip() else ""
    # Live: shrink_gui counts the errors of a running phase and tells about
    # the first one (phase_end only says how many, once the phase is over).
    events.emit("error", phase=events.current_phase(), error_kind=first.split(":", 1)[0],
                summary=first[:300])
    try:
        case = {"kind": first.split(":", 1)[0], "summary": first[:300],
                "runs": list(state._PENDING_FAILED_RUNS)}
        state._PENDING_FAILED_RUNS.clear()
        with _open_cases(_failed_cases_path(errors_log), "a") as f:
            f.write(json.dumps(case) + "\n")
    except (OSError, TypeError, ValueError):
        pass


def run_rerun_failed(args):
    """--rerun-failed: replay the recorded failed runs; returns the exit code."""
    # --pool: the lists of every job of the pool (cli.setup_outputs sets
    # args.rerun_sources), read one after the other.
    srcs = getattr(args, "rerun_sources", None)
    if args.rerun_failed or srcs is None:
        srcs = [args.rerun_failed or _failed_cases_path(args.errors_log)]
    found = [p for p in srcs if os.path.isfile(p)]
    if not found:
        print(red(f"--rerun-failed: {', '.join(srcs) or 'no other job of the pool'} not found "
                  "(no failed run recorded there)"))
        return 2
    for p in found:
        why = _untrusted(p)
        if why:
            print(red(f"--rerun-failed: {p} holds commands to run, and {why}: nothing replayed"))
            return 2
    src = found[0] if len(found) == 1 else f"{len(found)} jobs of the pool"
    cases = []
    for p in found:
        with open(p) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        cases.append(json.loads(ln))
                    except ValueError:
                        pass
    reps = max(1, args.rerun_repeat)
    print(cyan(bold(f"\n🔁 Re-running the failed cases of {src}  ({len(cases)} case(s), x{reps})")))
    still, n_ok, n_fail, n_skip = [], 0, 0, 0
    for case in cases:
        runs = case.get("runs") or []
        head = case.get("summary", "")[:150]
        if not runs:
            n_skip += 1
            print(dim(f"  ⏭  not replayable (no single failed run behind it): {head}"))
            continue
        case_fail = None
        for rep in range(reps):
            for r in runs:
                if r.get("executor") == "capture":
                    ok, _dur, code, _out, tail = _run_capture_stdout_impl(
                        r["cmd"], r.get("env") or {}, r.get("timeout"),
                        extra_ld_library_path=r.get("ld"), cwd=r.get("cwd"))
                    if not tail:  # ctest reports on stdout
                        tail = "\n".join((_out or "").splitlines()[-12:])
                else:
                    ok, _dur, code, tail, _mem = _run_cmd_impl(
                        r["cmd"], r.get("env") or {}, r.get("timeout"),
                        extra_ld_library_path=r.get("ld"), cwd=r.get("cwd"),
                        must_contain=r.get("must_contain"), numa_mode=r.get("numa"))
                log = _take_full_log()
                if not ok:
                    if log:
                        r["log"] = log      # the list kept below points to the newest output
                    case_fail = (rep + 1, code, tail, log)
                    break
            if case_fail:
                break
        if case_fail:
            n_fail += 1
            still.append(case)
            rep, code, tail, log = case_fail
            print(red(f"  ✗ still fails (repeat {rep}/{reps}, code {code}): {head}"))
            for tl in (tail or "").splitlines()[-8:]:
                print(dim("      " + tl))
            if log:
                print(dim(f"      full output: {log}"))
        else:
            n_ok += 1
            print(green(f"  ✓ passes x{reps}: {head}"))
    # Keep the previous list, then keep only what still fails (the not
    # replayable entries are kept too: they still need a full run to clear).
    dst = _failed_cases_path(args.errors_log)
    try:
        if os.path.abspath(src) == os.path.abspath(dst):
            os.replace(dst, dst.replace(".jsonl", ".prev.jsonl"))
        with _open_cases(dst, "w") as f:
            for case in still + [c for c in cases if not (c.get("runs") or [])]:
                f.write(json.dumps(case) + "\n")
    except OSError:
        pass
    print(bold(f"\n🔁 {n_ok} pass, {n_fail} still fail, {n_skip} not replayable  -> {dst}"))
    return 1 if n_fail else 3 if n_skip else 0      # 3: failures remain that only a full run can clear


def effective_timeout(base_timeout, per_thread, tc):
    """Timeout for a run at `tc` threads: base + per_thread * tc."""
    return int(base_timeout + per_thread * tc)


def run_with_rebuild_retry(build_root, config, var, stage, exe, env_vars,
                           timeout, extra_ld_library_path,
                           rebuild_retries, rebuild_wait, cwd=None, on_stdout=None):
    """Run `exe`; if it vanished (concurrent rebuild → code -2), wait, re-resolve
    and retry up to rebuild_retries times. on_stdout: as run_cmd()'s. Returns
    (ok, dur, code, err_tail, mem_mo, exe_used)."""
    for attempt in range(rebuild_retries + 1):
        # --mode selects the stage at run time (one executable per variant).
        # Harmless on the vector targets, which still come in two flavours and
        # simply get told the mode they were built for.
        ok, dur, code, err_tail, mem_mo = run_cmd(
            [exe, "--mode", stage], env_vars, timeout, extra_ld_library_path=extra_ld_library_path,
            cwd=cwd, on_stdout=on_stdout
        )
        if code != -2:
            return ok, dur, code, err_tail, mem_mo, exe
        # Binary disappeared — likely a rebuild in progress.
        if attempt < rebuild_retries:
            sys.stdout.write(
                f"\n   ⏳ binary busy/missing (rebuild in progress?), waiting "
                f"{rebuild_wait:.0f}s and re-resolving "
                f"[{attempt + 1}/{rebuild_retries}]...\n"
            )
            sys.stdout.flush()
            time.sleep(rebuild_wait)
            new_exe = resolve_exe(build_root, config, var, stage)
            if new_exe:
                exe = new_exe
    return ok, dur, code, err_tail, mem_mo, exe


def _run_capture_stdout_impl(cmd, env_vars, timeout, extra_ld_library_path=None, cwd=None, merge_stderr=False):
    """Sibling of run_cmd() that returns the FULL stdout instead of parsing
    peak memory / sanitizer hits / must_contain. This phase needs the raw
    CHUNK_STATS text and the checksum line, neither of which run_cmd()
    surfaces to its caller. Kept as a separate function rather than changing
    run_cmd()'s established return shape, which every other phase depends on.

    Returns (success, duration_s, returncode, stdout_text, stderr_tail).
    With merge_stderr, stdout_text is followed by the whole stderr: what the
    library logs there (the re-chunk decider's "decide ... [APPLIED]" lines) is
    then readable by the caller too.
    """
    start = time.perf_counter()
    # The decider's applied re-chunks (parsing._parse_applied_rechunks) are
    # log messages of level info, not written by default: ask for them,
    # unless the caller's environment says otherwise.
    _log = {"CHUNK_LOG": "warn,rechunk=info"}
    child_env = _numa.pinned_env({**_log, **os.environ, **env_vars})  # binding: see _run_cmd_impl
    if extra_ld_library_path:
        prev = child_env.get("LD_LIBRARY_PATH", "")
        child_env["LD_LIBRARY_PATH"] = (
            extra_ld_library_path + (":" + prev if prev else "")
        )
    cmd = _numa.interleave_prefix(child_env, state._NUMA_MODE) + list(cmd)  # --numa-interleave
    try:
        oom0 = killinfo.oom_counts()
        res = _run_group(cmd, timeout, env=child_env, cwd=cwd)
        err_tail = "\n".join(res.stderr.splitlines()[-30:]) if res.stderr else ""
        _write_full_log(cmd, child_env, res.returncode, res.stdout, res.stderr)
        text = (res.stdout or "") + ("\n" + res.stderr if merge_stderr and res.stderr else "")
        if res.returncode != 0:
            err_tail = _why_failed(res.returncode, oom0, res.stdout, err_tail)
        return (res.returncode == 0, time.perf_counter() - start, res.returncode, text, err_tail)
    except subprocess.TimeoutExpired as e:
        _write_full_log(cmd, child_env, -9, _text(e.stdout), _text(e.stderr), status="timeout")
        return False, float(timeout), -9, "", f"TIMEOUT after {timeout}s"
    except FileNotFoundError as e:
        return False, 0.0, -2, "", f"FileNotFoundError: {e}"
    except OSError as e:
        if getattr(e, "errno", None) == 26:  # ETXTBSY
            return False, 0.0, -2, "", f"ETXTBSY (text file busy): {e}"
        return False, 0.0, -1, "", f"{type(e).__name__}: {e}"
    except Exception as e:
        return False, 0.0, -1, "", f"{type(e).__name__}: {e}"
