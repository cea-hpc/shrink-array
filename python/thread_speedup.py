#!/usr/bin/env python3
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""thread_speedup.py -- thread speedup curves of shrink_bench executables on one
build target (Grace, Milan, or this machine), whatever runs the threads: OpenMP
(omp-* targets), the std::thread backend (std-*), or TBB (shrink_bench_tbb_*,
by full name). The executables carry their backend in their name:
shrink_bench_omp_*, shrink_bench_std_*, shrink_bench_serial_*. The thread count is OMP_NUM_THREADS, which the std backend and
the TBB bench read too (CHUNK_NUM_THREADS, which they would read first, is taken
out of the runs' environment). Formerly omp_speedup.py.

For each executable and each thread count from --min-threads to --max-threads
(powers of two, plus the max), --reps runs of

    OMP_NUM_THREADS=<t> OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active \\
        <exe> --mode perf --no_io --multiply <M> [extra args]

interleaved (repetition outer, then threads, then executables: a drift of the
machine hits every point alike). The time of a point is the BEST of its
repetitions (the least disturbed one); the speedup is against the same
executable at --min-threads, and the efficiency is speedup * min / threads.

Time measured: "Elapsed time computation" printed by shrink_bench (--metric
compute, the default: the parallel loops, without the array creation and the
fill), or the wall time of the process (--metric wall). An executable with a
point that does not print it is read on the wall time at every point, never one
time against the other; the end of the run names it.

Output, in --out (default $CCCWORKDIR/thread_speedup/
speedup_<target>_<host>_<date>/ when that work area exists, else
~/thread_speedup/speedup_<target>_<host>_<date>/):
  results.csv   one row per run: target, exe, threads, rep, wall_s, compute_s,
                mem_mo, rc
  summary.csv   one row per (exe, threads): best and median times, speedup,
                efficiency -- the curve
  plot.gp       gnuplot: speedup and efficiency against threads, one line per
                executable, the ideal line;  gnuplot plot.gp  ->  speedup.png
  speedup.png   the same, drawn here when matplotlib is installed
  meta.json     the command, host, CPU model, arguments
  errors.log    one entry per failed run (what shrink_gui's Erreurs tab shows)
  logs/         the full output of every run

Examples (from python/, on a compute node):
  python3 thread_speedup.py --target omp-llvm --min-threads 1 --max-threads 72 \\
      --exec shrink_bench_omp_vector_perf shrink_bench_omp_zero_any_dyn --multiply 2
  python3 thread_speedup.py --target omp-gnu --min-threads 4 --max-threads 128 \\
      --exec zero@dyn zero_any@1024 --threads 4 8 16 32 64 96 128 --reps 5

--exec takes a full name (shrink_bench_omp_zero_any_dyn, taken as it is), or
base@size (zero_any@dyn -> shrink_bench_<backend>_zero_any_dyn), or "vector"
(shrink_bench_<backend>_vector_perf), as bench_and_test.py names them: the
backend is the target's, whichever of shrink_bench_omp_ / _std_ / _serial_ its
build directory holds (bench_runner/settings.py, bench_exe_names; never the
names without a backend, which a rebuilt directory still holds, stale). --all-exec takes every one the target has
for this machine: vector, then zero / zero_or_value / zero_any in each size
(--size narrows it), then the TBB bench of each (shrink_bench_tbb_<variant>_<size>,
in std builds made with oneTBB); with --int64 their 64-bit declinations
(shrink_bench_<backend>_*_int64_* and shrink_bench_tbb_*_int64_*, the only ones past
INT_MAX elements: --multiply 2 and up). --int64 turns the --exec short names
into their int64 twins too (zero_any@dyn -> shrink_bench_<backend>_zero_any_int64_dyn,
vector -> _vector_int64_perf); a full name or a glob is taken as given.

--mode perf (the default) is the measurement: 1e9 elements x --multiply,
--no_io. --mode check runs the correctness mode (5e6 elements, read back
against the config's oracle): its speedup says whether the check path
scales, not how fast the library is. It runs in the oracle directory that
bench_and_test.py generated for the target (--oracle-dir, default
<bench_results>/<arch>/oracle/cmake-build-<target>), at the size the oracle
was made: --multiply 1, no --no_io. The build root is --build-root, else
$CHUNK_BUILD_ROOT, else $CCCWORKDIR/shrink-array when it exists (where
scripts/site_env.sh builds on CCC machines), else the repository; the
executable is looked up under
<root>/cmake-build-<target>/<dir ending with this machine's arch, this system's first>/examples/shrink_bench/.

--pool ID (shrink_gui's "Nœuds" field: one batch job per node, the same
command plus --pool=<the submission>): the runs given the same ID share the
executable list, as compile_all.sh --pool shares its configurations. Each walks
it in order and measures an executable only if it is the first to claim it
(an atomic mkdir in the pool directory, shared by the nodes: <out base>/.pools/
<ID>, or ID itself when it holds a /); the load balances itself. A run measures
its executables one after the other, each with its repetitions interleaved over
the thread counts. Each run writes its own output directory (the curves of its
executables); shrink_gui draws and sums up the pool's runs together.

--merge DIR [DIR ...] [--out OUTDIR] measures nothing: it merges the output
directories of several runs (the jobs of a pool, each printing
"<outdir>/summary.csv ..." at its end) into OUTDIR, created and refused when
it exists and is not empty (default: speedup_<target>_merged_<date> next to the
first DIR). Each DIR must hold a summary.csv. OUTDIR gets the rows of every
summary.csv (sorted as a run sorts them: executable, then threads), the runs of
every results.csv, and plot.gp and speedup.png written by the functions a run
uses, the title naming the hosts merged (node12+node13+node14; "<n>
nodes" past four) instead of this machine; its meta.json lists the directories
merged with their host, CPU and command. The speedups are copied, not
recomputed: each is against its executable at its own run's first thread
count, valid as it is. An executable found in several directories is taken
from the FIRST one given (as shrink_gui's Graphique tab does for a pool), the
others left out with a warning on stderr. Differences between the runs' meta.json
are warnings too, not errors: CPU model or architecture (the hostnames are
expected to differ, the CPU is not), build target, --mode, --multiply,
--metric, --numa, the executables' arguments (the speedups would not be
comparable), and the thread lists (fine for the plot, the curves just do not
share every point).

Python 3.6 or later, standard library only (matplotlib optional).
"""
import argparse
import csv
import datetime
import glob
import json
import math
import os
import platform
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["zero", "zero_or_value", "zero_any"]          # as multi_launch_stress.py --all_exec
try:
    # --exec chunk2a@dyn & co.: an old variant label is refused, with its new name.
    from bench_runner.settings import check_variant_label
except ImportError:
    def check_variant_label(label, option):   # copied alone: the new labels only
        return label
try:
    # The names of an executable, one per backend (shrink_bench_<backend>_<rest>).
    from bench_runner.settings import bench_exe_names
except ImportError:
    def bench_exe_names(rest):                  # copied alone: bench_runner's, as it is
        if rest.startswith("tbb_"):
            return ["shrink_bench_" + rest]
        return ["shrink_bench_%s_%s" % (b, rest) for b in ("omp", "std", "serial")]
try:
    # This system's build first: Milan on RHEL 8 and Turin on RHEL 9 are both x86_64.
    from bench_runner.settings import results_dir_name, this_os_first
except ImportError:
    def results_dir_name():                     # copied alone: the machine
        return platform.machine()

    def this_os_first(dirs, name=None):         # copied alone: the sorted order
        return dirs
SIZES = ["dyn", "1024", "256", "64"]
ORACLE_MARKER = "data_array_ORACLE_COMPLETE.marker"  # bench_runner/builds.py
REPO = os.path.dirname(HERE)
EXE_SUBPATH = os.path.join("examples", "shrink_bench")
COMPUTE_RE = re.compile(r"Elapsed time computation\s*:\s*([0-9.eE+-]+)\s*s")
MEM_RE = re.compile(r"Memory consumption[^:]*:\s*([0-9]+(?:\.[0-9]+)?)\s*Mo")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


# ------------------------------------------------------------------ helpers
def exe_name(spec, mode="perf"):
    """zero_any@dyn -> zero_any_dyn, vector -> vector_perf (vector_check in
    check mode: the one binary built twice), zero_any_int64_dyn as it is: the
    name without its "shrink_bench_<backend>_", which find_exe completes with
    the backend the target was built with. A full name (shrink_bench_...) or a
    path as it is."""
    if os.sep in spec or spec.startswith("shrink_bench_"):
        return spec
    if spec == "vector":
        return "vector_" + mode
    if "@" in spec:
        base, size = spec.split("@", 1)
        return "%s_%s" % (base, size)
    return spec


def int64_spec(spec):
    """--int64 on an --exec spec: zero_any@dyn -> zero_any_int64@dyn, vector ->
    vector_int64_perf, tbb_zero@1024 -> tbb_zero_int64@1024. A spec already
    int64, a full name, a path or a glob is left as it is."""
    if "int64" in spec or os.sep in spec or spec.startswith("shrink_bench_") or any(c in spec for c in "*?["):
        return spec
    if spec == "vector":
        return "vector_int64_perf"
    if "@" in spec:
        base, size = spec.split("@", 1)
        return "%s_int64@%s" % (base, size)
    return spec


def shown_name(name):
    """What a missing executable is reported as: a full name or a path as it
    is, an exe_name() one with its backends (shrink_bench_{omp,std,serial}_zero_dyn)."""
    if os.sep in name or name.startswith("shrink_bench_"):
        return name
    names = bench_exe_names(name)
    if len(names) == 1:
        return names[0]
    return "shrink_bench_{%s}_%s" % (",".join(n.split("_")[2] for n in names), name)


def arch_of(exe_dir):
    """The $arch of <cfg>/<arch>/examples/shrink_bench."""
    return os.path.basename(os.path.dirname(os.path.dirname(exe_dir)))


def glob_execs(root, target, pattern):
    """[(name, path)] of the executables of the target matching glob @p pattern
    (shrink_gui's "Choisir..." gives some), for this machine."""
    import fnmatch
    cfg = target if target.startswith("cmake-build-") else "cmake-build-" + target
    arch = platform.machine()
    out = {}
    for d in this_os_first(sorted(glob.glob(os.path.join(root, cfg, "*", EXE_SUBPATH))), name=arch_of):
        if not arch_of(d).endswith(arch):
            continue
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if fnmatch.fnmatchcase(f, pattern) and os.path.isfile(p) and os.access(p, os.X_OK):
                out.setdefault(f, p)
    return sorted(out.items())


def all_execs(root, target, a):
    """--all-exec: the executables the target has for this machine, vector
    first, then each variant in each size (--size), 32-bit or --int64, then
    the TBB bench of each, the same way. Those the target has not built are
    left out: the TBB bench of a build without oneTBB, and the int64 sizes
    that are not built (SHRINK_BENCH_INT64_SIZES and dyn only)."""
    specs = ["vector_int64_perf" if a.int64 else "vector"]
    for v in VARIANTS:
        for sz in a.size or SIZES:
            specs.append("%s%s@%s" % (v, "_int64" if a.int64 else "", sz))
    specs += ["tbb_%s%s@%s" % (v, "_int64" if a.int64 else "", sz) for v in VARIANTS for sz in a.size or SIZES]
    out = []
    for spec in specs:
        exe = find_exe(root, target, exe_name(spec, a.mode))
        if exe:
            out.append((os.path.basename(exe), exe))
    return out


def default_out_base():
    """Where the output directories go without --out: the CCC work area
    ($CCCWORKDIR) when there is one, else ~/thread_speedup -- never the source tree
    (shrink_gui runs it from python/)."""
    work = os.environ.get("CCCWORKDIR", "")
    return os.path.join(work if work and os.path.isdir(work) else os.path.expanduser("~"), "thread_speedup")


def default_oracle_dir(target):
    """bench_and_test.py's oracle of @p target: <output dir>/<arch>/oracle/<config>,
    its default output dir being $CCCWORKDIR/bench_results (else the cwd)."""
    work = os.environ.get("CCCWORKDIR", "")
    base = os.path.join(work, "bench_results") if work and os.path.isdir(work) else os.getcwd()
    return os.path.join(base, results_dir_name(), "oracle", "cmake-build-" + target)


def build_root(arg):
    """--build-root, else $CHUNK_BUILD_ROOT, else where scripts/site_env.sh puts
    the trees when the shell does not export it: $CCCWORKDIR/shrink-array when
    that directory exists (CCC machines: compile_all builds there), else the
    repository."""
    for v in (arg, os.environ.get("CHUNK_BUILD_ROOT")):
        if v and v != ".":
            return os.path.abspath(os.path.expanduser(os.path.expandvars(v)))
    work = os.environ.get("CCCWORKDIR", "")
    if work and os.path.isdir(os.path.join(work, "shrink-array")):
        return os.path.join(work, "shrink-array")
    return REPO


def find_exe(root, target, spec):
    """The executable @p spec (a name exe_name gave, or a path) of build
    target @p target, for this machine's architecture, or None. A full name
    is looked for as it is; an exe_name() one under each of its backend
    names (bench_exe_names), the build directory holding one backend."""
    name = spec
    if os.sep in name:
        return os.path.abspath(name) if os.access(name, os.X_OK) else None
    names = [name] if name.startswith("shrink_bench_") else bench_exe_names(name)
    cfg = target if target.startswith("cmake-build-") else "cmake-build-" + target
    arch = platform.machine()
    dirs = this_os_first(sorted(glob.glob(os.path.join(root, cfg, "*", EXE_SUBPATH))), name=arch_of)
    dirs = [d for d in dirs if arch_of(d).endswith(arch)]
    dirs += [os.path.join(root, cfg, EXE_SUBPATH), os.path.join(root, cfg)]
    for d in dirs:
        for n in names:
            c = os.path.join(d, n)
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
    return None


def usable_cores():
    """The CPUs this process may run on, one per physical core (OMP_PLACES=cores)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1
    seen = set()
    for c in cpus:
        base = "/sys/devices/system/cpu/cpu%d/topology/" % c
        try:
            key = (open(base + "physical_package_id").read().strip(), open(base + "core_id").read().strip())
        except OSError:
            key = ("cpu", c)
        seen.add(key)
    return len(seen)


def cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], universal_newlines=True, stderr=subprocess.DEVNULL)
        for ln in out.splitlines():
            if ln.startswith("Model name:"):
                return ln.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def thread_counts(a):
    if a.threads:
        ts = sorted(set(a.threads))
    else:
        ts, t = [], 1
        while t <= a.max_threads:
            if t >= a.min_threads:
                ts.append(t)
            t *= 2
        ts = sorted(set(ts + [a.min_threads, a.max_threads]))
    return [t for t in ts if a.min_threads <= t <= a.max_threads]


def numa_prefix(mode, threads):
    """numactl --interleave over the nodes the run spans (python/numa_launch.py,
    as bench_and_test.py does), when --numa auto."""
    if mode != "auto":
        return []
    try:
        sys.path.insert(0, HERE)
        import numa_launch
        return list(numa_launch.interleave_prefix({"OMP_NUM_THREADS": str(threads),
                                                   "OMP_PROC_BIND": "close"}))
    except Exception:
        return []


def why(rc):
    if rc is None or rc >= 0:
        return ""
    try:
        name = signal.Signals(-rc).name
    except ValueError:
        name = "signal %d" % -rc
    return name + (" (out of memory? see the log)" if rc == -9 else "")


class Events:
    """bench_runner/events.py's records, in $CHUNK_BENCH_EVENTS when set (run by
    shrink_gui): its progress, its Erreurs column and first-error notice, the
    Phases of its Résumé tab. Best effort, never raises."""

    def __init__(self):
        self.path = os.environ.get("CHUNK_BENCH_EVENTS") or None

    def emit(self, kind, **fields):
        if not self.path:
            return
        rec = {"t": round(time.time(), 3), "kind": kind}
        rec.update(fields)
        try:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except (OSError, TypeError, ValueError):
            pass


POOL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class Pool:
    """--pool: the executables shared between the runs given the same id, as
    compile_all.sh's configurations (functions_for_compile.sh, __pool_claim).
    A claim is the directory <pool>/<exe>, made by os.mkdir -- atomic on the
    cluster's shared file systems, NFS and Lustre included --; its owner file
    names the run (host, pid, Slurm job). Without --pool, every claim succeeds."""

    def __init__(self, pool_id, out_base):
        self.id = pool_id
        self.me = "%s.%d%s" % (socket.gethostname().split(".")[0], os.getpid(),
                               ".job" + os.environ["SLURM_JOB_ID"] if os.environ.get("SLURM_JOB_ID") else "")
        self.dir = None
        self.mine, self.others = [], []
        if not pool_id:
            return
        self.dir = os.path.abspath(pool_id) if os.sep in pool_id else os.path.join(out_base, ".pools", pool_id)

    def open(self):
        """Create the pool directory (a pool that cannot be written to would
        read as "every executable taken"), and drop the pools a week old."""
        if not self.dir:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
        except OSError as e:
            sys.exit("--pool %s: cannot create %s (%s)" % (self.id, self.dir, e))
        if not os.access(self.dir, os.W_OK):
            sys.exit("--pool %s: cannot write %s" % (self.id, self.dir))
        parent = os.path.dirname(self.dir)
        if os.path.basename(parent) == ".pools":
            old = time.time() - 7 * 86400
            for d in glob.glob(os.path.join(parent, "*")):
                try:
                    if d != self.dir and os.path.isdir(d) and os.path.getmtime(d) < old:
                        import shutil
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    pass
        print("[pool] %s: executables shared with the other runs of the pool (%s); this run is %s"
              % (self.id, self.dir, self.me), flush=True)

    def claim(self, name):
        """True: this run measures @p name; False: another run of the pool does."""
        if not self.dir:
            return True
        c = os.path.join(self.dir, name)
        try:
            os.mkdir(c)
        except FileExistsError:
            try:
                who = open(os.path.join(c, "owner")).read().strip()
            except OSError:
                who = ""            # not written yet: another run's all the same
            if who == self.me:
                return True
            self.others.append(name)
            print("[pool] %s: taken by %s, skipped here" % (name, who or "another run"), flush=True)
            return False
        with open(os.path.join(c, "owner"), "w") as f:
            f.write(self.me + "\n")
        self.mine.append(name)
        print("[pool] %s: claimed by this run" % name, flush=True)
        return True


def own_out_dir(path):
    """@p path, or path_2, path_3... the first that this run creates: the runs
    of a pool start together, on nodes whose names may not tell them apart
    (and with --out, they are given the same one)."""
    k = 1
    while True:
        cand = path if k == 1 else "%s_%d" % (path, k)
        try:
            os.makedirs(cand)
            return cand
        except FileExistsError:
            k += 1


def fmt_hms(s):
    s = int(s)
    return "%dh%02dm" % (s // 3600, s % 3600 // 60) if s >= 3600 else "%dm%02ds" % (s // 60, s % 60)


# --------------------------------------------------------------------- runs
K_RE = re.compile(rb"^k : (\d+) ", re.M)


def iter_max_of(bench_args):
    """The bench's iteration count: --iter_max N among its arguments, else 2000
    (examples/shrink_bench/bench_args.cpp)."""
    for i, x in enumerate(bench_args):
        if x == "--iter_max" and i + 1 < len(bench_args):
            try:
                return max(1, int(bench_args[i + 1]))
            except ValueError:
                pass
    return 2000


def last_iteration(log_path):
    """The last "k : N" the bench printed in @p log_path (its tail), or None."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            ks = K_RE.findall(f.read())
        return int(ks[-1]) if ks else None
    except OSError:
        return None


RUN_EVENT_S = 30     # a run_progress record every this many seconds (shrink_gui's progress bars)


def run_one(exe, threads, bench_args, a, log_path, ev=None, rep=1):
    # `true`, set by the gcc modules of Grace, names no policy: libomp spreads the
    # threads over the sockets under it (numa_launch.pinned_env). Read as close.
    bind = os.environ.get("OMP_PROC_BIND", "").strip()
    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               OMP_PROC_BIND="close" if bind.lower() in ("", "true") else bind,
               OMP_PLACES=os.environ.get("OMP_PLACES", "cores"),
               # numa_launch.pinned_env: libgomp's default wait policy put the
               # curves down past 128 threads on GH200.
               OMP_WAIT_POLICY=os.environ.get("OMP_WAIT_POLICY", "active"))
    # The std backend (and the TBB bench) read CHUNK_NUM_THREADS before
    # OMP_NUM_THREADS: left in the environment, it would pin every point.
    env.pop("CHUNK_NUM_THREADS", None)
    cmd = numa_prefix(a.numa, threads) + [exe] + bench_args
    # The output goes to the log as it comes (tail -f follows a run), and a
    # long run says every --progress seconds where it is (the bench's last
    # "k : N" iteration): its [n/N] line comes only at its end.
    name = os.path.basename(exe).replace("shrink_bench_", "")
    iters = iter_max_of(bench_args)
    t0 = time.time()
    next_note = a.progress if a.progress > 0 else None
    next_event = RUN_EVENT_S

    def run_event(el, k=None):
        if ev is not None:
            ev.emit("run_progress", phase="speedup", exe=os.path.basename(exe), threads=threads, rep=rep,
                    k=k, iters=iters, elapsed=round(el, 1))
    with open(log_path, "w") as f:
        f.write("# cmd: OMP_NUM_THREADS=%d %s\n" % (threads, " ".join(cmd)))
        f.flush()
        p = subprocess.Popen(cmd, env=env, cwd=a.workdir, stdout=f, stderr=subprocess.STDOUT)
        run_event(0.0)
        rc = None
        while rc is None:
            try:
                rc = p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            except BaseException:      # Ctrl-C, ...: the run does not outlive us
                p.kill()
                p.wait()
                raise
            if rc is not None:
                break
            el = time.time() - t0
            if a.timeout and el > a.timeout:
                p.kill()
                p.wait()
                rc = "timeout"
                continue
            k = None
            if el >= next_event:
                next_event += RUN_EVENT_S
                k = last_iteration(log_path)
                run_event(el, k)
            if next_note is not None and el >= next_note:
                next_note += a.progress
                k = last_iteration(log_path) if k is None else k
                where = ("  k %d/%d (%.0f %%)" % (k, iters, 100.0 * (k + 1) / iters)) if k is not None \
                    else "  (set-up, no iteration yet)"
                print("      ... %4d th  %-28s running for %s%s" % (threads, name, fmt_hms(el), where), flush=True)
        wall = time.time() - t0
        if rc == "timeout":
            f.write("\n[thread_speedup] TIMEOUT after %ss\n" % a.timeout)
        f.write("\n# rc: %s  wall: %.3f s\n" % (rc, wall))
    with open(log_path, errors="replace") as f:
        out = f.read()
    text = ANSI_RE.sub("", out)
    m = COMPUTE_RE.findall(text)
    mem = MEM_RE.findall(text)
    err = [ln.strip() for ln in text.splitlines() if ln.strip().lower().startswith("error")]
    return {"wall_s": wall, "compute_s": float(m[-1]) if m else None,
            "mem_mo": max(float(x) for x in mem) if mem else None, "rc": rc,
            "error": " / ".join(err[:2])}


DEFAULT_ALPHA = 0.7   # time ~ threads^-alpha until the runs say better (ETA only)


def scaling_alpha(points):
    """The exponent alpha of wall ~ threads^-alpha between the fewest and the
    most threads of @p points ({threads: wall}), clamped to [0, 1]; None with
    a single thread count."""
    ts = sorted(points)
    if len(ts) < 2 or points[ts[0]] <= 0 or points[ts[-1]] <= 0:
        return None
    alpha = math.log(points[ts[0]] / points[ts[-1]]) / math.log(float(ts[-1]) / ts[0])
    return min(1.0, max(0.0, alpha))


def eta_seconds(rows, remaining):
    """Seconds left for the @p remaining runs [(threads, exe name)], from the
    wall times of the @p rows done. A run is estimated from its executable's
    run at the nearest thread count, scaled by threads^-alpha (alpha: the
    executable's own scaling so far, else the median of the others', else
    DEFAULT_ALPHA); an executable not run yet, as the median of the others at
    that thread count. The mean of the runs done was far off: the first runs
    are the 1-thread ones, 10 to 300 times the longest of the last ones."""
    by = {}
    for r in rows:
        by.setdefault(r["exe"], {}).setdefault(r["threads"], []).append(r["wall_s"])
    pts = {e: {t: sum(w) / len(w) for t, w in d.items()} for e, d in by.items()}
    alphas = {e: scaling_alpha(p) for e, p in pts.items()}
    known = sorted(x for x in alphas.values() if x is not None)
    alpha_all = known[len(known) // 2] if known else DEFAULT_ALPHA

    def est(e, t):
        p = pts[e]
        if t in p:
            return p[t]
        alpha = alphas[e] if alphas[e] is not None else alpha_all
        t0 = min(p, key=lambda x: abs(math.log(float(x) / t)))
        return p[t0] * (float(t0) / t) ** alpha

    total = 0.0
    for t, e in remaining:
        if e in pts:
            total += est(e, t)
        elif pts:
            v = sorted(est(o, t) for o in pts)
            total += v[len(v) // 2]
    return total


def wall_only(rows, metric):
    """The executables to read on the wall time though @p metric is compute_s:
    one of their points has runs that ended well and none that printed the
    computation time. All their points then: a speedup divides two times of the
    same kind."""
    if metric != "compute_s":
        return set()
    printed = {}
    for r in rows:
        if r["rc"] == 0:
            k = (r["exe"], r["threads"])
            printed[k] = printed.get(k, False) or r["compute_s"] is not None
    return {exe for (exe, _), p in printed.items() if not p}


def summarize(rows, metric, tmin):
    """[(exe, threads, n_ok, best, median, best_wall, best_compute, mem, speedup, efficiency)]"""
    out = []
    on_wall = wall_only(rows, metric)
    by = {}
    for r in rows:
        by.setdefault((r["exe"], r["threads"]), []).append(r)
    base = {}
    for (exe, t) in sorted(by, key=lambda k: (k[0], k[1])):
        ok = [r for r in by[(exe, t)] if r["rc"] == 0]
        key = "wall_s" if exe in on_wall else metric
        vals = [r[key] for r in ok if r[key] is not None]
        best = min(vals) if vals else None
        med = statistics.median(vals) if vals else None
        walls = [r["wall_s"] for r in ok]
        comps = [r["compute_s"] for r in ok if r["compute_s"] is not None]
        mems = [r["mem_mo"] for r in ok if r["mem_mo"] is not None]
        if t == tmin and best:
            base[exe] = best
        sp = base[exe] / best if best and exe in base else None
        eff = sp * tmin / t if sp else None
        out.append([exe, t, len(ok), best, med, min(walls) if walls else None, min(comps) if comps else None,
                    max(mems) if mems else None, sp, eff])
    return out


RESULTS_HEADER = ["target", "exe", "threads", "rep", "wall_s", "compute_s", "mem_mo", "rc"]
SUMMARY_HEADER = ["target", "exe", "threads", "ok_runs", "best_s", "median_s", "best_wall_s",
                  "best_compute_s", "peak_mem_mo", "speedup", "efficiency"]


class whole_file:
    """open(path, "w") for a CSV written whole or not at all: to a file beside it,
    renamed once complete (the job can be killed at any moment)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path + ".tmp", "w", newline="")
        return self.f

    def __exit__(self, exc, *_):
        self.f.close()
        if exc is None:
            os.replace(self.path + ".tmp", self.path)


def write_csvs(outdir, a, rows, summary):
    with whole_file(os.path.join(outdir, "results.csv")) as f:
        w = csv.writer(f)
        w.writerow(RESULTS_HEADER)
        for r in rows:
            w.writerow([a.target, r["exe"], r["threads"], r["rep"], "%.4f" % r["wall_s"],
                        "" if r["compute_s"] is None else "%.4f" % r["compute_s"],
                        "" if r["mem_mo"] is None else "%.1f" % r["mem_mo"], r["rc"]])
    with whole_file(os.path.join(outdir, "summary.csv")) as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_HEADER)
        for row in summary:
            w.writerow([a.target] + [row[0], row[1], row[2]] +
                       ["" if v is None else ("%.4f" % v) for v in row[3:7]] +
                       ["" if row[7] is None else "%.1f" % row[7]] +
                       ["" if v is None else ("%.3f" % v) for v in row[8:]])


OWN_REF = 0     # plots: each curve has its own reference, no thread count is common


def speedup_label(ref):
    """The y axis of a speedup against @p ref threads."""
    return "speedup vs each curve's first point" if ref == OWN_REF else "speedup vs %d thread(s)" % ref


def write_gnuplot(outdir, a, execs, tmin, tmax, host=None, ref=None):
    """plot.gp: speedup and efficiency against threads, one line per exe. The
    title names @p host, this machine by default (--merge: the hosts of the
    runs merged). @p ref: the threads the speedups are against, @p tmin by
    default; OWN_REF draws no ideal speedup."""
    ref = tmin if ref is None else ref
    lines = ['# gnuplot plot.gp  ->  speedup.png (from summary.csv)',
             'set datafile separator ","', 'set terminal pngcairo size 1400,560 font ",11" noenhanced',
             'set output "speedup.png"', 'set multiplot layout 1,2 title "%s -- %s (%s, --multiply %g, %s time)"'
             % (a.target, host or socket.gethostname(), a.mode, a.multiply, a.metric.split("_")[0]),
             'set key top left', 'set grid', 'set logscale x 2', 'set xlabel "threads"',
             'set xrange [%g:%g]' % (tmin / 1.2, tmax * 1.2),
             'set ylabel "%s"' % speedup_label(ref), 'set logscale y 2']
    plots = [] if ref == OWN_REF else ['x/%g title "ideal" with lines dashtype 2 lc rgb "#898781"' % ref]
    for e in execs:
        plots.append("'summary.csv' using (strcol(2) eq \"%s\" ? $3 : NaN):10 title \"%s\" with linespoints pt 7"
                     % (e, e.replace("shrink_bench_", "")))
    lines.append("plot " + ", \\\n     ".join(plots))
    lines += ['unset logscale y', 'set key bottom left', 'set ylabel "efficiency"', 'set yrange [0:1.1]']
    plots = ['1 title "ideal" with lines dashtype 2 lc rgb "#898781"']
    for e in execs:
        plots.append("'summary.csv' using (strcol(2) eq \"%s\" ? $3 : NaN):11 title \"%s\" with linespoints pt 7"
                     % (e, e.replace("shrink_bench_", "")))
    lines.append("plot " + ", \\\n     ".join(plots))
    lines.append("unset multiplot")
    with open(os.path.join(outdir, "plot.gp"), "w") as f:
        f.write("\n".join(lines) + "\n")


def draw_png(outdir, a, summary, tmin, host=None, ref=None):
    """speedup.png with matplotlib, when it is there (False otherwise); its
    title names @p host and its axis @p ref as write_gnuplot's do."""
    ref = tmin if ref is None else ref
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    execs = list(dict.fromkeys(r[0] for r in summary))
    ts = sorted({r[1] for r in summary})
    if ref != OWN_REF:
        ax1.plot(ts, [t / float(ref) for t in ts], "--", color="#898781", label="ideal")
    ax2.axhline(1.0, ls="--", color="#898781", label="ideal")
    for e in execs:
        pts = [(r[1], r[8], r[9]) for r in summary if r[0] == e and r[8]]
        if not pts:
            continue
        lab = e.replace("shrink_bench_", "")
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], "o-", lw=2, ms=6, label=lab)
        ax2.plot([p[0] for p in pts], [p[2] for p in pts], "o-", lw=2, ms=6, label=lab)
    for ax in (ax1, ax2):
        try:
            ax.set_xscale("log", base=2)
        except (TypeError, ValueError):   # matplotlib < 3.3 (ValueError in 2.x)
            ax.set_xscale("log", basex=2)
        ax.set_xticks(ts)
        ax.set_xticklabels([str(t) for t in ts])
        ax.set_xlabel("threads")
        ax.grid(True, alpha=0.3)
    try:                                  # the ideal line stays a straight line
        ax1.set_yscale("log", base=2)
    except (TypeError, ValueError):
        ax1.set_yscale("log", basey=2)
    from matplotlib.ticker import ScalarFormatter
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.legend(loc="upper left")
    ax2.legend(loc="lower left")
    ax1.set_ylabel(speedup_label(ref))
    ax2.set_ylabel("efficiency")
    ax2.set_ylim(0, 1.1)
    fig.suptitle("%s -- %s (%s, --multiply %g, %s time)" % (a.target, host or socket.gethostname(), a.mode,
                                                         a.multiply, a.metric.split("_")[0]))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "speedup.png"), dpi=110)
    plt.close(fig)
    return True


def print_summary(summary):
    """The curve as a table on stdout, at the end of a run (and of --merge)."""
    print("\n%-28s %7s %10s %10s %8s %6s" % ("exe", "threads", "best s", "median s", "speedup", "eff."))
    for row in summary:
        print("%-28s %7d %10s %10s %8s %6s" % (
            row[0].replace("shrink_bench_", ""), row[1],
            "%.3f" % row[3] if row[3] else "-", "%.3f" % row[4] if row[4] else "-",
            "%.2f" % row[8] if row[8] else "-", "%.2f" % row[9] if row[9] else "-"))


# ------------------------------------------------------------------- --merge
# The meta.json keys two runs must share for their speedups to be drawn on one
# chart, with what a difference means. The CPU model stands for the machine:
# the hostnames of the nodes of one partition differ, their CPU does not.
MERGE_CHECKS = [
    ("cpu", "CPU models", "speedups measured on different processors are not comparable"),
    ("arch", "architectures", "speedups measured on different machines are not comparable"),
    ("target", "build targets", "another compiler or backend: the curves do not measure the same code"),
    ("mode", "modes (--mode)", "perf and check do not run the same work"),
    ("multiply", "workloads (--multiply)", "the speedup depends on the size of the problem"),
    ("metric", "metrics (--metric)", "compute and wall time do not time the same thing"),
    ("numa", "NUMA placements (--numa)", "the memory placement changes the scaling"),
    ("bench_args", "executable arguments", "the executables did not run the same work"),
    ("threads", "thread lists", "the plot is fine, but the curves do not share every point"),
]


def merge_parse_args(argv):
    """The arguments of --merge, a mode of its own: none of a measurement's."""
    p = argparse.ArgumentParser(
        prog="thread_speedup.py",
        description="Merge the output directories of several thread_speedup.py runs (the jobs of a "
                    "--pool over several nodes, typically) into one: summary.csv, results.csv, plot.gp, "
                    "speedup.png and meta.json, as one run over all their executables would have "
                    "written them. Nothing is measured.",
        epilog="An executable found in several directories is taken from the first one given (the "
               "order of the command line, as shrink_gui's Graphique tab does for the jobs of a pool), "
               "with a warning on stderr; so is every difference of CPU model, build target, --mode, "
               "--multiply, --metric, --numa, executable arguments or thread list between the runs.")
    p.add_argument("--merge", nargs="+", required=True, metavar="DIR",
                   help="output directories of thread_speedup.py, each holding its summary.csv (and its "
                        "meta.json, results.csv when there)")
    p.add_argument("--out", default=None, metavar="OUTDIR",
                   help="the merged directory, created; refused when it exists and is not empty (default: "
                        "speedup_<target>_merged_<date> next to the first DIR)")
    return p.parse_args(argv)


def read_run_dir(d):
    """{"dir", "summary": [rows as strings], "results": [rows] or None,
    "meta": {}} of the output directory @p d; an error message (str) when its
    summary.csv is missing or not thread_speedup.py's."""
    path = os.path.join(d, "summary.csv")
    if not os.path.isfile(path):
        return "%s: no summary.csv" % d
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != SUMMARY_HEADER:
        return "%s: not the summary.csv of thread_speedup.py (header %s)" % (path, ",".join(rows[0] if rows else []))
    out = {"dir": d, "summary": [r for r in rows[1:] if len(r) == len(SUMMARY_HEADER)], "results": None, "meta": {}}
    rpath = os.path.join(d, "results.csv")
    if os.path.isfile(rpath):
        with open(rpath, newline="") as f:
            res = list(csv.reader(f))
        if res and res[0] == RESULTS_HEADER:
            out["results"] = [r for r in res[1:] if len(r) == len(RESULTS_HEADER)]
    try:
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        out["meta"] = meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        pass
    return out


def summary_rows(rows):
    """summary.csv's rows (strings) as summarize() gives them, for draw_png:
    [exe, threads, n_ok, best, median, best_wall, best_compute, mem, speedup,
    efficiency], the empty cells None."""
    def num(v):
        try:
            return float(v)
        except ValueError:
            return None
    return [[r[1], int(r[2]), int(r[3] or 0)] + [num(v) for v in r[4:]] for r in rows]


def host_label(hosts):
    """The hosts of a merge as the plot title names them: node12+node13
    up to four, else "<n> nodes"."""
    short = list(dict.fromkeys(h.split(".")[0] for h in hosts if h))
    if not short:
        return "merged runs"
    return "+".join(short) if len(short) <= 4 else "%d nodes" % len(short)


def common_reference(rows, warn):
    """(rows, ref): the merged @p rows of summary.csv and the thread count their
    speedups are against. A run's are against its own first thread count: when
    every executable starts at the same one, the rows are returned as they are.
    Otherwise one axis would mix several references, and the speedups and
    efficiencies are recomputed from best_s against the smallest thread count
    that every executable measured; with none, the rows stay as they are and
    ref is OWN_REF."""
    exe, th, best, sp, eff = (SUMMARY_HEADER.index(k) for k in ("exe", "threads", "best_s", "speedup", "efficiency"))
    first, measured = {}, {}
    for r in rows:
        t = int(r[th])
        first[r[exe]] = min(t, first.get(r[exe], t))
        if r[best]:
            measured.setdefault(r[exe], {})[t] = float(r[best])
    if len(set(first.values())) == 1:
        return rows, next(iter(first.values()))
    starts = "the curves do not start at the same thread count (%s)" % ", ".join(
        "%s: %d" % (e, first[e]) for e in sorted(first))
    shared = set.intersection(*(set(m) for m in measured.values())) if measured else set()
    shared = {t for t in shared if all(m[t] > 0 for m in measured.values())}
    if not shared:
        warn(starts + " and share none: each speedup stays against its own curve's first point")
        return rows, OWN_REF
    ref = min(shared)
    warn(starts + ": speedups and efficiencies recomputed against %d thread(s), the first they all measured" % ref)
    out = []
    for r in rows:
        r = list(r)
        if r[best] and float(r[best]) > 0:
            s = measured[r[exe]][ref] / float(r[best])
            r[sp], r[eff] = "%.3f" % s, "%.3f" % (s * ref / int(r[th]))
        else:
            r[sp] = r[eff] = ""
        out.append(r)
    return out, ref


def merge_main(argv):
    """--merge: one output directory out of several runs', with no measurement.
    The speedup of a row is against the same executable at its run's first
    thread count: the rows are copied as they are when that count is the same
    for all, recomputed against a common one otherwise (common_reference()).
    An executable is taken from the first directory holding it;
    plot.gp and speedup.png are written by the functions a run uses, so the
    merged image looks like a run's, its title naming the hosts merged."""
    m = merge_parse_args(argv)
    dirs = [os.path.abspath(os.path.expanduser(d)) for d in m.merge]
    runs, bad = [], []
    for d in dirs:
        r = read_run_dir(d)
        (bad if isinstance(r, str) else runs).append(r)
    if bad:
        sys.exit("--merge: each DIR must be an output directory of thread_speedup.py, holding its "
                 "summary.csv:\n  %s\n(given: %s)" % ("\n  ".join(bad), " ".join(m.merge)))
    if len(set(dirs)) != len(dirs):
        sys.exit("--merge: a directory is given twice")

    def warn(msg):
        print("warning: " + msg, file=sys.stderr, flush=True)

    # The consistency of the runs: warnings, the user knows why they merge.
    for r in runs:
        if not r["meta"]:
            warn("%s: no meta.json, its consistency with the other runs is not checked" % r["dir"])
    for key, what, why_ in MERGE_CHECKS:
        vals = [(r["dir"], r["meta"][key]) for r in runs if key in r["meta"]]
        if len({json.dumps(v, sort_keys=True) for _, v in vals}) > 1:
            warn("different %s -- %s:\n  %s" % (what, why_, "\n  ".join(
                "%s: %s" % (d, " ".join(map(str, v)) if isinstance(v, list) else v) for d, v in vals)))
    targets = list(dict.fromkeys(row[0] for r in runs for row in r["summary"]))
    if len(targets) > 1 and not all("target" in r["meta"] for r in runs):
        warn("different build targets in the summary.csv files: %s" % ", ".join(targets))

    # Each executable from the first directory holding it.
    owner, dup = {}, {}
    for i, r in enumerate(runs):
        for e in dict.fromkeys(row[1] for row in r["summary"]):
            if e in owner:
                dup.setdefault(e, [runs[owner[e]]["dir"]]).append(r["dir"])
            else:
                owner[e] = i
    for e, ds in dup.items():
        warn("%s is in %d directories, kept from the first: %s (left out: %s)"
             % (e, len(ds), ds[0], ", ".join(ds[1:])))
    rows = [row for i, r in enumerate(runs) for row in r["summary"] if owner[row[1]] == i]
    rows.sort(key=lambda row: (row[1], int(row[2])))          # summarize()'s order
    if not rows:
        sys.exit("--merge: the summary.csv files hold no row")
    rows, ref = common_reference(rows, warn)
    results = None
    with_res = [r for r in runs if r["results"] is not None]
    if with_res:
        results = [row for i, r in enumerate(runs) if r["results"] is not None
                   for row in r["results"] if owner.get(row[1]) == i]
        for r in runs:
            if r["results"] is None:
                warn("%s: no results.csv, the merged one lacks its runs" % r["dir"])

    # The plot's settings: the first run's (a difference was warned of above).
    first = next((r["meta"] for r in runs if r["meta"]), {})
    a = argparse.Namespace(target=first.get("target") or targets[0], mode=first.get("mode") or "perf",
                           multiply=float(first.get("multiply") or 1.0), metric=first.get("metric") or "compute_s")
    hosts = [r["meta"].get("host", "") for r in runs]
    label = host_label(hosts)
    ts = sorted({int(row[2]) for row in rows})
    # The executables in the order of the runs' plans (vector first, then the
    # variants, sizes...: meta.json's "execs"), then any other.
    order = list(dict.fromkeys(e for r in runs for e in (r["meta"].get("execs") or {}) if e in owner))
    order += sorted(set(owner) - set(order))

    outdir = os.path.abspath(os.path.expanduser(m.out or os.path.join(
        os.path.dirname(dirs[0]), "speedup_%s_merged_%s" % (a.target, datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))))
    if os.path.isdir(outdir) and os.listdir(outdir):
        sys.exit("--merge: %s exists and is not empty (give another --out)" % outdir)
    os.makedirs(outdir, exist_ok=True)
    with whole_file(os.path.join(outdir, "summary.csv")) as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_HEADER)
        w.writerows(rows)
    if results is not None:
        with whole_file(os.path.join(outdir, "results.csv")) as f:
            w = csv.writer(f)
            w.writerow(RESULTS_HEADER)
            w.writerows(results)
    execs = {}
    for r in runs:
        for e, path in (r["meta"].get("execs") or {}).items():
            if owner.get(e) is not None and runs[owner[e]] is r:
                execs[e] = path
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({"command": " ".join(shlex.quote(x) for x in [sys.executable] + sys.argv),
                   "host": label, "hosts": hosts, "cpu": first.get("cpu"), "arch": first.get("arch"),
                   "target": a.target, "mode": a.mode, "multiply": a.multiply, "metric": a.metric,
                   "numa": first.get("numa"), "bench_args": first.get("bench_args"), "reps": first.get("reps"),
                   "threads": ts, "speedup_ref": ref or None, "execs": execs,
                   "merge": [{"dir": r["dir"], "host": r["meta"].get("host"), "cpu": r["meta"].get("cpu"),
                              "command": r["meta"].get("command"), "slurm_job": r["meta"].get("slurm_job"),
                              "pool": r["meta"].get("pool"), "date": r["meta"].get("date"),
                              "execs": [e for e in order if runs[owner[e]] is r]} for r in runs],
                   "date": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=1)
    summary = summary_rows(rows)
    write_gnuplot(outdir, a, order, ts[0], ts[-1], host=label, ref=ref)
    png = draw_png(outdir, a, summary, ts[0], host=label, ref=ref)
    print("merged %d run(s) (%s): %d executable(s), threads %s" % (len(runs), label, len(owner), ts))
    print_summary(summary)
    print("\n%s/summary.csv (the merged curve), %splot.gp%s, meta.json"
          % (outdir, "results.csv, " if results is not None else "",
             ", speedup.png" if png else " (gnuplot plot.gp -> speedup.png)"))
    return 0


# --------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="OpenMP speedup curves of shrink_bench executables on one build target "
                    "(CSV + gnuplot script + PNG when matplotlib is there).",
        epilog="Everything after -- goes to the executables (e.g. -- --iter_max 500). "
               "thread_speedup.py --merge DIR [DIR ...] [--out OUTDIR] measures nothing: it merges the "
               "output directories of several runs (the jobs of a --pool) into one, plot and image "
               "included (thread_speedup.py --merge DIR --help).")
    p.add_argument("--target", required=True,
                   help="build target (compile_all.sh config): omp-llvm, omp-gnu, omp-oneapi... "
                        "or cmake-build-omp-llvm")
    p.add_argument("--exec", dest="execs", nargs="+", metavar="EXE",
                   help="executables, space- or comma-separated: full name (shrink_bench_omp_zero_any_dyn), "
                        "base@size (zero_any@dyn), vector (shrink_bench_<backend>_vector_perf), a glob "
                        "pattern (shrink_bench_*_zero_any_*), or a path")
    p.add_argument("--all-exec", action="store_true",
                   help="every executable the target has here: vector, then zero / zero_or_value / "
                        "zero_any in each size, then their TBB bench (shrink_bench_tbb_*, when the build has "
                        "it; with --int64, its int64 twins too) (with --exec: added to them)")
    p.add_argument("--size", type=lambda v: [x for x in v.split(",") if x], default=None,
                   metavar="dyn,1024,...", help="--all-exec: these sizes only (default: %s)" % ",".join(SIZES))
    p.add_argument("--int64", action="store_true",
                   help="the 64-bit declinations (shrink_bench_<backend>_*_int64_*), needed past INT_MAX "
                        "elements (--multiply 2 and up): for --all-exec, and for the --exec short names "
                        "(zero_any@dyn -> zero_any_int64@dyn, vector -> vector_int64_perf); perf mode only")
    p.add_argument("--mode", choices=["perf", "check"], default="perf",
                   help="perf (default): the measurement. check: the correctness mode, run in the target's "
                        "oracle directory, --multiply 1 (see --oracle-dir)")
    p.add_argument("--oracle-dir", default=None,
                   help="--mode check: the directory holding the target's data_array* reference (default "
                        "$CCCWORKDIR/bench_results/<arch>/oracle/cmake-build-<target>)")
    p.add_argument("--min-threads", type=int, required=True, help="first thread count (speedup reference)")
    p.add_argument("--max-threads", type=int, required=True, help="last thread count")
    p.add_argument("--threads", type=int, nargs="+",
                   help="explicit thread counts (kept between min and max); default: the powers of "
                        "two between min and max, plus min and max")
    p.add_argument("--multiply", type=float, default=1.0, help="--multiply of the workload (default 1)")
    p.add_argument("--reps", type=int, default=3, help="runs per point, the best kept (default 3)")
    p.add_argument("--metric", choices=["compute", "wall"], default="compute",
                   help="time of a point: shrink_bench's 'Elapsed time computation' (default) or the "
                        "process wall time")
    p.add_argument("--numa", choices=["off", "auto"], default="off",
                   help="auto: numactl --interleave over the nodes a run spans (numa_launch.py); "
                        "off (default): first touch, as the scalability guard")
    p.add_argument("--timeout", type=float, default=0, help="seconds per run, 0 = none (default)")
    p.add_argument("--progress", type=float, default=300, metavar="S",
                   help="every S seconds of a run, a line saying how long it has run and its bench "
                        "iteration (default 300, 0 = none); the run's log fills as it goes (tail -f)")
    p.add_argument("--build-root", default=None,
                   help="holds cmake-build-<target>/ (default $CHUNK_BUILD_ROOT, "
                        "$CCCWORKDIR/shrink-array when it exists, the repository)")
    p.add_argument("--out", default=None, help="output directory (default <CCC work or ~>/thread_speedup/speedup_<target>_<host>_<date>)")
    p.add_argument("--pool", default=None, metavar="ID",
                   help="share the executables with the other runs given the same ID (one batch job per node, "
                        "as compile_all.sh --pool): each measures those it claims first; ID: a name, or a "
                        "directory shared by the nodes (default <out base>/.pools/ID)")
    p.add_argument("--allow-oversubscribe", action="store_true",
                   help="keep the thread counts above the usable cores (dropped by default)")
    p.add_argument("--dry-run", action="store_true", help="print the runs and exit")
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    a = p.parse_args(argv)
    a.extra = extra
    a.metric = a.metric + "_s"
    a.execs = [x for e in a.execs or [] for x in e.split(",") if x]
    if not a.execs and not a.all_exec:
        p.error("give --exec EXE [EXE ...] and/or --all-exec")
    if a.mode == "check":
        if a.multiply != 1.0:
            p.error("--mode check: the oracle was generated at the default size, --multiply must stay 1")
        if a.int64:
            p.error("--int64: perf mode only (the int64 binaries have no check reference)")
    bad = [x for x in a.size or [] if x not in SIZES]
    if bad:
        p.error("--size: %s (valid: %s)" % (", ".join(bad), ", ".join(SIZES)))
    if a.min_threads < 1 or a.max_threads < a.min_threads:
        p.error("need 1 <= --min-threads <= --max-threads")
    if a.reps < 1:
        p.error("--reps must be >= 1")
    if a.multiply <= 0:
        p.error("--multiply must be > 0")
    if a.pool is not None and os.sep not in a.pool and not POOL_ID_RE.match(a.pool):
        p.error("--pool %s: a name of letters, digits, '.', '_', '-', or a directory" % a.pool)
    return a


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(x == "--merge" or x.startswith("--merge=") for x in argv):
        return merge_main(argv)
    a = parse_args(argv)
    root = build_root(a.build_root)
    target = a.target[len("cmake-build-"):] if a.target.startswith("cmake-build-") else a.target
    a.target = target
    execs, missing = [], []
    for spec in a.execs or []:
        if any(c in spec for c in "*?[") and os.sep not in spec:
            hits = glob_execs(root, target, spec)
            execs += [h for h in hits if h[0] not in dict(execs)]
            if not hits:
                missing.append(spec)
            continue
        if os.sep not in spec and not spec.startswith("shrink_bench_"):
            spec = check_variant_label(spec, "--exec")    # chunk2a@dyn: refused
            if a.int64:
                spec = int64_spec(spec)                   # zero_any@dyn -> zero_any_int64@dyn
        name = exe_name(spec, a.mode)
        exe = find_exe(root, target, name)
        (execs.append((os.path.basename(exe), exe)) if exe else missing.append(shown_name(name)))
    if a.int64:
        narrow = [n for n, _ in execs if "int64" not in n]
        if narrow:
            print("warning: --int64, but these are not int64 executables (full name or glob, taken as "
                  "given): %s" % ", ".join(narrow), file=sys.stderr)
    if a.all_exec:
        found = all_execs(root, target, a)
        if not found:
            sys.exit("--all-exec: no shrink_bench executable for %s (%s) under %s/cmake-build-%s"
                     % (target, platform.machine(), root, target))
        execs += [e for e in found if e[0] not in dict(execs)]
    if missing:
        sys.exit("not found for %s (%s) in %s/cmake-build-%s/*%s/%s:\n  %s"
                 % (target, platform.machine(), root, target, platform.machine(), EXE_SUBPATH,
                    "\n  ".join(missing)))
    ts = thread_counts(a)
    cores = usable_cores()
    if not a.allow_oversubscribe:
        over = [t for t in ts if t > cores]
        ts = [t for t in ts if t <= cores]
        if over:
            print("note: %d usable cores here: %s thread(s) dropped (--allow-oversubscribe keeps them)"
                  % (cores, over))
    if not ts or ts[0] != a.min_threads:
        sys.exit("--min-threads %d cannot run here (%d usable cores)" % (a.min_threads, cores))
    if a.mode == "perf":
        bench_args = ["--mode", "perf", "--no_io", "--multiply", "%g" % a.multiply] + a.extra
        a.workdir = None
    else:
        # The check mode reads the oracle in its cwd, at its default size.
        bench_args = ["--mode", "check"] + a.extra
        a.workdir = os.path.abspath(os.path.expanduser(a.oracle_dir or default_oracle_dir(target)))
        if not os.path.isfile(os.path.join(a.workdir, ORACLE_MARKER)):
            sys.exit("--mode check: no complete oracle in %s (%s missing): generate it with "
                     "bench_and_test.py --configs cmake-build-%s (or --regen-ref), or give --oracle-dir"
                     % (a.workdir, ORACLE_MARKER, target))
    host = socket.gethostname().split(".")[0]
    outdir = os.path.abspath(a.out or os.path.join(
        default_out_base(), "speedup_%s_%s_%s" % (target, host, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))))
    pool = Pool(a.pool, os.path.dirname(outdir) if a.out else default_out_base())
    plan = [(r, t, name, exe) for r in range(1, a.reps + 1) for t in ts for name, exe in execs]
    print("%s on %s (%s, %d usable cores): %d run(s) -- threads %s, %s"
          % (target, host, cpu_model(), cores, len(plan), ts, " ".join(n for n, _ in execs)))
    print("args: " + " ".join(shlex.quote(x) for x in bench_args) + ("   numactl: auto" if a.numa == "auto" else ""))
    if a.dry_run:
        if pool.dir:
            print("[pool] %s: --dry-run, nothing claimed (every run is printed)" % pool.id)
        for r, t, name, exe in plan:
            print("rep %d  %4d threads  %s" % (r, t, exe))
        return 0
    if pool.dir:
        pool.open()
        outdir = own_out_dir(outdir)
        # The executables one after the other, each claimed when the run
        # reaches it: a plan made up front would claim them all at once.
        plan = None
    logs = os.path.join(outdir, "logs")
    os.makedirs(logs, exist_ok=True)
    print("📁 Outputs in %s" % outdir, flush=True)       # what shrink_gui reads (out_re)
    ev = Events()
    per_exe = a.reps * len(ts)
    total = len(execs) * per_exe
    ev.emit("start", total_runs=total, target=target, execs=[n for n, _ in execs], threads=ts)
    ev.emit("phase_start", phase="speedup")
    errors_log = os.path.join(outdir, "errors.log")
    open(errors_log, "w").close()
    if a.workdir is None:
        a.workdir = outdir      # the binaries write memory_mo.txt and friends in their cwd
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({"command": " ".join(shlex.quote(x) for x in [sys.executable] + sys.argv),
                   "host": socket.gethostname(), "cpu": cpu_model(), "arch": platform.machine(),
                   "usable_cores": cores, "target": target, "build_root": root,
                   "execs": dict(execs), "threads": ts, "reps": a.reps, "multiply": a.multiply,
                   "bench_args": bench_args, "mode": a.mode, "cwd": a.workdir, "metric": a.metric,
                   "numa": a.numa,
                   "slurm_job": os.environ.get("SLURM_JOB_ID"),
                   **({"pool": a.pool, "pool_dir": pool.dir} if pool.dir else {}),
                   "date": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=1)
    rows, t_start, n_fail = [], time.time(), 0
    interrupted = False
    # What is left to run, for the ETA: every planned run not done, less the
    # executables another run of the pool took.
    todo = [(r, t, name) for r in range(1, a.reps + 1) for t in ts for name, _ in execs]
    taken_elsewhere = set()

    def runs():
        """(rep, threads, name, exe) in order; with --pool, an executable's
        runs once this run has claimed it (the total drops by the others')."""
        nonlocal total
        if plan is not None:
            yield from plan
            return
        for name, exe in execs:
            if not pool.claim(name):
                total -= per_exe
                taken_elsewhere.add(name)
                continue
            for r in range(1, a.reps + 1):
                for t in ts:
                    yield (r, t, name, exe)
        if pool.others:
            ev.emit("progress", phase="speedup", done=len(rows), total=total)

    try:
        for i, (rep, t, name, exe) in enumerate(runs(), 1):
            log = os.path.join(logs, "%s__omp%d__r%d.log" % (name, t, rep))
            r = run_one(exe, t, bench_args, a, log, ev=ev, rep=rep)
            r.update(exe=name, threads=t, rep=rep)
            rows.append(r)
            todo.remove((rep, t, name))
            eta = eta_seconds(rows, [(tt, n) for _, tt, n in todo if n not in taken_elsewhere])
            tm = r["compute_s"] if a.metric == "compute_s" and r["compute_s"] is not None else r["wall_s"]
            status = ("%8.3f s" % tm) if r["rc"] == 0 else "FAIL rc=%s %s" % (r["rc"], why(r["rc"]) if isinstance(r["rc"], int) else "")
            if r["rc"] != 0:
                n_fail += 1
                if r["error"]:
                    status += "  -- " + r["error"][:200]
                head = "RUN_FAIL: %s @ %dth rep=%d rc=%s %s" % (name, t, rep, r["rc"],
                                                               why(r["rc"]) if isinstance(r["rc"], int) else "")
                with open(errors_log, "a") as f:
                    f.write(head.rstrip() + "\n" + ("  " + r["error"] + "\n" if r["error"] else "")
                            + "  full output: %s\n" % log)
                ev.emit("error", phase="speedup", error_kind="RUN_FAIL", summary=head.rstrip()[:300])
            ev.emit("progress", phase="speedup", done=i, total=total, eta_s=round(eta, 1))
            print("[%d/%d] rep %d %4d th  %-28s %s%s   ETA %s (%d s)"
                  % (i, total, rep, t, name.replace("shrink_bench_", ""), status,
                     "  %.0f Mo" % r["mem_mo"] if r["mem_mo"] else "", fmt_hms(eta), eta), flush=True)
            write_csvs(outdir, a, rows, summarize(rows, a.metric, ts[0]))   # usable even if stopped
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: the CSVs hold the runs done so far")
    ev.emit("phase_end", phase="speedup", status="interrupted" if interrupted else ("errors" if n_fail else "ok"),
            errors=n_fail, seconds=round(time.time() - t_start, 1))
    ev.emit("end", errors=n_fail, interrupted=interrupted, minutes=round((time.time() - t_start) / 60, 2))
    summary = summarize(rows, a.metric, ts[0])
    write_csvs(outdir, a, rows, summary)
    if pool.dir:
        execs = [e for e in execs if e[0] in pool.mine]
        print("[pool] %d executable(s) measured by this run, %d by the other runs of pool %s"
              % (len(pool.mine), len(pool.others), pool.id))
    write_gnuplot(outdir, a, [n for n, _ in execs], ts[0], ts[-1])
    png = draw_png(outdir, a, summary, ts[0])
    print_summary(summary)
    for name in sorted(wall_only(rows, a.metric)):
        print("note: %s: a point printed no computation time, its whole curve is on the wall time" % name)
    print("\n%s/summary.csv (the curve), results.csv (every run), plot.gp%s, logs/"
          % (outdir, ", speedup.png" if png else " (gnuplot plot.gp -> speedup.png)"))
    if n_fail:
        print("%d run(s) failed: see logs/ (their points are left out)" % n_fail)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
