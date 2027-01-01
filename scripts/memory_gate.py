#!/usr/bin/env python3
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""Admission of a run's compilers by the memory that is really free.

  memory_gate.py --id ID --root PID --history FILE [--reserve MB] [--interval S]
                 [--pool FIFO --size N --most M]
  memory_gate.py --check      exit status 0 if it can work here (Linux's /proc)

compile_all.sh starts one per run when the memory, not the cores, is what
limits it (functions_for_compile.sh, "Memory gate"). A fixed budget per
compiler has to be the worst case, 6 GB for an ASan job, while most files peak
at 1 to 3 GB: five compilers on 24 cores with 27 GB free. Here every compiler
takes one token of the jobserver, whatever its budget, and this script decides
which of those that ninja started may run:

  - a new compiler runs if the memory holds its expected peak, on top of what
    the admitted ones still have to grow to theirs and of a reserve; else it is
    stopped (SIGSTOP) at once, at about 100 MB, and continued (SIGCONT)
    when there is room, oldest first. One compiler always runs;
  - the expected peak is the one measured when that object was last compiled
    (FILE), else the largest one known for that object in a build of the same
    compiler, build type and sanitizer, else for the same file of the other
    variants of its target (operators_validation_zero_256 for
    operators_validation_pattern_256), else the budget of the build:
    CHUNK_MEM_PER_JOB_MB, _SANITIZER, _TSAN. So an unknown file costs its
    worst case, and the measures take over as the files get compiled;
  - the pool starts with the N tokens of the budget; a token is added, up to M
    (the cores), each time they are all taken and no compiler waits, and those
    left in the pool are taken out again while several wait. A waiting compiler
    is memory too;
  - CHUNK_MEM_GATE_GROWTH=<10..100> (percent, 100 by default) is the share of
    what the compilers are still expected to grow that is held for them: they
    do not all reach their peak at once. Under 100 the default reserve is a
    tenth of the memory, at most 64 GB, so that the next rule has room to act;
  - if the free memory falls under half the reserve all the same, the youngest
    compilers are stopped one after the other, so that the oldest can end.

The memory of a compiler is the kernel's rss count (/proc/<pid>/stat), except
with pages larger than 4 KB (AArch64, 64 KB): that count leaves out what each
core has not reported yet, up to 2 x cores pages per core, and gave 234 GB for
212 compilers that held 395 on a GH200 node. There smaps_rollup, which counts
the pages, corrects it (RSS_EXACT, once per RSS_REFRESH_S), and the peaks are
kept under names of their own ("aarch64:<build>"): those measured before, or on
another architecture, are not for them.

A compiler belongs to the run if CHUNK_MEM_GATE_ID is ID in its environment
(inherited through cmake, ninja and ccache, and kept when a build is handed
over to another process). The compilers of other runs count for what they
still have to grow, and are never touched.

Nothing stays stopped behind it: every compiler is continued when it ends, on
TERM, or when the process --root is gone. Its state is in /proc: started again
after a crash, it finds the stopped compilers there.
"""

import argparse
import fcntl
import json
import os
import re
import signal
import sys
import tempfile
import termios
import time

PAGE_MB = os.sysconf("SC_PAGE_SIZE") / 1048576.0
TICKS = os.sysconf("SC_CLK_TCK")

# cc1plus, cc1, lto1: gcc. The clang family compiles in its driver process or
# in a -cc1 child of it. nvc++ runs cpp1 and cpp2.
GCC = ("cc1plus", "cc1", "lto1")
CLANG = re.compile(r"^(clang|icpx|icx|dpcpp|armclang)")
NVHPC = ("cpp1", "cpp2")

RSS_EXACT = PAGE_MB > 4096 / 1048576.0   # the rss count is off by up to 2 x cores pages per core
RSS_REFRESH_S = 1.0      # reading smaps_rollup walks the page tables of the compiler
PEAKS_OF = os.uname().machine + ":" if RSS_EXACT else ""   # before the build, in the peaks' names

PREPROCESS_MB = 300      # a -E of ccache
FLOOR_MB = 400
KNOWN = (1.10, 128)      # on a peak measured for this very object
RELATED = (1.25, 256)    # on one measured in a build of the same class
SIBLING = (1.40, 256)    # on one measured for another variant of the target
VARIANT = re.compile(r"(_(std|omp|serial|tbb))?_(zero_or_value|zero_any|zero|pattern|vector)(_(dyn|\d+))?(?=\.dir/)")
SETTLED_S = 2            # the driver of an interrupted compiler has removed its object by then
PENDING_S = 300          # a compiler that ended without an object in this time: failed


def read(path):
    """The bytes of a /proc file, b"" once the process is gone."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return b""


def parse_stat(raw):
    """(state, start ticks, rss in MB) of a /proc/<pid>/stat, or None."""
    end = raw.rfind(b")")
    if end < 0:
        return None
    f = raw[end + 2:].split()
    if len(f) < 22:
        return None
    return f[0].decode(), int(f[19]), int(f[21]) * PAGE_MB


def exact_rss_mb(pid):
    """The memory of a process by its pages (smaps_rollup), None if unreadable."""
    m = re.search(rb"^Rss:\s+(\d+) kB", read("/proc/" + pid + "/smaps_rollup"), re.M)
    return int(m.group(1)) / 1024.0 if m else None


def object_of(args):
    """The object file of a compiler's command line, relative as given; "" if
    the command says none, None for a preprocessing."""
    if "-E" in args:
        return None
    if "-dumpdir" in args and "-dumpbase" in args:
        base = args[args.index("-dumpbase") + 1]
        if "-dumpbase-ext" in args:
            ext = args[args.index("-dumpbase-ext") + 1]
            if ext and base.endswith(ext):
                base = base[:-len(ext)]
        return args[args.index("-dumpdir") + 1] + base + ".o"
    if "-o" in args[:-1]:
        out = args[args.index("-o") + 1]
        if out.endswith(".o"):
            return out
    return ""


def build_of(cwd):
    """The configuration a build directory belongs to ("omp-gnu-debug"), after
    PEAKS_OF."""
    for part in cwd.split("/"):
        if part.startswith("cmake-build-"):
            return PEAKS_OF + part[len("cmake-build-"):]
    return PEAKS_OF + cwd


def class_of(build):
    """What the peak of an object depends on most: compiler, type, sanitizer
    (and what PEAKS_OF tells apart)."""
    machine, colon, name = build.rpartition(":")
    words = name.split("-")
    family = next((w for w in words if w in ("gnu", "llvm", "oneapi", "nvhpc", "aocc", "acfl")), "?")
    kind = "debug" if "debug" in words else "relwithdebinfo" if "relwithdebinfo" in words else "release"
    sanitizer = words[words.index("sanitizer") - 1] if "sanitizer" in words[1:] else ""
    return machine + colon + family, kind, sanitizer


def mem_available_mb():
    """What the run may still use: MemAvailable, or less under a cgroup limit
    (a batch allocation), page cache that can be dropped counted as free."""
    best = None
    m = re.search(rb"^MemAvailable:\s+(\d+)", read("/proc/meminfo"), re.M)
    if m:
        best = int(m.group(1)) / 1024.0
    for line in read("/proc/self/cgroup").decode(errors="replace").splitlines():
        number, controllers, path = line.split(":", 2)
        if number == "0" and os.path.exists("/sys/fs/cgroup/cgroup.controllers"):
            base, names = "/sys/fs/cgroup", ("memory.max", "memory.current", b"inactive_file")
        elif "memory" in controllers.split(","):
            base = "/sys/fs/cgroup/memory"
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes", b"total_inactive_file")
        else:
            continue
        directory = base + path.rstrip("/")
        while directory.startswith(base):
            limit = read(directory + "/" + names[0]).strip()
            if limit.isdigit() and int(limit) < 1 << 60:
                used = int(read(directory + "/" + names[1]).strip() or 0)
                m = re.search(rb"^" + names[2] + rb" (\d+)", read(directory + "/memory.stat"), re.M)
                room = (int(limit) - used + (int(m.group(1)) if m else 0)) / 1048576.0
                best = room if best is None else min(best, room)
            directory = directory.rpartition("/")[0]
    return best


class History:
    """The peaks measured, "<build>|<object>" -> MB, in a JSON file that
    several runs may update: the file is read again before it is replaced."""

    def __init__(self, path):
        self.path = path
        self.fresh = {}
        self.peaks = self._load()
        self.related = {}
        for key, mb in self.peaks.items():
            self._relate(key, mb)

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            return {k: round(float(v)) for k, v in data.items() if "|" in k}
        except (OSError, ValueError, AttributeError, TypeError):
            return {}

    def _relate(self, key, mb):
        build, _, obj = key.partition("|")
        for name in {obj, VARIANT.sub("_*", obj)}:
            related = (class_of(build), name)
            self.related[related] = max(mb, self.related.get(related, 0))

    def expected(self, build, obj, budget):
        """MB to count for <obj>: never more than measured, padded; <budget>
        when nothing is known."""
        mb, pad = self.peaks.get(build + "|" + obj), KNOWN
        if mb is None:
            mb, pad = self.related.get((class_of(build), obj)), RELATED
        if mb is None:
            mb, pad = self.related.get((class_of(build), VARIANT.sub("_*", obj))), SIBLING
        if mb is None:
            return float(budget)
        return max(mb * pad[0] + pad[1], FLOOR_MB)

    def learn(self, build, obj, mb):
        key = build + "|" + obj
        self.peaks[key] = self.fresh[key] = round(mb)
        self._relate(key, mb)

    def save(self):
        if not self.fresh:
            return
        merged = self._load()
        merged.update(self.fresh)
        try:
            fd, tmp = tempfile.mkstemp(prefix=".compile_peaks.", dir=os.path.dirname(self.path) or ".")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(merged, f, indent=0, sort_keys=True)
            os.replace(tmp, self.path)
            self.fresh = {}
        except OSError:
            pass             # a full or read-only disk: the next run starts from the budgets


def growth(job):
    """MB a compiler is still expected to take; one past its expected peak
    may go on a little."""
    if job["rss"] > job["expected"]:
        return 0.1 * job["rss"]
    return job["expected"] - job["rss"]


def decide(jobs, available, reserve, brake=False, share=1.0):
    """Which compilers change state: (pids to continue or let run, pids to stop).

    jobs: dicts with pid, start, rss, expected, admitted. Those not admitted
    run only when they fit, oldest first, and the first that does not fit holds
    the ones behind it, so that a large file is not passed over for ever. With
    <brake> none starts, and the youngest admitted one stops."""
    admitted = [j for j in jobs if j["admitted"]]
    waiting = sorted((j for j in jobs if not j["admitted"]), key=lambda j: (j["start"], j["pid"]))
    if brake and len(admitted) > 1:
        youngest = max(admitted, key=lambda j: (j["start"], j["pid"]))
        return [], [youngest["pid"]] + [j["pid"] for j in waiting]
    room = available - reserve - share * sum(growth(j) for j in admitted)
    run = []
    for j in waiting:
        need = share * growth(j)
        if need > room and (admitted or run):
            break
        room -= need
        run.append(j["pid"])
    return run, [j["pid"] for j in waiting if j["pid"] not in run]


def growth_share(value):
    """CHUNK_MEM_GATE_GROWTH as a factor: 1 when unset or not 10..100."""
    if value.isdigit() and 10 <= int(value) <= 100:
        return int(value) / 100.0
    if value:
        print("[MEM] CHUNK_MEM_GATE_GROWTH=%s ignored: expected 10..100 (percent)" % value, flush=True)
    return 1.0


def default_reserve(total_mb, share):
    """MB left free without --reserve: 5 % of the memory, between 1 and 8 GB;
    a tenth, up to 64 GB, when less than the whole growth is held."""
    if share < 1:
        return min(max(total_mb // 10, 1024), 65536)
    return min(max(total_mb // 20, 1024), 8192)


class Pool:
    """The run's jobserver, a FIFO with a byte per token. <size> is what it was
    filled with; what was added since is also in <fifo>.added, for a gate
    started again."""

    def __init__(self, fifo, size, most):
        self.fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        self.state = fifo + ".added"
        added = read(self.state).strip()
        self.added = int(added) if added.isdigit() else 0
        self.room = most - size
        self.next = 0.0

    def _note(self, added):
        self.added = added
        with open(self.state, "w") as f:
            f.write(str(added))

    def left(self):
        return int.from_bytes(fcntl.ioctl(self.fd, termios.FIONREAD, b"\0" * 4), sys.byteorder)

    def adjust(self, waiting):
        """One token at a time: ninja looks at the pool when a job ends only,
        and what it starts takes a moment to show."""
        if waiting == 0 and self.added < self.room and time.time() >= self.next and self.left() == 0:
            os.write(self.fd, b"+")
            self._note(self.added + 1)
            self.next = time.time() + 0.3
        elif waiting >= 3 and self.added > 0:
            try:
                os.read(self.fd, 1)
                self._note(self.added - 1)
            except BlockingIOError:
                pass


class Gate:
    def __init__(self, ident, history, reserve, pool=None, share=1.0):
        self.share = share
        self.pool = pool
        self.ident = ident
        self.history = history
        self.reserve = reserve
        self.budget = {
            "": self._mb("CHUNK_MEM_PER_JOB_MB", 3072),
            "san": self._mb("CHUNK_MEM_PER_JOB_MB_SANITIZER", 6144),
            "thread": self._mb("CHUNK_MEM_PER_JOB_MB_TSAN", 4608),
        }
        self.seen = {}       # pid -> the CHUNK_MEM_GATE_ID it runs under, "other" without one
        self.uid = os.getuid()
        self.jobs = {}       # (pid, start) -> job
        self.ended = {}      # (build, object path) -> [peak, first start (epoch), end]
        self.first = True
        self.most = 0
        self.lowest = None
        self.learned = 0
        self.brake_at = 0.0
        self.boot = time.time() - float(read("/proc/uptime").split()[0])

    @staticmethod
    def _mb(name, default):
        value = os.environ.get(name, "")
        return int(value) if value.isdigit() and int(value) > 0 else default

    def budget_of(self, build):
        sanitizer = class_of(build)[2]
        return self.budget["thread" if sanitizer == "thread" else "san" if sanitizer else ""]

    @staticmethod
    def is_compiler(comm, args):
        if comm in GCC or comm in NVHPC:
            return True
        return bool(CLANG.match(comm)) and ("-c" in args or "-cc1" in args)

    def scan(self):
        """Update self.jobs from /proc."""
        alive = set()
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
        for pid in pids:
            known = self.seen.get(pid)
            if known is None:
                try:
                    if os.stat("/proc/" + pid).st_uid != self.uid:
                        known = self.seen[pid] = "other"
                except OSError:
                    continue
            if known == "other":
                continue
            raw = read("/proc/" + pid + "/stat")
            stat = parse_stat(raw)
            if stat is None:
                continue
            state, start, rss = stat
            if state in "ZX":
                continue
            if known is None:
                env = read("/proc/" + pid + "/environ")
                m = re.search(rb"(?:^|\0)CHUNK_MEM_GATE_ID=([^\0]*)", env)
                if env and not m:
                    self.seen[pid] = "other"
                    continue
                if not m:
                    continue     # in the middle of its exec
                known = self.seen[pid] = m.group(1).decode(errors="replace")
            key = (pid, start)
            job = self.jobs.get(key)
            if job is None:
                comm = raw[raw.find(b"(") + 1:raw.rfind(b")")].decode(errors="replace")
                if comm not in GCC and comm not in NVHPC and not CLANG.match(comm):
                    continue     # looked at again: a fork that has not run its program yet
                args = read("/proc/" + pid + "/cmdline").decode(errors="replace").split("\0")
                if not self.is_compiler(comm, args):
                    continue
                job = self.new_job(pid, start, args, known)
                if job is None:
                    continue
                self.jobs[key] = job
            job["rss"] = self.corrected(pid, job, rss) if RSS_EXACT else rss
            job["peak"] = max(job["peak"], job["rss"])
            job["stopped"] = state in "Tt"
            alive.add(key)
        present = set(pids)
        self.seen = {p: v for p, v in self.seen.items() if p in present}
        for key in [k for k in self.jobs if k not in alive]:
            self.end(self.jobs.pop(key))

    @staticmethod
    def corrected(pid, job, rss):
        """The rss count plus what it left out when the pages were last counted."""
        now = time.monotonic()
        if now >= job.get("recount", 0.0):
            exact = exact_rss_mb(pid)
            if exact is not None:
                job["missing"] = max(exact - rss, 0.0)
            job["recount"] = now + RSS_REFRESH_S
        return rss + job.get("missing", 0.0)

    def new_job(self, pid, start, args, owner):
        try:
            cwd = os.readlink("/proc/" + pid + "/cwd")
        except OSError:
            return None
        build = build_of(cwd)
        obj = object_of(args)
        if obj is None:
            expected = PREPROCESS_MB
        else:
            expected = self.history.expected(build, obj, self.budget_of(build))
        return {"pid": int(pid), "start": start, "rss": 0.0, "peak": 0.0, "expected": expected, "build": build,
                "object": obj, "path": os.path.join(cwd, obj) if obj else "", "mine": owner == self.ident,
                "admitted": False, "stopped": False}

    def end(self, job):
        """A compiler is gone: its peak is kept once its object is there (an
        interrupted or failed one has none, and peaked too low)."""
        if not job["mine"] or not job["object"]:
            return
        key = (job["build"], job["object"], job["path"])
        began = self.boot + job["start"] / float(TICKS)
        peak, first, _ = self.ended.get(key, [0.0, began, 0.0])
        self.ended[key] = [max(peak, job["peak"]), min(first, began), time.time()]

    def collect(self):
        running = {(j["build"], j["object"], j["path"]) for j in self.jobs.values()}
        for key in [k for k in self.ended if k not in running]:
            peak, first, ended = self.ended[key]
            if time.time() < ended + SETTLED_S:
                continue
            try:
                st = os.stat(key[2])
                done = st.st_size > 0 and st.st_mtime >= first - 1
            except OSError:
                done = False
            if done:
                if peak > 0:
                    self.history.learn(key[0], key[1], peak)
                    self.learned += 1
                del self.ended[key]
            elif time.time() > ended + PENDING_S:
                del self.ended[key]

    @staticmethod
    def send(job, sig):
        """Signal a compiler if its pid is still that process."""
        stat = parse_stat(read("/proc/%d/stat" % job["pid"]))
        if stat and stat[1] == job["start"]:
            try:
                os.kill(job["pid"], sig)
            except OSError:
                pass

    def step(self):
        self.scan()
        self.collect()
        available = mem_available_mb()
        if self.first:
            # Started again after a crash: what runs had been admitted.
            for j in self.jobs.values():
                j["admitted"] = not j["stopped"]
            self.first = False
        for j in self.jobs.values():
            if not j["mine"]:
                j["admitted"] = not j["stopped"]
        foreign = [j for j in self.jobs.values() if not j["mine"] and j["admitted"]]
        mine = [j for j in self.jobs.values() if j["mine"]]
        room = available - sum(growth(j) for j in foreign)
        # One stop per second: it takes that long to show in the free memory.
        brake = available < self.reserve / 2 and time.time() >= self.brake_at
        run, stop = decide(mine, room, self.reserve, brake, self.share)
        if brake:
            self.brake_at = time.time() + 1
        by_pid = {j["pid"]: j for j in mine}
        for pid in run:
            j = by_pid[pid]
            j["admitted"] = True
        # Every admitted compiler seen stopped, not only those of <run>: the SIGSTOP of an
        # earlier step takes effect once a compiler in the middle of its exec (a slow file
        # system) gets there, which can be after it was admitted.
        for j in mine:
            if j["admitted"] and j["stopped"] and j["pid"] not in stop:
                self.send(j, signal.SIGCONT)
        for pid in stop:
            j = by_pid[pid]
            j["admitted"] = False
            if not j["stopped"]:
                self.send(j, signal.SIGSTOP)
        if self.pool:
            self.pool.adjust(len(stop))
        self.most = max(self.most, sum(1 for j in mine if j["admitted"]))
        self.lowest = available if self.lowest is None else min(self.lowest, available)

    def release(self):
        """Continue every compiler of the run."""
        self.scan()
        for j in self.jobs.values():
            if j["mine"]:
                self.send(j, signal.SIGCONT)
        self.collect()
        self.history.save()

    def summary(self):
        return ("[MEM] up to %d compiler(s) at once, %.1f GB free at the lowest, %d peak(s) measured"
                % (self.most, (self.lowest or 0) / 1024.0, self.learned))


def main():
    ap = argparse.ArgumentParser(description="Admit a run's compilers by the free memory.")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--id", default="")
    ap.add_argument("--root", type=int, default=0)
    ap.add_argument("--history", default="")
    ap.add_argument("--reserve", type=int, default=0)
    ap.add_argument("--pool", default="")
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--most", type=int, default=0)
    ap.add_argument("--interval", type=float, default=0.1)
    a = ap.parse_args()
    if a.check:
        return 0 if mem_available_mb() and parse_stat(read("/proc/self/stat")) and read("/proc/self/environ") else 1
    if not (a.id and a.root and a.history):
        ap.error("--id, --root and --history are required")
    share = growth_share(os.environ.get("CHUNK_MEM_GATE_GROWTH", ""))
    reserve = a.reserve
    if reserve <= 0:
        m = re.search(rb"^MemTotal:\s+(\d+)", read("/proc/meminfo"), re.M)
        reserve = default_reserve(int(m.group(1)) // 1024 if m else 40960, share)
    if share < 1:
        print("[MEM] %d %% of the expected growth held (CHUNK_MEM_GATE_GROWTH), %.0f GB reserved"
              % (round(share * 100), reserve / 1024.0), flush=True)

    ending = []
    signal.signal(signal.SIGTERM, lambda *_: ending.append(1))
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # ^C is for the builds; compile_all.sh ends us
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    gate = Gate(a.id, History(a.history), reserve, Pool(a.pool, a.size, a.most) if a.pool else None,
                share)
    saved = time.time()
    try:
        while not ending and os.path.exists("/proc/%d" % a.root):
            gate.step()
            if time.time() - saved > 60:
                gate.history.save()
                saved = time.time()
            time.sleep(a.interval)
    finally:
        gate.release()
    print(gate.summary(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
