# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""The live progress line and bar shared by every phase."""
import collections
import time

from . import events
from .builds import short_config_label
from .term import _hms, dim, green


# Fixed field widths so every progress line aligns regardless of config/variant
# name length. CONFIG_W fits the longest short label
# ("llvm-have-aggressive-compression" = 31) with one space of slack, so nothing
# is truncated (the old [:30] chopped the trailing 'n' off "...compression").
CONFIG_W = 32
VARIANT_W = 23  # longest label is "tbb_zero_or_value@1024" (23): no variant is truncated

# Fixed-width column widths for the live progress line, shared by every phase
# (CHECK / SAN / PERF / STL) so their columns line up vertically. Any phase that
# doesn't use a column passes None and gets a blank of the right width.
TH_W  = 5   # "  8th"
RUN_W = 11  # "Run:  1/16 "


def _prog(phase, color_fn, cfg, var="", *, th=None, run=None, reps=None, extra=""):
    """Format one live progress line with fixed columns:

        HH:MM:SS PHASE  config......... | variant....... |   Nth | Run:  r/reps | extra

    The phase label is padded to width BEFORE colouring, so ANSI escape codes
    never enter the width computation (which would break alignment). Columns the
    phase doesn't use (th / run) are blanked to their fixed width.
    """
    th_s  = f"{th:>3}th" if th is not None else " " * TH_W
    run_s = (f"Run:{run:3}/{reps:<3}" if (run is not None and reps is not None)
             else " " * RUN_W)
    return (f"{dim(_hms())} "
            f"{color_fn(f'{phase:<5}')} "
            f"{short_config_label(cfg)[:CONFIG_W]:<{CONFIG_W}} | "
            f"{var[:VARIANT_W]:<{VARIANT_W}} | "
            f"{th_s} | {run_s} | {extra}")


def get_progress_bar(current, total, width=20):
    if total <= 0:
        return f"|{'-' * width}| n/a"
    percent = float(current) / total
    done = int(width * percent)
    bar = green("█" * done) + dim("-" * (width - done))
    return f"|{bar}| {percent:5.1%}"


class RunCounter:
    """Runs done so far out of the campaign's total: the progress bar and the
    ETA of the check, STL, sanitizer and perf phases."""

    # The recent pace eta_s() also reads (seconds), as shrink_gui's
    # remote_helper.eta_from_progress.
    RECENT_S = 900

    def __init__(self, total):
        self._idx = 0
        self.total = total
        self.start = time.time()
        self._marks = collections.deque()  # (time, idx) of the last RECENT_S seconds

    def eta_s(self):
        """Seconds left: the larger of the whole run's mean pace and the last
        RECENT_S seconds' one, applied to the runs left. The mean alone said
        "1.2 min" at 99 % of a campaign whose last runs (serial perf, 90-300 s
        each) took an hour: thousands of runs of seconds before them."""
        done, left = self._idx, self.total - self._idx
        if done <= 0 or left <= 0:
            return 0.0
        now = time.time()
        eta = (now - self.start) / done * left
        if self._marks:
            t0, i0 = self._marks[0]
            if done > i0 and now > t0:
                eta = max(eta, (now - t0) / (done - i0) * left)
        return eta

    # The phases count with `counter.idx += 1`: the setter is where every run
    # done is seen, so it reports to events.jsonl (throttled there).
    @property
    def idx(self):
        return self._idx

    @idx.setter
    def idx(self, value):
        self._idx = value
        now = time.time()
        self._marks.append((now, value))
        while self._marks and self._marks[0][0] < now - self.RECENT_S:
            self._marks.popleft()
        events.progress(value, self.total)

    def skip(self, n):
        """--pool: @p n runs of the total left to another job (a unit it
        claimed). Taken off the total rather than counted as done: the bar
        and the ETA are this job's own, and it ends at 100%."""
        if n > 0:
            self.total = max(self._idx, self.total - n)
            events.progress(self._idx, self.total)
