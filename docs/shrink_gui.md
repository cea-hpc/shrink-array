# shrink_gui: submit and follow the runs on the cluster

> French version: [shrink_gui_fr.md](shrink_gui_fr.md).

> November 2026, `shrink_gui` 0.19 (prototype). A window on the laptop to submit
> `compile_all.sh`, `bench_and_test.py`, `multi_launch_stress.py` and `thread_speedup.py` on the cluster, or to
> run them on the laptop itself (§3, "This machine"), follow
> their log, read their summary and fetch their results. The code is described in the
> docstring of `python/shrink_gui/__init__.py`.

***

## 1. How it works

Everything goes through `ssh <cluster>`, and therefore through the master connection (ControlMaster) you
open yourself: the interface never handles a password. Nothing is installed on the cluster.
Each call sends a small Python program (`remote_helper.py`, Python 3.6 compatible) on ssh's
standard input, run by the login node's `python3`.

A **run** is a directory on the cluster, `<runs directory>/<id>/`:

| file | contents |
|---|---|
| `meta.json` | what was asked: program, partition, command, mode, commit |
| `run.sh` | what runs on the compute node: repository, `site_env.sh`, command |
| `job.sh` | the batch script given to `ccc_msub` (`#MSUB` directives) |
| `launch.sh` | detached mode: `ccc_mprun <options> bash run.sh` |
| `node.sh` | one job of N nodes: what `run.sh` starts on each node, in its `n<K>/` directory (§3) |
| `out.log` | everything the job printed |
| `jobid` | (`ccc_msub`) the batch id, for `squeue` and `ccc_mdel` |
| `submit.log` | (`ccc_msub`) the submission command (`$ ccc_msub job.sh`) and what the batch system answered |
| `start_time` | when the run started on the node (seconds since the epoch), for the Duration column |
| `exit_code` | written when the command returns |
| `stopped` | written when the run is stopped ("Stop", or the batch system's SIGTERM) |
| `events.jsonl` | (`bench_and_test.py`) structured progress: phases, k/N |

## 2. Requirements and start

- On the laptop: Python 3.9 or later and **PySide6** 6.2 or later: `pip install ".[gui]"` from the
  repository root (`pyproject.toml` declares the tools' dependencies; it installs no module, the GUI
  still runs from `python/`).
- On the cluster: Python 3.6 or later, the shrink-array repository cloned, and the site's
  submit command for the batch mode (`ccc_msub` on inti; see §6).
- An ssh master connection, opened once per session:

```sh
ssh -fNM inti          # the host name of ~/.ssh/config, with ControlMaster/ControlPath
```

Then, on the laptop:

```sh
cd shrink-array/python && python3 -m shrink_gui     # or, from the root: python3 python/shrink_gui
```

At startup the interface checks the connection. The top line shows the node, its Python
version, and the commit of the cluster's repository, compared with your local clone's if you
gave one ("Local repository"). Without a master connection it shows the `ssh -fNM` command to
run.

Then, every 30 s, it checks that the cluster still answers (master connection, then an
`ssh <cluster> true` limited to 20 s). When the connection is lost, a window says so (once),
and so does the system tray; run `ssh -fNM` again: when the connection is back, the full check
runs again by itself.

## 3. The window

### Where and how

| field | role |
|---|---|
| Partition | `gh200-bxi` (ARM, 288 cores) or `milan-bxi` (x86, 64 cores), then the other partitions `ccc_mpinfo` lists at the connection check (below); also sets the architecture of the defaults |
| Submission | `ccc_msub` (batch, the default) or `ccc_mprun` detached from the login node |
| Max time (-T) | accepts `2 d`, `1 h 30`, `90 min`, `1-00:00:00` |
| QoS (-Q) | "auto" picks the QoS from the duration, according to the limits `ccc_mqinfo` reports |
| Memory per core | `-M`, in MB: all the node's by default (the `MpC` of `ccc_mpinfo`, else the site file's `mem_per_core`), as the scheduler alone may give much less (1,600 of 3,027 MB on `gh200-bxi`); per partition, remembered once changed; 0 for the scheduler's. A `-M` written in the directives wins |
| Nodes | in batch mode: the number of nodes that share the work, as one job of N nodes or N one-node jobs (below) |
| Start | after a `compile_all.sh` run that has not finished yet (Slurm dependency `afterok`/`afterany`), and/or not before a given time |
| Builds up to date | before the command, `ninja -n` on the builds used: refuse (code 96), warn, or skip. "Nettoyer les builds…" beside it: §5 |
| Directives, Launcher (job) | the `#MSUB` lines and the launcher on the node; per partition, remembered |
| Repository (inti), Runs (inti) | the shrink-array repository and the runs directory, on the cluster |
| Git (inti) | branch, commit, local changes, ahead of or behind the upstream; `git pull` and `git pull --rebase` buttons (§5) |
| Results (local), Local repository | where "Fetch" copies on the laptop; your local clone, to compare the commits |

### What

The program to run, and its options **read from the script itself** on the cluster ("Read
options"): the Python scripts' `argparse`, `compile_all.sh`'s `usage()`. An option added to a
script therefore appears in the form without touching the interface. The options are in
alphabetical order (dashes and case aside), after the positional arguments, kept in the
script's order. Changed options are in
bold; an option left at its default is not put on the command line. "Save as defaults"
replaces this program's defaults on this architecture. "Command" shows exactly what will run.

Under the extra arguments, the **environment** field takes variables to export before the
command, on the node: `NAME=value` words separated by spaces (`NAME="a b"` for a value with
spaces). For instance `CHUNK_LLVM_ROOT=~/llvm-22` for `compile_all.sh`, or a run-time switch of
the library for a bench. They are exported before `scripts/site_env.sh`, which may read them,
and again after it: the run's value wins over the site's. A leading `~/` is the home directory
of the machine the run is on; nothing else of a value is expanded. The field is kept per
program, written to `meta.json` and taken back by "Reuse its options"; "Command" shows the
variables before the command, and the run's log has them (`[gui] env: ...`). A word that is not
`NAME=value`, or a name the run's script uses for itself (`RUN_DIR`, `PY`...), blocks the
submission.

When the window is not tall enough for the two groups (a laptop screen), they scroll together;
"Submit" stays below them, always in view.

Before submitting an argparse script, the window has the script itself check the command on
the cluster: its module-level `parse_args(argv)` function when it has one (`thread_speedup.py`:
its own checks included, without running `main`), otherwise its `parse_args()` call. An unknown
option, an invalid value or a failed check of the script blocks the submission, with the reason in the status
bar, instead of a job that stops immediately on a usage error. `"validate": False` in `PROGRAMS`
turns this check off for a program.

`compile_all.sh` only runs as a batch job, never on the login node. Its `--target` and
`--exec` fields have a "Choose…" button listing the configurations and executables found on
the cluster.

**Compiling on several nodes.** With "Nodes" N > 1 and "N jobs of one node", "Submit" creates N batch jobs, one node
each, with the same directives and the same command plus ``--pool=<the submission's id>``.
They appear in the table as `compile_all.sh [k/N]`, runs `<id>-n1` to `<id>-nN`. Each job walks
the configurations in the usual order and builds a configuration only if it is the first to
claim it (an atomic `mkdir` in `$CHUNK_BUILD_ROOT/.pools/<id>/`); it skips those another job
claimed. The load balances itself: a job claims its next configuration once its node has a build slot
for the one before (one claimed ahead at most), however much the builds cost, and nothing needs to
know beforehand which configurations this architecture builds. A job that starts once the others have claimed
everything ends immediately, with code 0. Each log ends with
`[POOL] n configuration(s) built by this run, m by the other runs of pool <id>`.
"Start: after" then offers the submission as one entry, "after `<id>` (N nodes)": the job waits
for all N (`--dependency=afterok:j1:…:jN`). "Reuse its options" makes a new pool: the form's
values never include the `--pool` the window added. The field is hidden in detached
mode. `--pool` can also be given by hand, to a
`compile_all.sh` run from a shell (`--help`).

**One job of N nodes.** The default beside "Nodes" is "one job of N nodes": a single
submission whose directives ask N nodes and N tasks (`-N N -n N`, `-c` kept: a node's cores per
task). `run.sh` prints its banner and makes the build check once, on the job's first node, then
starts `node.sh` on every node through the partition's launcher or, without one, the site's
`[batch] step` command (`ccc_mprun` on inti, `srun` by default), made `-N N -n N -c <cores>`.
Node K (the task's rank + 1) works in `<id>/n<K>`: its own `out.log` (node 1's is also in the
run's log), `events.jsonl`, kept copies and `exit_code`; the scripts name it `n<K>` from
`CHUNK_BENCH_KEEP_DIR`. The run (`compile_all.sh [×N]`) fails when a node fails; its Summary,
Chart, Errors and Errors column gather its nodes as for N jobs. On inti a user's jobs beyond
24 h (`xlong`) share 128 cores: N one-node jobs then run one after another (the QoS line says
so) and a job of N nodes must fit `normal` (24 h at most), its QoS checked on N × a node's cores.
Changing "Nodes" from N1 to N2 multiplies the duration by N1 / N2 (rounded up to the quarter
hour, 30 min at least) until the duration is typed by hand.

`thread_speedup.py` (thread speedup curves of shrink_bench executables on one target, regardless of what
runs the threads -- OpenMP, the std::thread backend or TBB; formerly `omp_speedup.py`: `--target`,
`--exec` or `--all-exec`, `--min-threads`, `--max-threads`, `--multiply`) likewise runs as a
batch job only, with the same "Choose…" buttons. Its progress and errors are shown as
`bench_and_test.py`'s are; the Summary gives its `summary.csv`, and the Chart its curves
(speedup with the ideal line, efficiency or time; colour = the variant, shape = the size, a
dash-dot line = the TBB bench, which `--all-exec` includes too when the build has it).
"Compare with" overlays another run (another compiler, another commit) and gives the B / A
ratio. Its outputs go to `$CCCWORKDIR/thread_speedup/` (else `~/thread_speedup/`); the runs
recorded under the old name are read as its own.

**Speedup curves on several nodes.** "Nodes" N > 1 works for `thread_speedup.py` as for
`compile_all.sh`: N one-node jobs, `thread_speedup.py [k/N]`, the same command plus
`--pool=<id>`. The jobs share the executable list: each walks it in order and measures an
executable only if it is the first to claim it (an atomic `mkdir` in
`$CCCWORKDIR/thread_speedup/.pools/<id>/`), with its repetitions interleaved over the thread
counts. Each job writes its own output directory (`speedup_<target>_<host>_<date>`, plus `_2`,
`_3`… when two jobs start in the same second on hosts of the same name), and its log ends with
`[pool] n executable(s) measured by this run, m by the other runs of pool <id>`. The Chart and
the Summary of any of the N jobs gather them all, one set of curves ("2 of 2 nodes" in the
note); "Compare with" offers another submission over several nodes as one entry and never the
submission itself. The speedup of an executable is measured on one node only, so the N nodes
must be of the same kind (one partition). `--pool` can be given by hand too (`--help`).

**The other two programs on several nodes.** "Nodes" N > 1 works for them too. The jobs of
`multi_launch_stress.py` share the `--runs`: each claims the next free run index, and the first
failure stops them all. Those of `bench_and_test.py` share, within each phase, the configurations:
each one is done by the first job that claims it, and its oracle is generated once, the other jobs
waiting for it. Each job writes to a directory of its own (`bench_results/<arch>/pool_<id>/n<K>` for
`bench_and_test.py`, `oracle/` staying shared). The Summary, Chart and Errors of any of the N jobs
gather them all.

**One image of the N nodes.** Each job's `speedup.png` shows only the executables it measured.
The Chart's "Save image…" button (on each of its pages, enabled when a chart is drawn) writes
the chart exactly as shown -- the N jobs' curves gathered, the filters and the compared run
included -- as PNG, or as SVG (vector) when the name ends in `.svg` and PySide6 has QtSvg; the
name proposed is the submission's (`<pool>_<target>_speedup.png`), the dialog reopens in the
directory of the last image saved, and the status bar gives the path written. On the cluster,
`thread_speedup.py --merge DIR [DIR ...] --out OUTDIR` measures nothing and merges the jobs'
output directories (each prints `<outdir>/summary.csv ...` at its end) into one, as one run
over all the executables would have written it: `summary.csv`, `results.csv`, `meta.json`
(the directories merged, with their host, CPU and command), and `plot.gp` and `speedup.png`
drawn by the functions a run uses, the title naming the hosts (`node12+node13+node14`,
"`<n>` nodes" past four). The speedups are copied, not recomputed (each is against its own
run's first thread count); an executable found in several directories is taken from the first
one given, as the Chart does, with a warning, and so is any difference of CPU model, target,
`--mode`, `--multiply`, `--metric`, `--numa`, executable arguments or thread list.

### The runs

The table lists the runs in the runs directory, refreshed every 15 s: program, partition,
commit, job, status, progress (k/N and time left when the program reports them), errors (live
for `bench_and_test.py`, failed runs for `multi_launch_stress.py`), duration (since the start on
the node, updated every second while the run is in progress, then its total once it is over; the tooltip gives the
start, the end and the max time asked), last line of the log. A
notification announces when a run ends, and the first error of a running one.

Under the table, two bars show the progress of the selected run: the whole run and, for
`thread_speedup.py`, the bench iteration of the executable being measured. They are hidden when the
run gives no progress.

Several runs can be selected at once: Ctrl / Shift + click, Ctrl+A, or the "Selection" button
(all, finished runs, failed runs, none). "Stop" then stops all the active ones, "Delete"
deletes all the finished ones after a single confirmation (in one call on the cluster; the
active ones are left alone), "Fetch results" copies them one after the other. With "also the
outputs", the outputs that are not a run's own (no directory announced in its log, or a shared
directory a newer run rewrote) are kept and its run directory is deleted anyway; the status
bar's tooltip says which and why. The same goes for a single run. The log and the
tabs follow the current row.

| tab | contents |
|---|---|
| Log | the selected run's log, followed live; search with Ctrl+F. At submission, before the job's own log exists, the run directory, the program's command line and the submission command (`cd <run> && ccc_msub job.sh`, with the batch system's answer) |
| Summary | `multi_launch_stress.py`: per build (runs, failures, times); `bench_and_test.py`: its phases (duration, errors) or its `bench_summary.csv` |
| Chart | `multi_launch_stress.py`: each run's time against the thread count, filtered by build and variant; "Compare with" overlays another run. `bench_and_test.py`: its `bench_summary.csv`, one line per variant against the thread count for one config (time, peak memory or speedup); "Compare with" overlays another run of the same architecture, dashed, and gives the B / A ratio (geometric mean over the common points, and the worst point) |
| Errors | the error log read in the output directory: `bench_errors.log` for `bench_and_test.py` (one entry per failure, as soon as it happens), the failed runs' `error_*.txt` for `multi_launch_stress.py`; the tab turns red when there are errors. For `bench_and_test.py`, the list on the left gives each failure (`failed_cases.jsonl`); a click shows its complete output (`run_logs/`). "Rerun failures…" submits a `--rerun-failed --rerun-repeat N` run of the run shown, same partition and options, with its logs kept separately in `run_logs/rerun-<date>` |

| button | effect |
|---|---|
| Stop | `ccc_mdel` of the job, or stops `ccc_mprun` in detached mode; refused for a run that has ended (its PID or job id is no longer its own) |
| Fetch results | copies to "Results (local)" the run directory and the program's summary files (CSV, log, errors; never the `output_*`) |
| Reuse its options | puts the run's program, partition and options back in the form |
| Delete | deletes the run directory (finished runs only: the cluster side checks it again, and a run whose state cannot be known from here -- started from another login node, no `squeue` -- asks for a second confirmation); optionally also the outputs that are this run's own (in a shared output directory, `bench_results/<arch>`: the files it wrote between its submission and its end, never those of older or later runs, nor `oracle/`; a directory of its own goes whole only when no other run writes in it or below it), and the local copy |

### This machine

The "this machine" box beside the host field sends the runs to the machine the window runs
on instead of the cluster: no ssh and no job scheduler. The helper runs through `bash -c`
here (from Windows, through `wsl.exe`: in WSL), and the run goes in the background. It does
not depend on the window: closing it leaves the run going, as a batch job would.

- **Partition**: a single one, "this machine", with the architecture, core count and memory
  the connection check found. Its defaults are its own (`ARCH_DEFAULTS[(program, "local")]`).
  The QoS and directive fields belong to the scheduler, so they are hidden.
- **Submission**: "in the background on this machine". `launch.sh` runs `run.sh`, under
  `timeout` when a maximum duration is set (exit code 124 once it is exceeded).
- **Launcher**: a prefix of `run.sh`, remembered. By default, where `systemd-run --user` works,
  `systemd-run --user --scope -q -p MemoryMax=90% -p MemorySwapMax=0`: a run past 90% of the RAM
  is killed on its own instead of bringing WSL down (empty where systemd-run does not work, and
  as it was saved for a machine whose launcher was saved before 0.18). A fixed cap also works:
  `-p MemoryMax=16G`.
- **Repository, Runs**: kept separate from the cluster's (by default `~/shrink-array` and
  `~/shrink_runs` of this machine); switching back and forth keeps both.
- **Start, Builds up to date, Stop, Fetch, Delete**: as on the cluster. "Start: after" waits
  for a `compile_all.sh` run of this machine; "Stop" ends the run's process group.
- `compile_all.sh` runs here too: it is refused only from the cluster's login node.

## 4. Examples

**Build, then test once the build has succeeded.** Program `compile_all.sh`, mode `ccc_msub`,
"Submit". Then program `bench_and_test.py`, "Start: after" that build run, "if it succeeds",
"Submit". The second job waits for the first in the Slurm queue; if the first fails, the
second stays pending and the interface says so.

**Build on three nodes, then test.** Program `compile_all.sh`, mode `ccc_msub`, "Nodes" 3,
"Submit": three jobs share the configurations. Then `bench_and_test.py`, "Start: after"
the submission ("after `<id>` (3 nodes)"), "if it succeeds", "Submit": the bench starts when
the three jobs have ended without a failure.

**A stress campaign on x86.** Partition `milan-bxi`, program `multi_launch_stress.py`,
"Architecture defaults" (8 to 64 threads, the builds of `build_x86_64.txt`), "Submit". The
Chart tab fills in as the runs come in.

**Build and test on the laptop.** Tick "this machine", program `compile_all.sh` with its
`--target`, "Submit"; then `bench_and_test.py`, "Start: after" that run, "Submit". With a
launcher `systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0`, a run that
needs more memory is killed on its own.

The equivalent command lines, without the interface, are in
[example_bench_test.txt](example_bench_test.txt) and
[example_multi_launch_stress.txt](example_multi_launch_stress.txt).

## 5. Updating the cluster's repository

The "Git (inti)" row is filled at every connection check, then every two minutes, after a
`git fetch` on the cluster: a `git pull` made elsewhere (in a terminal) shows there too. The
button that reloads the branches does it at once.

- `git pull` and `git pull --rebase` run with no prompt (a password request would hang the
  ssh call), within a 5-minute limit.
- The interface asks first, and warns when runs are still active: a build or a bench in
  progress could read sources changed under it.
- A conflict **cancels** the operation (`git merge --abort` or `git rebase --abort`): the
  repository stays as it was, and a window shows git's output.
- When the commit changed, the connection is checked again and the script options read again.

### Cleaning the builds

Once `compile_all.sh` is done, a build directory still holds what only the build itself needed:
the object files (about half of a build's size: 172 MiB of `.o` against 124 MiB of executables
in a `zero_any` build with its validations), their dependency files, the precompiled headers,
the static libraries. "Nettoyer les builds…", beside "Builds up to date", lists every
configured build of the build root (`<build root>/cmake-build-<name>/<arch>`, every
architecture) with what cleaning it would free, its total size and its last clean; the builds
with something to free are checked.

- **Removed**: `*.o`, `*.obj`, `*.o.d`, `*.gch`, `*.pch`, `*.a`.
- **Kept**: the executables, the shared libraries (an executable may load one through its
  RPATH), `build.ninja`, `CMakeCache.txt`, `.ninja_log`, `.ninja_deps`, the generated sources
  (`Unity/`, the build stamp). The build stays a build: the next `compile_all.sh` recompiles
  everything and relinks, with no new configuration.
- The interface asks first, and warns when a `compile_all.sh` run is still active: cleaning a
  build it compiles makes it fail.
- **"Builds up to date" after a clean.** `ninja -n` would rebuild every missing object: every
  cleaned build would be stale. So the clean first runs the same `ninja -n` and writes its
  verdict to `.shrink_gui_cleaned` in the build directory. Until the next build (a
  `.ninja_log` newer than that file), the check of `run.sh` judges a cleaned build by its
  sources: up to date if it was when cleaned and no C/C++ source or header, `CMakeLists.txt`
  or `*.cmake` / `*.in` file of the repository (`CMAKE_HOME_DIRECTORY`) is newer than the
  file; otherwise not up to date, with the reason ("cleaned, chunk/foo.h changed since").
  A clean without `ninja` on the login node, or of a build with no executable, records "not
  checked": the build counts as stale until its next compilation.
- After a partial rebuild (one `--target`), the builds of the other targets have no objects
  any more and the mark is gone: the check sees them stale. Rebuild them, or set the check to
  "warn".

## 6. Adapting it to a site

What depends on the site is in a TOML file, the first one found among:

1. the file named by the `SHRINK_GUI_SITE` environment variable;
2. `~/.config/shrink_gui/site.toml` (`$XDG_CONFIG_HOME/shrink_gui/site.toml`);
3. `python/shrink_gui/sites/cea_inti.toml`, CEA's inti, the default.

To create one, copy an example to `~/.config/shrink_gui/site.toml` and edit it:
`sites/cea_inti.toml` (`ccc_msub`, `#MSUB`, `ccc_mprun`; every key commented) or
`sites/slurm_example.toml` (plain Slurm: `sbatch`, `#SBATCH`, `scancel`, no detached mode).

| table | contents |
|---|---|
| `[site]` | the name shown in the interface, the ssh host, repository, runs directory, build root, partition at start |
| `[batch]` | the scheduler: mode label, submit, cancel and QoS commands, the job-id pattern, the directive prefix and the templates of its lines (name, time, output, error, QoS, Slurm start conditions) |
| `[detached]` | the detached mode's command and its time, QoS and memory options; left out when the site has none |
| `[qos]` | the QoS limits used until the connection check reads them |
| `[partitions.<name>]` | label, architecture, directives, launcher, detached options, memory per core (`mem_per_core`, MB) |
| `[discovered]` | the templates of the partitions `[batch] partition_info` lists (`ccc_mpinfo`, ``sinfo -o '%P %c %D %a'``) that `[partitions]` does not describe: directives, launcher and detached options with `{name}` and `{cores}` (the cores of one node), a pattern on the name for the ARM ones (`arm`, the others are x86) and one for those not to offer (`skip`) |
| `[defaults."<program>".<arch>]` | the option defaults per program and architecture (`{build_root}` is the site's) |

The partitions the machine lists are read at each connection check and remembered for the next
start; a partition both in the table and in `[partitions]` keeps the site file's entry. What the
window will read can be checked on the cluster, from the repository's `python/` directory:
`ccc_mpinfo | python3 -m shrink_gui.partitions`.

A file that cannot be used (syntax, unknown or missing key, unknown template field) stops the
window with a message naming the file and the key. The file is read with `tomllib`
(Python 3.11+), `tomli` if installed, else a small built-in reader of the subset the examples use.

The batch jobs are Slurm's underneath: the interface follows them with `squeue`, and the start
conditions are Slurm options (`--dependency`, `--begin`).

What depends on the repository stays in `python/shrink_gui/config.py`:

| name | contents |
|---|---|
| `PROGRAMS` | the programs: script, working directory, how options are read, progress and output patterns |
| `PRESETS["local"]`, `LOCAL_DEFAULTS` | this machine: its "partition", repository and runs directory |
| `LOCAL_SHELL` | how the helper runs on this machine (`bash -c`, or `wsl.exe -e bash -c` on Windows) |
| `SHRINK_GUI_SSH` (environment variable) | the ssh binary to use (default `ssh`) |

What you type in the window is remembered from one session to the next (QSettings). The
language is chosen at the top right (French or English).

## 7. Tests

```sh
pip install ".[test]"   # pytest and PySide6, from the repository root
cd python && python3 -m pytest shrink_gui/tests -q
```

The CI runs them at the versions `.github/python-tests-requirements.txt` pins
(`pip install --require-hashes -r .github/python-tests-requirements.txt`). The tests run without a display (`QT_QPA_PLATFORM=offscreen`) against a fake local cluster:
fake `ssh`, `ccc_msub`, `squeue`, `ccc_mdel`, `ccc_mprun`, `ccc_mqinfo` and `ccc_mpinfo` (`tests/fakes`), with
the inti site file regardless of what `~/.config` holds; `test_site.py` also runs a plain Slurm site
(fake `sbatch` and `scancel`).
They are skipped when PySide6 is not installed.

## 8. Limits

- A prototype, written for the TGCC machines; another site needs to write its own site file (§6). The
  scheduler must be Slurm underneath (`squeue`, `--dependency`, `--begin`).
- One connection at a time. The interface does not open the master connection itself.
- Several nodes (§3): the build directory `$CHUNK_BUILD_ROOT` (`compile_all.sh`,
  `multi_launch_stress.py`), the output directory of `bench_and_test.py` and
  `$CCCWORKDIR/thread_speedup/` (`thread_speedup.py`) must be on a file system that all the
  nodes share (the claims are directories there). Every job asks for the same time
  (-T) as a single job would. A job that fails lets the others go on, except with
  `multi_launch_stress.py` (§3); its configurations (its
  executables) are not taken back by them.
- This machine from Windows (`wsl.exe`) is not covered by the tests (they run on Linux).
  WSL may stop a distribution once none of its windows is left open: keep one open while a
  run is in progress.
