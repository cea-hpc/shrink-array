#!/bin/bash
# Copyright 2024-2026 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0

# BUILD_FLAGS stays empty: the per-build job count comes from
# CMAKE_BUILD_PARALLEL_LEVEL, derived in functions_for_compile.sh. Forcing
# "-- -j 8" here would override it ("ninja-build -j 32 -j 8": ninja keeps the
# last one) and pin every build at 8 jobs whatever the node.
BUILD_FLAGS=""

# NOTE: CMAKE_BUILD_PARALLEL_LEVEL is no longer hard-coded here. It is derived
# in functions_for_compile.sh from the core count divided by CHUNK_MAX_JOBS,
# so the cores are SHARED between the concurrent builds instead of being
# multiplied by them. Set it in the environment to override.

# Site layer: paths, compilers, Environment Modules or not (site_env.sh).
source "$(dirname "${BASH_SOURCE[0]}")/site_env.sh"

# ── --tmp[=DIR]: sources and build trees on a node-local disk ────────────────
# On a node whose sources sit on NFS and build trees on Lustre, the compilers
# wait on the file systems (GH200: CPU 38 % busy and 59 % idle, 65 compilers
# waiting for pages in folio_wait_bit_common), while /tmp is a tmpfs of 239 GB. --tmp copies the sources (the tracked files and the untracked,
# not ignored ones, as they are in the working tree, mtimes kept) to
# DIR/src, builds in DIR/build, without ccache (see --no-ccache), then copies
# the logs back to the usual $CHUNK_BUILD_ROOT/logs. DIR: ${TMPDIR:-/tmp}/
# shrink-array-$USER by default; a later --tmp run in the same DIR rebuilds
# only what changed. DIR must belong to the user and not be writable by others.
# The trees stay in DIR (a tmpfs takes memory: remove DIR
# when done). A full run needs about 170 GB on x86 (CHUNK_TMP_MIN_GB, default
# 200: less free in DIR is refused, 0 skips the check).
_tmp_dir=""
_tmp_args=()
for _a in "$@"; do
    case $_a in
        --tmp)   _tmp_dir="${TMPDIR:-/tmp}/shrink-array-${USER:-$(id -un)}" ;;
        --tmp=*) _tmp_dir="${_a#*=}"; [ -n "$_tmp_dir" ] || { echo "ERROR: --tmp= (expected a directory)" >&2; exit 2; } ;;
        *)       _tmp_args+=("$_a") ;;
    esac
done
if [ -n "$_tmp_dir" ] && [ -z "${CHUNK_TMP_COPY:-}" ]; then
    _persist_root="$CHUNK_BUILD_ROOT"
    # src/ is deleted, copied again and run from there: DIR, whose default name
    # anyone can guess in a shared /tmp, must be this user's and closed to the others.
    if [ ! -e "$_tmp_dir" ] && [ ! -L "$_tmp_dir" ]; then
        mkdir -p "$(dirname "$_tmp_dir")" && mkdir -m 700 "$_tmp_dir" || exit 2
    fi
    if [ -L "${_tmp_dir%/}" ] || [ ! -d "$_tmp_dir" ]; then
        echo "ERROR: --tmp: $_tmp_dir is a link or not a directory: give a real directory" >&2; exit 2
    fi
    read -r _tmp_owner _tmp_mode < <(stat -c '%u %a' "$_tmp_dir")
    if [ "$_tmp_owner" != "$(id -u)" ]; then
        echo "ERROR: --tmp: $_tmp_dir belongs to another user: choose another one (--tmp=<dir>)" >&2; exit 2
    fi
    if (( (8#$_tmp_mode & 8#022) != 0 )); then
        echo "ERROR: --tmp: $_tmp_dir is writable by others (mode $_tmp_mode): chmod go-w it, or choose another one" >&2; exit 2
    fi
    _tmp_dir="$(cd "$_tmp_dir" && pwd)"
    case "$_tmp_dir/" in
        "$CHUNK_SRC_DIR"/*) echo "ERROR: --tmp=$_tmp_dir is inside the sources ($CHUNK_SRC_DIR)" >&2; exit 2 ;;
    esac
    _free_gb=$(( $(df -Pk "$_tmp_dir" | awk 'NR == 2 { print $4 }') / 1048576 ))
    _used_kb=$(du -sk "$_tmp_dir/build" 2>/dev/null | cut -f1)
    _used_gb=$(( ${_used_kb:-0} / 1048576 ))
    if [ "${CHUNK_TMP_MIN_GB:-200}" -gt 0 ] && [ $(( _free_gb + _used_gb )) -lt "${CHUNK_TMP_MIN_GB:-200}" ]; then
        echo "ERROR: --tmp: $_free_gb GB free in $_tmp_dir (+ $_used_gb GB of earlier builds), less than CHUNK_TMP_MIN_GB=${CHUNK_TMP_MIN_GB:-200}" >&2
        echo "       (a full run takes about 170 GB on x86; --target=<glob> builds fewer, CHUNK_TMP_MIN_GB=0 skips the check)" >&2
        exit 2
    fi
    echo "[INFO] --tmp: sources → $_tmp_dir/src, builds → $_tmp_dir/build ($_free_gb GB free), no ccache, logs back to $_persist_root/logs"
    # A fresh copy each run, so that a file deleted in the sources is gone; tar
    # keeps the mtimes, so ninja rebuilds only what changed since the last run.
    rm -rf "$_tmp_dir/src" && mkdir -p "$_tmp_dir/src" || exit 2
    if ! git -C "$CHUNK_SRC_DIR" ls-files -z --cached --others --exclude-standard \
        | (cd "$CHUNK_SRC_DIR" && tar --null --ignore-failed-read -T - -cf - 2>/dev/null) \
        | tar -xf - -C "$_tmp_dir/src"; then
        echo "ERROR: --tmp: copying $CHUNK_SRC_DIR to $_tmp_dir/src failed" >&2
        exit 2
    fi
    # The copy has no .git: the build stamp says git=none, so name the commit here.
    echo "[INFO] --tmp: sources at $(git -C "$CHUNK_SRC_DIR" describe --always --dirty --abbrev=10 2>/dev/null || echo '?')"
    CHUNK_TMP_COPY=1 CHUNK_SRC_DIR="$_tmp_dir/src" CHUNK_BUILD_ROOT="$_tmp_dir/build" CHUNK_CCACHE=off \
    CHUNK_COMPILE_PEAKS="${CHUNK_COMPILE_PEAKS:-$_persist_root/.compile_peaks.json}" \
    CHUNK_TMP_COMPILER="${CHUNK_TMP_COMPILER:-$_tmp_dir/compiler}" \
        bash "$_tmp_dir/src/scripts/compile_all.sh" "${_tmp_args[@]}"
    _rc=$?
    if [ -d "$_tmp_dir/build/logs" ]; then
        mkdir -p "$_persist_root/logs" && cp -a "$_tmp_dir/build/logs/." "$_persist_root/logs/" \
            && echo "[INFO] --tmp: logs copied to $_persist_root/logs"
    fi
    exit "$_rc"
fi
unset _a _tmp_args

# Unload/reload the main build tools
module unload cmake 2>/dev/null || true
module unload ninja 2>/dev/null || true
# The same CMake as compile_all_gnu.sh: the newest the modules offer (4.0.3),
# else 3.31.4, else the default module (3.20) -- which has no cxx_std_23 entry
# for IntelLLVM 2026 (the CMakeLists then passes -std itself).
chunk_module_load_first cmake/4.0.3 cmake/3.31.4 cmake
module load ninja
chunk_ensure_ninja || exit 1   # an x86 ~/.local/bin/ninja on an ARM node: site_env.sh

# Default value for dry-run mode
DRYRUN=false
BUILD_ONLY=false
FRESH_CACHE=false   # --fresh-cache: wipe CMakeCache.txt before each configure (functions_for_compile.sh::maybe_wipe_cache)
DEBUG_ONLY=false
arch="$(source /etc/os-release && echo ${ID^^}_${VERSION_ID}__$(uname -m))"

# ARM detection — oneapi is x86-only on CEA machines, so we skip that whole
# section on aarch64.
is_arm=false
if [ "$(uname -m)" = "aarch64" ]; then
    is_arm=true
    echo "[INFO] aarch64 detected — skipping oneapi builds"
fi

# ── mold ─────────────────────────────────────────────────────────────────────
# The module name differs per machine: aarch64 has a standalone `mold`, x86
# packages it behind gnu/11. Load it only if mold is not already reachable, and
# NEVER let its dependency stay in front of the compiler we actually build with:
# loading gnu/11 next to gcc 15.2 rewrote COMPILER_PATH and the link then died
# with "collect2: fatal error: cannot find 'ld'".
#
# So: load, capture mold's absolute path, unload the dependency straight away.
# The top-level CMakeLists finds mold by path and routes the driver to it
# without touching the toolchain search path (see USE_MOLD there). Set
# CHUNK_NO_MOLD=1 to skip all of this.
load_mold() {
    [ -n "${CHUNK_NO_MOLD:-}" ] && { echo "[INFO] mold disabled (CHUNK_NO_MOLD)"; return 0; }

    if command -v mold >/dev/null 2>&1; then
        export CHUNK_MOLD_PATH="$(command -v mold)"
        echo "[INFO] mold already in PATH: $CHUNK_MOLD_PATH"
        return 0
    fi

    # Resolve mold's path in a SUBSHELL, never in this environment.
    #
    # On x86 the mold module depends on gnu/11, which conflicts with the
    # gnu/15.2.0 already loaded for the build:
    #     Loading gnu/11.2.0
    #       ERROR: Module cannot be loaded due to a conflict.
    #     ERROR: Your current Module state is not compatible with 'mold/2.42.0'!
    # And when it DOES load, gnu/11 displaces the build compiler's own ld and the
    # link dies with "collect2: fatal error: cannot find 'ld'".
    #
    # Either way the module environment is the problem, and we only ever needed
    # one thing from it: where the mold binary lives. So swap the conflicting
    # module inside a subshell, read the path, and let the subshell take the
    # damaged environment with it. CMake is handed the absolute path
    # (CHUNK_MOLD_PATH) and routes the driver to it without touching the
    # toolchain search path.
    local found
    found=$(
        {
            if [ "$is_arm" = true ]; then
                module load mold
            else
                # -f: let the module system swap the conflicting gnu version
                # rather than refuse. Confined to this subshell.
                module unload gnu 2>/dev/null || true
                module load gnu/11 mold/2.42.0 2>/dev/null || module load mold 2>/dev/null || true
            fi
        } >/dev/null 2>&1
        command -v mold 2>/dev/null
    )

    if [ -n "$found" ] && [ -x "$found" ]; then
        export CHUNK_MOLD_PATH="$found"
        echo "[INFO] mold: $CHUNK_MOLD_PATH (resolved in a subshell; module state untouched)"
    else
        echo "[WARN] mold not found — builds will use the default linker"
    fi
}
load_mold

# oneAPI (icpx) builds, x86-only. The icpx 2026.0 ICE in clang CodeGen
# (EmitCtorList -> getPointerBitCastOrAddrSpaceCast on a null Constant, emitting
# global_ctors for the explicit TypeState instantiations; Intel
# priority-support ticket) has its fallback in chunk/CMakeLists.txt:
# -DCHUNK_ICPX_O0_WORKAROUND=ON compiles the three TUs it hit at -O0 under icpx.
# Set to false to skip oneAPI.
enable_oneapi=true

# AOCC (AMD Optimizing C/C++ Compiler, clang-based) — x86-only, like oneapi.
# OFF by default: the library requires C++23, and AOCC 5 (LLVM 17) cannot
# compile libstdc++ 15 in C++23 mode. --with-aocc or --only=aocc turns it back
# on (a newer AOCC). Auto-detects the newest aocc-compiler/<ver> module.
enable_aocc=false

# ACfL (Arm Compiler for Linux, armclang++, clang-based) -- ARM-only, the
# counterpart of the two above. Flip to false to skip. Found as the ACfL
# section says (CHUNK_ACFL_ROOT, armclang++ in PATH, $CCCWORKDIR/opt, module).
enable_acfl=true

# Per-compiler / sanitizer switches (default on). Toggle here, or via CLI:
#   --no-gnu --no-oneapi --no-nvhpc --no-llvm --no-aocc --no-acfl --no-sanitizers
#   --only=<gnu|oneapi|nvhpc|llvm|aocc|acfl>   (build just that compiler)
# nvhpc is OFF by default: about 1h30 per build on x86, no performance gain
# over the others, and no C++23, which the library requires. --with-nvhpc or
# --only=nvhpc turns it back on.
enable_gnu=true
enable_nvhpc=false
enable_llvm=true
enable_sanitizers=true   # the llvm debug thread/address-sanitizer builds
llvm_cs_size=""          # on-demand llvm build with a custom CHUNK_SIZE (e.g. 1024); empty = off
NO_HARDENING=false       # --no-hardening: skip CHUNK_GLIBCXX_ASSERTIONS / CHUNK_UBSAN on Debug+sanitizer builds
WITH_LEDGER=false        # --with-ledger: also build the gnu debug ledger config (forwarded)
WITH_TOKEN=false         # --with-token-sanitizer: also build the llvm token (alloc-token) sanitizer config
LTO=false                # --lto: link-time optimisation on the optimised builds (forwarded)
PGO=""                   # --pgo=generate|use: profile-guided optimisation, two passes (forwarded)

# Parse command-line arguments
usage() {
    cat >&2 <<EOF
Usage: $0 [--dryrun] [--build] [--debug-only]

  --dryrun      Print the commands instead of running them.
  --build       Skip the cmake configure step (rebuild only).
  --tmp[=DIR]   Copy the sources to DIR/src and build in DIR/build, a
                node-local disk (default \${TMPDIR:-/tmp}/shrink-array-\$USER),
                without ccache; the logs come back to \$CHUNK_BUILD_ROOT/logs.
                For nodes whose sources and build trees are on NFS or Lustre
                (GH200: compilers waiting on pages, CPU 60 % idle). GCC's
                cc1plus is copied to DIR/compiler too, where the kernel cannot
                drop its pages (CHUNK_TMP_COMPILER=off: not copied). Needs
                CHUNK_TMP_MIN_GB (default 200) GB free in DIR.
  --no-ccache   Configure every build with CHUNK_USE_CCACHE=OFF (also
                CHUNK_CCACHE=off): for runs where ccache only misses (a full
                compile_all: 97 % misses on GH200, a 100 GB cache in cleanup).
  --fresh-cache Remove each selected build dir's CMakeCache.txt before
                configuring, so every option is re-read from CMakeLists.txt
                instead of a value cached by an earlier configure. Use it
                after any change to CMakeLists.txt or to a -D option, and
                whenever a measurement is about to be trusted: a stale
                CHUNK_RECLAIM_EMPTY_SLABS=OFF in one cache cost two days.
                Forwarded to compile_all_gnu.sh.
  --debug-only  Compile only the debug builds (skip release / RelWithDebInfo).
  --only=<c>       Build only compiler <c> (gnu|oneapi|nvhpc|llvm|aocc|acfl).
  --std=<N>        Build the tree as C++<N> (20, 23 or 26): every gnu
                   configuration gets -DCMAKE_CXX_STANDARD=<N>. Default:
                   CHUNK_CXX_STANDARD (functions_for_compile.sh; 26 on the cpp26
                   branch), else each configuration's own. At 26 only the gnu
                   builds are made (GCC 16: the only compiler with C++26
                   reflection and contracts for now); --only=<other> is then
                   an error.
  --target=<glob>  Build only the config(s) whose name matches <glob>
                   (e.g. omp-llvm, 'omp-llvm*', '*sanitizer*', '*check*'), or
                   any glob of a comma-separated list (omp-llvm,omp-gnu-debug).
                   Combine with --only=<c> to also skip other compilers' configure.
                   A glob that matches no known configuration is an error
                   (exit 2) naming the closest ones, before anything runs.
  --exec=<glob>    Build only the Ninja target(s) matching <glob> inside each
                   selected build dir. A literal name builds one executable,
                   e.g. --exec=shrink_bench_omp_zero_256. The bench
                   executables carry the threading backend of their build
                   (shrink_bench_omp_*, shrink_bench_std_*, shrink_bench_serial_*):
                   --exec='shrink_bench_*_zero_256' builds that one in every
                   backend. A pattern builds a
                   family, e.g. --exec='*_dyn' (all dynamic exes) or
                   --exec='*_256' (all static-256 exes) or
                   --exec='shrink_bench_*_zero_any_*', or a comma-separated list
                   of names and patterns (--exec='shrink_bench_*_zero_256,*_dyn').
                   Patterns are matched against
                   the real Ninja target list; quote them so the shell does not
                   expand the glob first. Ninja still builds each target's deps
                   (the chunk libs), just not the other exes. A name or pattern
                   that matches nothing in a build dir skips that dir (warned),
                   never falls back to a full build; matching nothing anywhere
                   is an error (exit 1) naming the closest targets. Combine with
                   --target=<glob> to also restrict which build dirs are configured.
  --no-<c>         Skip compiler <c> (gnu|oneapi|nvhpc|llvm|aocc|acfl).
  --with-nvhpc     Also build nvhpc, off by default (slow: ~1h30 on x86,
                   no performance gain; no C++23).
  --with-aocc      Also build aocc, off by default (AOCC 5 cannot compile
                   libstdc++ 15 in C++23 mode).
  --no-sanitizers  Skip the llvm thread/address-sanitizer builds.
  --with-token-sanitizer
                   Also build cmake-build-omp-llvm-debug-std-alloc-token-sanitizer
                   (-DCHUNK_SANITIZER=token, the alloc-token census, Clang >= 22),
                   off by default. A --target glob that selects it builds it
                   too; --no-sanitizers skips it.
  --with-ledger    Also build cmake-build-omp-gnu-debug-ledger (Debug OpenMP
                   with CHUNK_FORCE_LEDGER=ON), off by default. Forwarded to
                   compile_all_gnu.sh. A --target glob that selects it builds
                   it too.
  --jobs=N         Build at most N configurations at once (default 4). The core
                   budget is split across them, so this bounds the total number
                   of compiler processes instead of multiplying it. Use 1 to
                   serialise when a build gets OOM-killed. With ninja >= 1.13
                   the budget is a shared jobserver instead: a build that ends
                   leaves its cores to the ones still running (CHUNK_NINJA=<a
                   ninja >= 1.13> configures with it; CHUNK_JOBSERVER=off: the
                   fixed shares only). When the memory is the limit, as many
                   compilers run as the free memory holds, by the peaks of
                   the previous builds (CHUNK_MEM_GATE=off: a fixed budget
                   per compiler).
  --no-hardening   Do not add -DCHUNK_GLIBCXX_ASSERTIONS=ON to Debug/sanitizer builds,
                   nor -DCHUNK_UBSAN=ON to the address-sanitizer builds (default: added).
  --lto            Link-time optimisation (CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON)
                   on the optimised builds of every compiler but nvhpc; not
                   on Debug nor sanitizer builds. Forwarded to
                   compile_all_gnu.sh. The other builds, and every build of a
                   run without --lto, are configured with it OFF. It lives in
                   each build dir's cache: give an LTO run its own
                   CHUNK_BUILD_ROOT to keep the non-LTO builds for comparison
                   (switching a dir rebuilds it in full).
  --pgo=<pass>     Profile-guided optimisation, in two passes on the same
                   build dirs (the optimised builds, as --lto): generate
                   instruments them; run their executables (a shrink_bench
                   run with --iter_max 200 is enough: an instrumented run is
                   several times slower in parallel), which write the
                   profiles into <build dir>/pgo-profile; then use recompiles
                   with them. Forwarded to compile_all_gnu.sh. Without it the
                   builds are configured with CHUNK_PGO=OFF. As for --lto,
                   give these runs their own CHUNK_BUILD_ROOT to keep the
                   plain builds.
  --llvm-cs=<N>    Also build an llvm RelWithDebInfo variant with CHUNK_SIZE=N (power of two).
  --pool=<id>      Share the configurations with the other runs given the same
                   <id> (one batch job per node; shrink_gui's "Nodes" field):
                   each run builds those it claims first, in the usual order,
                   and skips the others' (functions_for_compile.sh, pool_init).
                   <id>: a name (under \$CHUNK_BUILD_ROOT/.pools) or a directory
                   on a file system all the nodes share. A new id per submission.
  --list-targets   List the configurations --target accepts (each one's name,
                   whether it is configured here, x86-64 or ARM only), then
                   exit without building. Honours --target=<glob>.
  --list-execs     List the targets --exec accepts in each configured build
                   dir (the executables and libraries of its Ninja list), then
                   exit. Honours --target=<glob> and --exec=<glob>, e.g.
                   --list-execs --target=omp-llvm --exec='*validation*'.
  --list           Both lists.
  -h, --help    Show this help.

The std threading backend (CHUNK_THREADS=std) is built next to the OpenMP one,
with every compiler: std-llvm, std-llvm-check, std-oneapi, std-aocc, std-acfl
(std-nvhpc with nvhpc) here, std-gnu, std-gnu-check and the TSan build in
compile_all_gnu.sh. They lengthen the build; --target='omp-*' leaves them out,
--target='std-*' makes them alone.
Their TBB bench (shrink_bench_tbb_*) and tbb_validation need oneTBB: made when
one is found (site_env.sh: TBBROOT, CHUNK_TBB_DIR, \$CCCWORKDIR/tbb-<arch>) or
CHUNK_WITH_TBB=1, left out with CHUNK_WITH_TBB=0 (the script says which at the start). The std
TSan build gets TBB from CHUNK_TBB_TSAN_DIR only (a oneTBB built with TSan).

CHUNK_LLVM_ROOT=<dir>: the llvm builds take <dir>/bin/clang++ (LLVM's release
tarball, extracted) instead of the newest llvm module, e.g. where that module
has no OpenMP runtime. A <dir> without bin/clang++ is warned, the module used.

ARM only, the acfl family (omp-acfl, std-acfl, omp-acfl-debug): Arm Compiler
for Linux's armclang++, taken from CHUNK_ACFL_ROOT=<install prefix> (what
`spack location -i acfl` prints), else armclang++ in PATH (`spack load acfl`),
else the newest \$CCCWORKDIR/opt/*/acfl-* (a Spack install_tree there), else the
newest acfl / arm-compiler-for-linux module. None found: the family is skipped.
oneapi and aocc are x86-only and skipped on ARM.
EOF
}

for arg in "$@"; do
    case $arg in
        --dryrun)
            DRYRUN=true
            shift
            ;;
        --build)
            BUILD_ONLY=true
            shift
            ;;
        --fresh-cache)
            FRESH_CACHE=true
            shift
            ;;
        --tmp|--tmp=*)   shift ;;  # handled at the top (re-run from the copy)
        --no-ccache)     export CHUNK_CCACHE=off; shift ;;
        --debug-only)
            DEBUG_ONLY=true
            shift
            ;;
        --list-targets)  LIST_TARGETS=true;                    shift ;;
        --list-execs)    LIST_EXECS=true;                      shift ;;
        --list)          LIST_TARGETS=true; LIST_EXECS=true;   shift ;;
        --no-gnu)        enable_gnu=false;        shift ;;
        --no-oneapi)     enable_oneapi=false;     shift ;;
        --no-nvhpc)      enable_nvhpc=false;      shift ;;
        --with-nvhpc)    enable_nvhpc=true;       shift ;;
        --with-aocc)     enable_aocc=true;        shift ;;
        --no-llvm)       enable_llvm=false;       shift ;;
        --no-aocc)       enable_aocc=false;       shift ;;
        --no-acfl)       enable_acfl=false;       shift ;;
        --no-sanitizers) enable_sanitizers=false; shift ;;
        --no-hardening)  NO_HARDENING=true;       shift ;;
        --with-ledger)   WITH_LEDGER=true;        shift ;;
        --with-token-sanitizer) WITH_TOKEN=true;  shift ;;
        --lto)           LTO=true;                shift ;;
        --pgo=*)
            PGO="${arg#*=}"
            case "$PGO" in
                generate|use) ;;
                *) echo "ERROR: --pgo=$PGO (expected generate or use)" >&2; exit 2 ;;
            esac
            shift ;;
        --jobs=*)
            # How many build DIRS may compile at once (see functions_for_compile.sh).
            export CHUNK_MAX_JOBS="${arg#*=}"
            case "$CHUNK_MAX_JOBS" in
                ''|*[!0-9]*|0) echo "ERROR: --jobs=$CHUNK_MAX_JOBS (expected a positive integer)" >&2; exit 2 ;;
            esac
            shift ;;
        --llvm-cs=*)
            llvm_cs_size="${arg#*=}"
            case "$llvm_cs_size" in
                ''|*[!0-9]*) echo "ERROR: --llvm-cs=$llvm_cs_size (expected a positive integer)" >&2; exit 1 ;;
            esac
            # power-of-two check: (n & (n-1)) == 0
            if [ $(( llvm_cs_size & (llvm_cs_size - 1) )) -ne 0 ]; then
                echo "ERROR: --llvm-cs=$llvm_cs_size must be a power of two" >&2; exit 1
            fi
            shift ;;
        --target=*)
            export CHUNK_BUILD_TARGET="${arg#*=}"
            shift
            ;;
        --pool=*)
            # Checked and created by pool_init, once build_root is known.
            export CHUNK_POOL="${arg#*=}"
            [ -n "$CHUNK_POOL" ] || { echo "ERROR: --pool= (expected a name or a directory)" >&2; exit 2; }
            shift
            ;;
        --exec=*)
            export CHUNK_BUILD_EXEC="${arg#*=}"
            shift
            ;;
        --std=*)
            # Checked (20, 23, 26) in functions_for_compile.sh, sourced below.
            export CHUNK_CXX_STANDARD="${arg#*=}"
            shift ;;
        --only=*)
            only="${arg#*=}"
            enable_gnu=false; enable_oneapi=false; enable_nvhpc=false; enable_llvm=false; enable_aocc=false
            enable_acfl=false
            case "$only" in
                gnu)    enable_gnu=true ;;
                oneapi) enable_oneapi=true ;;
                nvhpc)  enable_nvhpc=true ;;
                llvm)   enable_llvm=true ;;
                aocc)   enable_aocc=true ;;
                acfl)   enable_acfl=true ;;
                *) echo "ERROR: --only=$only (expected gnu|oneapi|nvhpc|llvm|aocc|acfl)" >&2; exit 1 ;;
            esac
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument '$arg'" >&2
            usage
            exit 2
            ;;
    esac
done

run_cmd() {
    if [ "$DRYRUN" = true ]; then
        echo "$@"
    else
        eval "$@"
    fi
}

skip_release() { [ "$DEBUG_ONLY" = true ]; }

# ── Module hygiene between compiler families ─────────────────────────────────
#
# The module environment is process-global, and the families are configured one
# after another in THIS shell, so whatever one leaves loaded the next inherits.
# Unloading only what a family knows about by name -- gcc, llvm, cuda,
# inteloneapi -- leaves the TRANSITIVE dependencies loaded. That is a real
# failure, not a tidiness issue: compile_all_gnu.sh loads binutils/2.43 for
# gcc/16.1.0 on aarch64, nvhpc then needs binutils/2.42, and the load fails in
# cascade:
#
#     Loading binutils/2.42
#       ERROR: Module cannot be loaded due to a conflict.
#     Loading c/gcc/15.2.0
#       ERROR: Load of requirement binutils/2.42 failed
#     Loading gcc/15.2.0
#       ERROR: Load of requirement c/gcc/15.2.0 failed
#
# ...and the build silently proceeds with whatever compiler was left in PATH.
#
# So: unload the whole known set before each family, by BARE name so the loaded
# version goes whatever it is (`module unload binutils` beats
# `module unload binutils/2.43`, which misses 2.42 and vice versa). Unloading
# something that is not loaded is not an error.
#
# Not done with a subshell per family, which would be the tidier answer: the
# builds are started with launch_build in the BACKGROUND, and jobs started inside
# a subshell are invisible to the parent's wait_all.
reset_compiler_modules() {
    local m
    for m in gcc llvm binutils cuda inteloneapi aocc-compiler nvhpc acfl arm-compiler-for-linux \
             c/gcc c++/gcc fortran/gcc; do
        run_cmd "module unload $m 2>/dev/null || true"
    done
}

# The gcc whose libstdc++ clang / icpx / nvc++ / aocc / armclang++ use: gcc/15.2.0 where it
# exists (inti), else the newest gcc/<ver> module. A hard-coded gcc/15.2.0 on a
# machine without it failed to load, and the llvm module, which needs a gcc,
# failed after it: clang++ then came from the system PATH, the wrong llvm.
# Empty without modules: the families then skip the load.
if module is-avail gcc/15.2.0 >/dev/null 2>&1 ||
    module -t avail gcc/15.2.0 2>&1 | grep -qE '^gcc/15\.2\.0(\(.*\))?$'; then
    gcc_module=gcc/15.2.0
else
    gcc_module=$(chunk_newest_module gcc)
fi
[ "$CHUNK_HAVE_MODULES" = false ] && gcc_module=""
load_gcc_module() {
    [ -n "$gcc_module" ] && run_cmd "module load $gcc_module"
    return 0
}



run_cmd "module load ninja"
[ "$DRYRUN" = true ] || chunk_ensure_ninja || exit 1
run_cmd "chunk_module_load_first cmake/4.0.3 cmake/3.31.4 cmake"

source "$CHUNK_SCRIPT_DIR/functions_for_compile.sh"

# --target=<glob> that matches none of the configurations either script knows:
# stop here with the closest names, before a single configure runs.
check_target_arg $(known_build_names "$0" "$CHUNK_SCRIPT_DIR/compile_all_gnu.sh")

# --list-targets / --list-execs / --list: the inventory, then nothing built.
if [ "${LIST_TARGETS:-false}" = true ] || [ "${LIST_EXECS:-false}" = true ]; then
    list_build_inventory "${LIST_TARGETS:-false}" "${LIST_EXECS:-false}" \
        $(known_build_names "$0" "$CHUNK_SCRIPT_DIR/compile_all_gnu.sh")
    exit 0
fi

# C++26: the gnu family only (chunk_cxx26, functions_for_compile.sh). Decided
# before anything is configured; the llvm sanitizer, token and -cs builds live
# inside the llvm section and go with it.
if chunk_cxx26; then
    if [ -n "${only:-}" ] && [ "$only" != gnu ]; then
        echo "ERROR: --only=$only with C++$CHUNK_CXX_STANDARD: only the gnu builds compile C++26 for now (GCC 16)" >&2
        exit 2
    fi
    echo "[INFO] C++$CHUNK_CXX_STANDARD: gnu builds only -- oneapi, nvhpc, llvm, aocc and acfl skipped (no C++26 reflection nor contracts there yet)"
    enable_oneapi=false
    enable_nvhpc=false
    enable_llvm=false
    enable_aocc=false
    enable_acfl=false
    enable_sanitizers=false
    llvm_cs_size=""
    WITH_TOKEN=false
    if [ "$enable_gnu" = false ]; then
        echo "[WARN] C++$CHUNK_CXX_STANDARD and --no-gnu: nothing to build"
    fi
fi

# oneTBB for the std-backend builds (TBB bench, tbb_validation): TBB_CMAKE_OPT
# and TBB_TSAN_CMAKE_OPT, see set_tbb_options in functions_for_compile.sh. Said
# here, once: compile_all_gnu.sh, run below, finds CHUNK_TBB_NOTICE_DONE set.
set_tbb_options

# Hardening switch, read by hardening_opts_for (functions_for_compile.sh) for
# every cmake configure issued here, and inherited by compile_all_gnu.sh.
if [ "$NO_HARDENING" = true ]; then
    export CHUNK_HARDENING=off
    echo "compile_all.sh: --no-hardening → Debug/sanitizer builds without CHUNK_GLIBCXX_ASSERTIONS / CHUNK_UBSAN"
else
    export CHUNK_HARDENING=on
fi

# LTO switch, read by lto_opts_for (functions_for_compile.sh) for every cmake
# configure issued here, and inherited by compile_all_gnu.sh.
if [ "$LTO" = true ]; then
    export CHUNK_LTO=on
    echo "compile_all.sh: --lto → CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON on the optimised builds (not Debug, sanitizers, nvhpc)"
else
    export CHUNK_LTO=off
fi

# PGO pass, read by pgo_opts_for (functions_for_compile.sh), inherited by
# compile_all_gnu.sh.
if [ -n "$PGO" ]; then
    export CHUNK_PGO="$PGO"
    echo "compile_all.sh: --pgo=$PGO → CHUNK_PGO=$(printf '%s' "$PGO" | tr '[:lower:]' '[:upper:]') on the optimised builds (not Debug, sanitizers, nvhpc)"
else
    export CHUNK_PGO=off
fi

build_root="$CHUNK_BUILD_ROOT"
run_cmd "echo $build_root"

run_cmd "create_build_root"
pool_init

# The gnu family runs FIRST: nothing of ours is in flight yet, so the drain
# below waits for nothing, and the builds it leaves running are handed over to
# us (adopt_handoff) instead of being waited for. Before, the gnu delegation
# came after oneapi and blocked until its LAST build ended: no other family
# could start meanwhile, whatever the free slots.
# Delegate to the GNU builds
gnu_args=""
[ "$DRYRUN" = true ]     && gnu_args="$gnu_args --dryrun"
[ "$BUILD_ONLY" = true ] && gnu_args="$gnu_args --build"
[ "$DEBUG_ONLY" = true ] && gnu_args="$gnu_args --debug-only"
[ "$NO_HARDENING" = true ] && gnu_args="$gnu_args --no-hardening"
[ "$WITH_LEDGER" = true ] && gnu_args="$gnu_args --with-ledger"
[ "$LTO" = true ] && gnu_args="$gnu_args --lto"
[ -n "$PGO" ] && gnu_args="$gnu_args --pgo=$PGO"
[ -n "${CHUNK_MAX_JOBS:-}" ] && gnu_args="$gnu_args --jobs=$CHUNK_MAX_JOBS"
# CHUNK_SLOT_DIR is exported by __slot_dir(): passing it down makes the gnu
# script share THIS run's slot pool instead of opening a second one, which is
# what let 9 ninjas run under two independent caps of 4.
__slot_dir >/dev/null   # create it now: with no build of our own it would not exist yet
export CHUNK_SLOT_DIR
[ -n "${CHUNK_BUILD_EXEC:-}" ] && gnu_args="$gnu_args --exec=$CHUNK_BUILD_EXEC"
[ "$FRESH_CACHE" = true ] && gnu_args="$gnu_args --fresh-cache"
if [ "$enable_gnu" = true ]; then
    # Drain OUR OWN builds before handing over.
    #
    # The oneapi/llvm builds started above run in the background, and
    # compile_all_gnu.sh is a separate process with its own job table and its own
    # [RUN ] block. Delegating while ours are still compiling meant two families
    # sharing the node with neither aware of the other, and only the gnu
    # progress on screen -- clang++ processes churning invisibly in top while
    # the display showed four gnu builds. Waiting here keeps one family, one
    # display, one load at a time.
    #
    # The slot semaphore already bounds the TOTAL, so this is about legibility
    # and node pressure rather than correctness; --no-gnu / --only= still let a
    # family be run on its own.
    if [ "${#JOB_NAME[@]}" -gt 0 ]; then
        target_filter_summary
echo -e '\n─── Waiting for the builds started here before delegating to gnu ───\n'
        wait_all
    fi

    # The gnu script returns the failure count of the builds it saw end (the
    # others it hands over, see below); aggregate it into the final summary.
    #
    # Run it directly, NOT through run_cmd. In --dryrun, run_cmd echoes its
    # argument instead of executing it, so the delegation itself was printed and
    # the child never started -- and since --only=gnu skips everything this
    # script builds on its own, `--only=gnu --dryrun` printed one line and
    # nothing else. The child gets --dryrun in $gnu_args, so it prints ITS cmake
    # commands, which is the point of asking for a dry run.
    # CHUNK_ARGS_CHECKED_BY_PARENT: --target was validated above and the
    # --exec verdict is given once, by our check_arg_epilogue, over the markers
    # both processes leave in the slot dir.
    # CHUNK_HANDOFF_FILE: the child does not wait for its last builds; it hands
    # them over (handoff_jobs), and adopt_handoff below makes them ours.
    CHUNK_HANDOFF_FILE="$(__slot_dir)/gnu-handoff"
    rm -f "$CHUNK_HANDOFF_FILE"
    CHUNK_ARGS_CHECKED_BY_PARENT=1 CHUNK_HANDOFF_FILE="$CHUNK_HANDOFF_FILE" CHUNK_HANDOFF_PARENT=$$ \
        "$CHUNK_SCRIPT_DIR/compile_all_gnu.sh"$gnu_args
    gnu_rc=$?
    # Its builds still running are ours now: tracked, displayed and waited for
    # with our own, while the families below start as slots free up.
    adopt_handoff "$CHUNK_HANDOFF_FILE"
    if [ "$gnu_rc" -ne 0 ]; then
        echo "[WARN] compile_all_gnu.sh: $gnu_rc failed gnu build(s)"
        N_FAILED=$(( N_FAILED + gnu_rc ))
    fi
else
    echo "[SKIP] gnu builds disabled (enable_gnu=$enable_gnu)"
fi

# Without modules, icpx comes from PATH or from oneAPI's setvars.sh. Neither:
# oneAPI is not installed here, and its three configures could only fail.
if [ "$enable_oneapi" = true ] && [ "$CHUNK_HAVE_MODULES" = false ] \
   && ! command -v icpx >/dev/null 2>&1 && [ ! -f "$CHUNK_ONEAPI_SETVARS" ]; then
    echo "[INFO] no icpx in PATH and no $CHUNK_ONEAPI_SETVARS: oneapi not installed"
    enable_oneapi=false
fi

if [ "$enable_oneapi" = true ] && [ "$is_arm" = false ]; then

set_build_header 'Compiling oneapi openmp:'

# gcc 15.2.0 (else the newest gcc module) so icpx finds <format> (libstdc++)

reset_compiler_modules
load_gcc_module
run_cmd "module load inteloneapi/26.0.0"
run_cmd "module load ninja"
[ "$DRYRUN" = true ] || chunk_ensure_ninja || exit 1

# Without modules, oneAPI's own setvars.sh puts icpx on PATH.
if [ "$CHUNK_HAVE_MODULES" = false ] && ! command -v icpx >/dev/null 2>&1 && [ -f "$CHUNK_ONEAPI_SETVARS" ]; then
    run_cmd "source \"$CHUNK_ONEAPI_SETVARS\" > /dev/null 2>&1"
fi
ONEAPI_STDLIB_OPT="$(chunk_gcc_toolchain_opt flags)"

if skip_release; then
    echo "[debug-only] skipping oneapi release builds"
else
    if [ "$BUILD_ONLY" = false ]; then
        run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-oneapi/$arch $ONEAPI_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON $INT64_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-omp-oneapi/$arch" $BUILD_FLAGS
    # No -manual-compression twins: -DHAVE_MANUAL_COMPRESSION is read by no
    # CMakeLists and no source (compression is embedded and incremental), so
    # they would compile the very same code a second time.

    set_build_header 'Compiling oneapi:'
    if [ "$BUILD_ONLY" = false ]; then
        run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-oneapi/$arch $ONEAPI_STDLIB_OPT -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-oneapi/$arch" $BUILD_FLAGS

    # The std backend under icpx, with the TBB bench when oneTBB is found
    # (TBB_CMAKE_OPT, set_tbb_options): TBB's threads against OpenMP's, same compiler.
    set_build_header 'Compiling oneapi std backend (no openmp):'
    if [ "$BUILD_ONLY" = false ]; then
        run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-oneapi/$arch $ONEAPI_STDLIB_OPT -DCHUNK_THREADS=std $INT64_OPT $TBB_CMAKE_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-std-oneapi/$arch" $BUILD_FLAGS

    # The std allocator under icpx (CHUNK_STD_ALLOC: every buffer a real
    # malloc, no fast_allocators pools), the twin of omp-llvm-std-alloc and
    # omp-gnu-std-alloc: the pool-vs-malloc comparison with this compiler too.
    set_build_header 'Compiling oneapi openmp std_alloc:'
    if [ "$BUILD_ONLY" = false ]; then
        run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-oneapi-std-alloc/$arch $ONEAPI_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON $INT64_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-omp-oneapi-std-alloc/$arch" $BUILD_FLAGS
fi

set_build_header 'Compiling oneapi debug openmp:'
if [ "$BUILD_ONLY" = false ]; then
    run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-oneapi-debug/$arch $ONEAPI_STDLIB_OPT -DCMAKE_BUILD_TYPE=Debug -DCHUNK_OPENMP:BOOL=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-omp-oneapi-debug/$arch" $BUILD_FLAGS

# Debug + std allocator, OpenMP and serial, no sanitizer: the icpx twins of
# omp-llvm-debug-std-alloc and llvm-debug-std-alloc (gdb / ledger runs of the
# std-alloc path, without the sanitizers' slowdown and allocator interposition).
set_build_header 'Compiling oneapi debug openmp std_alloc:'
if [ "$BUILD_ONLY" = false ]; then
    run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-oneapi-debug-std-alloc/$arch $ONEAPI_STDLIB_OPT -DCMAKE_BUILD_TYPE=Debug -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-omp-oneapi-debug-std-alloc/$arch" $BUILD_FLAGS

set_build_header 'Compiling oneapi debug std_alloc (no openmp):'
if [ "$BUILD_ONLY" = false ]; then
    run_cmd "CXX=icpx cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-oneapi-debug-std-alloc/$arch $ONEAPI_STDLIB_OPT -DCMAKE_BUILD_TYPE=Debug -DCHUNK_OPENMP:BOOL=OFF -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-oneapi-debug-std-alloc/$arch" $BUILD_FLAGS

else
    echo "[SKIP] oneapi builds disabled (enable_oneapi=$enable_oneapi, is_arm=$is_arm)"
fi  # end of "if enable_oneapi && !is_arm"


# NVHPC Section
if [ "$enable_nvhpc" = true ]; then
set_build_header 'Compiling nvhpc openmp:'
latest_nvhpc=$(module -t av nvhpc 2>&1 | tr -s '[:space:]' '\n' | grep -oE 'nvhpc/[0-9]+(\.[0-9]+)*' | sort -V -u | tail -1)
# Without modules: the SDK found by site_env.sh (CHUNK_NVCXX), if any.
[ "$CHUNK_HAVE_MODULES" = false ] && [ -n "$CHUNK_NVCXX" ] && latest_nvhpc="local"

if [ -n "$latest_nvhpc" ]; then
    reset_compiler_modules
    if [ "$latest_nvhpc" = local ] || run_cmd "module load $latest_nvhpc"; then
        load_gcc_module
        [ "$DRYRUN" = true ] || [ "$latest_nvhpc" = local ] || chunk_check_binutils nvhpc warn
        if [ "$latest_nvhpc" = local ]; then nvcxx="$CHUNK_NVCXX"; else nvcxx="$(command -v nvc++ 2>/dev/null)"; fi
    [ -z "$nvcxx" ] && nvcxx="nvc++"  # same dry-run fallback as clangxx
        if [ -n "$nvcxx" ]; then
            NVHPC_STDLIB_OPT="$(chunk_gcc_toolchain_opt flags)"

            if skip_release; then
                echo "[debug-only] skipping nvhpc release build"
            else
                if [ "$BUILD_ONLY" = false ]; then
                    run_cmd "CXX='$nvcxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-nvhpc/$arch -DCMAKE_CXX_COMPILER='$nvcxx' $NVHPC_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON $INT64_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja || echo '[WARN] nvhpc release configure failed'"
                fi
                launch_build "$build_root/cmake-build-omp-nvhpc/$arch" $BUILD_FLAGS

                set_build_header 'Compiling nvhpc std backend (no openmp):'
                if [ "$BUILD_ONLY" = false ]; then
                    run_cmd "CXX='$nvcxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-nvhpc/$arch -DCMAKE_CXX_COMPILER='$nvcxx' $NVHPC_STDLIB_OPT -DCHUNK_THREADS=std $INT64_OPT $TBB_CMAKE_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja || echo '[WARN] nvhpc std configure failed'"
                fi
                launch_build "$build_root/cmake-build-std-nvhpc/$arch" $BUILD_FLAGS
            fi

            set_build_header 'Compiling nvhpc debug openmp:'
            if [ "$BUILD_ONLY" = false ]; then
                run_cmd "CXX='$nvcxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-nvhpc-debug/$arch -DCMAKE_CXX_COMPILER='$nvcxx' $NVHPC_STDLIB_OPT -DCMAKE_BUILD_TYPE=Debug -DCHUNK_OPENMP:BOOL=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja || echo '[WARN] nvhpc debug configure failed'"
            fi
            launch_build "$build_root/cmake-build-omp-nvhpc-debug/$arch" $BUILD_FLAGS
        fi
        run_cmd "module unload $latest_nvhpc"
    fi
fi
else
    echo "[SKIP] nvhpc builds disabled (enable_nvhpc=$enable_nvhpc)"
fi

if [ "$enable_oneapi" = true ] && [ "$is_arm" = false ]; then
    run_cmd "module unload inteloneapi/26.0.0"
fi

# LLVM Section
if [ "$enable_llvm" = true ]; then
set_build_header 'Setting up llvm:'
reset_compiler_modules

latest_llvm=$(module av llvm 2>&1 | tr -s '[:space:]' '\n' | grep -oE 'llvm/[0-9]+(\.[0-9]+)*' | sort -V -u | tail -1)
# Without modules: CHUNK_CLANGXX from PATH (site_env.sh).
[ "$CHUNK_HAVE_MODULES" = false ] && latest_llvm="$CHUNK_CLANGXX (PATH)"
# CHUNK_LLVM_ROOT: an LLVM tree of one's own (LLVM's release tarball, extracted)
# in place of the llvm module, e.g. where the module has no OpenMP runtime
# (llvm/22.1.6 on the Turin nodes: no omp.h, no libomp.so). The release carries
# clang, libomp, Archer and the sanitizer runtimes; the gcc module is still
# loaded below for libstdc++ (CHUNK_USE_LIBCXX=OFF), and the RUNPATH to libomp comes
# from the top CMakeLists.txt (-print-file-name). A root without bin/clang++ is
# said so, and the module is used.
chunk_llvm_root=""
if [ -n "${CHUNK_LLVM_ROOT:-}" ]; then
    if [ -x "$CHUNK_LLVM_ROOT/bin/clang++" ]; then
        chunk_llvm_root="$CHUNK_LLVM_ROOT"
        latest_llvm="$chunk_llvm_root (CHUNK_LLVM_ROOT)"
    else
        echo "[WARN] CHUNK_LLVM_ROOT=$CHUNK_LLVM_ROOT: no executable bin/clang++ there, using ${latest_llvm:-no llvm}" >&2
    fi
fi
if [ -z "$latest_llvm" ]; then
    echo "ERROR: no llvm module available on this system" >&2
    exit 1
fi

echo "Using $latest_llvm (latest available)"
# Without modules latest_llvm is "clang++-N (PATH)", a label, not a module:
# eval'ed by run_cmd, its parenthesis is a shell syntax error.
if [ "$CHUNK_HAVE_MODULES" = true ]; then
    # gcc first: the llvm module needs one loaded. A failed llvm load stops
    # here -- going on would build with the system clang++.
    _chunk_gxx_before=$(command -v g++ 2>/dev/null)
    load_gcc_module
    # No toolchain set by the site (a local site with gcc modules): the gcc
    # module just loaded is clang's libstdc++, when it changed what g++
    # resolves to. --gcc-toolchain takes the installation prefix, the parent
    # of its bin/.
    _chunk_gxx_after=$(command -v g++ 2>/dev/null)
    if [ -z "${CHUNK_GCC_TOOLCHAIN_DIR:-}" ] && [ -n "$_chunk_gxx_after" ] &&
        [ "$(readlink -f "$_chunk_gxx_after")" != "$(readlink -f "${_chunk_gxx_before:-/nonexistent}")" ]; then
        CHUNK_GCC_TOOLCHAIN_DIR=$(dirname "$(dirname "$(readlink -f "$_chunk_gxx_after")")")
        export CHUNK_GCC_TOOLCHAIN_DIR
    fi
    if [ -n "$chunk_llvm_root" ]; then
        echo "[INFO] llvm from CHUNK_LLVM_ROOT, no llvm module: $("$chunk_llvm_root/bin/clang++" --version 2>&1 | head -1)"
    elif ! run_cmd "module load $latest_llvm"; then
        echo "ERROR: module load $latest_llvm failed (gcc: ${gcc_module:-none}); not building with the system clang++" >&2
        echo "       what $latest_llvm requires:" >&2
        module show "$latest_llvm" 2>&1 | grep -E 'prereq|depends-on|module load|conflict' | sed 's/^/         /' >&2
        exit 1
    fi
    # Reload ninja in case loading LLVM unloaded it
    run_cmd "module load ninja"
    [ "$DRYRUN" = true ] || chunk_ensure_ninja || exit 1
    # aarch64 off the CEA site: binutils/2.43 where it exists, else the newest
    # binutils module, as compile_all_gnu.sh does (the system one, RHEL 9's
    # 2.35, is too old). Not at CEA: the llvm modules there carry their own
    # requirements (see the binutils/2.42 conflict of nvhpc above), and the
    # Inti builds stay as they were.
    if [ "$(uname -m)" = aarch64 ] && [ "$CHUNK_SITE" != cea ]; then
        newest_binutils=$(chunk_newest_module binutils)
        [ -n "$newest_binutils" ] && run_cmd "chunk_module_load_first binutils/2.43 $newest_binutils"
    fi
    [ "$DRYRUN" = true ] || chunk_check_binutils llvm warn
fi

if [ -n "$chunk_llvm_root" ]; then
    clangxx="$chunk_llvm_root/bin/clang++"
elif [ "$CHUNK_HAVE_MODULES" = true ]; then
    clangxx="$(command -v clang++ 2>/dev/null)"
else
    clangxx="$(command -v "$CHUNK_CLANGXX" 2>/dev/null)"
fi
if [ -z "$clangxx" ]; then
    # Dry-run (module load only echoed) or clang++ not yet in PATH: keep the
    # bare name. CMake resolves it in PATH at configure time, and the echoed
    # dry-run command stays copy-pastable into a shell with modules loaded —
    # an empty expansion would bake CXX='' -DCMAKE_CXX_COMPILER= into the
    # output, which then fails with "No CMAKE_CXX_COMPILER could be found".
    clangxx="clang++"
fi
LLVM_CXX_OPT="-DCMAKE_CXX_COMPILER=$clangxx"
# The C compiler (formal/ enables C) of the same tree: the llvm module put its
# clang first in PATH, CHUNK_LLVM_ROOT does not, and the cc found then is the
# gcc module's, which refuses the sanitizer link flags (-fsanitize=alloc-token).
[ -n "$chunk_llvm_root" ] && LLVM_CXX_OPT="$LLVM_CXX_OPT -DCMAKE_C_COMPILER=$chunk_llvm_root/bin/clang"

LLVM_STDLIB_OPT="-DCHUNK_USE_LIBCXX=OFF $(chunk_gcc_toolchain_opt cmake)"
echo "llvm → libstdc++ from ${CHUNK_GCC_TOOLCHAIN_DIR:-the default gcc} (CHUNK_USE_LIBCXX=OFF)"

# Launch order: longest first, as in compile_all_gnu.sh. A build gets its share
# of the cores when it is launched and keeps it, so the ones launched last are
# the ones left running alone at the end: the sanitizers (RelWithDebInfo, then
# Debug) go first, then the releases, then the short Debug builds.

# Optimised thread-sanitizer build, with the switches of the *_check_* benchmark
# binaries: RelWithDebInfo so the scheduling and the inlining are the
# production ones -- a race that needs them does not show in the Debug TSan
# build below --, CHECK_OPTIM as in those binaries, and
# CHUNK_AGGRESSIVE_COMPRESSION=1 at run time for the aggressive scheduling (this
# build was ...-have-aggressive-compression-thread-sanitizer when the switch was a
# compile-time one). LLVM
# libomp carries the TSan annotations for barriers / omp for / tasks (Archer),
# which is what makes the reports meaningful across region boundaries; the same
# build with libgomp reports a race at every region end. Hardening
# (CHUNK_GLIBCXX_ASSERTIONS) is added by default as for every -DCHUNK_SANITIZER build;
# --no-hardening removes it if it perturbs the timing too much.
if [ "$enable_sanitizers" = true ]; then
set_build_header 'Compiling llvm relwithdebinfo openmp check thread sanitizer:'
if skip_release; then
   echo "[debug-only] skipping llvm relwithdebinfo check thread-sanitizer build"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-relwithdebinfo-check-thread-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_CHECK_OPTIM=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=thread"
   fi
   launch_build "$build_root/cmake-build-omp-llvm-relwithdebinfo-check-thread-sanitizer/$arch"
fi
fi

# TSan on the std backend (CHUNK_THREADS=std), optimised, CHECK_OPTIM: the
# teams are std::jthreads synchronised with std::atomic wait/notify and
# std::barrier, all of which TSan instruments, so a report here is not a
# barrier the tool missed (the libomp twin above relies on Archer's
# annotations). The bench runs it at OMP_NUM_THREADS=8, which is the team size
# of that backend too. Its TBB bench is made only with an instrumented oneTBB
# (CHUNK_TBB_TSAN_DIR): an uninstrumented libtbb hides the hand-off of every
# task from TSan.
if [ "$enable_sanitizers" = true ]; then
set_build_header 'Compiling llvm relwithdebinfo std check thread sanitizer:'
if skip_release; then
   echo "[debug-only] skipping llvm relwithdebinfo std check thread-sanitizer build"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-llvm-relwithdebinfo-check-thread-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_THREADS=std -DCHUNK_CHECK_OPTIM=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=thread $TBB_TSAN_CMAKE_OPT"
   fi
   launch_build "$build_root/cmake-build-std-llvm-relwithdebinfo-check-thread-sanitizer/$arch"
fi
fi

if [ "$enable_sanitizers" = true ]; then

# Token (alloc-token census) on the std_alloc axis only: it instruments
# malloc / operator new, and under fast_allocators the chunk buffers come from
# mmap'd slabs the census never sees.
# Opt-in: built with --with-token-sanitizer, or when a --target glob selects it.
if [ "$WITH_TOKEN" = true ] || { [ -n "${CHUNK_BUILD_TARGET:-}" ] && __target_wants "omp-llvm-debug-std-alloc-token-sanitizer"; }; then
set_build_header 'Compiling llvm debug openmp std_alloc token sanitizer:'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-debug-std-alloc-token-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS= -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=token"
fi
launch_build "$build_root/cmake-build-omp-llvm-debug-std-alloc-token-sanitizer/$arch"
else
    echo "[default] skipping llvm debug openmp std_alloc token sanitizer (--with-token-sanitizer builds it)"
fi

set_build_header 'Compiling llvm debug openmp thread sanitizer:'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-debug-thread-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=thread"
fi
launch_build "$build_root/cmake-build-omp-llvm-debug-thread-sanitizer/$arch"

# (No fast-allocator ASan build: with the fast allocator the chunk buffers
# live inside the library's slab arenas, which ASan sees as a few large blocks
# -- an overflow or use-after-free inside a slab goes unreported. ASan runs on
# the std-alloc builds, where every buffer is a real malloc.)

set_build_header 'Compiling llvm debug openmp std_alloc thread sanitizer:'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-debug-std-alloc-thread-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS= -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=thread"
fi
launch_build "$build_root/cmake-build-omp-llvm-debug-std-alloc-thread-sanitizer/$arch"

set_build_header 'Compiling llvm debug openmp std_alloc address sanitizer:'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-debug-std-alloc-address-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS= -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=address"
fi
launch_build "$build_root/cmake-build-omp-llvm-debug-std-alloc-address-sanitizer/$arch"
else
    echo "[SKIP] sanitizer builds disabled (enable_sanitizers=$enable_sanitizers)"
fi

set_build_header 'Compiling llvm openmp:'
if skip_release; then
   echo "[debug-only] skipping llvm release build"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON $INT64_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
   fi
   launch_build "$build_root/cmake-build-omp-llvm/$arch"
fi

# Release + CHUNK_STATS: same flags as the plain release OMP build above, plus
# the instrumentation counters. Needed for anything that wants a still-fast
# binary with CHUNK_STATS on (e.g. bench_and_test.py's seq-vs-omp compare
# phase, which reads `still compressed (at exit)` from the run's stdout — the
# plain release build never prints it, since CHUNK_STATS is off there). Kept
# as its own target rather than always-on so ordinary release runs stay at
# the plain build's baseline perf. No -DCMAKE_BUILD_TYPE override, same as the
# plain target above: stays at CMake's own default (Release), it just adds
# the counters.
set_build_header 'Compiling llvm release openmp with stats (CHUNK_STATS):'
if skip_release; then
   echo "[debug-only] skipping llvm release-stats build"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-stats/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_STATS:BOOL=ON -DCHUNK_OPENMP:BOOL=ON $INT64_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
   fi
   launch_build "$build_root/cmake-build-omp-llvm-stats/$arch"
fi

set_build_header 'Compiling llvm openmp with check (CHECK_OPTIM):'
if skip_release; then
   echo "[debug-only] skipping llvm openmp with check"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-check/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_CHECK_OPTIM=ON -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
   fi
   launch_build "$build_root/cmake-build-omp-llvm-check/$arch"
fi

set_build_header 'Compiling llvm openmp std_alloc:'
if skip_release; then
   echo "[debug-only] skipping llvm std_alloc (release) build"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-std-alloc/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON $INT64_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
   fi
   launch_build "$build_root/cmake-build-omp-llvm-std-alloc/$arch"
fi

# The std backend (CHUNK_THREADS=std, docs/threading_backends.md): the library's
# teams on std::jthread workers of its own, no OpenMP (it forces OMP OFF; the
# team size is still OMP_NUM_THREADS / CHUNK_NUM_THREADS). Release, for the
# timings against OpenMP -- with the TBB bench (shrink_bench_tbb_*) when oneTBB
# is there, see set_tbb_options -- and CHECK_OPTIM, for the validations
# (std_thread_validation, and tbb_validation with oneTBB). They add two
# configurations to the matrix and, with TBB, three more bench targets per
# size: the build takes longer. --target='std-*' makes them alone,
# --target='omp-*' leaves them out.
set_build_header 'Compiling llvm std backend (no openmp):'
if skip_release; then
   echo "[debug-only] skipping llvm std-backend release build"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-llvm/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_THREADS=std $INT64_OPT $TBB_CMAKE_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
   fi
   launch_build "$build_root/cmake-build-std-llvm/$arch"
fi

set_build_header 'Compiling llvm std backend with check (CHECK_OPTIM):'
if skip_release; then
   echo "[debug-only] skipping llvm std-backend with check"
else
   if [ "$BUILD_ONLY" = false ]; then
      run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-llvm-check/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_THREADS=std -DCHUNK_CHECK_OPTIM=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $TBB_CMAKE_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
   fi
   launch_build "$build_root/cmake-build-std-llvm-check/$arch"
fi

# No -have-aggressive-compression build any more: the switch is a run-time one
# (CHUNK_AGGRESSIVE_COMPRESSION=1, chunk/config.h); bench_and_test.py and
# multi_launch_stress.py run cmake-build-omp-llvm with it under that name.

set_build_header 'Compiling llvm debug openmp:'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-debug/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS= -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-omp-llvm-debug/$arch"

# ─── llvm custom CHUNK_SIZE variants (large-chunk validation, on demand) ─────
# Two builds: RelWithDebInfo (perf/repro at scale) and Debug (-O0 -g, for gdb
# investigation of the large-chunk bugs). The Debug build is always produced
# when --llvm-cs is requested (that is the point of the flag); the release one
# is skipped under --debug-only like the other release builds.
if [ -n "$llvm_cs_size" ]; then
    echo -e "\nCompilation llvm openmp CHUNK_SIZE=$llvm_cs_size (RelWithDebInfo):\n"
    if skip_release; then
        echo "[SKIP] llvm cs$llvm_cs_size release (skipped by --debug-only)"
    else
        if [ "$BUILD_ONLY" = false ]; then
           run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-cs$llvm_cs_size/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SIZE=$llvm_cs_size -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
        fi
        launch_build "$build_root/cmake-build-omp-llvm-cs$llvm_cs_size/$arch"
    fi

    echo -e "\nCompilation llvm openmp CHUNK_SIZE=$llvm_cs_size (Debug):\n"
    if [ "$BUILD_ONLY" = false ]; then
       run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-cs$llvm_cs_size-debug/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SIZE=$llvm_cs_size -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-omp-llvm-cs$llvm_cs_size-debug/$arch"
fi

set_build_header 'Compiling llvm debug:'
if [ "$BUILD_ONLY" = false ]; then
   # -DCHUNK_OPENMP:BOOL=OFF (the -D syntax is NAME:TYPE=VALUE).
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-llvm-debug/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-llvm-debug/$arch"

# Non-OMP std-alloc Debug (no sanitizer): serial ledger repro of the rechunk
# double-free without the ASan slowdown. Runs deterministically at small sizes
# (e.g. --divisor 100), so it is the fast gdb/ledger path.
set_build_header 'Compiling llvm debug std_alloc (no openmp):'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-llvm-debug-std-alloc/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=OFF -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-llvm-debug-std-alloc/$arch"

# OMP std-alloc Debug (no sanitizer): gdb + ledger repro of the rechunk
# double-free in the PARALLEL teardown/compression path (the crash fires from an
# omp worker, thr>0), without the ASan/TSan slowdown. Reproduces at small sizes
# with rechunk on (e.g. --divisor 4).
set_build_header 'Compiling llvm debug openmp std_alloc (no sanitizer):'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-llvm-debug-std-alloc/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS= -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
fi
launch_build "$build_root/cmake-build-omp-llvm-debug-std-alloc/$arch"

# Non-OMP std-alloc Debug + AddressSanitizer: the killer for the double-free.
# Serial + small + deterministic means ASan is fast here, and it prints the
# alloc / first-free / second-free sites directly (no guessing).
set_build_header 'Compiling llvm debug std_alloc address sanitizer (no openmp):'
if [ "$BUILD_ONLY" = false ]; then
   run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-llvm-debug-std-alloc-address-sanitizer/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=OFF -DCHUNK_STD_ALLOC:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja -DCHUNK_SANITIZER=address"
fi
launch_build "$build_root/cmake-build-llvm-debug-std-alloc-address-sanitizer/$arch"

# Non-OMP llvm RELEASE build. Builds the _check targets (declared
# unconditionally in CMakeLists; OMP only adds linkage) so bench_and_test can
# run CHECK on the non-OMP path — the one that showed the zero_any type-2
# divergence. Skipped by --debug-only like other release builds.
if skip_release; then
    echo "[debug-only] skipping llvm non-omp release build"
else
    if [ "$BUILD_ONLY" = false ]; then
       run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-llvm/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-llvm/$arch"
fi

# Sequential twin of cmake-build-omp-llvm-stats above: same release build,
# CHUNK_STATS on, OMP off. This is the other half of the seq-vs-omp compare
# pair bench_and_test.py's Phase 4 looks for (find_llvm_seq_omp_pairs derives
# "cmake-build-llvm-stats" from "cmake-build-omp-llvm-stats" by stripping
# "omp-"). Without both halves built, that phase has nothing to compare
# against and skips itself with a note.
set_build_header 'Compiling llvm release with stats (CHUNK_STATS):'
if skip_release; then
    echo "[debug-only] skipping llvm non-omp release-stats build"
else
    if [ "$BUILD_ONLY" = false ]; then
       run_cmd "CXX='$clangxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-llvm-stats/$arch $LLVM_CXX_OPT $LLVM_STDLIB_OPT -DCHUNK_STATS:BOOL=ON -DCHUNK_OPENMP:BOOL=OFF $INT64_OPT -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-llvm-stats/$arch"
fi

else
    echo "[SKIP] llvm builds disabled (enable_llvm=$enable_llvm)"
fi

# ─── AOCC Section (AMD Optimizing C/C++ Compiler, clang-based — x86-only) ─────
if [ "$enable_aocc" = true ] && [ "$is_arm" = false ]; then
set_build_header 'Compiling aocc openmp:'
reset_compiler_modules

# Pick the newest aocc-compiler/<ver> module available (5.2.0 > 5.0.0 > 4.1.0).
latest_aocc=$(module av aocc 2>&1 | tr -s '[:space:]' '\n' | grep -oE 'aocc-compiler/[0-9]+(\.[0-9]+)*' | sort -V -u | tail -1)
if [ -z "$latest_aocc" ]; then
    echo "[SKIP] no aocc-compiler module available on this system"
else
    echo "Using $latest_aocc (latest available)"
    run_cmd "module load $latest_aocc"
    run_cmd "module load ninja"
    [ "$DRYRUN" = true ] || chunk_ensure_ninja || exit 1

    # After loading the aocc module, clang++ in PATH is AOCC's clang++.
    aoccxx="$(command -v clang++ 2>/dev/null)"
    [ -z "$aoccxx" ] && aoccxx="clang++"  # same dry-run fallback as clangxx
    AOCC_CXX_OPT="-DCMAKE_CXX_COMPILER=$aoccxx"

    # AOCC provides its own clang front-end but relies on the system libstdc++;
    # point it at the gcc toolchain, exactly like the llvm section does.
    load_gcc_module
    AOCC_STDLIB_OPT="-DCHUNK_USE_LIBCXX=OFF $(chunk_gcc_toolchain_opt cmake)"
    echo "aocc → libstdc++ from ${CHUNK_GCC_TOOLCHAIN_DIR:-the default gcc} (CHUNK_USE_LIBCXX=OFF)"

    if skip_release; then
        echo "[debug-only] skipping aocc release build"
    else
        if [ "$BUILD_ONLY" = false ]; then
            run_cmd "CXX='$aoccxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-aocc/$arch $AOCC_CXX_OPT $AOCC_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON $INT64_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
        fi
        launch_build "$build_root/cmake-build-omp-aocc/$arch" $BUILD_FLAGS

        set_build_header 'Compiling aocc std backend (no openmp):'
        if [ "$BUILD_ONLY" = false ]; then
            run_cmd "CXX='$aoccxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-aocc/$arch $AOCC_CXX_OPT $AOCC_STDLIB_OPT -DCHUNK_THREADS=std $INT64_OPT $TBB_CMAKE_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
        fi
        launch_build "$build_root/cmake-build-std-aocc/$arch" $BUILD_FLAGS
    fi

    set_build_header 'Compiling aocc debug openmp:'
    if [ "$BUILD_ONLY" = false ]; then
        run_cmd "CXX='$aoccxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-aocc-debug/$arch $AOCC_CXX_OPT $AOCC_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-omp-aocc-debug/$arch" $BUILD_FLAGS

    run_cmd "module unload $latest_aocc"
fi
else
    echo "[SKIP] aocc builds disabled (enable_aocc=$enable_aocc, is_arm=$is_arm)"
fi

# ─── ACfL Section (Arm Compiler for Linux, clang-based — ARM-only) ────────────
# Arm's HPC compiler: armclang++ with its libomp, the Arm Performance Libraries'
# vector libm. The ARM counterpart of the oneapi and aocc sections. CMake names
# it ARMClang: the CMakeLists.txt blocks that MATCH "Clang" apply (libstdc++
# through the gcc toolchain, as aocc and llvm), those that test "Clang" exactly
# do not (no OMPT tool: no multi_mat_embedded here).
# armclang++, in order: $CHUNK_ACFL_ROOT (an install prefix: `spack location -i
# acfl`), armclang++ in PATH (`spack load acfl`), the newest
# $CCCWORKDIR/opt/*/acfl-* (a Spack install_tree), the newest acfl /
# arm-compiler-for-linux module.
if [ "$enable_acfl" = true ] && [ "$is_arm" = true ]; then
set_build_header 'Compiling acfl openmp:'
reset_compiler_modules

acflxx=""
acfl_module=""
if [ -n "${CHUNK_ACFL_ROOT:-}" ]; then
    acflxx=$(find "$CHUNK_ACFL_ROOT" -maxdepth 3 -path '*/bin/armclang++' 2>/dev/null | sort -V | tail -1)
    [ -z "$acflxx" ] && echo "[WARN] CHUNK_ACFL_ROOT=$CHUNK_ACFL_ROOT has no */bin/armclang++: looking elsewhere"
fi
[ -z "$acflxx" ] && acflxx="$(command -v armclang++ 2>/dev/null)"
if [ -z "$acflxx" ] && [ -n "${CCCWORKDIR:-}" ]; then
    acflxx=$(find "$CCCWORKDIR"/opt/*/acfl-* -maxdepth 3 -path '*/bin/armclang++' 2>/dev/null | sort -V | tail -1)
fi
if [ -z "$acflxx" ] && [ "$CHUNK_HAVE_MODULES" != false ]; then
    acfl_module=$(module av acfl arm-compiler-for-linux 2>&1 | tr -s '[:space:]' '\n' |
                  grep -oE '(acfl|arm-compiler-for-linux)/[0-9]+(\.[0-9]+)*' | sort -V -u | tail -1)
fi
if [ -z "$acflxx" ] && [ -z "$acfl_module" ]; then
    echo "[SKIP] no Arm Compiler for Linux: set CHUNK_ACFL_ROOT, or spack load acfl (see --help)"
else
    if [ -n "$acfl_module" ]; then
        run_cmd "module load $acfl_module"
        acflxx="$(command -v armclang++ 2>/dev/null)"
        [ -z "$acflxx" ] && acflxx="armclang++"  # dry run: the module is not loaded
    fi
    echo "Using $acflxx${acfl_module:+ ($acfl_module)}"
    run_cmd "module load ninja"
    [ "$DRYRUN" = true ] || chunk_ensure_ninja || exit 1
    ACFL_CXX_OPT="-DCMAKE_CXX_COMPILER=$acflxx"

    # As aocc: the clang front-end on the gcc toolchain's libstdc++ (C++23's
    # headers need a recent one; ACfL's own gcc may be older).
    load_gcc_module
    ACFL_STDLIB_OPT="-DCHUNK_USE_LIBCXX=OFF $(chunk_gcc_toolchain_opt cmake)"
    echo "acfl → libstdc++ from ${CHUNK_GCC_TOOLCHAIN_DIR:-the default gcc} (CHUNK_USE_LIBCXX=OFF)"

    if skip_release; then
        echo "[debug-only] skipping acfl release builds"
    else
        if [ "$BUILD_ONLY" = false ]; then
            run_cmd "CXX='$acflxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-acfl/$arch $ACFL_CXX_OPT $ACFL_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON $INT64_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
        fi
        launch_build "$build_root/cmake-build-omp-acfl/$arch" $BUILD_FLAGS

        set_build_header 'Compiling acfl std backend (no openmp):'
        if [ "$BUILD_ONLY" = false ]; then
            run_cmd "CXX='$acflxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-std-acfl/$arch $ACFL_CXX_OPT $ACFL_STDLIB_OPT -DCHUNK_THREADS=std $INT64_OPT $TBB_CMAKE_OPT -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
        fi
        launch_build "$build_root/cmake-build-std-acfl/$arch" $BUILD_FLAGS
    fi

    set_build_header 'Compiling acfl debug openmp:'
    if [ "$BUILD_ONLY" = false ]; then
        run_cmd "CXX='$acflxx' cmake -S \"$CHUNK_SRC_DIR\" -B $build_root/cmake-build-omp-acfl-debug/$arch $ACFL_CXX_OPT $ACFL_STDLIB_OPT -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -G Ninja"
    fi
    launch_build "$build_root/cmake-build-omp-acfl-debug/$arch" $BUILD_FLAGS

    [ -n "$acfl_module" ] && run_cmd "module unload $acfl_module"
fi
else
    echo "[SKIP] acfl builds disabled (enable_acfl=$enable_acfl, is_arm=$is_arm)"
fi


# Wait for every build and print the summary as they finish.
echo -e '\n─── Waiting for remaining builds ───\n'
wait_all
rc=$?
pool_summary
# A --target / --exec that let nothing through is an error, not a quiet "OK".
if ! check_arg_epilogue; then
    echo -e "\nend — nothing built\n"
    exit 1
fi
if [ "$rc" -eq 0 ]; then
    echo -e "\nend — all builds OK\n"
else
    echo -e "\nend — $rc failed build(s) (logs: $LOG_DIR)\n"
fi
exit "$rc"
