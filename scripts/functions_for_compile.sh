#!/bin/bash
# Copyright 2025-2026 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# --fresh-cache: drop a build dir's CMakeCache.txt before it is (re)configured,
# so cached variables (SHRINK_BENCH_DYN_SIZE, toolchain, generator, stale option()s) are
# re-read from the -D flags / CMakeLists defaults instead of sticking at their
# old cached value. Scoped to the dir being configured; never fires in --build
# mode (no configure happens then, and wiping would break the ninja rebuild).
maybe_wipe_cache() {  # <build-dir>
    [ "${FRESH_CACHE:-false}" = true ] || return 0
    [ "${BUILD_ONLY:-false}" = true ] && return 0
    local dir=$1
    [ -n "$dir" ] && [ -f "$dir/CMakeCache.txt" ] || return 0
    if [ "${DRYRUN:-false}" = true ]; then
        echo "rm -f $dir/CMakeCache.txt  # --fresh-cache"
    else
        echo "[fresh-cache] rm $dir/CMakeCache.txt"
        rm -f "$dir/CMakeCache.txt"
    fi
    return 0
}

# ─── GCC's compilers on the node (CHUNK_TMP_COMPILER, set by --tmp) ──────────
# Hundreds of compilers fill the memory next to the cores (GH200: 480 GB of the
# node's 857, the rest being the GPUs', which counts as free): the kernel then
# drops the pages it can, the compiler's own code, and reads them again from
# Lustre, up to 47,000 faults in 10 s. The pages of a tmpfs stay. Copies cc1plus
# and cc1 there and sets chunk_tmp_compiler_opt, the CMake option (one word) that
# adds -B to the flags: g++ looks beside itself before COMPILER_PATH, but after -B.
# CHUNK_TMP_COMPILER=off: no copy.
chunk_tmp_compiler_opt=""
chunk_tmp_compiler() {  # <g++>
    case "${CHUNK_TMP_COMPILER:-off}" in off|"") return 0 ;; esac
    [ "${DRYRUN:-false}" = true ] && return 0
    local tool path dir
    dir="$CHUNK_TMP_COMPILER/$("$1" -dumpmachine)-$("$1" -dumpfullversion)" || return 0
    mkdir -p "$dir" || return 0
    for tool in cc1plus cc1; do
        path="$("$1" -print-prog-name=$tool)"
        [ -x "$path" ] || continue
        # Under its final name only once whole.
        cp -pL "$path" "$dir/.$tool.$$" && mv -f "$dir/.$tool.$$" "$dir/$tool" || { rm -f "$dir/.$tool.$$"; return 0; }
    done
    [ -x "$dir/cc1plus" ] || return 0
    cat > "$dir/flags.cmake" <<EOF
foreach(_lang C CXX)
    if(NOT "\${CMAKE_\${_lang}_FLAGS}" MATCHES "-B$dir")
        set(CMAKE_\${_lang}_FLAGS "\${CMAKE_\${_lang}_FLAGS} -B$dir" CACHE STRING "" FORCE)
    endif()
endforeach()
EOF
    chunk_tmp_compiler_opt="-DCMAKE_PROJECT_INCLUDE_BEFORE=$dir/flags.cmake"
    echo "[INFO] --tmp: cc1plus is $("$1" "-B$dir" -print-prog-name=cc1plus)"
}

# ─── 64-bit-index bench executables (SHRINK_BENCH_INT64) ─────────────────────
# Added to the configure line of the release OpenMP (perf) configurations and of
# the four stats ones (omp-gnu-stats, gnu-stats, omp-llvm-stats, llvm-stats: a
# stats run past INT_MAX elements, and bench_runner's scaling phase, need them):
# shrink_bench_<backend>_<variant>_int64_<1024|dyn> and the vector_int64_perf
# baseline (examples/shrink_bench/CMakeLists.txt). omp-gnu-region-end declares
# them too, for --exec. Perf instruments first, so the debug, check, sanitizer
# and plain serial builds do without.
# Opt-out: INT64_OPT= ./compile_all.sh (or -DSHRINK_BENCH_INT64=OFF).
INT64_OPT=${INT64_OPT--DSHRINK_BENCH_INT64=ON}

# ─── C++ standard of the tree (CHUNK_CXX_STANDARD) ───────────────────────────
# Empty: each configuration keeps its own standard (C++20 at least, through
# chunk_require_cxx20; C++23 for the gnu builds on aarch64, compile_all_gnu.sh).
# 20, 23 or 26: every gnu configuration is configured with
# -DCMAKE_CXX_STANDARD=<N>. At 26, compile_all.sh builds the gnu family only:
# GCC 16 is, for now, the only compiler with C++26 static reflection and
# contracts (Clang 23 has neither; oneAPI, AOCC and nvc++ follow Clang or lag
# behind it).
# The cpp26 branch sets the default below to 26: its CMakeLists refuses a
# compiler without contracts. The environment (CHUNK_CXX_STANDARD=23
# ./compile_all.sh) or compile_all.sh --std=N overrides it.
: "${CHUNK_CXX_STANDARD:=26}"
case "$CHUNK_CXX_STANDARD" in
    ''|20|23|26) ;;
    *) echo "ERROR: CHUNK_CXX_STANDARD=$CHUNK_CXX_STANDARD (expected 20, 23 or 26, or empty)" >&2; exit 2 ;;
esac
export CHUNK_CXX_STANDARD
# True when the tree is built as C++26: the gnu family only.
chunk_cxx26() { [ -n "$CHUNK_CXX_STANDARD" ] && [ "$CHUNK_CXX_STANDARD" -ge 26 ]; }

# ─── oneTBB for the std-backend builds (CHUNK_THREADS=std) ───────────────────
# The TBB bench (shrink_bench_tbb_<variant>_<size>, the release std build, for
# the timings) and the validation of the TBB adaptor (tbb_validation,
# chunk/tbb_adaptor.h, the check build) need oneTBB. Sets, for the configure
# lines of the std builds:
#   TBB_CMAKE_OPT       -DCHUNK_WITH_TBB=ON when oneTBB is in the environment --
#                       TBBROOT, which oneAPI's vars.sh sets (and `spack load
#                       intel-oneapi-tbb` through it) -- or when CHUNK_WITH_TBB=1
#                       forces it (a oneTBB installed system-wide sets no TBBROOT);
#                       CHUNK_WITH_TBB=0 leaves it out. The library never links TBB.
#   TBB_TSAN_CMAKE_OPT  the same for the ThreadSanitizer std build, from
#                       CHUNK_TBB_TSAN_DIR only: the CMake package directory of a
#                       oneTBB built with TSan (its CMake: -DTBB_SANITIZE=thread;
#                       <prefix>/lib/cmake/TBB, or lib64). An uninstrumented
#                       libtbb hides the hand-off of every task from TSan, which
#                       then reports TBB's own scheduling and every value passed
#                       from one task to another.
# Says what it decided (once per run: the child script of compile_all.sh finds
# CHUNK_TBB_NOTICE_DONE set), so that a std build made without the TBB bench is
# never a surprise.
set_tbb_options() {
    if [ "${CHUNK_WITH_TBB:-}" = "1" ] || { [ -z "${CHUNK_WITH_TBB:-}" ] && [ -n "${TBBROOT:-}" ]; }; then
        TBB_CMAKE_OPT="-DCHUNK_WITH_TBB=ON"
    else
        TBB_CMAKE_OPT=""
    fi
    if [ -n "${CHUNK_TBB_TSAN_DIR:-}" ] && [ "${CHUNK_WITH_TBB:-}" != "0" ]; then
        TBB_TSAN_CMAKE_OPT="-DCHUNK_WITH_TBB=ON -DTBB_DIR=$CHUNK_TBB_TSAN_DIR"
    else
        TBB_TSAN_CMAKE_OPT=""
    fi
    if [ -z "${CHUNK_TBB_NOTICE_DONE:-}" ]; then
        if [ -n "$TBB_CMAKE_OPT" ]; then
            echo "[tbb] oneTBB: the std builds get the TBB bench (shrink_bench_tbb_*) and tbb_validation (${TBBROOT:-CHUNK_WITH_TBB=1})"
        elif [ "${CHUNK_WITH_TBB:-}" = "0" ]; then
            echo "[tbb] CHUNK_WITH_TBB=0: the std builds are made WITHOUT the TBB bench and tbb_validation"
        else
            echo "[tbb] oneTBB not found (TBBROOT unset): the std builds are made WITHOUT the TBB bench (shrink_bench_tbb_*)"
            echo "[tbb]   and tbb_validation. Install oneTBB in \$CCCWORKDIR/tbb-\$(uname -m) or ~/opt/tbb (found by site_env.sh), set CHUNK_TBB_DIR,"
            echo "[tbb]   or load one (oneAPI vars.sh, spack load intel-oneapi-tbb)."
        fi
        if [ -n "$TBB_TSAN_CMAKE_OPT" ]; then
            echo "[tbb] the std ThreadSanitizer build uses the instrumented oneTBB of CHUNK_TBB_TSAN_DIR"
        elif [ -n "$TBB_CMAKE_OPT" ]; then
            echo "[tbb] the std ThreadSanitizer build is made without TBB (CHUNK_TBB_TSAN_DIR names an instrumented oneTBB)"
        fi
        export CHUNK_TBB_NOTICE_DONE=1
    fi
}

# ─── Hardening (CHUNK_GLIBCXX_ASSERTIONS / CHUNK_UBSAN) ──────────────────────
# Decides, from a cmake configure argument string, which hardening options of
# chunk/CMakeLists.txt to switch on. One rule, applied identically to every
# compiler section (gnu via compile_with_cmake, llvm/oneapi/nvhpc via run_cmd):
#
#   -DCMAKE_BUILD_TYPE=Debug or -DCHUNK_SANITIZER=<x>  →  -DCHUNK_GLIBCXX_ASSERTIONS=ON
#       libstdc++ precondition checks (vector::operator[] bounds...). This is what
#       exposed the out-of-bounds operator[] in allocate_chunk_internal. ABI-safe
#       and cheap, so every Debug / sanitizer flavour gets it -- nvhpc included.
#
#   -DCHUNK_SANITIZER=address                          →  -DCHUNK_UBSAN=ON
#       UBSan pairs with ASan in the same build; never with TSan (the CMake side
#       refuses the combination, we simply never ask for it).
#
# Release / RelWithDebInfo flavours are untouched: the bench compares their
# timings and memory, instrumentation would skew them.
#
# Opt-out: --no-hardening (compile_all.sh / compile_all_gnu.sh) exports
# CHUNK_HARDENING=off. Explicit -DCHUNK_GLIBCXX_ASSERTIONS= / -DCHUNK_UBSAN= in
# the args always win (nothing is added for an option already present).
hardening_opts_for() {  # <cmake-args> → echo extra -D flags ("" if none)
    [ "${CHUNK_HARDENING:-on}" = off ] && return 0
    local args=$1 out=""
    local debug=false asan=false san=false
    case "$args" in *-DCMAKE_BUILD_TYPE=Debug*) debug=true ;; esac
    case "$args" in *-DCHUNK_SANITIZER=address*|*-DCHUNK_SANITIZER=token*)     asan=true; san=true ;;
                    *-DCHUNK_SANITIZER=*)            san=true ;; esac
    if { $debug || $san; }; then
        case "$args" in *CHUNK_GLIBCXX_ASSERTIONS*) ;;
                        *) out="$out -DCHUNK_GLIBCXX_ASSERTIONS=ON" ;; esac
    fi
    if $asan; then
        case "$args" in *CHUNK_UBSAN*) ;;
                        *) out="$out -DCHUNK_UBSAN=ON" ;; esac
    fi
    printf '%s' "${out# }"
}

# --lto (CHUNK_LTO=on, compile_all.sh / compile_all_gnu.sh): link-time
# optimisation, CMake's CMAKE_INTERPROCEDURAL_OPTIMIZATION (-flto=auto with
# GCC, -flto=thin with Clang and its derivatives; the archives through gcc-ar /
# llvm-ar, which CMake picks next to the compiler). Only on the optimised
# builds: not on Debug, not on a sanitizer build, not with nvc++ (no IPO in
# CMake for NVHPC). Every other configure gets an explicit OFF, so that a
# cache left ON by an earlier --lto run does not stay so. The flag lives in the
# cache of the build dir: point CHUNK_BUILD_ROOT elsewhere for an LTO run to
# keep the non-LTO builds next to it (a switch rebuilds the dir in full).
lto_opts_for() {  # <cmake-args or cmd-string> → echo the IPO -D flag
    local args=$1
    case "$args" in *CMAKE_INTERPROCEDURAL_OPTIMIZATION*) return 0 ;; esac
    if [ "${CHUNK_LTO:-off}" = on ]; then
        case "$args" in
            *-DCMAKE_BUILD_TYPE=Debug*|*-DCHUNK_SANITIZER=*|*nvc++*|*nvcxx*) ;;
            *) printf '%s' "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON"; return 0 ;;
        esac
    fi
    printf '%s' "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF"
}

# --pgo=generate|use (CHUNK_PGO): profile-guided optimisation, the CMake
# option CHUNK_PGO (top-level CMakeLists.txt): GENERATE instruments, USE
# recompiles with the profiles the instrumented executables wrote into their
# build dir (pgo-profile/). The same optimised builds as --lto; OFF elsewhere,
# and on every build of a run without --pgo.
pgo_opts_for() {  # <cmake-args or cmd-string> → echo the CHUNK_PGO -D flag
    local args=$1
    case "$args" in *-DCHUNK_PGO=*) return 0 ;; esac
    case "${CHUNK_PGO:-off}" in
        generate|use)
            case "$args" in
                *-DCMAKE_BUILD_TYPE=Debug*|*-DCHUNK_SANITIZER=*|*nvc++*|*nvcxx*) ;;
                *) printf '%s' "-DCHUNK_PGO=$(printf '%s' "$CHUNK_PGO" | tr '[:lower:]' '[:upper:]')"; return 0 ;;
            esac ;;
    esac
    printf '%s' "-DCHUNK_PGO=OFF"
}

# Insert the hardening, LTO and PGO flags into a full `... cmake -S ... -B ... [|| fallback]`
# command string (compile_all.sh style). Flags go before any trailing `||` so
# the fallback branch is preserved; cmake does not care about -D ordering.
__with_hardening() {  # <cmd-string> → echo rewritten command
    local cmd=$1 extra
    extra=$(hardening_opts_for "$cmd")
    extra="${extra:+$extra }$(lto_opts_for "$cmd") $(pgo_opts_for "$cmd")"
    [ -z "$extra" ] && { printf '%s' "$cmd"; return 0; }
    case "$cmd" in
        *" || "*) printf '%s %s || %s' "${cmd%% || *}" "$extra" "${cmd#* || }" ;;
        *)        printf '%s %s' "$cmd" "$extra" ;;
    esac
}

# CHUNK_NINJA=<ninja>: the ninja the build dirs are configured with
# (CMAKE_MAKE_PROGRAM), e.g. a ninja >= 1.13 for the shared jobserver when the
# one on PATH is older. " -DCMAKE_MAKE_PROGRAM=<it>", or nothing when unset.
# A dir that changes ninja rebuilds in full once (see the jobserver above).
__ninja_opt() {
    [ -n "${CHUNK_NINJA:-}" ] && printf ' -DCMAKE_MAKE_PROGRAM=%s' "$CHUNK_NINJA"
    return 0
}

# CHUNK_CCACHE=off (compile_all.sh --no-ccache, --tmp): " -DCHUNK_USE_CCACHE=OFF"
# on every configure, else nothing (the build dir keeps its CHUNK_USE_CCACHE).
__ccache_opt() {
    [ "${CHUNK_CCACHE:-}" = off ] && printf ' -DCHUNK_USE_CCACHE=OFF'
    return 0
}

run_cmd() {
    # --target applies HERE, not in launch_build at the end of the block: by
    # then the title and the whole cmake line have already been printed, which
    # is what made --dryrun --target=<glob> unreadable. A cmake configure names
    # its build dir with -B, so the filter has everything it needs.
    case "$*" in
        *cmake*" -B "*)
            local _tdir
            _tdir=$(printf '%s' "$*" | sed -nE 's/.* -B[[:space:]]+"?([^"[:space:]]+).*/\1/p')
            if [ -n "$_tdir" ] && ! __dir_wants "$_tdir"; then
                __PENDING_HEADER=""   # this block says nothing at all
                return 0
            fi
            # --pool: another run configures and builds it (launch_build says so).
            if [ -n "$_tdir" ] && [ -n "${CHUNK_POOL:-}" ]; then
                local _pn=${_tdir#"${build_root:-}"/}; _pn=${_pn%%/*}; _pn=${_pn#cmake-build-}
                if ! __pool_claim "$_pn"; then
                    __PENDING_HEADER=""
                    return 0
                fi
            fi
            ;;
    esac
    __flush_header
    # If this run_cmd carries a `cmake ... -B <dir>` configure and --fresh-cache
    # is active, wipe that dir's cache first (see maybe_wipe_cache).
    if [ "${FRESH_CACHE:-false}" = true ]; then
        case "$*" in
            *cmake*" -B "*)
                local _bdir
                _bdir=$(printf '%s' "$*" | sed -nE 's/.* -B[[:space:]]+"?([^"[:space:]]+).*/\1/p')
                maybe_wipe_cache "$_bdir"
                ;;
        esac
    fi
    # A cache naming a ninja that does not run here loses it (site_env.sh).
    if [ "${DRYRUN:-false}" != true ] && [ "${BUILD_ONLY:-false}" != true ]; then
        case "$*" in
            *cmake*" -B "*)
                local _ndir
                _ndir=$(printf '%s' "$*" | sed -nE 's/.* -B[[:space:]]+"?([^"[:space:]]+).*/\1/p')
                [ -n "$_ndir" ] && chunk_drop_dead_make_program "$_ndir"
                ;;
        esac
    fi
    # Hardening: every cmake configure that goes through run_cmd (llvm, oneapi,
    # nvhpc sections of compile_all.sh) gets the same flags as the gnu builds.
    local _cmd="$*"
    case "$_cmd" in
        *cmake*" -B "*) _cmd="$(__with_hardening "$_cmd")$(__ninja_opt)$(__ccache_opt)" ;;
    esac
    if [ "$DRYRUN" = true ]; then
        echo "$_cmd"
    else
        eval "$_cmd"
    fi
}

# ─── Parallel-build tracking (shared by compile_all.sh / compile_all_gnu.sh) ──
# Every Ninja build is launched in the background with its output redirected to
# a dedicated log ($LOG_DIR/<name>.log). launch_build prints a [LAUNCH] line and
# records pid → (name, log, t0); wait_all consumes the jobs as they finish and
# prints [ OK ]/[FAIL] + duration the moment a build completes — no more
# interleaved Ninja output, no more guessing which build is done.
# NB: per-process state — a child script (compile_all_gnu.sh) has its own table
# and must call wait_all before returning (its ninjas would otherwise be
# orphaned, out of reach of the parent's wait).
# ─── Build target filter (--target=<glob>) ───────────────────────────────────
# CHUNK_BUILD_TARGET (exported by compile_all.sh / compile_all_gnu.sh) is a glob
# matched against the readable build name (the cmake-build-<name> component,
# without prefix or $arch). Empty = build everything. Examples:
#   omp-llvm        -> only cmake-build-omp-llvm            (exact)
#   'omp-llvm*'     -> the whole omp-llvm family
#   '*sanitizer*'   -> every sanitizer build
#   '*check*'       -> every check build
#   'omp-llvm,*thread-sanitizer'  -> a list: any of its globs (commas never
#                      appear in a configuration or target name)

# <name> matches one of the comma-separated globs of <list>. Split with
# `read -a`: an unquoted $list would also be pathname-expanded ('*_dyn'
# against the files of the current directory).
__glob_list_match() {  # <name> <list> -> 0 match, 1 none
    local __pats __p
    IFS=, read -r -a __pats <<< "$2"
    for __p in "${__pats[@]}"; do
        [ -n "$__p" ] || continue
        # shellcheck disable=SC2254
        case "$1" in ($__p) return 0 ;; esac
    done
    return 1
}

__target_wants() {  # <name> -> 0 build it, 1 skip it
    [ -z "${CHUNK_BUILD_TARGET:-}" ] && return 0
    __glob_list_match "$1" "$CHUNK_BUILD_TARGET"
}

# The first element of a --target / --exec list that matches none of
# <names...>: printed, status 0; every element matches something: status 1.
# A list is checked element by element, so a typo in one of its globs is an
# error even when the others match.
__first_unmatched() {  # <list> <names...>
    local __pats __p __n
    IFS=, read -r -a __pats <<< "$1"; shift
    for __p in "${__pats[@]}"; do
        [ -n "$__p" ] || continue
        for __n in "$@"; do
            # shellcheck disable=SC2254
            case "$__n" in ($__p) continue 2 ;; esac
        done
        printf '%s\n' "$__p"
        return 0
    done
    return 1
}

# Same predicate, taking a build DIRECTORY instead of a readable name: strips
# $build_root and the $arch component, exactly as launch_build and
# compile_with_cmake do, so the three agree on what a name is.
__dir_wants() {  # <build-dir> -> 0 build it, 1 skip it
    local __n=${1#"${build_root:-}"/}; __n=${__n%%/*}; __n=${__n#cmake-build-}
    __target_wants "$__n"
}

# ─── Shared configuration pool (--pool=<id>) ─────────────────────────────────
# Several compile_all.sh runs given the same --pool -- one batch job per node,
# submitted together by shrink_gui -- share ONE list of configurations. Each
# walks it in the usual order and builds a configuration only if it is the
# first to claim it, by an atomic mkdir in the pool directory (atomic on a
# cluster's shared file systems, NFS and Lustre included); the others skip it.
# The load balances itself: a node claims the next free configuration when it
# reaches it, which a full slot pool delays (launch_build waits for a slot
# before the walk goes on), whatever the builds cost. A run whose job starts
# once the others have claimed everything builds nothing and ends with rc 0.
#
# The pool is $build_root/.pools/<id> for a name, or the directory given when it
# holds a /. A claim is the directory <pool>/<config>; its owner file names the
# run that made it (CHUNK_POOL_ME: host and pid of the top-level script,
# inherited by compile_all_gnu.sh, so that the two count as one run). --dryrun
# claims nothing. One id per submission: in a pool where everything is
# claimed, a new run builds nothing.
# __HOST also tells apart the names this run makes in the shared build_root
# (.build-slots.<host>.<pid>, logs/<date>-<host>-<pid>): two nodes can run a
# script under the same pid at the same second.
__HOST=$(uname -n | cut -d. -f1)
: "${CHUNK_POOL_ME:=$__HOST.$$${SLURM_JOB_ID:+.job$SLURM_JOB_ID}}"
export CHUNK_POOL_ME

__pool_dir() {
    case "$CHUNK_POOL" in
        */*) printf '%s' "$CHUNK_POOL" ;;
        *)   printf '%s' "${build_root:-$CHUNK_BUILD_ROOT}/.pools/$CHUNK_POOL" ;;
    esac
}

# Checked and created once, after build_root is known: a pool that cannot be
# written to would otherwise read as "every configuration taken".
pool_init() {
    [ -n "${CHUNK_POOL:-}" ] || return 0
    case "$CHUNK_POOL" in
        */*) ;;
        .|..|*[!A-Za-z0-9._-]*)
            echo "ERROR: --pool=$CHUNK_POOL (a name of letters, digits, '.', '_', '-', or a directory)" >&2
            exit 2 ;;
    esac
    if [ "${DRYRUN:-false}" = true ]; then
        [ "${CHUNK_ARGS_CHECKED_BY_PARENT:-}" = 1 ] ||
            echo "[POOL] $CHUNK_POOL: --dryrun, nothing claimed (every configuration is printed)"
        return 0
    fi
    local p; p="$(__pool_dir)"
    if ! mkdir -p "$p" 2>/dev/null || [ ! -w "$p" ]; then
        echo "ERROR: --pool=$CHUNK_POOL: cannot create or write $p" >&2
        exit 2
    fi
    # The pools of earlier submissions: nobody claims there a week later.
    if [ "${CHUNK_ARGS_CHECKED_BY_PARENT:-}" != 1 ]; then
        find "${build_root:-$CHUNK_BUILD_ROOT}/.pools" -mindepth 1 -maxdepth 1 -type d -mtime +7 \
             -exec rm -rf {} + 2>/dev/null
        echo "[POOL] $CHUNK_POOL: configurations shared with the other runs of the pool ($p);" \
             "this run is $CHUNK_POOL_ME"
    fi
}

__pool_claim() {  # <name> [say] -> 0 this run builds it, 1 another run of the pool does
    [ -n "${CHUNK_POOL:-}" ] || return 0
    [ "${DRYRUN:-false}" = true ] && return 0
    local c who
    c="$(__pool_dir)/$1"
    if mkdir "$c" 2>/dev/null; then
        printf '%s\n' "$CHUNK_POOL_ME" > "$c/owner"
        printf '%s\n' "$1" >> "$(__slot_dir)/pool-mine"
        echo "[POOL] $1: claimed by this run"
        return 0
    fi
    # Not created here: another run's, even when its owner file is not
    # written yet (an empty read), unless an earlier call of this run made it.
    who=$(cat "$c/owner" 2>/dev/null)
    [ "$who" = "$CHUNK_POOL_ME" ] && return 0
    if [ -n "${2:-}" ]; then
        echo "[POOL] $1: taken by ${who:-another run} of pool $CHUNK_POOL, skipped here"
        printf '%s\n' "$1" >> "$(__slot_dir)/pool-others"
    fi
    return 1
}

# How the configurations were shared, at the end of the top-level script.
pool_summary() {
    [ -n "${CHUNK_POOL:-}" ] && [ "${DRYRUN:-false}" != true ] || return 0
    [ "${CHUNK_ARGS_CHECKED_BY_PARENT:-}" = 1 ] && return 0
    local d mine=0 others=0; d="$(__slot_dir)"
    [ -f "$d/pool-mine" ] && mine=$(wc -l < "$d/pool-mine")
    [ -f "$d/pool-others" ] && others=$(wc -l < "$d/pool-others")
    printf '[POOL] %d configuration(s) built by this run, %d by the other runs of pool %s\n' \
           "$mine" "$others" "$CHUNK_POOL"
}

# Deferred block title. compile_all.sh announces a configuration before it knows
# whether --target keeps it; storing the line lets run_cmd print it only if it
# emits something. Replaces `echo -e '\nCompiling X:\n'`.
__PENDING_HEADER=""
set_build_header() { __PENDING_HEADER="$1"; }
__flush_header() {
    [ -n "$__PENDING_HEADER" ] || return 0
    printf '\n%s\n\n' "$__PENDING_HEADER"
    __PENDING_HEADER=""
}

# How many configurations --target let through, and how many it saw.
__TARGET_SEEN=0
__TARGET_KEPT=0
target_filter_summary() {
    [ -n "${CHUNK_BUILD_TARGET:-}" ] || return 0
    printf '[TARGET] %s of %s configurations match --target=%s\n' \
           "$__TARGET_KEPT" "$__TARGET_SEEN" "$CHUNK_BUILD_TARGET"
}

# ─── Typo guard for --target / --exec ────────────────────────────────────────
# A --target or --exec that matches nothing is an error naming the closest
# known argument(s) -- Levenshtein distance, as suggest_closest does for the
# bench's flags -- not a silent "0 of 27 configurations match" and exit 0.
#
#   --target  is checked BEFORE anything runs, against the cmake-build-<name>
#             names written in the scripts themselves (known_build_names): the
#             list is static, so there is no reason to configure twenty build
#             dirs first. A name that exists but is disabled on this node
#             (oneapi on ARM, --no-llvm...) still gets through here and is
#             caught by check_arg_epilogue at the end.
#   --exec    can only be checked against a configured build dir (the Ninja
#             target list). launch_build checks each dir as it goes -- a
#             literal name is looked up exactly as a pattern is now, instead of
#             being handed to cmake to fail in a log -- and records what it saw
#             in the run's slot directory (shared with the gnu child, so the
#             verdict is global: an executable missing from a sanitizer dir but
#             present in the gnu ones is a [WARN] per dir, not an error).
__closest_names() {  # <query> <names...> → the 3 nearest names, nearest first
    local q=$1 sub=0; shift
    # A pattern is compared as a fragment: '*sanitiser*' should find
    # omp-gnu-debug-thread-sanitizer, not the short names a whole-string
    # distance favours. The glob characters themselves carry nothing to compare.
    case "$q" in *[*?[]*) sub=1 ;; esac
    q=${q//[\*\?\[\]]/}
    printf '%s\n' "$@" | sort -u | awk -v q="$q" -v frag="$sub" '
        # Levenshtein distance from q to b (frag=0), or to the closest substring
        # of b (frag=1: free start and end in b).
        function lev(a, b,   la, lb, i, j, c, best, prev, cur) {
            la = length(a); lb = length(b)
            for (j = 0; j <= lb; j++) prev[j] = frag ? 0 : j
            for (i = 1; i <= la; i++) {
                cur[0] = i
                for (j = 1; j <= lb; j++) {
                    c = (substr(a, i, 1) == substr(b, j, 1)) ? 0 : 1
                    best = prev[j] + 1
                    if (cur[j-1] + 1 < best) best = cur[j-1] + 1
                    if (prev[j-1] + c < best) best = prev[j-1] + c
                    cur[j] = best
                }
                for (j = 0; j <= lb; j++) prev[j] = cur[j]
            }
            if (!frag) return prev[lb]
            best = prev[0]
            for (j = 1; j <= lb; j++) if (prev[j] < best) best = prev[j]
            return best
        }
        NF { printf "%d\t%d\t%s\n", lev(q, $0), length($0), $0 }
    ' | sort -t "$(printf '\t')" -k1,1n -k2,2n -k3,3 | head -n 3 | cut -f3-
}

# The build names a script can configure: every cmake-build-<name> it mentions,
# with the run's ICF suffix and --llvm-cs size substituted (<N> when unknown).
known_build_names() {  # <script>... → one name per line
    grep -oh 'cmake-build-[^/"[:space:]]*' "$@" 2>/dev/null \
      | sed -e 's/^cmake-build-//' \
            -e "s/\${ICF_SUFFIX}/${ICF_SUFFIX:-}/g" \
            -e "s/\$llvm_cs_size/${llvm_cs_size:-<N>}/g" \
      | grep -v '[$]' | sort -u
}

check_target_arg() {  # <known names...> → exit 2 when --target=<glob> matches none
    [ -n "${CHUNK_BUILD_TARGET:-}" ] || return 0
    [ "${CHUNK_ARGS_CHECKED_BY_PARENT:-}" = 1 ] && return 0
    local bad
    bad=$(__first_unmatched "$CHUNK_BUILD_TARGET" "$@") || return 0
    if [ "$bad" = "$CHUNK_BUILD_TARGET" ]; then
        echo "ERROR: --target=$CHUNK_BUILD_TARGET matches no build configuration" >&2
    else
        echo "ERROR: --target=$CHUNK_BUILD_TARGET: '$bad' matches no build configuration" >&2
    fi
    echo "       did you mean: $(__closest_names "$bad" "$@" | paste -sd' ')" >&2
    echo "       (a glob over the cmake-build-<name> names of the scripts, e.g. --target='omp-llvm*')" >&2
    exit 2
}

# Per-run markers, in the slot directory both scripts share:
#   exec-matched     touched by the first build dir where --exec matched
#   exec-candidates  the target names of every dir where it did not
__exec_record() {  # matched|<candidate names...>
    local d; d="$(__slot_dir)"
    if [ "$1" = matched ]; then
        : > "$d/exec-matched"
    elif [ $# -gt 0 ]; then   # no names (list unreadable): nothing to suggest from
        printf '%s\n' "$@" >> "$d/exec-candidates"
    fi
}

# The cmake target names a configured build dir can build, from the Ninja rule
# names (CXX_EXECUTABLE_LINKER__<target>_<Config>): executables and libraries,
# without the object files, the CTest phonies and the per-dir helpers.
__ninja_target_names() {  # <build-dir> → one name per line (empty if unknown)
    [ -f "$1/build.ninja" ] || return 0
    # The ninja CMake itself builds with (its cache), not the one on PATH: a
    # module load further down (gcc/16.1.0 on ARM) can drop ninja from PATH
    # while cmake --build still finds it through the cache -- the builds ran,
    # the list came back empty and every --exec pattern "matched no target".
    local _ninja
    _ninja=$(sed -n 's/^CMAKE_MAKE_PROGRAM:[A-Z]*=//p' "$1/CMakeCache.txt" 2>/dev/null)
    [ -x "$_ninja" ] || _ninja=$(command -v ninja || command -v ninja-build) || return 0
    "$_ninja" -C "$1" -t targets all 2>/dev/null \
      | sed -nE 's/^.*: CXX_(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY)_LINKER__(.*)$/\2/p' \
      | sed -E 's/_(Debug|Release|RelWithDebInfo|MinSizeRel)?$//' | sort -u
}

# --list-targets / --list-execs (compile_all.sh): what --target and --exec
# accept on this machine, then nothing built. Both honour --target=<glob>, and
# the executables --exec=<glob>. A configuration is "configured" when its
# directory has a build.ninja; only those have executables to list (the same
# `ninja -t targets all` list --exec is resolved against).
list_build_inventory() {  # <list targets: true|false> <list execs: true|false> <names...>
    local want_t=$1 want_e=$2; shift 2
    local root="${build_root:-$CHUNK_BUILD_ROOT}" name dir note shown=0 conf=0
    local is_arm_here=false
    [ "$(uname -m)" = "aarch64" ] && is_arm_here=true
    if [ "$want_t" = true ]; then
        echo "Configurations (--target=<glob>), in $root/cmake-build-<name>/$arch:"
        for name in "$@"; do
            [ -n "${CHUNK_BUILD_TARGET:-}" ] && ! __glob_list_match "$name" "$CHUNK_BUILD_TARGET" && continue
            dir="$root/cmake-build-$name/$arch"
            if [ -f "$dir/build.ninja" ]; then note="configured"; conf=$((conf + 1)); else note="-"; fi
            case "$name" in
                *oneapi*|*aocc*) [ "$is_arm_here" = true ] && note="$note, x86-64 only: not here" || note="$note, x86-64 only" ;;
                *acfl*)          [ "$is_arm_here" = true ] && note="$note, ARM only" || note="$note, ARM only: not here" ;;
                *nvhpc*)         note="$note, with --with-nvhpc" ;;
                *token*)         note="$note, with --with-token-sanitizer" ;;
                *ledger*)        note="$note, with --with-ledger" ;;
            esac
            printf '  %-58s %s\n' "$name" "$note"
            shown=$((shown + 1))
        done
        echo "$shown configuration(s), $conf configured here."
    fi
    if [ "$want_e" = true ]; then
        [ "$want_t" = true ] && echo
        echo "Targets (--exec=<glob>) of the configured build dirs:"
        local targets t kept any=false
        for name in "$@"; do
            [ -n "${CHUNK_BUILD_TARGET:-}" ] && ! __glob_list_match "$name" "$CHUNK_BUILD_TARGET" && continue
            dir="$root/cmake-build-$name/$arch"
            [ -f "$dir/build.ninja" ] || continue
            mapfile -t targets < <(__ninja_target_names "$dir")
            kept=()
            for t in "${targets[@]}"; do
                [ -n "${CHUNK_BUILD_EXEC:-}" ] && ! __glob_list_match "$t" "$CHUNK_BUILD_EXEC" && continue
                kept+=("$t")
            done
            [ ${#kept[@]} -eq 0 ] && continue
            any=true
            echo "  $name (${#kept[@]}):"
            if command -v column >/dev/null 2>&1; then
                printf '%s\n' "${kept[@]}" | column -c "${COLUMNS:-120}" | sed 's/^/      /'
            else
                printf '      %s\n' "${kept[@]}"
            fi
        done
        [ "$any" = true ] || echo "  none: no selected configuration is configured here${CHUNK_BUILD_EXEC:+ with a target matching --exec=$CHUNK_BUILD_EXEC} (a first run of compile_all.sh configures them)"
    fi
}

# End of run: the verdict --target / --exec could not give up front. Returns 1
# (and prints the error) when a filter let nothing through at all.
check_arg_epilogue() {
    [ "${CHUNK_ARGS_CHECKED_BY_PARENT:-}" = 1 ] && return 0   # the parent's job
    local d rc=0; d="$(__slot_dir)"
    if [ -n "${CHUNK_BUILD_TARGET:-}" ] && [ ! -f "$d/target-matched" ]; then
        echo "ERROR: --target=$CHUNK_BUILD_TARGET is a known name but no configuration was selected in this run" >&2
        echo "       (family disabled by --no-<c>/--only=<c>, --debug-only, or not built on this architecture?)" >&2
        rc=1
    fi
    if [ -n "${CHUNK_BUILD_EXEC:-}" ] && [ "${DRYRUN:-false}" != true ] && [ ! -f "$d/exec-matched" ] \
       && [ -s "$d/pool-others" ]; then
        # The other runs of the pool built the other dirs: theirs is the verdict.
        echo "[WARN] --exec=$CHUNK_BUILD_EXEC matches no target in the build dirs of this run" \
             "(the other runs of pool $CHUNK_POOL had the others)"
    elif [ -n "${CHUNK_BUILD_EXEC:-}" ] && [ "${DRYRUN:-false}" != true ] && [ ! -f "$d/exec-matched" ]; then
        echo "ERROR: --exec=$CHUNK_BUILD_EXEC matches no target in any selected build dir" >&2
        if [ -s "$d/exec-candidates" ]; then
            local _cands=()   # the targets of the dirs where it was looked up
            mapfile -t _cands < <(sort -u "$d/exec-candidates")
            echo "       did you mean: $(__closest_names "$(__first_unmatched "$CHUNK_BUILD_EXEC" "${_cands[@]}" || echo "$CHUNK_BUILD_EXEC")" "${_cands[@]}" | paste -sd' ')" >&2
        else
            echo "       (no target list could be read: build dir not configured, or no ninja to list it with)" >&2
        fi
        rc=1
    fi
    rm -f "$d/target-matched" "$d/exec-matched" "$d/exec-candidates"
    return $rc
}

declare -A JOB_NAME JOB_LOG JOB_T0 JOB_SLOT
# JOB_ADOPTED[pid]=1: a build started by compile_all_gnu.sh and handed over to
# this process (adopt_handoff). Not our child: `wait` cannot see it, so its end
# is read from <log>.rc, which launch_build's wrapper writes as the build exits.
declare -A JOB_ADOPTED
JOB_SLOT_PENDING=""
LOG_DIR=""
N_FAILED=0

# ─── Concurrency cap ─────────────────────────────────────────────────────────
# Without a cap, every compile_with_cmake launched its ninja immediately: 20
# build dirs x CMAKE_BUILD_PARALLEL_LEVEL compilers all resident at once, each
# holding a template-heavy TU in memory. The node ends up thrashing and every
# build crawls in lockstep (observed: 20 builds all at ~55% after 560s).
#
# CHUNK_MAX_JOBS caps how many build DIRS run at a time; launch_build blocks
# until a slot frees. The core budget is then split across those slots instead
# of being multiplied by them, so total compiler processes stay near the core
# count whatever the number of configurations.
#
# Override either knob from the environment: CHUNK_MAX_JOBS=1 serialises
# entirely (useful when a build gets OOM-killed), and an explicitly set
# CMAKE_BUILD_PARALLEL_LEVEL is always respected as-is.
# Remember whether --jobs / CHUNK_MAX_JOBS was given: only the default is
# narrowed: to what --target selects, and when the budget is too small for
# it (both below).
__max_jobs_given="${CHUNK_MAX_JOBS:+1}"
CHUNK_MAX_JOBS="${CHUNK_MAX_JOBS:-4}"
# Fewest compile jobs a build should get before the default number of builds
# at a time is lowered (see __narrow_slots_to_budget).
CHUNK_MIN_JOBS_PER_BUILD="${CHUNK_MIN_JOBS_PER_BUILD:-3}"

# How many cores to plan for. nproc is the right answer: it already reflects the
# CPU affinity mask, so taskset / scheduler placement are respected.
#
# NOT the cgroup quota. An earlier version divided the cgroup CPU quota by its
# period and used that -- on a 288-core node it reported 1 usable core and gave
# every build a single compile job. The quota throttles CPU TIME on a shared
# node; it is not a bound on how many compilers may run. It is reported below
# for information only, never used to size the build.
__usable_cores() {
    local list n
    # Count the CPUs in the affinity mask, straight from the kernel.
    #
    # NOT nproc: it also honours OMP_NUM_THREADS, so a shell that exported
    # OMP_NUM_THREADS=1 (as every reproduction run here does) makes nproc answer
    # 1 while Cpus_allowed_list says "0-63,128-191" -- 128 CPUs. That is how a
    # 256-core node ended up compiling one TU at a time.
    if [ -r /proc/self/status ]; then
        list=$(awk -F'\t' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null)
        if [ -n "$list" ]; then
            n=$(printf '%s' "$list" | awk -F, '{
                    total = 0
                    for (i = 1; i <= NF; i++) {
                        if (split($i, r, "-") == 2) total += r[2] - r[1] + 1
                        else                        total += 1
                    }
                    print total
                 }')
            [ "${n:-0}" -ge 1 ] 2>/dev/null && { echo "$n"; return; }
        fi
    fi
    # Fall back to nproc, ignoring OMP_NUM_THREADS if we can.
    env -u OMP_NUM_THREADS nproc 2>/dev/null || nproc 2>/dev/null || echo 8
}

# Cgroup quota, for the informational line only. Empty when there is none.
__cgroup_quota() {
    local q p
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r q p < /sys/fs/cgroup/cpu.max 2>/dev/null
        if [ "${q:-max}" != "max" ] && [ "${p:-0}" -gt 0 ] 2>/dev/null; then
            echo "$(( q / p ))"; return
        fi
    fi
    if [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
        q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)
        p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null)
        if [ "${q:--1}" -gt 0 ] 2>/dev/null && [ "${p:-0}" -gt 0 ] 2>/dev/null; then
            echo "$(( q / p ))"; return
        fi
    fi
    echo ""
}

# How many compilers the available MEMORY can hold. On this code base a single
# cc1plus on the heavy template TUs peaks in the gigabytes, so the core count is
# not the binding constraint: 128 concurrent compilers on a node whose free RAM
# fits 40 will swap, and every build stalls before finishing its first TU (the
# status line then sits at "starting..." for ten minutes because ninja has not
# completed a single edge).
#
# Budget CHUNK_MEM_PER_JOB_MB per compiler, default 3 GB: one gcc -O3 -g
# cc1plus on bench_phase_compute.cpp peaks at ~2.8 GB (measured, gcc 13), so the
# old 2 GB default under-budgeted every build. Sanitizer builds get their own
# budget, CHUNK_MEM_PER_JOB_MB_SANITIZER (default twice the above): ASan+UBSan
# peaks higher (~3.6 GB on the same TU) and gcc 15 / shrink_bench.cpp higher
# still -- those were the builds OOM-killed at --jobs=1; gcc 16.2, RelWithDebInfo:
# 5.4 GB on shrink_bench_omp_zero_any_dyn's unity TU. ThreadSanitizer builds
# (a *thread-sanitizer* name) get CHUNK_MEM_PER_JOB_MB_TSAN, default 1.5 times
# CHUNK_MEM_PER_JOB_MB: 4.1 GB on that TU, 3.3 GB on the validation unity
# TUs (same measure), so 6 GB left a third of their memory idle. Raise any of
# them if a build still gets killed ("Killed signal terminated program cc1plus").
CHUNK_MEM_PER_JOB_MB="${CHUNK_MEM_PER_JOB_MB:-3072}"
CHUNK_MEM_PER_JOB_MB_SANITIZER="${CHUNK_MEM_PER_JOB_MB_SANITIZER:-$(( 2 * CHUNK_MEM_PER_JOB_MB ))}"
CHUNK_MEM_PER_JOB_MB_TSAN="${CHUNK_MEM_PER_JOB_MB_TSAN:-$(( 3 * CHUNK_MEM_PER_JOB_MB / 2 ))}"

# Memory left under the tightest cgroup limit of this process, in MB; empty when
# no limit applies (or none can be read). /proc/meminfo describes the whole
# NODE: inside a batch allocation (Slurm puts the job in a memory-limited
# cgroup) MemAvailable can be several times what the job may actually use, and
# the derived job count then OOM-kills its own compilers. The limit may sit on
# any ancestor (job, step, task), so the whole chain up to the root is walked
# and the smallest headroom wins. Reclaimable page cache (inactive_file) is
# counted as free, as MemAvailable does.
__cgroup_mem_avail_mb() {
    local base path dir lim cur inact avail best=""
    if [ -r /sys/fs/cgroup/cgroup.controllers ]; then
        # cgroup v2 (unified): "0::<path>"
        base=/sys/fs/cgroup
        path=$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup 2>/dev/null)
        dir="$base${path%/}"
        while [ -n "$dir" ]; do
            if [ -r "$dir/memory.max" ]; then
                lim=$(cat "$dir/memory.max" 2>/dev/null)
                if [ -n "$lim" ] && [ "$lim" != max ]; then
                    cur=$(cat "$dir/memory.current" 2>/dev/null)
                    inact=$(awk '$1 == "inactive_file" {print $2; exit}' "$dir/memory.stat" 2>/dev/null)
                    avail=$(( (lim - ${cur:-0} + ${inact:-0}) / 1048576 ))
                    [ "$avail" -lt 0 ] && avail=0
                    if [ -z "$best" ] || [ "$avail" -lt "$best" ]; then best=$avail; fi
                fi
            fi
            [ "$dir" = "$base" ] && break
            dir=${dir%/*}
        done
    else
        # cgroup v1: the "memory" controller line, "<id>:...memory...:<path>"
        base=/sys/fs/cgroup/memory
        [ -d "$base" ] || { echo ""; return; }
        path=$(awk -F: '$2 ~ /(^|,)memory(,|$)/ {print $3; exit}' /proc/self/cgroup 2>/dev/null)
        dir="$base${path%/}"
        while [ -n "$dir" ]; do
            if [ -r "$dir/memory.limit_in_bytes" ]; then
                lim=$(cat "$dir/memory.limit_in_bytes" 2>/dev/null)
                # "Unlimited" reads as ~2^63 rounded down to a page.
                if [ -n "$lim" ] && [ "$lim" -lt 1152921504606846976 ] 2>/dev/null; then
                    cur=$(cat "$dir/memory.usage_in_bytes" 2>/dev/null)
                    inact=$(awk '$1 == "total_inactive_file" {print $2; exit}' "$dir/memory.stat" 2>/dev/null)
                    avail=$(( (lim - ${cur:-0} + ${inact:-0}) / 1048576 ))
                    [ "$avail" -lt 0 ] && avail=0
                    if [ -z "$best" ] || [ "$avail" -lt "$best" ]; then best=$avail; fi
                fi
            fi
            [ "$dir" = "$base" ] && break
            dir=${dir%/*}
        done
    fi
    echo "$best"
}

# Memory the builds may use, in MB: the smaller of the node's MemAvailable and
# the cgroup headroom. Sets __mem_mb (empty when neither can be read) and
# __mem_source (which one won, for the [JOBS] line). Globals rather than an
# echo: a $(...) subshell would lose __mem_source.
__mem_avail_mb() {
    local node="" cg
    if [ -r /proc/meminfo ]; then
        node=$(awk '/^MemAvailable:/ {print int($2 / 1024); exit}' /proc/meminfo 2>/dev/null)
    fi
    cg="$(__cgroup_mem_avail_mb)"
    if [ -n "$cg" ] && { [ -z "$node" ] || [ "$cg" -lt "$node" ]; }; then
        __mem_mb=$cg;   __mem_source="cgroup limit"
    else
        __mem_mb=$node; __mem_source="MemAvailable"
    fi
}

# Compile jobs per build for a per-compiler budget of $1 MB, from the memory
# budget, the core budget and CHUNK_MAX_JOBS; at least 1.
__jobs_for_budget() {  # <mb-per-job>
    local cores=$__ncores n
    if [ -n "$__mem_mb" ]; then
        n=$(( __mem_mb / $1 ))
        [ "$n" -lt "$cores" ] && cores=$n
    fi
    n=$(( cores / CHUNK_MAX_JOBS ))
    [ "$n" -lt 1 ] && n=1
    echo "$n"
}

# A --target that keeps fewer configurations than CHUNK_MAX_JOBS leaves the
# other slots empty, and their share of the cores with them: --target=omp-gnu
# alone ran ONE build with a quarter of the budget (2 compile jobs on a
# 24-thread machine). Size the slots by what can actually run. An explicit
# --jobs is capped too: it is an upper bound on builds at a time, and slots
# beyond the selected builds only shrink each one's share (--target=omp-oneapi
# --jobs=160 compiled on 1 core out of 160).
if [ -n "${CHUNK_BUILD_TARGET:-}" ]; then
    __n_selected=0
    for __n in $(known_build_names "$(dirname "${BASH_SOURCE[0]}")/compile_all.sh" \
                                   "$(dirname "${BASH_SOURCE[0]}")/compile_all_gnu.sh"); do
        __target_wants "$__n" && __n_selected=$(( __n_selected + 1 ))
    done
    if [ "$__n_selected" -ge 1 ] && [ "$__n_selected" -lt "$CHUNK_MAX_JOBS" ]; then
        [ -n "$__max_jobs_given" ] && __capped_from=$CHUNK_MAX_JOBS
        CHUNK_MAX_JOBS="$__n_selected"
        export CHUNK_MAX_JOBS # compile_all_gnu.sh, run by compile_all.sh, shares the slots
    fi
fi

# Fewer builds at a time when the budget cannot feed the default number of
# them. A WSL with 23 GB of 24 threads had room for 6 compilers (3 GB each):
# 4 builds at a time got 6 / 4 = 1 job each -- 4 compilers out of 6, and as
# the builds finished at different times, often a single core busy. Lower the
# DEFAULT number of builds until each one gets CHUNK_MIN_JOBS_PER_BUILD jobs
# (2 builds x 3 jobs there); a --jobs / CHUNK_MAX_JOBS given explicitly is
# kept. Exported: compile_all_gnu.sh, run by compile_all.sh, shares the slots.
__narrow_slots_to_budget() {  # <mb-per-job>
    [ -n "$__max_jobs_given" ] && return 0
    local total=$__ncores slots
    if [ -n "$__mem_mb" ] && [ $(( __mem_mb / $1 )) -lt "$total" ]; then
        total=$(( __mem_mb / $1 ))
    fi
    slots=$(( total / CHUNK_MIN_JOBS_PER_BUILD ))
    [ "$slots" -lt 1 ] && slots=1
    if [ "$slots" -lt "$CHUNK_MAX_JOBS" ]; then
        __narrowed_from=$CHUNK_MAX_JOBS
        CHUNK_MAX_JOBS=$slots
        export CHUNK_MAX_JOBS
    fi
}

# CHUNK_PAR_DERIVED marks a level WE derived and exported: compile_all.sh
# exports CMAKE_BUILD_PARALLEL_LEVEL before delegating to compile_all_gnu.sh,
# which must re-derive (and size its sanitizer builds) rather than take that
# value for a user's explicit setting.
if [ -z "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ] || [ "${CHUNK_PAR_DERIVED:-}" = 1 ]; then
    __ncores="$(__usable_cores)"
    __mem_avail_mb
    __narrow_slots_to_budget "$CHUNK_MEM_PER_JOB_MB"
    CMAKE_BUILD_PARALLEL_LEVEL="$(__jobs_for_budget "$CHUNK_MEM_PER_JOB_MB")"
    CHUNK_SAN_PARALLEL_LEVEL="$(__jobs_for_budget "$CHUNK_MEM_PER_JOB_MB_SANITIZER")"
    CHUNK_TSAN_PARALLEL_LEVEL="$(__jobs_for_budget "$CHUNK_MEM_PER_JOB_MB_TSAN")"
    if [ -n "$__mem_mb" ] && [ $(( __mem_mb / CHUNK_MEM_PER_JOB_MB )) -lt "$__ncores" ]; then
        __derived="derived, limited by memory: ${__mem_mb} MB ($__mem_source) / ${CHUNK_MEM_PER_JOB_MB} MB per job"
    else
        __derived="derived, limited by cores"
    fi
    CHUNK_PAR_DERIVED=1
    export CMAKE_BUILD_PARALLEL_LEVEL CHUNK_PAR_DERIVED
else
    __ncores="$(__usable_cores)"
    # An explicit level is respected as-is, sanitizer builds included.
    CHUNK_SAN_PARALLEL_LEVEL=$CMAKE_BUILD_PARALLEL_LEVEL
    CHUNK_TSAN_PARALLEL_LEVEL=$CMAKE_BUILD_PARALLEL_LEVEL
    __derived="from the environment"
fi

# Say it out loud: this is the knob people get wrong, and a build that looks
# hung is usually one compiling with 1-2 cores.
printf '[JOBS] %s usable core(s), %s build(s) at a time, %s compile job(s) each (%s) -> ~%s compiler process(es)\n' \
       "$__ncores" "$CHUNK_MAX_JOBS" "$CMAKE_BUILD_PARALLEL_LEVEL" "$__derived" \
       "$(( CHUNK_MAX_JOBS * CMAKE_BUILD_PARALLEL_LEVEL ))"
if [ -n "${__capped_from:-}" ]; then
    printf '[JOBS] %s build(s) at a time instead of --jobs=%s: --target selects only %s configuration(s)\n' \
           "$CHUNK_MAX_JOBS" "$__capped_from" "$CHUNK_MAX_JOBS"
fi
if [ -n "${__narrowed_from:-}" ]; then
    printf '[JOBS] %s build(s) at a time instead of %s: the budget gives each at least %s job(s) (CHUNK_MIN_JOBS_PER_BUILD; --jobs=N overrides)\n' \
           "$CHUNK_MAX_JOBS" "$__narrowed_from" "$CHUNK_MIN_JOBS_PER_BUILD"
fi
if [ "$CHUNK_SAN_PARALLEL_LEVEL" != "$CMAKE_BUILD_PARALLEL_LEVEL" ]; then
    printf '[JOBS] sanitizer builds: %s compile job(s) each (%s MB per job, CHUNK_MEM_PER_JOB_MB_SANITIZER)\n' \
           "$CHUNK_SAN_PARALLEL_LEVEL" "$CHUNK_MEM_PER_JOB_MB_SANITIZER"
fi
if [ "$CHUNK_TSAN_PARALLEL_LEVEL" != "$CMAKE_BUILD_PARALLEL_LEVEL" ]; then
    printf '[JOBS] ThreadSanitizer builds: %s compile job(s) each (%s MB per job, CHUNK_MEM_PER_JOB_MB_TSAN)\n' \
           "$CHUNK_TSAN_PARALLEL_LEVEL" "$CHUNK_MEM_PER_JOB_MB_TSAN"
fi
__quota="$(__cgroup_quota)"
if [ -n "$__quota" ]; then
    printf '[JOBS] note: cgroup CPU quota is ~%s core-equivalent(s) of CPU TIME on this node.\n' "$__quota"
    printf '[JOBS]       that throttles throughput, not parallelism -- it does not size the build.\n'
fi
if [ "$CMAKE_BUILD_PARALLEL_LEVEL" -le 2 ] && [ "$CHUNK_MAX_JOBS" -gt 1 ]; then
    printf '[JOBS] only %s job(s) per build -- each configuration will take a long time.\n' \
           "$CMAKE_BUILD_PARALLEL_LEVEL"
    printf '[JOBS] fewer, wider builds are usually faster here: try --jobs=1 or --jobs=2.\n'
fi

# ─── Shared jobserver: the cores of the builds that ended go to the others ──
# A fixed share per build (above) is set when the build is launched, and ninja
# cannot widen its -j afterwards: with --jobs=16 on 64 cores each build got 4
# compile jobs, and the last ones, left running alone, compiled on 4 cores of
# 64 for half an hour. A GNU make jobserver fixes that: one pool of tokens for
# the whole run, a FIFO (--jobserver-auth=fifo:, as make 4.4 makes it). Every
# ninja >= 1.13 started WITHOUT -j joins it (an explicit -j makes ninja ignore
# it, measured), takes a token per compile job and gives it back when the job
# ends -- so the cores of a finished build go to the builds still running.
#
# Size: the budget above, the cores or what the memory holds at
# CHUNK_MEM_PER_JOB_MB per job. Each ninja also runs one job of its own
# without a token (measured: 4 tokens and 2 ninjas run 6 jobs), so the script
# holds one token for each build it starts on the pool, given back when the
# build ends (__js_reserve, the slot keeps the count): the total stays the
# budget, and the last build left gets all of it.
#
# A build whose ninja is older (its CMAKE_MAKE_PROGRAM, the one CMake
# configured it with) keeps its fixed -j and takes as many tokens out of the
# pool while it runs, so the total still holds. The sanitizer builds, when
# the memory is what limits them, have jobs that weigh
# CHUNK_MEM_PER_JOB_MB_SANITIZER / CHUNK_MEM_PER_JOB_MB tokens each, which a
# ninja cannot take: jobserver_broker.sh runs them on a pool of their own, one
# token of it per <weight> of the run's, filled and emptied as ninja's job ends
# show it (they used to keep a fixed -j, and the last ASan build, alone at the
# end, compiled on its launch share of the node).
# CHUNK_NINJA=<a ninja >= 1.13> configures the build dirs with that ninja
# (CMAKE_MAKE_PROGRAM). Each dir it changes rebuilds in full once: ninja 1.13
# writes its .ninja_log in format v7, and 1.11 and 1.13 each start over on the
# other's log (measured). Running the same dir with two ninjas alternately
# rebuilds it each time -- hence the ninja of the cache, never another one.
#
# CHUNK_JOBSERVER=off: the fixed shares only, as before. An explicit
# CMAKE_BUILD_PARALLEL_LEVEL also keeps them (it is respected as-is).
# The process that creates the pool (compile_all.sh, or compile_all_gnu.sh
# run alone) keeps it open and removes it on exit; compile_all_gnu.sh under
# compile_all.sh finds CHUNK_JOBSERVER_FIFO in its environment and joins it.
# Add <function> to the EXIT handlers (the slot pool's and the jobserver's
# both run, whichever is installed first).
__add_exit_trap() {  # <function>
    local prev
    prev=$(trap -p EXIT | sed -E "s/^trap -- '(.*)' EXIT$/\1/")
    trap "${prev:+$prev; }$1" EXIT
}
declare -A __JS_NINJA_OK
if [ -n "${CHUNK_NINJA:-}" ] && ! "$CHUNK_NINJA" --version >/dev/null 2>&1; then
    echo "ERROR: CHUNK_NINJA=$CHUNK_NINJA does not run here" >&2
    exit 2
fi
# Does this build dir's ninja take part in a jobserver (>= 1.13)?
__js_client() {  # <build-dir>
    local prog v major minor
    prog=$(sed -n 's/^CMAKE_MAKE_PROGRAM:[A-Z]*=//p' "$1/CMakeCache.txt" 2>/dev/null)
    [ -n "$prog" ] || return 1
    if [ -z "${__JS_NINJA_OK[$prog]:-}" ]; then
        __JS_NINJA_OK[$prog]=no
        v=$("$prog" --version 2>/dev/null)
        IFS=. read -r major minor _ <<< "$v"
        case "$major.$minor" in
            *[!0-9.]*|.*|*.) ;;
            *) { [ "$major" -gt 1 ] || { [ "$major" -eq 1 ] && [ "$minor" -ge 13 ]; }; } &&
                   __JS_NINJA_OK[$prog]=yes ;;
        esac
    fi
    [ "${__JS_NINJA_OK[$prog]}" = yes ]
}

# Put <n> tokens back into the pool. Opened read-write (<>): an open for
# writing alone would block if no process held the FIFO any more.
__js_give() {  # <n>
    [ "${1:-0}" -gt 0 ] 2>/dev/null && [ -p "${CHUNK_JOBSERVER_FIFO:-}" ] || return 0
    printf "%${1}s" "" | tr ' ' '+' 1<>"$CHUNK_JOBSERVER_FIFO"
}

# Take <n> tokens out of the pool for a build that does not use it (fixed -j),
# waiting for them as __wait_for_slot waits for a slot (display kept live, our
# ended builds reaped). Sets __JS_TAKEN.
__js_reserve() {  # <n>
    local want=$1 c
    __JS_TAKEN=0
    [ "$want" -gt 0 ] 2>/dev/null && [ -p "${CHUNK_JOBSERVER_FIFO:-}" ] || return 0
    __wait_tick_begin
    while [ "$__JS_TAKEN" -lt "$want" ]; do
        if IFS= read -r -N 1 -t 1 c 0<>"$CHUNK_JOBSERVER_FIFO" && [ -n "$c" ]; then
            __JS_TAKEN=$(( __JS_TAKEN + 1 ))
        else
            __wait_tick
        fi
    done
    __wait_tick_end
}

# The weight of a job of <mb> MB in tokens of <unit> MB: ceil(4 * mb / unit)
# quarters, reduced -- "1", "2", "3/2", "5/4" (at least 1).
__js_weight() {  # <mb> <unit>
    local num=$(( (4 * $1 + $2 - 1) / $2 )) den=4
    [ "$num" -le "$den" ] && { echo 1; return; }
    while [ $(( num % 2 )) -eq 0 ] && [ "$den" -gt 1 ]; do
        num=$(( num / 2 )) den=$(( den / 2 ))
    done
    if [ "$den" -eq 1 ]; then echo "$num"; else echo "$num/$den"; fi
}

# The tokens <k> jobs of weight <w> ("n" or "num/den") take: ceil(k * w).
__js_cost() {  # <k> <w>
    local num=${2%%/*} den=1
    [[ $2 == */* ]] && den=${2#*/}
    echo $(( ($1 * num + den - 1) / den ))
}

# ─── Memory gate: as many compilers as the free memory really holds ─────────
# The budgets above are the worst case of each kind of build, and most files
# need a third of it: an ASan and a TSan build ran 5 compilers on 24 cores with
# 27 GB free of 40. When the memory is what limits the run, every job weighs
# one token instead, and scripts/memory_gate.py decides which of the compilers
# may run: those whose expected peak, measured when the same object was last
# compiled (.compile_peaks.json in the build root, or CHUNK_COMPILE_PEAKS) or
# else the budget, fits in the memory free at that moment. The others wait
# stopped (SIGSTOP), at about 100 MB each. It adds tokens to the pool, up to
# one per core, as long as none waits.
#
# CHUNK_MEM_GATE=off, no python3 (>= 3.6) or no /proc: the budgets only.
# CHUNK_MEM_RESERVE_MB: what it leaves free (5 % of the memory, 1 to 8 GB).
# It is no child of ours: cancel_all and wait_all wait for our children.
__MEM_GATE="${CHUNK_SCRIPT_DIR:-$(dirname "${BASH_SOURCE[0]}")}/memory_gate.py"
__mem_gate_ok() {
    [ "${CHUNK_MEM_GATE:-on}" != off ] && command -v python3 >/dev/null 2>&1 &&
        python3 -I "$__MEM_GATE" --check >/dev/null 2>&1
}
__mem_gate_start() {  # <tokens in the pool> <tokens at most>
    local log
    log=$(mktemp "${TMPDIR:-/tmp}/chunk-memory-gate.XXXXXX") || return 1
    CHUNK_MEM_GATE_ID="$__HOST.$$"
    export CHUNK_MEM_GATE_ID
    # Started again if it is killed: it finds the stopped compilers in /proc.
    # The pid is the loop's, which hands the TERM on.
    __MEM_GATE_PID=$(
        CHUNK_MEM_PER_JOB_MB=$CHUNK_MEM_PER_JOB_MB CHUNK_MEM_PER_JOB_MB_SANITIZER=$CHUNK_MEM_PER_JOB_MB_SANITIZER \
        CHUNK_MEM_PER_JOB_MB_TSAN=$CHUNK_MEM_PER_JOB_MB_TSAN \
            bash -c 'trap "kill \$c 2>/dev/null; wait \$c; exit" TERM; trap "" INT HUP
                     while :; do "$@" & c=$!; wait $c && break; sleep 1; done' memory-gate \
            python3 -I "$__MEM_GATE" --id "$CHUNK_MEM_GATE_ID" --root "$$" --reserve "${CHUNK_MEM_RESERVE_MB:-0}" \
            --pool "$__js_fifo" --size "$1" --most "$2" \
            --history "${CHUNK_COMPILE_PEAKS:-${CHUNK_BUILD_ROOT:-.}/.compile_peaks.json}" </dev/null >"$log" 2>&1 &
        echo $!
    )
    __MEM_GATE_LOG=$log
    return 0
}
# End the gate, which continues every stopped compiler first; its summary line.
__mem_gate_stop() {
    [ -n "${__MEM_GATE_PID:-}" ] || return 0
    local n=0
    kill -TERM "$__MEM_GATE_PID" 2>/dev/null
    while kill -0 "$__MEM_GATE_PID" 2>/dev/null && [ "$n" -lt 50 ]; do
        sleep 0.1
        n=$(( n + 1 ))
    done
    __MEM_GATE_PID=""
    cat "$__MEM_GATE_LOG" 2>/dev/null
    rm -f "$__MEM_GATE_LOG"
}

if [ -z "${CHUNK_JOBSERVER_FIFO:-}" ] && [ "${CHUNK_JOBSERVER:-on}" != off ] && [ "${DRYRUN:-false}" != true ] &&
   [ "${CHUNK_PAR_DERIVED:-}" = 1 ] && command -v mkfifo >/dev/null 2>&1; then
    __js_size=$__ncores
    if [ -n "$__mem_mb" ] && [ $(( __mem_mb / CHUNK_MEM_PER_JOB_MB )) -lt "$__js_size" ]; then
        __js_size=$(( __mem_mb / CHUNK_MEM_PER_JOB_MB ))
    fi
    # The memory limits the run (its sanitizer builds at least): the gate, and
    # up to a token per core.
    __js_most=$__js_size __js_gate=no
    if [ -n "$__mem_mb" ] && [ "$__ncores" -ge 2 ] &&
       [ $(( __mem_mb / CHUNK_MEM_PER_JOB_MB_SANITIZER )) -lt "$__ncores" ] && __mem_gate_ok; then
        __js_gate=yes __js_most=$__ncores
    fi
    __js_fifo="${TMPDIR:-/tmp}/chunk-jobserver.$__HOST.$$"
    rm -f "$__js_fifo"
    if [ "$__js_most" -ge 2 ] && mkfifo -m 600 "$__js_fifo" 2>/dev/null && exec {__js_fd}<>"$__js_fifo"; then
        CHUNK_JOBSERVER_FIFO=$__js_fifo
        CHUNK_JOBSERVER_SIZE=$__js_size
        # Tokens per sanitizer job: 1 when the memory holds a sanitizer job per
        # core, else the ratio of the two budgets, rounded up to a quarter of a
        # token and written as a fraction (3/2 for 4608 / 3072 MB): a whole
        # number of tokens made a 1.5 job weigh 2, a quarter of the memory idle.
        # The ThreadSanitizer builds alike, on their own budget.
        CHUNK_JOBSERVER_SAN_WEIGHT=1 CHUNK_JOBSERVER_TSAN_WEIGHT=1
        if [ -n "$__mem_mb" ] && [ $(( __mem_mb / CHUNK_MEM_PER_JOB_MB_SANITIZER )) -lt "$__ncores" ]; then
            CHUNK_JOBSERVER_SAN_WEIGHT=$(__js_weight "$CHUNK_MEM_PER_JOB_MB_SANITIZER" "$CHUNK_MEM_PER_JOB_MB")
        fi
        if [ -n "$__mem_mb" ] && [ $(( __mem_mb / CHUNK_MEM_PER_JOB_MB_TSAN )) -lt "$__ncores" ]; then
            CHUNK_JOBSERVER_TSAN_WEIGHT=$(__js_weight "$CHUNK_MEM_PER_JOB_MB_TSAN" "$CHUNK_MEM_PER_JOB_MB")
        fi
        if [ "$__js_gate" = yes ]; then
            if __mem_gate_start "$__js_size" "$__js_most"; then
                __add_exit_trap __mem_gate_stop
                CHUNK_JOBSERVER_SIZE=$__js_most
                CHUNK_JOBSERVER_SAN_WEIGHT=1 CHUNK_JOBSERVER_TSAN_WEIGHT=1
                printf '[JOBS] memory gate: up to %s compile job(s) instead of %s, as many as the free memory holds (CHUNK_MEM_GATE=off: the budgets above)\n' \
                       "$__js_most" "$__js_size"
            fi
        fi
        export CHUNK_JOBSERVER_FIFO CHUNK_JOBSERVER_SIZE CHUNK_JOBSERVER_SAN_WEIGHT CHUNK_JOBSERVER_TSAN_WEIGHT
        __js_give "$__js_size"
        __js_cleanup() {
            [ -n "${__js_fd:-}" ] && exec {__js_fd}<&-
            rm -f "$CHUNK_JOBSERVER_FIFO" "$CHUNK_JOBSERVER_FIFO.added"
        }
        __add_exit_trap __js_cleanup
        printf '[JOBS] jobserver: %s compile job(s) shared by the builds (ninja >= 1.13), a build that ends leaves its cores to the others\n' \
               "$__js_size"
    else
        rm -f "$__js_fifo"
    fi
    unset __js_size __js_fifo __js_most __js_gate
fi
unset __ncores __derived __quota __mem_mb __mem_source __narrowed_from __capped_from

launch_build() {  # <build-dir> [cmake --build extra args…]
    local dir=$1; shift
    # Readable name: the cmake-build-* path component, without prefix or $arch.
    local name=${dir#"$build_root"/}; name=${name%%/*}; name=${name#cmake-build-}
    __TARGET_SEEN=$(( __TARGET_SEEN + 1 ))
    if ! __target_wants "$name"; then
        # Counted, not printed: target_filter_summary() says how many were
        # skipped, once, instead of a line per configuration.
        __PENDING_HEADER=""
        return 0
    fi
    __TARGET_KEPT=$(( __TARGET_KEPT + 1 ))
    : > "$(__slot_dir)/target-matched"   # seen by check_arg_epilogue
    if ! __pool_claim "$name" say; then   # --pool: another run builds it
        __PENDING_HEADER=""
        return 0
    fi
    __flush_header
    if [ "$DRYRUN" = true ]; then
        # Trailing shell comment: the echoed line stays copy-pastable as-is.
        local _dry_exec=""
        if [ -n "${CHUNK_BUILD_EXEC:-}" ]; then
            case "$CHUNK_BUILD_EXEC" in
                *[*?[,]*) _dry_exec="--target <targets matching '$CHUNK_BUILD_EXEC'> " ;;
                *)       _dry_exec="--target $CHUNK_BUILD_EXEC " ;;
            esac
        fi
        echo "cmake --build $dir ${_dry_exec}$*  # → log $name.log"
        return
    fi
    # No build.ninja: the configure did not produce one -- it failed (run_cmd
    # goes on to launch_build whatever its cmake returned; its error is on the
    # screen, above), or never ran (--build on a dir never configured). Said
    # here, as a failure, instead of a ninja whose log only reads "loading
    # 'build.ninja': No such file or directory" -- which hid that llvm 22 on the
    # Turin nodes has no OpenMP runtime behind ten omp-llvm "build" failures.
    if [ ! -f "$dir/build.ninja" ]; then
        __clear_status
        N_FAILED=$(( N_FAILED + 1 ))
        printf '[FAIL] %-50s not configured: %s\n' "$name" \
               "$([ "${BUILD_ONLY:-false}" = true ] && echo "--build on a dir never configured" \
                  || echo "its cmake configure failed, the error is on the screen above")"
        __PENDING_HEADER=""
        return 0
    fi
    # --exec=<glob>: build only the Ninja target(s) matching <glob> (e.g. one
    # executable, or a family like '*_dyn' / '*_256') instead of the whole build
    # dir. CHUNK_BUILD_EXEC holds the pattern. A literal name (no glob chars) is
    # passed straight through — cheapest path, unchanged behaviour. A pattern is
    # resolved against the real target list (`ninja -t targets all`) so we can
    # feed cmake several concrete `--target` names (cmake --build --target does
    # NOT accept globs). ${x:+...} expands to nothing when unset, so the default
    # (build everything) is byte-identical.
    # Resolved BEFORE the slot is taken: a dir that turns out to build nothing
    # returns from here without holding a slot.
    local _exec_target=()
    if [ -n "${CHUNK_BUILD_EXEC:-}" ]; then
        # The dir's real targets, when it is configured (else we cannot check
        # and a literal name goes through as before).
        local _names=() _t
        mapfile -t _names < <(__ninja_target_names "$dir")
        case "$CHUNK_BUILD_EXEC" in
            *[*?[,]*)
                # Pattern, or a comma-separated list of names and patterns:
                # every matching target, fed to cmake as concrete names
                # (cmake --build --target does NOT accept globs).
                local _matches=()
                for _t in "${_names[@]}"; do
                    __glob_list_match "$_t" "$CHUNK_BUILD_EXEC" && _matches+=(--target "$_t")
                done
                # Not configured yet (no target list): a list of plain names
                # goes through as is, as a single plain name does below.
                if [ ${#_names[@]} -eq 0 ]; then
                    case "$CHUNK_BUILD_EXEC" in
                        *[*?[]*) ;;
                        *)
                            local _lit
                            IFS=, read -r -a _lit <<< "$CHUNK_BUILD_EXEC"
                            for _t in "${_lit[@]}"; do
                                [ -n "$_t" ] && _matches+=(--target "$_t")
                            done
                            ;;
                    esac
                fi
                # An element of a list that matches nothing here: said, per
                # dir, even when the others matched (a typo would otherwise
                # vanish in the list).
                if [ ${#_names[@]} -gt 0 ] && [ ${#_matches[@]} -gt 0 ]; then
                    local _miss
                    _miss=$(__first_unmatched "$CHUNK_BUILD_EXEC" "${_names[@]}") &&
                        printf '[WARN] %-40s no Ninja target matches %s (from --exec=%s)\n' \
                               "$name" "$_miss" "$CHUNK_BUILD_EXEC"
                fi
                if [ ${#_matches[@]} -eq 0 ]; then
                    if [ ${#_names[@]} -eq 0 ]; then
                        printf '[WARN] %-40s target list unreadable, cannot resolve --exec=%s (building nothing here)\n' \
                               "$name" "$CHUNK_BUILD_EXEC"
                    else
                        printf '[WARN] %-40s no Ninja target matches --exec=%s (building nothing here)\n' \
                               "$name" "$CHUNK_BUILD_EXEC"
                    fi
                    # Nothing matched: skip this build dir entirely rather than
                    # falling back to a full build (which would surprise the user).
                    __exec_record "${_names[@]}"
                    return 0
                fi
                _exec_target=("${_matches[@]}")
                ;;
            *)
                # Literal target name: looked up when the list is known, so a
                # typo is a [WARN] here and an error at the end (with the
                # closest name) instead of a ninja "unknown target" in a log.
                if [ ${#_names[@]} -gt 0 ]; then
                    local _found=false
                    for _t in "${_names[@]}"; do
                        [ "$_t" = "$CHUNK_BUILD_EXEC" ] && { _found=true; break; }
                    done
                    if [ "$_found" = false ]; then
                        printf '[WARN] %-40s no Ninja target named --exec=%s (building nothing here)\n' \
                               "$name" "$CHUNK_BUILD_EXEC"
                        __exec_record "${_names[@]}"
                        return 0
                    fi
                fi
                _exec_target=(--target "$CHUNK_BUILD_EXEC")
                ;;
        esac
        __exec_record matched
    fi
    # Wait for a free slot BEFORE starting: this is what keeps the node from
    # running every configuration at once.
    __wait_for_slot

    if [ -z "$LOG_DIR" ]; then
        LOG_DIR="$build_root/logs/$(date +%Y%m%d-%H%M%S)-$__HOST-$$"
        mkdir -p "$LOG_DIR"
        echo "[INFO] build logs → $LOG_DIR"
    fi
    local log="$LOG_DIR/$name.log"
    # setsid: dedicated session (pgid = pid) → the INT trap can kill the whole
    # tree (cmake + ninja + compilers) via kill -- -pid. Since the child is not
    # a group leader, setsid execs without forking: $! remains our direct child
    # (wait/kill -0 unchanged).
    #
    # Sanitizer builds run fewer compile jobs: each cc1plus needs more memory
    # (CHUNK_MEM_PER_JOB_MB_SANITIZER, CHUNK_MEM_PER_JOB_MB_TSAN for TSan). Passed through the environment of this
    # one cmake --build, so the other builds keep CMAKE_BUILD_PARALLEL_LEVEL.
    local _par=$CMAKE_BUILD_PARALLEL_LEVEL _weight=1
    case "$name" in
        *thread-sanitizer*) _par=${CHUNK_TSAN_PARALLEL_LEVEL:-$CMAKE_BUILD_PARALLEL_LEVEL}
                            _weight=${CHUNK_JOBSERVER_TSAN_WEIGHT:-1} ;;
        *sanitizer*) _par=${CHUNK_SAN_PARALLEL_LEVEL:-$CMAKE_BUILD_PARALLEL_LEVEL}
                     _weight=${CHUNK_JOBSERVER_SAN_WEIGHT:-1} ;;
    esac
    # The shared jobserver (see __js_client): no -j, the pool's tokens, and one
    # token held for the job ninja runs without one. Else the fixed -j, and as
    # many tokens held while it runs. The slot keeps the count; __slot_release
    # gives them back.
    local _par_env=(CMAKE_BUILD_PARALLEL_LEVEL="$_par") _how="$_par compile jobs" _broker=()
    if [ -p "${CHUNK_JOBSERVER_FIFO:-}" ]; then
        local _want
        if [ "$_weight" = 1 ] && __js_client "$dir"; then
            _want=1
            _par_env=(-u CMAKE_BUILD_PARALLEL_LEVEL
                      MAKEFLAGS="-j$CHUNK_JOBSERVER_SIZE --jobserver-auth=fifo:$CHUNK_JOBSERVER_FIFO")
            _how="jobserver, up to $CHUNK_JOBSERVER_SIZE compile jobs"
        elif __js_client "$dir"; then
            # Jobs that weigh <weight> tokens: jobserver_broker.sh gives ninja
            # a pool of its own, one token of it per <weight> of the run's,
            # and ceil(<weight>) tokens held for the job ninja runs without one.
            _want=$(__js_cost 1 "$_weight")
            _broker=("$CHUNK_SCRIPT_DIR/jobserver_broker.sh" "$_weight")
            _par_env=(-u CMAKE_BUILD_PARALLEL_LEVEL -u MAKEFLAGS)
            local _max_jobs=1
            while [ "$(__js_cost $(( _max_jobs + 1 )) "$_weight")" -le "$CHUNK_JOBSERVER_SIZE" ]; do
                _max_jobs=$(( _max_jobs + 1 ))
            done
            _how="jobserver, $_weight tokens per job, up to $_max_jobs compile jobs"
        else
            _want=$(__js_cost "$_par" "$_weight")
            [ "$_want" -gt "$CHUNK_JOBSERVER_SIZE" ] && _want=$CHUNK_JOBSERVER_SIZE
            [ "$_weight" = 1 ] && _how="$_par compile jobs, its ninja is older than 1.13: no jobserver"
        fi
        __js_reserve "$_want"
        [ -n "$JOB_SLOT_PENDING" ] && [ "$__JS_TAKEN" -gt 0 ] &&
            printf '%s' "$__JS_TAKEN" > "$JOB_SLOT_PENDING/tokens"
    fi
    # The wrapper writes the build's exit status to <log>.rc as it exits: what
    # lets a process that is not the build's parent -- compile_all.sh adopting
    # the gnu builds still running (adopt_handoff) -- know when it ended and how.
    rm -f "$log.rc"
    local _run=(bash -c '__rc_file=$1; shift; "$@"; __rc=$?; printf "%s\n" "$__rc" > "$__rc_file"; exit "$__rc"'
                chunk-build "$log.rc" "${_broker[@]}" cmake --build "$dir" "${_exec_target[@]}" "$@")
    if command -v setsid >/dev/null 2>&1; then
        env "${_par_env[@]}" setsid "${_run[@]}" >"$log" 2>&1 &
    else
        env "${_par_env[@]}" "${_run[@]}" >"$log" 2>&1 &
    fi
    local pid=$!
    JOB_NAME[$pid]=$name
    JOB_LOG[$pid]=$log
    JOB_T0[$pid]=$SECONDS
    JOB_SLOT[$pid]="$JOB_SLOT_PENDING"   # released by __report_job
    JOB_SLOT_PENDING=""
    printf '[LAUNCH] %s (pid %d, %s)\n' "$name" "$pid" "$_how"
}

# ^C: async jobs start with SIGINT ignored (POSIX behavior of non-interactive
# shells), so a Ctrl-C alone would kill the script and leave every ninja
# running, silently since their output goes to the logs. cancel_all kills each build
# group (setsid session) then exits. Installed at source time: applies to
# compile_all.sh AND compile_all_gnu.sh (each kills its own jobs, both receive
# the terminal's INT).
cancel_all() {
    trap - INT TERM   # no re-entrance
    __clear_status
    echo
    echo "[INT] interrupted — stopping in-flight builds:"
    local pid
    for pid in "${!JOB_NAME[@]}"; do
        printf '       stop %-50s (pid %d)\n' "${JOB_NAME[$pid]}" "$pid"
        # Whole group when in a dedicated session; fall back to the bare pid.
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        __slot_release "${JOB_SLOT[$pid]:-}"
    done
    __mem_gate_stop    # a stopped compiler ends on no signal but KILL
    wait 2>/dev/null   # reap before returning (no zombie orphans)
    echo "[INT] builds stopped (logs kept in $LOG_DIR)"
    exit 130
}
trap cancel_all INT TERM

# ─── Live progress ───────────────────────────────────────────────────────────
# Ninja writes its "[N/M] ..." progress into each build log; we re-read the log
# tails periodically and render one [RUN ] line per in-flight build. On a real
# terminal (auto-detected, override with BUILD_STATUS=on|off) the block is
# redrawn in place with ANSI cursor moves every ~2s; otherwise a plain snapshot
# is printed every ~30s (safe for redirected output / CI logs).
BUILD_STATUS="${BUILD_STATUS:-auto}"
__STATUS_N=0   # lines currently on screen (ANSI mode)

__status_enabled() {
    case "$BUILD_STATUS" in
        on)  return 0 ;;
        off) return 1 ;;
        *)   [ -t 1 ] && [ "${TERM:-dumb}" != dumb ] ;;
    esac
}

__term_cols() {  # terminal width, re-read every draw (a window can be resized)
    local c
    c=$(tput cols 2>/dev/null) || c=""
    [ -n "$c" ] || c=${COLUMNS:-80}
    [ "$c" -gt 20 ] 2>/dev/null || c=80
    printf '%s' "$c"
}

__clear_status() {  # erase the previously drawn [RUN ] block (ANSI mode only)
    [ "$__STATUS_N" -gt 0 ] || return 0
    printf '\033[%dA\033[J' "$__STATUS_N"
    __STATUS_N=0
}

__job_progress() {  # <log> → "[N/M] (P%)" from the log tail, or "configuring…"
    local prog n m
    prog=$(tail -c 8192 "$1" 2>/dev/null | grep -oE '\[[0-9]+/[0-9]+\]' | tail -1)
    if [ -z "$prog" ]; then printf 'starting…'; return; fi
    n=${prog#[}; m=${n#*/}; m=${m%]}; n=${n%%/*}
    if [ "$m" -gt 0 ] 2>/dev/null; then
        printf '%s (%d%%)' "$prog" $(( 100 * n / m ))
    else
        printf '%s' "$prog"
    fi
}

__draw_status() {  # one [RUN ] line per tracked job, pid-sorted (stable order)
    # Every line is TRUNCATED to the terminal width. __clear_status erases by
    # moving up __STATUS_N ROWS, so a line that wraps makes the block taller
    # than the count and the erase lands in the middle of it: the display then
    # scrolls one block per refresh instead of redrawing in place. The old
    # format was exactly 80 columns wide with the longest config name
    # ("omp-gnu-relwithdebinfo-std-alloc-address-sanitizer", 49 chars), which
    # wrapped on every 80-column terminal. The name field now takes whatever
    # room is left, and the line is cut to width - 1 whatever happens.
    local pid dt line cols name_w
    local cols=$(__term_cols)
    local lines=0
    # "[RUN ] " + name + " " + "9999s" + "  " + "[1234/5678] (100%)" -> the name
    # gets the rest, never less than 12 columns.
    local name
    name_w=$(( cols - 34 ))
    [ "$name_w" -ge 12 ] || name_w=12
    for pid in $(printf '%s\n' "${!JOB_NAME[@]}" | sort -n); do
        dt=$(( SECONDS - JOB_T0[$pid] ))
        # A name too long is cut at the FRONT, not the back: these names share
        # long prefixes (omp-gnu-, omp-llvm-) and differ at the end, so
        # "omp-gnu-relwithdebinfo-std-alloc-address-sanitizer" and its
        # -thread-sanitizer twin are told apart by their last characters.
        name=${JOB_NAME[$pid]}
        [ "${#name}" -le "$name_w" ] || name="…${name: -$(( name_w - 1 ))}"
        line=$(printf '[RUN ] %-*s %4ds  %s' "$name_w" "$name" "$dt" \
                      "$(__job_progress "${JOB_LOG[$pid]}")")
        printf '%.*s\n' "$(( cols - 1 ))" "$line"
        lines=$(( lines + 1 ))
    done
    __STATUS_N=$lines
}

__report_job() {  # <pid> <rc> — print the status and remove the job from the table
    local pid=$1 rc=$2
    __clear_status
    local name=${JOB_NAME[$pid]}
    local dt=$(( SECONDS - JOB_T0[$pid] ))
    if [ "$rc" -eq 0 ]; then
        printf '[ OK ] %-50s %4ds\n' "$name" "$dt"
    else
        N_FAILED=$(( N_FAILED + 1 ))
        printf '[FAIL] %-50s %4ds  rc=%d  → %s\n' "$name" "$dt" "$rc" "${JOB_LOG[$pid]}"
        # Show the ERROR, not the end of the file. `tail -n 8` was misleading:
        # one gcc warning on an inline template takes ten lines of "inlined
        # from" chain, so the tail of the log showed a harmless warning while
        # the real error, higher up, stayed invisible -- time was lost
        # suspecting a -Werror these configurations do not have (it needs
        # CHUNK_WERROR AND the Debug type). Hence: ninja's first "FAILED:"
        # block, else the first "error:" line, and the tail when there is
        # neither (configure failure, OOM kill, rc=127...).
        local __log=${JOB_LOG[$pid]} __ln
        __ln=$(grep -n -m1 -E '^FAILED:|(^|[ /])[Ee]rror:' "$__log" 2>/dev/null | cut -d: -f1)
        if [ -n "$__ln" ]; then
            echo "       ── first error (line $__ln) ──"
            sed -n "${__ln},$((__ln + 14))p" "$__log" | sed 's/^/       /'
        else
            echo '       ── last lines (no error line found) ──'
            tail -n 8 "$__log" | sed 's/^/       /'
        fi
    fi
    __slot_release "${JOB_SLOT[$pid]:-}"
    unset "JOB_NAME[$pid]" "JOB_LOG[$pid]" "JOB_T0[$pid]" "JOB_SLOT[$pid]" "JOB_ADOPTED[$pid]"
}

# Reap exactly ONE finished tracked job and report it. Returns 0 if a job was
# reaped, 1 otherwise (untracked child, or nothing left). Shares the pid-scan
# trick documented in wait_all: `wait -n` tells us a child ended, and the
# tracked pid that no longer answers kill -0 is the one it belongs to.
__reap_one() {
    local rc reaped pid alive
    wait -n; rc=$?
    reaped=""
    if __find_ended "$rc"; then reaped=$__ENDED_PID; rc=$__ENDED_RC; fi
    if [ -z "$reaped" ]; then
        if [ "$rc" -eq 127 ]; then
            alive=false
            for pid in "${!JOB_NAME[@]}"; do
                kill -0 "$pid" 2>/dev/null && { alive=true; break; }
            done
            [ "$alive" = true ] && return 1
            return 1
        fi
        return 1
    fi
    __report_job "$reaped" "$rc"
    return 0
}

# ─── Cross-process slot semaphore ────────────────────────────────────────────
# The in-memory job table only knows about THIS process's builds. compile_all.sh
# launches oneapi/llvm itself and then delegates gnu to compile_all_gnu.sh, a
# separate process that sources this file again and starts its own table -- so
# two caps of 4 coexisted and 9 ninjas ran at once, each sized for a node it did
# not have to itself. The gnu builds then sat at "starting..." behind oneapi
# builds that had the machine.
#
# A directory of token files, shared by every process of the run, fixes that:
# taking a slot is `mkdir` (atomic), releasing it is `rmdir`. CHUNK_SLOT_DIR is
# exported so the child script joins the SAME pool instead of opening its own.
__slot_dir() {
    if [ -z "${CHUNK_SLOT_DIR:-}" ]; then
        CHUNK_SLOT_DIR="${build_root:-/tmp}/.build-slots.$__HOST.$$"
        export CHUNK_SLOT_DIR
    fi
    mkdir -p "$CHUNK_SLOT_DIR" 2>/dev/null
    printf '%s' "$CHUNK_SLOT_DIR"
}

# The pool dir must not outlive the run (.build-slots.<pid>/ would pile up in
# build_root, one per interrupted run). Only the process that opened it removes
# it -- the one that found no CHUNK_SLOT_DIR in
# its environment; compile_all_gnu.sh under compile_all.sh inherits it and
# leaves it alone. On EXIT, so ^C (cancel_all exits) and early exits clean up
# too. The path is recomputed: __slot_dir mostly runs in $(...), so the
# assignment may never have reached this shell. rmdir, never rm -rf: a token
# still held by a live process keeps the dir.
if [ -z "${CHUNK_SLOT_DIR:-}" ]; then
    __slot_dir_cleanup() {
        local d="${CHUNK_SLOT_DIR:-${build_root:-/tmp}/.build-slots.$__HOST.$$}"
        [ -d "$d" ] || return 0
        rm -f "$d/target-matched" "$d/exec-matched" "$d/exec-candidates" \
              "$d/pool-mine" "$d/pool-others" 2>/dev/null
        # Our own tokens first: still alive here, __slots_gc would keep them.
        local tok
        for tok in "$d"/slot-*; do
            [ "$(cat "$tok/owner" 2>/dev/null)" = "$$" ] && __slot_release "$tok"
        done
        __slots_gc
        rmdir "$d" 2>/dev/null
        return 0
    }
    __add_exit_trap __slot_dir_cleanup
fi

# Drop stale tokens whose owning process is gone (a killed run leaves them).
__slots_gc() {
    local d tok pid
    d="$(__slot_dir)"
    for tok in "$d"/slot-*; do
        [ -d "$tok" ] || continue
        pid=$(cat "$tok/owner" 2>/dev/null)
        case "$pid" in ''|*[!0-9]*) continue ;; esac
        if ! kill -0 "$pid" 2>/dev/null; then
            __slot_release "$tok"
        fi
    done
}

__slots_held() {
    local d n
    d="$(__slot_dir)"
    n=$(find "$d" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
    printf '%s' "${n:-0}"
}

# Try to take a slot ONCE. Sets JOB_SLOT_PENDING and returns 0 on success, 1 if
# every slot is busy. Prints nothing.
#
# The slot names are FIXED (slot-0 .. slot-N-1) and mkdir is the whole test:
# only one process can create a given name, so acquisition is atomic. Counting
# the tokens first and then creating a uniquely-named one is a check-then-act
# race -- two processes both see "room left" and both succeed, which measured
# cap+1 builds in flight.
#
# Deliberately NOT a function that echoes its result: called as
# JOB_SLOT_PENDING="$(__slot_acquire)", the whole wait loop would run in a
# SUBSHELL -- the progress display would go into the captured string instead of
# the terminal (corrupting the token path), and __reap_one could not update the
# parent's job table, so nothing would be reaped and the [RUN ] lines would
# freeze. Setting a global from the current shell avoids both.
__slot_try() {
    local d tok k
    d="$(__slot_dir)"
    __slots_gc
    k=0
    while [ "$k" -lt "${CHUNK_MAX_JOBS:-4}" ]; do
        tok="$d/slot-$k"
        if mkdir "$tok" 2>/dev/null; then
            # Record the owner so __slots_gc can reclaim it if we die.
            printf '%s' "$$" > "$tok/owner" 2>/dev/null
            JOB_SLOT_PENDING="$tok"
            return 0
        fi
        k=$(( k + 1 ))
    done
    return 1
}

__slot_release() {  # <token path>
    [ -n "${1:-}" ] || return 0
    # The jobserver tokens a fixed -j build took out of the pool (launch_build).
    if [ -f "$1/tokens" ]; then
        __js_give "$(cat "$1/tokens" 2>/dev/null)"
        rm -f "$1/tokens" 2>/dev/null
    fi
    rm -f "$1/owner" 2>/dev/null
    rmdir "$1" 2>/dev/null
    return 0
}

# One turn of a wait for a slot or for jobserver tokens: keep the display live
# and our own finished builds reaped while we wait -- in THIS shell, so the job
# table and the [RUN ] block are the real ones (reaping one also gives its slot
# and its tokens back). __wait_tick_begin before the loop, __wait_tick_end after.
__wait_tick_begin() {
    __WT_LAST=$SECONDS
    __WT_TICKER=""
}
__wait_tick() {
    if __status_enabled; then
        __clear_status
        __draw_status
    elif [ $(( SECONDS - __WT_LAST )) -ge 30 ]; then
        __draw_status; __STATUS_N=0
        __WT_LAST=$SECONDS
    fi
    if [ "${#JOB_NAME[@]}" -gt 0 ]; then
        # Same refresh ticker as wait_all: __reap_one calls `wait -n`, which
        # blocks until SOME child exits. With only long builds running that
        # is minutes away, and the [RUN ] block would sit frozen the whole
        # time. An UNtracked `sleep 2 &` is a child too, so its exit wakes
        # `wait -n` on schedule and the loop redraws. It is not in JOB_NAME,
        # so __reap_one finds no tracked pid gone and simply returns 1.
        if [ -z "$__WT_TICKER" ] || ! kill -0 "$__WT_TICKER" 2>/dev/null; then
            sleep 2 & __WT_TICKER=$!
        fi
        __reap_one || :
    else
        sleep 2
    fi
}
__wait_tick_end() {
    if [ -n "$__WT_TICKER" ]; then kill "$__WT_TICKER" 2>/dev/null; wait "$__WT_TICKER" 2>/dev/null; fi
    __WT_TICKER=""
    __clear_status
}

# Block until this process may start another build.
__wait_for_slot() {
    [ "${CHUNK_MAX_JOBS:-0}" -gt 0 ] || return 0
    JOB_SLOT_PENDING=""
    __wait_tick_begin
    until __slot_try; do
        __wait_tick
    done
    __wait_tick_end
}

# ─── Ended jobs, and handing jobs over between processes ─────────────────────
# Which tracked job has ended? Sets __ENDED_PID / __ENDED_RC and returns 0, or
# returns 1. $1 is the status `wait -n` just returned. A child of ours that
# ended is reaped by that wait -n and stops answering kill -0 (until then a
# zombie still does). An ADOPTED job is not our child: it has ended when its
# <log>.rc is written -- or, killed before writing it, when its pid is gone.
# The status comes from <log>.rc whenever it exists (exact for every job; the
# wait -n status is only the fallback of a build killed by a signal).
__find_ended() {  # <wait -n status>
    local pid f
    __ENDED_PID=""
    for pid in "${!JOB_NAME[@]}"; do
        if [ -n "${JOB_ADOPTED[$pid]:-}" ]; then
            if [ -s "${JOB_LOG[$pid]}.rc" ] || ! kill -0 "$pid" 2>/dev/null; then __ENDED_PID=$pid; break; fi
        elif ! kill -0 "$pid" 2>/dev/null; then
            __ENDED_PID=$pid; break
        fi
    done
    [ -n "$__ENDED_PID" ] || return 1
    f="${JOB_LOG[$__ENDED_PID]}.rc"
    __ENDED_RC=$1
    if [ -s "$f" ]; then
        __ENDED_RC=$(cat "$f")
    elif [ -n "${JOB_ADOPTED[$__ENDED_PID]:-}" ]; then
        __ENDED_RC=1   # gone without a status: killed (SIGKILL, OOM killer...)
    fi
    return 0
}

# compile_all_gnu.sh under compile_all.sh (CHUNK_HANDOFF_FILE set): instead of
# waiting for its last builds -- which kept compile_all.sh from starting a
# single nvhpc/llvm/aocc build while one long gnu build finished and the other
# slots sat idle -- report those already finished, and hand the others over:
# one line each in CHUNK_HANDOFF_FILE (pid, start epoch, slot, log, name).
# Their slots are given to the parent (CHUNK_HANDOFF_PARENT) right away, so the
# __slots_gc of either process cannot reclaim them once we exit. The builds keep
# running: each is in its own session (setsid). Returns the failures reported.
handoff_jobs() {
    if [ -z "${CHUNK_HANDOFF_FILE:-}" ] || [ "$DRYRUN" = true ]; then
        wait_all
        return
    fi
    local pid rc now tmp="$CHUNK_HANDOFF_FILE.tmp"
    for pid in "${!JOB_NAME[@]}"; do
        if [ -s "${JOB_LOG[$pid]}.rc" ]; then
            wait "$pid" 2>/dev/null; rc=$?
            rc=$(cat "${JOB_LOG[$pid]}.rc" 2>/dev/null || echo "$rc")
            __report_job "$pid" "$rc"
        fi
    done
    __clear_status
    : > "$tmp"
    now=$(date +%s)
    for pid in "${!JOB_NAME[@]}"; do
        printf '%s\t%s\t%s\t%s\t%s\n' "$pid" "$(( now - (SECONDS - JOB_T0[$pid]) ))" "${JOB_SLOT[$pid]:-}" \
               "${JOB_LOG[$pid]}" "${JOB_NAME[$pid]}" >> "$tmp"
        if [ -n "${JOB_SLOT[$pid]:-}" ] && [ -n "${CHUNK_HANDOFF_PARENT:-}" ]; then
            printf '%s' "$CHUNK_HANDOFF_PARENT" > "${JOB_SLOT[$pid]}/owner" 2>/dev/null
        fi
        printf '[HANDOFF] %-50s (pid %d) -> compile_all.sh\n' "${JOB_NAME[$pid]}" "$pid"
        unset "JOB_NAME[$pid]" "JOB_LOG[$pid]" "JOB_T0[$pid]" "JOB_SLOT[$pid]" "JOB_ADOPTED[$pid]"
    done
    mv -f "$tmp" "$CHUNK_HANDOFF_FILE"
    return "$N_FAILED"
}

# compile_all.sh: take over the builds compile_all_gnu.sh handed over
# (handoff_jobs). They are tracked, displayed and reported like ours, and
# waited for by the final wait_all; their slots become ours.
adopt_handoff() {  # <hand-off file>
    local f=$1 pid t0 slot log name now
    [ -s "$f" ] || { rm -f "$f"; return 0; }
    now=$(date +%s)
    while IFS=$'\t' read -r pid t0 slot log name; do
        [ -n "$pid" ] || continue
        JOB_NAME[$pid]=$name
        JOB_LOG[$pid]=$log
        JOB_T0[$pid]=$(( SECONDS - (now - t0) ))
        JOB_SLOT[$pid]=$slot
        JOB_ADOPTED[$pid]=1
        [ -n "$slot" ] && [ -d "$slot" ] && printf '%s' "$$" > "$slot/owner" 2>/dev/null
        printf '[ADOPT] %-50s (pid %d, started by compile_all_gnu.sh)\n' "$name" "$pid"
    done < "$f"
    rm -f "$f"
}

wait_all() {
    [ "$DRYRUN" = true ] && return 0
    local pid rc reaped alive

    # wait -n -p <var> (bash ≥ 5.1) would be ideal, but not every front-end
    # node has bash 5.1. Portable path (bash ≥ 4.3): wait -n reaps ONE child;
    # we identify which one by scanning our pids — the one that vanished
    # (kill -0 fails). A job that finished but was not waited on yet stays a
    # zombie, so kill -0 still sees it: at most one tracked pid disappears per
    # iteration, and the wait -n rc belongs to it.
    if ! ( : & wait -n 2>/dev/null ); then
        # bash < 4.3: no wait -n — statuses are correct but reported in
        # launch order, not completion order.
        for pid in "${!JOB_NAME[@]}"; do
            if [ -n "${JOB_ADOPTED[$pid]:-}" ]; then
                # Not our child: poll its status file (or its disappearance).
                while [ ! -s "${JOB_LOG[$pid]}.rc" ] && kill -0 "$pid" 2>/dev/null; do sleep 2; done
                rc=$(cat "${JOB_LOG[$pid]}.rc" 2>/dev/null); rc=${rc:-1}
            else
                wait "$pid"; rc=$?
            fi
            __report_job "$pid" "$rc"
        done
        return "$N_FAILED"
    fi

    # Refresh ticker: an UNtracked `sleep 2 &` child whose exit wakes wait -n
    # up even when no build finished, so the [RUN ] block gets redrawn. In
    # non-terminal mode, print a plain snapshot roughly every 30s instead.
    local ticker="" last_snapshot=$SECONDS
    while [ "${#JOB_NAME[@]}" -gt 0 ]; do
        if __status_enabled; then
            __clear_status
            __draw_status
        elif [ $(( SECONDS - last_snapshot )) -ge 30 ]; then
            __draw_status; __STATUS_N=0   # plain snapshot: nothing to erase
            last_snapshot=$SECONDS
        fi
        if [ -z "$ticker" ] || ! kill -0 "$ticker" 2>/dev/null; then
            sleep 2 & ticker=$!
        fi
        wait -n; rc=$?
        reaped=""
        if __find_ended "$rc"; then reaped=$__ENDED_PID; rc=$__ENDED_RC; fi
        if [ -z "$reaped" ]; then
            # None of our pids vanished. rc=127 is ambiguous: "no children
            # left" OR an UNtracked child (subshell, module) that exited with
            # 127. If our jobs are still alive (zombies included), keep going.
            if [ "$rc" -eq 127 ]; then
                alive=false
                for pid in "${!JOB_NAME[@]}"; do
                    kill -0 "$pid" 2>/dev/null && { alive=true; break; }
                done
                [ "$alive" = true ] && continue
                echo "[WARN] wait -n: no children left"; break
            fi
            continue  # untracked child reaped: nothing to report
        fi
        # NB: a job exiting with rc=127 (e.g. cmake not found, module not
        # loaded) is reaped, hence detected here and reported [FAIL] rc=127 —
        # it does not go through the ambiguous branch above.
        __report_job "$reaped" "$rc"
    done
    __clear_status
    if [ -n "$ticker" ]; then kill "$ticker" 2>/dev/null; wait "$ticker" 2>/dev/null; fi
    return "$N_FAILED"
}

create_build_root()
{
# Check if the build directory exists, if not, create it
if [ ! -d "$build_root" ]; then
    echo "The build directory $build_root does not exist. Creating it..."
    mkdir -p "$build_root"
    if [ $? -ne 0 ]; then
        echo "Error creating the build directory $build_root"
        exit 1
    fi
else
    echo "The build directory $build_root already exists."
fi
}

# Function to compile with CMake and Ninja.
# Synchronous configure (configure errors stay readable on screen and count
# into N_FAILED), asynchronous build via launch_build (log + tracking).
compile_with_cmake() {
    local build_dir=$1
    local cmake_args=$2
    local build_name=$3
    # Optional 4th argument; defaults to the caller-exported CXX (the old
    # code passed CXX="" to cmake when $4 was absent).
    local compiler=${4:-$CXX}
    # Further arguments: the only targets to build here (default: all). --exec
    # replaces them: the names it is given are looked up in every build.
    local _only=() _t
    if [ -z "${CHUNK_BUILD_EXEC:-}" ]; then
        for _t in "${@:5}"; do _only+=(--target "$_t"); done
    fi

    local __name=${build_dir#"$build_root"/}; __name=${__name%%/*}; __name=${__name#cmake-build-}
    if ! __target_wants "$__name"; then
        return 0   # counted and summarised by launch_build / target_filter_summary
    fi
    # --pool: another run configures and builds it; launch_build counts and says so.
    if ! __pool_claim "$__name"; then
        launch_build "$build_dir"
        return 0
    fi

    echo -e "\nCompiling $build_name:\n"

    # Hardening flags derived from the flavour (Debug / sanitizer) -- same rule
    # as run_cmd applies to the other compilers, see hardening_opts_for.
    local _hard
    _hard=$(hardening_opts_for "$cmake_args")
    [ -n "$_hard" ] && cmake_args="$cmake_args $_hard"
    cmake_args="$cmake_args $(lto_opts_for "$cmake_args") $(pgo_opts_for "$cmake_args")$(__ninja_opt)$(__ccache_opt)"

    if [ "$DRYRUN" = true ]; then
        if [ "$BUILD_ONLY" = false ]; then
            maybe_wipe_cache "$build_dir"
            echo "CXX=${compiler} cmake -S \"$CHUNK_SRC_DIR\" -B \"$build_dir\" $cmake_args -G Ninja"
        fi
        launch_build "$build_dir" "${_only[@]}"
        return 0
    fi

    if [ "$BUILD_ONLY" = false ]; then
        maybe_wipe_cache "$build_dir"
        chunk_drop_dead_make_program "$build_dir"
        if ! CXX="${compiler}" cmake -S "$CHUNK_SRC_DIR" -B "$build_dir" $cmake_args -G Ninja; then
            echo "Error configuring CMake for $build_name"
            N_FAILED=$(( N_FAILED + 1 ))  # visible in the final exit code
            return 1
        fi
    fi

    launch_build "$build_dir" "${_only[@]}"
}
