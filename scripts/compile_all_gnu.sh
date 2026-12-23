#!/bin/bash
# Copyright 2025-2026 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0

# NOTE: CMAKE_BUILD_PARALLEL_LEVEL is no longer hard-coded here. It is derived
# in functions_for_compile.sh from the core count divided by CHUNK_MAX_JOBS,
# so the cores are SHARED between the concurrent builds instead of being
# multiplied by them. Set it in the environment to override.

# Site layer: paths, compilers, Environment Modules or not (site_env.sh).
source "$(dirname "${BASH_SOURCE[0]}")/site_env.sh"

# Targeted module unloads instead of a module purge (avoids datadir conflicts on ARM)
module unload gcc 2>/dev/null || true
module unload cmake 2>/dev/null || true
module unload ninja 2>/dev/null || true
module unload c/gcc 2>/dev/null || true
module unload c++/gcc 2>/dev/null || true
module unload fortran/gcc 2>/dev/null || true

# The newest CMake the modules offer (4.0.3), else 3.31.4, else the default.
chunk_module_load_first cmake/4.0.3 cmake/3.31.4 cmake
module load ninja
chunk_ensure_ninja || exit 1   # an x86 ~/.local/bin/ninja on an ARM node: site_env.sh

# Parse command-line arguments
DRYRUN=false
BUILD_ONLY=false
DEBUG_ONLY=false
FRESH_CACHE=false   # --fresh-cache: rm each build dir's CMakeCache.txt before configuring
NO_IPA_ICF=false
NO_HARDENING=false # --no-hardening: skip CHUNK_GLIBCXX_ASSERTIONS / CHUNK_UBSAN on Debug+sanitizer builds
WITH_LEDGER=false  # --with-ledger: also build cmake-build-omp-gnu-debug-ledger (off by default)
LTO=false          # --lto: link-time optimisation on the optimised builds (functions_for_compile.sh)
PGO=""             # --pgo=generate|use: profile-guided optimisation (functions_for_compile.sh)

while [[ $# -gt 0 ]]; do
    case $1 in
        --dryrun)
            DRYRUN=true
            shift
            ;;
         --build)
            BUILD_ONLY=true
            shift
            ;;
        --debug-only)
            DEBUG_ONLY=true
            shift
            ;;
        --fresh-cache)
            FRESH_CACHE=true
            shift
            ;;
        --no-ipa-icf)
            NO_IPA_ICF=true
            shift
            ;;
        --with-ledger)
            WITH_LEDGER=true
            shift
            ;;
        --lto)
            # Link-time optimisation on the optimised builds (rule in
            # functions_for_compile.sh::lto_opts_for).
            LTO=true
            shift
            ;;
        --pgo=*)
            # Profile-guided optimisation, generate then use (rule in
            # functions_for_compile.sh::pgo_opts_for).
            PGO="${1#*=}"
            case "$PGO" in
                generate|use) ;;
                *) echo "ERROR: --pgo=$PGO (expected generate or use)" >&2; exit 2 ;;
            esac
            shift
            ;;
        --jobs=*)
            # How many build DIRS may compile at once. The core budget is split
            # across them, so this bounds total compiler processes rather than
            # multiplying them. 1 serialises entirely.
            export CHUNK_MAX_JOBS="${1#*=}"
            case "$CHUNK_MAX_JOBS" in
                ''|*[!0-9]*) echo "ERROR: --jobs=$CHUNK_MAX_JOBS (expected a positive integer)" >&2; exit 2 ;;
                0)           echo "ERROR: --jobs=0 (expected a positive integer)" >&2; exit 2 ;;
            esac
            shift
            ;;
        --no-hardening)
            # Debug and sanitizer flavours normally get -DCHUNK_GLIBCXX_ASSERTIONS=ON,
            # and the address-sanitizer ones -DCHUNK_UBSAN=ON as well (rule in
            # functions_for_compile.sh::hardening_opts_for). This turns that off.
            NO_HARDENING=true
            shift
            ;;
        --target=*)
            export CHUNK_BUILD_TARGET="${1#*=}"
            shift
            ;;
        --pool=*)
            # Shared with other runs (see --pool in compile_all.sh, pool_init).
            # Under compile_all.sh it comes through CHUNK_POOL instead.
            export CHUNK_POOL="${1#*=}"
            [ -n "$CHUNK_POOL" ] || { echo "ERROR: --pool= (expected a name or a directory)" >&2; exit 2; }
            shift
            ;;
        --exec=*)
            # Build only the Ninja target(s) matching it inside each selected
            # build dir, e.g. --exec='shrink_bench_*_zero_256' (the bench
            # executables carry their backend: shrink_bench_omp_zero_256 in
            # an OpenMP build, shrink_bench_std_ / _serial_ elsewhere), --exec='*_dyn', or a
            # comma-separated list of both. Combine with
            # --target=<glob> to also restrict WHICH build dirs are configured.
            export CHUNK_BUILD_EXEC="${1#*=}"
            shift
            ;;
        *)
            # Previously swallowed silently — a --debug_only (underscore) went
            # unnoticed and the intended flag was never applied.
            echo "ERROR: unknown argument '$1' (expected --dryrun|--build|--debug-only|--fresh-cache|--no-ipa-icf|--no-hardening|--with-ledger|--lto|--pgo=<generate|use>|--jobs=<N>|--target=<glob>|--exec=<ninja-target>|--pool=<id>)" >&2
            exit 2
            ;;
    esac
done

# --debug-only: build only the Debug flavours.
skip_release() { [ "$DEBUG_ONLY" = true ]; }

if [ "$NO_IPA_ICF" = true ]; then
    ICF_CMAKE_OPT="-DCHUNK_NO_IPA_ICF=ON"
    ICF_SUFFIX="-noicf"
    echo "compile_all_gnu.sh: --no-ipa-icf enabled → adding $ICF_CMAKE_OPT (build dirs suffixed with '$ICF_SUFFIX')"
else
    ICF_CMAKE_OPT=""
    ICF_SUFFIX=""
fi

export FRESH_CACHE   # seen by compile_with_cmake / run_cmd via maybe_wipe_cache

# Hardening switch, read by hardening_opts_for (functions_for_compile.sh).
# Default on; --no-hardening (or an inherited CHUNK_HARDENING=off from
# compile_all.sh) turns it off.
if [ "$NO_HARDENING" = true ]; then
    export CHUNK_HARDENING=off
    echo "compile_all_gnu.sh: --no-hardening → Debug/sanitizer builds without CHUNK_GLIBCXX_ASSERTIONS / CHUNK_UBSAN"
else
    export CHUNK_HARDENING="${CHUNK_HARDENING:-on}"
fi

# LTO switch, read by lto_opts_for (functions_for_compile.sh). Default off;
# --lto (or an inherited CHUNK_LTO=on from compile_all.sh) turns it on.
if [ "$LTO" = true ]; then
    export CHUNK_LTO=on
    echo "compile_all_gnu.sh: --lto → CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON on the optimised builds"
else
    export CHUNK_LTO="${CHUNK_LTO:-off}"
fi

# PGO pass, read by pgo_opts_for (functions_for_compile.sh). Default off;
# --pgo=<pass> (or an inherited CHUNK_PGO from compile_all.sh) sets it.
if [ -n "$PGO" ]; then
    export CHUNK_PGO="$PGO"
    echo "compile_all_gnu.sh: --pgo=$PGO → CHUNK_PGO on the optimised builds"
else
    export CHUNK_PGO="${CHUNK_PGO:-off}"
fi

source "$CHUNK_SCRIPT_DIR/functions_for_compile.sh"

# --target=<glob> that matches none of this script's configurations: stop here
# with the closest names (skipped when compile_all.sh already checked).
check_target_arg $(known_build_names "$0")

build_root="$CHUNK_BUILD_ROOT"

create_build_root
pool_init

# The g++ PATH resolves to before the loads below: they decide the compiler
# only if they change it (see after the block).
gxx_before_loads="$(command -v g++ 2>/dev/null)"

# --- Architecture detection & compiler/flags selection ---
if [ "$(uname -m)" = "aarch64" ]; then
    echo "[ARM/aarch64 detected] Loading gcc/16.1.0 with -mcpu=native"
    # binutils/2.43 where it exists, else the newest binutils module; the
    # check stops here if the system one (RHEL 9: 2.35) is still the one used.
    newest_binutils=$(chunk_newest_module binutils)
    [ -n "$newest_binutils" ] && chunk_module_load_first binutils/2.43 "$newest_binutils"
    module load gcc/16.1.0
    chunk_check_binutils gnu || exit 1
    ARCH_FLAGS="-DCMAKE_CXX_FLAGS=-mcpu=native -DCHUNK_COMPILE_PIPE=ON" # C++23: required by the CMakeLists itself
else
    # Same compiler as aarch64. The g++-16 x86_64 -O3 ICEs have their
    # workarounds in place: -fno-tree-vectorize on shrink_bench.cpp
    # (examples/shrink_bench/CMakeLists.txt) and the O2 pins of bench_utils.h.
    echo "[x86_64 detected] Loading gcc/16.1.0 with -march=native"
    module load gcc/16.1.0
    ARCH_FLAGS="-DCMAKE_CXX_FLAGS=-march=native -DCHUNK_COMPILE_PIPE=ON"
fi

# The standard of the tree, when one is set (CHUNK_CXX_STANDARD, functions_for_compile.sh),
# replaces the per-architecture one.
if [ -n "$CHUNK_CXX_STANDARD" ]; then
    ARCH_FLAGS="${ARCH_FLAGS% -DCMAKE_CXX_STANDARD=*} -DCMAKE_CXX_STANDARD=$CHUNK_CXX_STANDARD"
    echo "[std] C++$CHUNK_CXX_STANDARD for every gnu configuration (CHUNK_CXX_STANDARD)"
fi

# The g++ of the loads when they changed what g++ resolves to (a module tree
# whose gcc/16 now heads PATH), whether or not CHUNK_HAVE_MODULES says modules
# are there: testing that alone took CHUNK_GXX -- the broken gcc-toolset-14 --
# over the gcc 16 the loads had just put first. Loads that changed nothing:
# CHUNK_GXX (the source-built GCC, a gcc-toolset, the newest g++-N, see
# site_env.sh), else the g++ on PATH.
gxx_after_loads="$(command -v g++ 2>/dev/null)"
if [ -n "$gxx_after_loads" ] && [ "$gxx_after_loads" != "$gxx_before_loads" ]; then
    gxx="$gxx_after_loads"
    echo "[site] g++ from the loaded modules: $gxx"
elif [ -n "${CHUNK_GXX:-}" ]; then
    gxx="$(command -v "$CHUNK_GXX" 2>/dev/null)"
    echo "[site] the loads left g++ unchanged: gcc is $CHUNK_GXX"
else
    gxx="$gxx_after_loads"
fi
[ -z "$gxx" ] && gxx="g++"  # dry-run fallback: bare name, resolved at configure time
export CXX="$gxx"
chunk_tmp_compiler "$gxx"
ARCH_FLAGS="$ARCH_FLAGS${chunk_tmp_compiler_opt:+ $chunk_tmp_compiler_opt}"

arch="$(source /etc/os-release && echo ${ID^^}_${VERSION_ID}__$(uname -m))"

# Cleaned-up calls: no more ambiguous quoting in the forwarded string
# Launch order: longest first. A build gets its share of the cores when it is
# launched and keeps it, so the builds that run alone at the end are the ones
# launched last; started first, the long ones (the sanitizers, RelWithDebInfo
# ahead of Debug: ~700 s against 65-480 s for the others on gh200) overlap the
# short ones instead of trailing behind them. Then the releases, then Debug.

# oneTBB for the std builds (TBB bench and tbb_validation): TBB_CMAKE_OPT and
# TBB_TSAN_CMAKE_OPT, see set_tbb_options in functions_for_compile.sh.
set_tbb_options

# Sanitizers on OPTIMISED code (RelWithDebInfo, i.e. -O2 + -g).
#
# Why these exist: every other sanitizer flavour here is CMAKE_BUILD_TYPE=Debug,
# so a bug that only shows up under optimisation is never seen by TSan or ASan --
# their silence proves nothing about the -O2 binaries. That was exactly the case
# for the std-alloc heap corruption ("corrupted size vs. prev_size" in
# malloc_consolidate, from ChunkBase::alloc_values under a live rechunk): it does
# not reproduce in Debug, and the Debug sanitizer builds had nothing to report.
#
# -O2 also changes what the tools see: inlining and reordering are part of the
# failing behaviour, and dropped frame pointers would make the reports unusable
# (chunk/CMakeLists.txt adds -fno-omit-frame-pointer for any SANITIZER build).
#
# Usage note: TSan's shadow memory scales with the thread count -- start these
# at OMP_NUM_THREADS=8..16, not 249; a race shows up long before that.
compile_with_cmake "$build_root/cmake-build-omp-gnu-relwithdebinfo-std-alloc-thread-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SANITIZER=thread -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu relwithdebinfo openmp std-alloc thread sanitizer"

compile_with_cmake "$build_root/cmake-build-omp-gnu-relwithdebinfo-std-alloc-address-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SANITIZER=address -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu relwithdebinfo openmp std-alloc address sanitizer"

# Optimised TSan build with the switches of the *_check_* benchmark binaries:
# fast allocator (default), CHECK_OPTIM, and CHUNK_AGGRESSIVE_COMPRESSION=1 at
# run time for the aggressive scheduling (a run-time switch now: this build was
# ...-thread-sanitizer-have-aggressive-compression when it was a compile-time one),
# RelWithDebInfo so inlining and scheduling are the production ones (a race
# that needs them does not show in a Debug build). GNU-specific caveat: libgomp is not TSan-instrumented, so TSan does not
# see its barriers and reports a race at every parallel-region boundary (the
# "destroy_after_flush vs flush_deferred" report is one). Read this build's
# output next to the LLVM+libomp twin in compile_all.sh, whose runtime carries
# the barrier annotations; a report that only the GNU build shows is a
# barrier the tool did not see, a report both show is a bug.
compile_with_cmake "$build_root/cmake-build-omp-gnu-relwithdebinfo-check-thread-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_CHECK_OPTIM=ON -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SANITIZER=thread -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu relwithdebinfo openmp check thread sanitizer"

# TSan on the std backend, optimised, CHECK_OPTIM (the validations): unlike
# libgomp the std backend is standard C++ (std::atomic wait/notify, std::barrier), so
# TSan sees every synchronisation of the library's teams -- a report here is
# not a barrier the tool missed. The run for std_thread_validation:
# OMP_NUM_THREADS=8 (the std backend's team size, and the harness's thread count).
compile_with_cmake "$build_root/cmake-build-std-gnu-relwithdebinfo-thread-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_THREADS=std -DCHUNK_CHECK_OPTIM=ON -DCHUNK_SANITIZER=thread -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $TBB_TSAN_CMAKE_OPT" \
  "gnu relwithdebinfo std thread sanitizer"

compile_with_cmake "$build_root/cmake-build-omp-gnu-debug-thread-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_OPENMP:BOOL=ON -DCHUNK_SANITIZER=thread -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug openmp thread sanitizer"

# (No fast-allocator ASan build: with the fast allocator the chunk buffers
# live inside the library's slab arenas, which ASan sees as a few large blocks
# -- an overflow or use-after-free inside a slab goes unreported. ASan runs on
# the std-alloc builds below, where every buffer is a real malloc.)

compile_with_cmake "$build_root/cmake-build-omp-gnu-debug-std-alloc-thread-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SANITIZER=thread -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug openmp std-alloc thread sanitizer"

compile_with_cmake "$build_root/cmake-build-omp-gnu-debug-std-alloc-address-sanitizer${ICF_SUFFIX}/$arch" \
  "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCHUNK_SANITIZER=address -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug openmp std-alloc address sanitizer"

if skip_release; then
    echo "[debug-only] skipping gnu openmp"
else
    compile_with_cmake "$build_root/cmake-build-omp-gnu${ICF_SUFFIX}/$arch" \
      "-DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $INT64_OPT" \
      "gnu openmp"
fi

if skip_release; then
    echo "[debug-only] skipping gnu openmp with check"
else
    compile_with_cmake "$build_root/cmake-build-omp-gnu-check${ICF_SUFFIX}/$arch" \
      "-DCHUNK_CHECK_OPTIM=ON -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
      "gnu openmp with check"
fi

# Optimised build with the CHUNK_STATS instrumentation counters ON (per-variant,
# per-thread; reduced and printed at end of run). Kept as a SINGLE stats target
# per compiler on purpose -- crossing CHUNK_STATS with every other axis would
# blow up the build matrix, and the counters are orthogonal to alloc/sanitizer.
if skip_release; then
    echo "[debug-only] skipping gnu openmp with stats"
else
    compile_with_cmake "$build_root/cmake-build-omp-gnu-stats${ICF_SUFFIX}/$arch" \
      "-DCHUNK_STATS:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $INT64_OPT" \
      "gnu openmp with stats"
fi

if skip_release; then
    echo "[debug-only] skipping gnu openmp std allocator"
else
    compile_with_cmake "$build_root/cmake-build-omp-gnu-std-alloc${ICF_SUFFIX}/$arch" \
      "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $INT64_OPT" \
      "gnu openmp std allocator"
fi

# No compression inside the parallel regions (CHUNK_PHASES=between):
# with libgomp the library compresses at their end, and the bench makes no phase
# call. The option is one of the whole library, hence a build directory; three
# executables only, to keep the build time down (~80 s on a Turin node, against
# some fifteen benches in omp-gnu): the zero_any bench, whose memory peak this
# mode changes, vector_check, which writes the reference its --mode check
# reads, and vector_perf, the baseline bench_and_test.py times it against (its
# list: CONFIG_ONLY_VARIANTS, python/bench_runner/settings.py). By hand:  ctest -R '^shrink_bench_omp_(vector_check|zero_any_check_256)$'
# $INT64_OPT only declares the int64 benches: they are built when --exec names
# them (--exec='*int64*'), not by default.
if skip_release; then
    echo "[debug-only] skipping gnu openmp, compression at the regions' ends"
else
    compile_with_cmake "$build_root/cmake-build-omp-gnu-region-end${ICF_SUFFIX}/$arch" \
      "-DCHUNK_PHASES:STRING=between -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $INT64_OPT" \
      "gnu openmp, compression at the regions' ends" "" \
      shrink_bench_omp_zero_any_256 shrink_bench_omp_vector_check shrink_bench_omp_vector_perf
fi

# Embedded compression with libgomp, the phase calls made by the library at the
# regions and barriers (CHUNK_PHASES=auto), as OMPT does with clang: a pass
# runs next to the writes, hence the configuration to give multi_launch_stress.py.
# Four executables only (CONFIG_ONLY_VARIANTS again).
if skip_release; then
    echo "[debug-only] skipping gnu openmp, automatic phases"
else
    compile_with_cmake "$build_root/cmake-build-omp-gnu-automatic-phases${ICF_SUFFIX}/$arch" \
      "-DCHUNK_PHASES:STRING=auto -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
      "gnu openmp, automatic phases" "" \
      shrink_bench_omp_zero_any_256 shrink_bench_omp_zero_or_value_256 shrink_bench_omp_vector_check shrink_bench_omp_vector_perf
fi

# No -have-aggressive-compression build any more: the switch is a run-time one
# (CHUNK_AGGRESSIVE_COMPRESSION=1, chunk/config.h); bench_and_test.py and
# multi_launch_stress.py run cmake-build-omp-gnu with it under that name.

if skip_release; then
    echo "[debug-only] skipping gnu"
else
    compile_with_cmake "$build_root/cmake-build-gnu${ICF_SUFFIX}/$arch" \
      "-DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
      "gnu"
fi

if skip_release; then
    echo "[debug-only] skipping gnu with check (no openmp)"
else
    compile_with_cmake "$build_root/cmake-build-gnu-check${ICF_SUFFIX}/$arch" \
      "-DCHUNK_CHECK_OPTIM=ON -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
      "gnu with check (no openmp)"
fi

if skip_release; then
    echo "[debug-only] skipping gnu std allocator (no openmp)"
else
    compile_with_cmake "$build_root/cmake-build-gnu-std-alloc${ICF_SUFFIX}/$arch" \
      "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT" \
      "gnu std allocator (no openmp)"
fi

# The std backend (CHUNK_THREADS=std, docs/threading_backends.md step 7): the
# library's teams on std::jthread workers of its own, no OpenMP (it forces
# OMP OFF). Release, for the OpenMP-vs-std timings, and CHECK_OPTIM, for the
# validations -- std_thread_validation among them, the arrays driven from the
# application's own std::threads.
if skip_release; then
    echo "[debug-only] skipping gnu std"
else
    compile_with_cmake "$build_root/cmake-build-std-gnu${ICF_SUFFIX}/$arch" \
      "-DCHUNK_THREADS=std -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $INT64_OPT $TBB_CMAKE_OPT" \
      "gnu std (no openmp)"
fi

if skip_release; then
    echo "[debug-only] skipping gnu std with check"
else
    compile_with_cmake "$build_root/cmake-build-std-gnu-check${ICF_SUFFIX}/$arch" \
      "-DCHUNK_THREADS=std -DCHUNK_CHECK_OPTIM=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $TBB_CMAKE_OPT" \
      "gnu std with check (no openmp)"
fi

# Sequential twin of cmake-build-omp-gnu-stats above: same release build, same
# CHUNK_STATS counters, OpenMP OFF. bench_and_test.py's seq-vs-OMP compare
# (find_llvm_seq_omp_pairs) derives "cmake-build-gnu-stats" from
# "cmake-build-omp-gnu-stats" by stripping the "omp-", and compares `still
# compressed (at exit)` between the two -- a number that must not depend on the
# thread count. Without this build the GNU stats pair is half-present and the
# whole phase reports "no sequential counterpart built for gnu-stats", which is
# exactly what it did until now (compile_all.sh has carried the llvm twin for a
# while; the GNU one was simply never added).
if skip_release; then
    echo "[debug-only] skipping gnu with stats (no openmp)"
else
    compile_with_cmake "$build_root/cmake-build-gnu-stats${ICF_SUFFIX}/$arch" \
      "-DCHUNK_STATS:BOOL=ON -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo $ARCH_FLAGS $ICF_CMAKE_OPT $INT64_OPT" \
      "gnu with stats (no openmp)"
fi

compile_with_cmake "$build_root/cmake-build-omp-gnu-debug${ICF_SUFFIX}/$arch" \
  "-DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug openmp"

# The regions'-end configuration above (CHUNK_PHASES=between) in Debug: the
# invariant checks of that mode. The same three executables.
compile_with_cmake "$build_root/cmake-build-omp-gnu-debug-region-end${ICF_SUFFIX}/$arch" \
  "-DCHUNK_PHASES:STRING=between -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug openmp, compression at the regions' ends" "" \
  shrink_bench_omp_zero_any_256 shrink_bench_omp_vector_check shrink_bench_omp_vector_perf

# Debug OpenMP WITH the pool ledger forced on. The ledger is off by default
# under OpenMP (its global mutex serialises every alloc/free and distorts the
# concurrency a debug build is meant to exercise -- see pool_ledger.h), so
# without this target its double-free / illegal-park detection would never run
# in the one mode where those bugs actually appear. Kept as a SINGLE dedicated
# target, like the stats one: crossing CHUNK_FORCE_LEDGER with every other axis
# would blow up the matrix for no added coverage.
# NB: passed as a CMake option, NOT via -DCMAKE_CXX_FLAGS -- $ARCH_FLAGS already
# sets CMAKE_CXX_FLAGS (-mcpu=native on ARM) and the second one would win.
# Opt-in: built with --with-ledger, or when a --target glob selects it.
if [ "$WITH_LEDGER" = true ] || { [ -n "${CHUNK_BUILD_TARGET:-}" ] && __target_wants "omp-gnu-debug-ledger${ICF_SUFFIX}"; }; then
    compile_with_cmake "$build_root/cmake-build-omp-gnu-debug-ledger${ICF_SUFFIX}/$arch" \
      "-DCHUNK_FORCE_LEDGER:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT $SYNC_CMAKE_OPT" \
      "gnu debug openmp with ledger"
else
    echo "[default] skipping gnu debug openmp with ledger (--with-ledger builds it)"
fi

# Debug + std allocator + OpenMP, WITHOUT a sanitizer. The two std-alloc debug
# flavours below only exist in thread/address-sanitizer form, so a plain debug
# run of the std-alloc path had no build dir of its own -- and a sanitizer build
# is not a substitute: it is ~10x slower and its allocator interposition hides
# the very std-allocator behaviour this config is meant to exercise.
compile_with_cmake "$build_root/cmake-build-omp-gnu-debug-std-alloc${ICF_SUFFIX}/$arch" \
  "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=ON -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug openmp std allocator"

compile_with_cmake "$build_root/cmake-build-gnu-debug${ICF_SUFFIX}/$arch" \
  "-DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug"

compile_with_cmake "$build_root/cmake-build-gnu-std-alloc-debug${ICF_SUFFIX}/$arch" \
  "-DCHUNK_STD_ALLOC:BOOL=ON -DCHUNK_OPENMP:BOOL=OFF -DCMAKE_BUILD_TYPE=Debug $ARCH_FLAGS $ICF_CMAKE_OPT" \
  "gnu debug std allocator (no openmp)"

# Run alone: wait for every gnu build and print the summary as they finish.
# Under compile_all.sh (CHUNK_HANDOFF_FILE): hand the builds still running over
# to it instead (handoff_jobs) -- waiting here kept compile_all.sh from starting
# any other family while the last, longest gnu build finished.
if [ -n "${CHUNK_HANDOFF_FILE:-}" ] && [ "$DRYRUN" != true ]; then
    echo -e '\n─── Handing the gnu builds still running over to compile_all.sh ───\n'
    handoff_jobs
else
    echo -e '\n─── Waiting for gnu builds ───\n'
    wait_all
fi
rc=$?
pool_summary
# Standalone run: a --target / --exec that let nothing through is an error
# (under compile_all.sh the parent gives that verdict for both scripts).
if ! check_arg_epilogue; then
    echo -e "\ncompile_all_gnu: nothing built\n"
    exit 1
fi
if [ -s "${CHUNK_HANDOFF_FILE:-/nonexistent}" ]; then
    echo -e "\ncompile_all_gnu: $(wc -l < "$CHUNK_HANDOFF_FILE") build(s) still running, handed over to compile_all.sh; $rc failed so far\n"
elif [ "$rc" -eq 0 ]; then
    echo -e "\ncompile_all_gnu: all builds OK\n"
else
    echo -e "\ncompile_all_gnu: $rc failed build(s) (logs: $LOG_DIR)\n"
fi
exit "$rc"
