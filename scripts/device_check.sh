#!/bin/bash
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ─────────────────────────────────────────────────────────────────────────────
# device_check.sh -- build and run the device validations and device_bench on
# the GPU node it runs on: the commands of a GH200 or MI300A check in one file,
# instead of a script pasted into a terminal.
#
#   scripts/device_check.sh cuda|hip [--no-bench] [--repeat N] [--jobs N]
#                           [--kokkos <kokkos-5.3.0.tar.gz>] [--pattern]
#
# --pattern: only the pattern variant (docs/gpu_design.md 8.4): device_pattern_validation
# and device_pattern_bench (2^27 cells, 4 GiB of ints flat), nothing else.
#
# --kokkos also builds the Kokkos facade (-DCHUNK_DEVICE_KOKKOS=ON, Kokkos from the
# tarball given: the compute nodes do not reach GitHub) in build-kokkos-<lang>-<arch>
# and runs kokkos_validation. KOKKOS_ARCH overrides the Kokkos architecture
# (default: HOPPER90, AMPERE86 or TURING75 from CUDA_ARCH; AMD_GFX942_APU for hip).
# --jobs: compilations at once, 8 by default -- a step that does not hold the whole
# node has little memory, and 48 HIP compilations of Kokkos were killed (MI300A).
#
# Run it ON the GPU node (the GH200's host is aarch64: a build made on an x86
# login node does not run there): the build tree is build-device-<lang>-<arch>
# in the repository, configured once, then only rebuilt -- configured afresh
# when its configuration changes (CUDA_ARCH, HIP_ARCH, ROCM_PATH, the compilers
# or their versions: build-device-*/device_check.config records them). The logs
# go to device-check-<lang>-<commit>/ in the repository.
#
# The validations run are every device_*_validation* test the configure
# registered (ctest -N), so a new one is not forgotten here.
#
# The toolchain comes from the environment (module load before, or the
# variables below); the script loads nothing.
#   cuda: nvcc on PATH (or CMAKE_CUDA_COMPILER), a g++ it accepts;
#         CUDA_ARCH, default 90 (GH200)
#   hip:  ROCM_PATH (default: from the clang++ on PATH, else /opt/rocm);
#         HIP_ARCH, default gfx942 (MI300A). The root is given to CMake
#         (CMAKE_HIP_COMPILER_ROCM_ROOT) and to clang (--rocm-path): CMake takes
#         it from `clang++ -v -print-targets`, without the flags, and ROCm
#         10.2's clang reports llvm/bin/../../.. -- the layout with
#         lib/llvm/bin, one level too high where llvm/ sits at the root (inti's
#         module); its driver also looked for libamdhip64.so there.
#
# Exit status: 0 when every validation passes (and the repeats of
# device_assign_validation) and every bench run ends with 0, 1 otherwise.
# ─────────────────────────────────────────────────────────────────────────────
set -u

lang=${1:-}
shift || true
bench=1
repeat=10
jobs=8
kokkos=""
pattern_only=0
while [ $# -gt 0 ]; do
    case "$1" in
        --pattern) pattern_only=1 ;;
        --no-bench) bench=0 ;;
        --repeat) repeat=$2; shift ;;
        --jobs) jobs=$2; shift ;;
        --kokkos) kokkos=$(readlink -f "$2"); shift ;;
        *) echo "device_check.sh: unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
case "$lang" in
    cuda | hip) ;;
    *) echo "usage: scripts/device_check.sh cuda|hip [--no-bench] [--repeat N] [--jobs N] [--kokkos <tarball>]" >&2; exit 2 ;;
esac
if [ -n "$kokkos" ] && [ ! -f "$kokkos" ]; then
    echo "device_check.sh: --kokkos: no file $kokkos" >&2
    exit 2
fi

src=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
cd "$src" || exit 1
commit=$(git log -1 --format=%h 2>/dev/null || echo unknown)
build=build-device-$lang-$(uname -m)
logs=device-check-$lang-$commit
mkdir -p "$logs"
gxx=$(command -v g++)
gen=()
command -v ninja > /dev/null && gen=(-G Ninja)

echo "device_check: $lang, repo $src at $(git log --oneline -1 2>/dev/null), host $(uname -m), build $build"

cmake_args=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$gxx"
            -DCHUNK_BUILD_VALIDATION=ON -DCHUNK_DEVICE_CORE_CHECK=ON)
if [ "$lang" = cuda ]; then
    command -v nvidia-smi > /dev/null && nvidia-smi -L
    cmake_args+=(-DCHUNK_DEVICE_LANGUAGE=CUDA -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-90}"
                 -DCMAKE_CUDA_HOST_COMPILER="$gxx")
else
    if [ -z "${ROCM_PATH:-}" ]; then
        clang=$(command -v clang++ || true)
        ROCM_PATH=$([ -n "$clang" ] && dirname "$(dirname "$(dirname "$clang")")" || echo /opt/rocm)
    fi
    # A clang++ that is not ROCm's (the system's /usr/bin/clang++ gives /): stop here, not in CMake.
    if [ ! -f "$ROCM_PATH/lib/cmake/hip-lang/hip-lang-config.cmake" ]; then
        echo "device_check.sh: ROCM_PATH=$ROCM_PATH is not a ROCm (no lib/cmake/hip-lang): load the ROCm module or set ROCM_PATH" >&2
        exit 2
    fi
    command -v rocminfo > /dev/null && rocminfo | grep -m1 -o "gfx9[0-9a-f]*"
    gcc_dir=$(dirname "$("$gxx" -print-libgcc-file-name)")
    cmake_args+=(-DCHUNK_DEVICE_LANGUAGE=HIP -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCH:-gfx942}"
                 -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM_PATH"
                 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH"
                 "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH --gcc-install-dir=$gcc_dir")
    echo "device_check: ROCM_PATH=$ROCM_PATH"
fi

# What the build tree was configured with: the CMake arguments and the
# compilers that answer, path and version. A tree configured otherwise is
# configured afresh: CMake keeps a compiler and the architectures of its cache
# whatever this script passes the second time.
toolchain_id() {
    printf '%s\n' "$@"
    "$gxx" --version 2> /dev/null | head -1
    if [ "$lang" = cuda ]; then
        local nvcc=${CUDACXX:-$(command -v nvcc || true)}
        echo "nvcc=$nvcc"
        [ -n "$nvcc" ] && "$nvcc" --version 2> /dev/null | tail -1
    else
        "$ROCM_PATH/llvm/bin/clang++" --version 2> /dev/null | head -1
    fi
}
# configure <tree> <log> <cmake arguments...>: once, and again when the
# configuration changes.
configure() {
    local tree=$1 log=$2
    shift 2
    local want
    want=$(toolchain_id "${gen[@]}" "$@")
    if [ -f "$tree/CMakeCache.txt" ] && [ "$(cat "$tree/device_check.config" 2> /dev/null)" != "$want" ]; then
        echo "device_check: $tree was configured otherwise, configured afresh:"
        diff <(cat "$tree/device_check.config" 2> /dev/null) <(printf '%s\n' "$want") | grep '^[<>]' | sed 's/^/    /'
        rm -rf "$tree"
    fi
    [ -f "$tree/CMakeCache.txt" ] && return 0
    if ! cmake -S . -B "$tree" "${gen[@]}" "$@" > "$log" 2>&1; then
        tail -30 "$log"
        rm -rf "$tree" # the next run configures afresh
        return 1
    fi
    printf '%s\n' "$want" > "$tree/device_check.config"
}

if ! configure "$build" "$logs/cmake.log" "${cmake_args[@]}"; then
    echo "device_check: configure failed ($logs/cmake.log)"
    exit 1
fi
if [ $pattern_only = 1 ]; then
    targets="device_pattern_validation device_pattern_convert_validation"
else
    # Every device validation the configure registered (the test is named after its executable).
    targets=$(ctest --test-dir "$build" -N -R '^device_.*_validation' | sed -n 's/^ *Test *#[0-9]*: *//p' | tr '\n' ' ')
    if [ -z "$targets" ]; then
        echo "device_check: no device_*_validation test in $build (CHUNK_DEVICE_LANGUAGE not taken?)"
        exit 1
    fi
fi
echo "device_check: $(echo $targets | wc -w) validations: $targets"
# shellcheck disable=SC2086 # the target list splits on purpose
if ! cmake --build "$build" -j "$jobs" --target $targets device_bench device_pattern_bench device_hybrid_bench > "$logs/build.log" 2>&1; then
    tail -30 "$logs/build.log"
    echo "device_check: build failed ($logs/build.log)"
    exit 1
fi

bin=$build/examples
status=0
for t in $targets; do
    timeout 900 "$bin/validation/$t" > "$logs/$t.log" 2>&1
    rc=$?
    echo "$t rc=$rc $(tail -1 "$logs/$t.log")"
    [ $rc -eq 0 ] || status=1
done
fails=0
[ $pattern_only = 1 ] && repeat=0
for k in $(seq 1 "$repeat"); do
    timeout 900 "$bin/validation/device_assign_validation" > "$logs/assign_repeat.log" 2>&1 || {
        echo "device_assign_validation repeat $k rc=$?"
        fails=$((fails + 1))
    }
done
echo "device_assign_validation repeats: $fails failure(s) out of $repeat"
[ $fails -eq 0 ] || status=1

if [ $bench = 1 ] && [ $pattern_only = 0 ]; then
    "$bin/device_bench/device_bench" 30 10 > "$logs/device_bench.log" 2>&1
    rc=$?
    echo "device_bench rc=$rc"
    [ $rc -eq 0 ] || status=1
    grep -E "^== S|assign\(\)|claim waits" "$logs/device_bench.log"
fi
if [ $bench = 1 ] && [ $pattern_only = 0 ]; then
    "$bin/device_bench/device_hybrid_bench" 27 10 > "$logs/device_hybrid_bench.log" 2>&1
    rc=$?
    echo "device_hybrid_bench rc=$rc"
    [ $rc -eq 0 ] || status=1
    cat "$logs/device_hybrid_bench.log"
fi
if [ $bench = 1 ]; then
    "$bin/device_bench/device_pattern_bench" 27 20 > "$logs/device_pattern_bench.log" 2>&1
    rc=$?
    echo "device_pattern_bench rc=$rc"
    [ $rc -eq 0 ] || status=1
    cat "$logs/device_pattern_bench.log"
fi
if [ -n "$kokkos" ]; then
    kbuild=build-kokkos-$lang-$(uname -m)
    if [ "$lang" = cuda ]; then
        case "${CUDA_ARCH:-90}" in
            90) karch=HOPPER90 ;;
            86) karch=AMPERE86 ;;
            80) karch=AMPERE80 ;;
            75) karch=TURING75 ;;
            *) karch="" ;;
        esac
    else
        karch=AMD_GFX942_APU
    fi
    karch=${KOKKOS_ARCH:-$karch}
    if [ -z "$karch" ]; then
        echo "device_check: --kokkos: set KOKKOS_ARCH for CUDA_ARCH=${CUDA_ARCH}"
        exit 1
    fi
    if ! configure "$kbuild" "$logs/cmake_kokkos.log" "${cmake_args[@]}" -DCHUNK_DEVICE_KOKKOS=ON \
        -DCHUNK_KOKKOS_ARCH="$karch" -DCHUNK_KOKKOS_URL="$kokkos" -DCHUNK_STATIC_SIZES=256 \
        -DCHUNK_BUILD_DYN=OFF; then
        echo "device_check: Kokkos configure failed ($logs/cmake_kokkos.log)"
        exit 1
    fi
    if ! cmake --build "$kbuild" -j "$jobs" --target kokkos_validation > "$logs/build_kokkos.log" 2>&1; then
        tail -30 "$logs/build_kokkos.log"
        echo "device_check: Kokkos build failed ($logs/build_kokkos.log; 'Killed': fewer --jobs)"
        exit 1
    fi
    timeout 900 "$kbuild/examples/kokkos/kokkos_validation" > "$logs/kokkos_validation.log" 2>&1
    rc=$?
    echo "kokkos_validation ($karch) rc=$rc $(tail -1 "$logs/kokkos_validation.log")"
    [ $rc -eq 0 ] || status=1
fi
echo "device_check: logs in $src/$logs"
exit $status
