#!/bin/bash
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# Coverity Scan: capture a clean build with cov-build, then submit it to
# scan.coverity.com (project cea-hpc-shrink-array) in the three steps of the
# current upload flow -- builds/init, the PUT of the archive to the signed
# Google Storage URL, builds/<id>/enqueue. Without the enqueue the upload
# succeeds and nothing is analysed.
#
# Usage: scripts/coverity_submit.sh [--capture-only | --submit-only]
#   --capture-only  build cov-int/ and cov-int.tgz, submit nothing
#   --submit-only   submit the cov-int.tgz already in COV_BUILD_DIR
#
# Environment:
#   COVERITY_TOKEN  the project token (scan.coverity.com, Project Settings);
#                   TOKEN is read if COVERITY_TOKEN is unset. Never written,
#                   and given to curl on its standard input, never on its
#                   command line (which ps shows to every user of the machine).
#   COVERITY_EMAIL  where the result mail goes (default: git config user.email)
#   COV_BIN         cov-analysis bin/ directory (default: the 2024.12.1 tree
#                   under ${XDG_CACHE_HOME:-~/.cache}/coverity, unpacked from
#                   ~/Downloads/cov-analysis-linux64-2024.12.1.tar.gz if absent).
#                   Coverity Scan only accepts cov-build 2024.12.1 or 2024.6.1.
#   COV_BUILD_DIR   the build tree (default: the repository's build-cov; emptied,
#                   so only under /tmp/, $RUNNER_TEMP or the repository's build-*)
#
# Under /tmp, writable by every user, a directory another user created first
# could hold their cov-build, run with your account, or links into your files:
# COV_BIN and COV_BUILD_DIR there must be yours and writable by you alone,
# down from the first directory below /tmp.
#   GCC_MODULE      compiler module, where modules exist (default: gcc/gcc-14.2.0-x86_64)
#   CXX             the C++ compiler (default: the g++ on PATH after the module)
#   CMAKE_ARGS      extra CMake arguments (default: -DCHUNK_OPENMP=ON, size 256)
#   JOBS            build parallelism (default: 2)
#
# The proxy is the shell's (https_proxy): scan.coverity.com and
# storage.googleapis.com go through it, with Kerberos (--proxy-negotiate: the
# CEA proxy accepts nothing else and answers 407; without a proxy, or with one
# that asks for nothing, the option does nothing). .github/workflows/coverity.yml
# runs this script weekly (COV_BIN from the download, CXX=g++-14).
set -euo pipefail

PROJECT=cea-hpc-shrink-array
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODE=all
case "${1:-}" in
    --capture-only) MODE=capture ;;
    --submit-only) MODE=submit ;;
    "") ;;
    *) sed -n '4,40p' "$0"; exit 2 ;;
esac

COV_BUILD_DIR=${COV_BUILD_DIR:-$REPO/build-cov}
GCC_MODULE=${GCC_MODULE:-gcc/gcc-14.2.0-x86_64}
CMAKE_ARGS=${CMAKE_ARGS:--DCHUNK_OPENMP=ON -DCHUNK_STATIC_SIZES=256 -DCHUNK_BUILD_DYN=OFF}
JOBS=${JOBS:-2}

die() { echo "coverity_submit: $*" >&2; exit 1; }

# A path under /tmp: every existing directory from the one below /tmp down to
# the path itself must belong to this user and be writable by nobody else.
# What does not exist yet is created by this user (mkdir -p, cmake), so mode
# 700 for the first one when this script creates it.
check_private_tmp() {
    local path dir rel first owner mode
    # Not resolved (-s): a link is checked, and refused, where it is.
    path=$(realpath -s -m -- "$1")
    [[ "$path" == /tmp/?* ]] || return 0
    rel=${path#/tmp/}
    first=/tmp/${rel%%/*}
    if [ ! -e "$first" ] && [ ! -L "$first" ]; then
        mkdir -m 700 -- "$first" || die "cannot create $first"
    fi
    dir=$first
    while :; do
        if [ -e "$dir" ]; then
            [ ! -L "$dir" ] || die "$dir (under $1) is a link: give the real path"
            [ -d "$dir" ] || die "$dir (under $1) is not a directory"
            read -r owner mode < <(stat -c '%u %a' -- "$dir")
            [ "$owner" = "$(id -u)" ] || die "$dir (under $1) belongs to another user: choose another path"
            (( (8#$mode & 8#022) == 0 )) || die "$dir (under $1) is writable by others (mode $mode): chmod go-w, or choose another path"
        fi
        [ "$dir" = "$path" ] && break
        rel=${path#"$dir"/}
        dir=$dir/${rel%%/*}
    done
}

# COV_BUILD_DIR is emptied with rm -rf: only a tree under /tmp/, under the
# runner's temp, or a build-* directory at the top of the repository (the CI's
# build-cov), resolved first so that .. and links cannot step out of it; never
# the repository, one of its parents, or anything else in it.
check_build_dir() {
    local dir repo runner_temp
    [ -n "${COV_BUILD_DIR:-}" ] || die "COV_BUILD_DIR is empty"
    dir=$(realpath -m -- "$COV_BUILD_DIR")
    repo=$(realpath -m -- "$REPO")
    if [[ "$dir" == "$repo"/build-?* && "$dir" != "$repo"/build-*/* ]]; then
        return
    fi
    if [[ "$repo/" != "$dir"/* && "$dir" != "$repo"/* ]]; then
        [[ "$dir" == /tmp/?* ]] && return
        if [ -n "${RUNNER_TEMP:-}" ]; then
            runner_temp=$(realpath -m -- "$RUNNER_TEMP")
            [[ "$dir" == "$runner_temp"/?* ]] && return
        fi
    fi
    die "COV_BUILD_DIR=${COV_BUILD_DIR:-} ($dir) is emptied with rm -rf: give a directory under /tmp/, \$RUNNER_TEMP or $REPO/build-*"
}

capture() {
    local cov_root=${XDG_CACHE_HOME:-$HOME/.cache}/coverity/cov-analysis-linux64-2024.12.1
    local tarball=$HOME/Downloads/cov-analysis-linux64-2024.12.1.tar.gz
    if [ -z "${COV_BIN:-}" ]; then
        if [ ! -x "$cov_root/bin/cov-build" ]; then
            [ -f "$tarball" ] || die "no cov-analysis: set COV_BIN, or download $tarball from scan.coverity.com"
            echo "unpacking $tarball"
            mkdir -p "$(dirname "$cov_root")"
            tar xzf "$tarball" -C "$(dirname "$cov_root")"
        fi
        COV_BIN=$cov_root/bin
    fi
    check_private_tmp "$COV_BIN"
    export PATH=$COV_BIN:$PATH
    cov-build --ident | head -3

    # A clean tree: cov-build only sees what it watches being compiled.
    # (\rm: rm may be aliased to rm -i in the login shell.)
    check_build_dir
    check_private_tmp "$COV_BUILD_DIR"
    \rm -rf "$COV_BUILD_DIR"
    # shellcheck disable=SC1091
    if command -v module > /dev/null 2>&1 || [ -f /etc/profile.d/modules.sh ]; then
        source /etc/profile.d/modules.sh 2> /dev/null || true
        # Not fatal: a machine with modules need not have this one (set -e would stop here).
        module load "$GCC_MODULE" || echo "coverity_submit: no module $GCC_MODULE, using ${CXX:-the g++ on PATH}" >&2
    fi
    # shellcheck disable=SC2086
    # No ccache: a cache hit skips the compiler, and cov-build captures only
    # the compilations it sees run.
    cmake -S "$REPO" -B "$COV_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="${CXX:-$(command -v g++)}" -DCHUNK_USE_CCACHE=OFF $CMAKE_ARGS
    cd "$COV_BUILD_DIR"
    nice -n 19 cov-build --dir cov-int cmake --build . -j"$JOBS"
    tail -3 cov-int/build-log.txt
    grep -q 'compilation units (100%) are ready for analysis' cov-int/build-log.txt ||
        die "not every compilation unit was captured: see $COV_BUILD_DIR/cov-int/build-log.txt"
    tar czf cov-int.tgz cov-int
    ls -l cov-int.tgz
}

submit() {
    local token=${COVERITY_TOKEN:-${TOKEN:-}}
    local email=${COVERITY_EMAIL:-$(git -C "$REPO" config user.email || true)}
    local version desc resp code
    [ -n "$token" ] || die "COVERITY_TOKEN (or TOKEN) is empty"
    [ -n "$email" ] || die "COVERITY_EMAIL is empty"
    command -v jq > /dev/null || die "jq is needed"
    check_private_tmp "$COV_BUILD_DIR"
    cd "$COV_BUILD_DIR"
    [ -f cov-int.tgz ] || die "no $COV_BUILD_DIR/cov-int.tgz: run the capture first"
    version=$(sed -n 's/^project(shrink_array VERSION \([0-9.]*\).*/\1/p' "$REPO/CMakeLists.txt")
    desc="shrink-array $(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"

    # 1. A new build. Refused while an earlier one is still queued. The token
    # on standard input (token@-), never on the command line.
    resp=$(printf %s "$token" | curl -sS --proxy-negotiate -U : -X POST --data-urlencode token@- --data-urlencode "email=$email" \
        -d file_name=cov-int.tgz --data-urlencode "version=$version" --data-urlencode "description=$desc" \
        "https://scan.coverity.com/projects/$PROJECT/builds/init")
    echo "$resp" | jq -e .build_id > /dev/null 2>&1 || die "builds/init refused: $resp"
    echo "$resp" > resp.json # in the build tree, never in the repository
    echo "build $(jq -r .build_id resp.json): $(jq -r .info resp.json)"

    # 2. The archive to the signed URL (jq turns the & back into &).
    # curl alone exits 0 on an HTTP error: the code is checked.
    code=$(curl -sS --proxy-negotiate -U : -X PUT --header 'Content-Type: application/json' --upload-file cov-int.tgz \
        -o /dev/null -w '%{http_code}' "$(jq -r .url resp.json)")
    [ "$code" = 200 ] || die "upload: HTTP $code"
    echo "upload: HTTP 200"

    # 3. Into the analysis queue.
    resp=$(printf %s "$token" | curl -sS --proxy-negotiate -U : -X PUT --data-urlencode token@- \
        "https://scan.coverity.com/projects/$PROJECT/builds/$(jq -r .build_id resp.json)/enqueue")
    echo "$resp" | jq -e .id > /dev/null 2>&1 || die "enqueue refused: $resp"
    echo "enqueued: $resp -- the result mail goes to $email"
}

case $MODE in
    capture) capture ;;
    submit) submit ;;
    all) capture; submit ;;
esac
