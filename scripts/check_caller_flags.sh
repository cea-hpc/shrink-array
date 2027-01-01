#!/bin/bash
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
#
# The per-configuration flags of the caller (a package, a preset, a project that
# includes this one) reach the compiler; without any, the library's own do. The
# configure step alone, nothing is compiled: the flags are read in the cache and
# in the compile commands.
#
# Usage: scripts/check_caller_flags.sh   (exit 1 on a difference; CXX: the compiler)
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT
fails=0

# expect <label> <build dir> <in every command of the library> <in none>
expect() {
    local commands
    commands=$(grep '"command"' "$2/compile_commands.json" | grep 'chunk_zero_any_256\.dir')
    if [ -z "$commands" ] || grep -qv -e "$3" <<< "$commands" || { [ -n "$4" ] && grep -q -e "$4" <<< "$commands"; }; then
        echo "check_caller_flags: $1: '$3' expected, not '$4', in: ${commands:-no command}"
        fails=$((fails + 1))
    fi
}
configure() { # <source> <build dir> [cmake arguments]
    local source=$1 build=$2
    shift 2
    if ! cmake -S "$source" -B "$build" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "$@" > "$build.log" 2>&1; then
        cat "$build.log"
        exit 1
    fi
}
lib=(-DCHUNK_STATIC_SIZES=256 -DCHUNK_BUILD_DYN=OFF -DSHRINK_ARRAY_BUILD_EXAMPLES=OFF -DSHRINK_ARRAY_BUILD_TESTS=OFF)

configure "$root" "$work/own" "${lib[@]}" -DCMAKE_BUILD_TYPE=Release
expect "the library's own" "$work/own" " -O3 -g1 -DNDEBUG " ""
# The same tree, another option: the library's flags follow it, they are not taken for the caller's.
configure "$root" "$work/own" -DCHUNK_DEBUG_INFO=none
expect "the library's own, reconfigured" "$work/own" " -O3 -g0 -DNDEBUG " " -g1 "
# The same tree, then the caller's flags.
configure "$root" "$work/own" "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -g"
expect "given to an existing tree" "$work/own" " -O2 -g " " -O3 "

for config in Release RelWithDebInfo Debug; do
    configure "$root" "$work/$config" "${lib[@]}" -DCMAKE_BUILD_TYPE=$config "-DCMAKE_CXX_FLAGS_${config^^}=-O1 -DCALLER"
    expect "given, $config" "$work/$config" " -O1 -DCALLER " " -O[03] "
    configure "$root" "$work/$config" # again: still the caller's
    expect "given, $config, reconfigured" "$work/$config" " -O1 -DCALLER " " -O[03] "
done

configure "$root/examples/fetch_content" "$work/consumer" "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DCALLER"
expect "given by a consuming project" "$work/consumer" " -O1 -DCALLER " " -O3 "

[ "$fails" -eq 0 ] && echo "check_caller_flags: OK"
[ "$fails" -eq 0 ]
