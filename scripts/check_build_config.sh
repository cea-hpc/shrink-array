#!/bin/bash
# Copyright 2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
#
# What a configure decides for each library: with a multi-config generator, the debug
# checks and the target flags follow the configuration built, not CMAKE_BUILD_TYPE;
# with -DCHUNK_SIZE=N, every library has one chunk size, the one of its name. The
# configure step alone, nothing is compiled: read in the compile commands and in the
# generated headers.
#
# Usage: scripts/check_build_config.sh [source dir]
#        (exit 1 on a difference; CXX: the compiler; needs Ninja)
set -u
root=$(cd "${1:-$(dirname "$0")/..}" && pwd)
work=$(mktemp -d) || exit 1
trap 'rm -rf "$work"' EXIT
fails=0

fail() {
    echo "check_build_config: $*"
    fails=$((fails + 1))
}
configure() { # <build dir> [cmake arguments]
    local build=$1
    shift
    if ! cmake -S "$root" -B "$build" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DSHRINK_ARRAY_BUILD_EXAMPLES=OFF \
            -DSHRINK_ARRAY_BUILD_TESTS=OFF "$@" > "$build.log" 2>&1; then
        cat "$build.log"
        exit 1
    fi
}
# commands <build dir> <target> [configuration]: its compile commands
commands() {
    grep '"command"' "$1/compile_commands.json" | grep "/$2\.dir/${3:+$3/}"
}
# sizes <build dir> <target>: every CHUNK_SIZE its commands define
sizes() {
    commands "$1" "$2" | grep -o -e '-DCHUNK_SIZE=[0-9]*' | sort -u | tr '\n' ' '
}

# A Release left in the cache, or given by habit: the generator ignores it, the library too.
configure "$work/multi" -G "Ninja Multi-Config" -DCHUNK_NATIVE_TUNING=ON -DCMAKE_BUILD_TYPE=Release
for config in Debug Release RelWithDebInfo; do
    cmds=$(commands "$work/multi" chunk_zero_any_256 $config)
    [ -n "$cmds" ] || fail "$config: no command"
    want=0 tuned=yes
    [ $config = Debug ] && want=1 tuned=no
    found=no
    grep -q -e '-m\(arch\|cpu\)=native' <<< "$cmds" && found=yes
    [ $found = $tuned ] || fail "$config: target flags: $found, $tuned expected"
    for lib in chunk fast_allocators; do
        # The header the commands include, not any header generated.
        dir=$(grep -o -e "-I$work/multi/$lib/generated[^ ]*" <<< "$cmds" | sort -u | cut -c3-)
        got=$(grep -ho 'OPT_DEBUG *[01]' "$dir/$lib/build_options.h" | grep -o '[01]$')
        [ "$got" = $want ] || fail "$config: $lib/build_options.h has OPT_DEBUG ${got:-none}, $want expected"
    done
done

configure "$work/size" -G Ninja -DCHUNK_SIZE=128
for target in chunk chunk_zero_128 chunk_zero_any_128; do
    [ "$(sizes "$work/size" $target)" = "-DCHUNK_SIZE=128 " ] || fail "CHUNK_SIZE=128: $target: $(sizes "$work/size" $target)"
done
[ -z "$(sizes "$work/size" chunk_zero_any_dyn)" ] || fail "CHUNK_SIZE=128: a size in the _dyn library"
# An explicit list of sizes keeps them.
configure "$work/both" -G Ninja -DCHUNK_SIZE=128 "-DCHUNK_STATIC_SIZES=256;1024"
for size in 256 1024; do
    [ "$(sizes "$work/both" chunk_zero_any_$size)" = "-DCHUNK_SIZE=$size " ] ||
        fail "CHUNK_SIZE=128: chunk_zero_any_$size: $(sizes "$work/both" chunk_zero_any_$size)"
done

[ "$fails" -eq 0 ] && echo "check_build_config: OK"
[ "$fails" -eq 0 ]
