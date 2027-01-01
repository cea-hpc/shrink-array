#!/bin/bash
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# ─────────────────────────────────────────────────────────────────────────────
# site_env.sh -- the site layer of the build scripts, sourced by
# compile_all.sh and compile_all_gnu.sh before anything else.
#
# The scripts were written for the CEA machines: `module load` for every tool,
# the sources in ~/shrink-array, the build trees under /ccc/work, the GCC
# toolchain for clang / icpx / nvc++ under /ccc/products. Everything
# site-specific is decided HERE, so the same scripts run on a workstation:
#
#   CHUNK_SITE              cea when /ccc/products exists, else local
#   CHUNK_SRC_DIR           the repository (from this script's location)
#   CHUNK_BUILD_ROOT         where the cmake-build-<name>/<arch> trees go:
#                             cea   $CCCWORKDIR/shrink-array (the TGCC work area)
#                             local $CCCWORKDIR/shrink-array when CCCWORKDIR
#                                   is set, else the repository itself (as
#                                   CLion does)
#   CHUNK_GCC_TOOLCHAIN_DIR the libstdc++ that clang / icpx / nvc++ use:
#                             cea   /ccc/products/gcc-15.2.0/system/default
#                             local the newest ~/opt/gcc-X.Y.Z or /opt/gcc-X.Y.Z
#                                   built from source (CHUNK_LOCAL_GCC_DIR,
#                                   also the gnu compiler), else empty (the
#                                   compilers' own default)
#   CHUNK_INTEL_ICPX_GLOB   where CMake looks for an icpx whose libm (libimf)
#                           to link when icpx is not loaded:
#                             cea   /ccc/products/icx-*/system/default/*/bin/icpx
#                             local empty
#   ARMPL_ROOT              the ArmPL of the fast-math examples, on aarch64:
#                             cea   the armpl-25.07 install, when present
#                             local empty (CMake then takes ARMPL_DIR)
#   CHUNK_HAVE_MODULES      true when Environment Modules is available
#   TBBROOT                 a oneTBB for the std builds' TBB bench, when one is
#                           found (kept if already set): CHUNK_TBB_DIR, else
#                             cea   $CCCWORKDIR/tbb-<arch>, $CCCWORKDIR/tbb/<arch>,
#                                   $CCCWORKDIR/tbb (<arch> = uname -m)
#                             local ~/opt/tbb-<arch>, ~/opt/tbb*, ~/opt/oneTBB*, /opt/tbb*
#                           and only a libtbb built for this architecture
#                           exported with its CMAKE_PREFIX_PATH and
#                           LD_LIBRARY_PATH entries; CHUNK_WITH_TBB=0: no search
#   CHUNK_WITH_TBB=1        none of those but the system's (libtbb-dev,
#                           tbb-devel: <libdir>/cmake/TBB/TBBConfig.cmake),
#                           which CMake finds alone; CHUNK_SYSTEM_TBB names it
#
# Each can be set in the environment first to override. The build names
# (cmake-build-<name>/<arch>, arch = ID_VERSION__machine from os-release) are
# the same on every site: scripts/gen_clion_profiles.py derives the CLion
# profiles from them.
# ─────────────────────────────────────────────────────────────────────────────

CHUNK_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${CHUNK_SRC_DIR:=$(cd "$CHUNK_SCRIPT_DIR/.." && pwd)}"

if [ -z "${CHUNK_SITE:-}" ]; then
    # The GCC toolchain, not the bare /ccc/products: a workstation can carry an
    # empty /ccc/products (and Environment Modules without any compiler).
    if [ -d /ccc/products/gcc-15.2.0 ]; then CHUNK_SITE=cea; else CHUNK_SITE=local; fi
fi

# chunk_local_gcc: the newest GCC built from source under ~/opt or /opt
# (<root>/gcc-X.Y.Z/bin/g++, i.e. configure --prefix=$HOME/opt/gcc-16.2.0),
# the workstation's counterpart of /ccc/products/gcc-X.Y.Z. Empty if none.
chunk_local_gcc() {
    ls -d "$HOME"/opt/gcc-[0-9]*.[0-9]*.[0-9]* /opt/gcc-[0-9]*.[0-9]*.[0-9]* 2>/dev/null \
        | while read -r d; do [ -x "$d/bin/g++" ] && echo "$d"; done \
        | sort -t- -k2 -V | tail -1
}

if [ "$CHUNK_SITE" = cea ]; then
    # Not under the sources in ~ (quota): stop rather than guess when the TGCC
    # environment did not set CCCWORKDIR.
    : "${CHUNK_BUILD_ROOT:=${CCCWORKDIR:?site_env.sh: CCCWORKDIR unset, set CHUNK_BUILD_ROOT}/shrink-array}"
    : "${CHUNK_GCC_TOOLCHAIN_DIR:=/ccc/products/gcc-15.2.0/system/default}"
    # CMake's defaults for these come from the environment (CMakeLists.txt,
    # examples/CMakeLists.txt): the repository names no path of the site.
    : "${CHUNK_INTEL_ICPX_GLOB:=/ccc/products/icx-*/system/default/*/bin/icpx}"
    export CHUNK_INTEL_ICPX_GLOB
    _chunk_site_armpl=/ccc/products2/armpl-25.07/Rhel_9__aarch64/gcc--12.3.0__cuda--12.4/default
    if [ -z "${ARMPL_ROOT:-}" ] && [ "$(uname -m)" = aarch64 ] && [ -d "$_chunk_site_armpl" ]; then
        export ARMPL_ROOT=$_chunk_site_armpl
    fi
    unset _chunk_site_armpl
else
    # A machine of the TGCC environment off the CEA network (CCCWORKDIR set,
    # no /ccc/products/gcc-15.2.0) keeps its trees in the work area, as cea
    # does: the sources in ~ have the quota.
    if [ -n "${CCCWORKDIR:-}" ]; then
        : "${CHUNK_BUILD_ROOT:=$CCCWORKDIR/shrink-array}"
    else
        : "${CHUNK_BUILD_ROOT:=$CHUNK_SRC_DIR}"
    fi
    # A GCC built from source is both the gnu compiler (CHUNK_GXX below) and
    # the libstdc++ of clang / icpx, as gcc-15.2.0 is at CEA. None: the
    # drivers' own default.
    : "${CHUNK_LOCAL_GCC_DIR:=$(chunk_local_gcc)}"
    : "${CHUNK_GCC_TOOLCHAIN_DIR:=$CHUNK_LOCAL_GCC_DIR}"
fi

# Environment Modules: absent on a workstation. A stand-in that fails quietly
# keeps every `module load x || ...` and `if run_cmd "module load x"` of the
# scripts on their "not available" path; the tools are then taken from PATH.
# A local site takes its compilers from modules only where a gcc module exists:
# AlmaLinux ships Environment Modules with no compiler module (the stand-in),
# a machine with a module tree of its own (gcc/16) loads it as CEA does --
# stubbed, its loads changed nothing and the broken gcc-toolset-14 was taken.
if type module >/dev/null 2>&1 &&
    { [ "$CHUNK_SITE" = cea ] || module -t av gcc 2>&1 | grep -qE '^gcc/[0-9]'; }; then
    CHUNK_HAVE_MODULES=true
else
    CHUNK_HAVE_MODULES=false
    module() { return 1; }
fi

export CHUNK_SITE CHUNK_SRC_DIR CHUNK_BUILD_ROOT CHUNK_GCC_TOOLCHAIN_DIR CHUNK_LOCAL_GCC_DIR CHUNK_HAVE_MODULES CHUNK_SCRIPT_DIR

# chunk_module_load_first <module>...: load the first module of the list that
# exists; the last one is loaded unconditionally (the fallback, e.g. the bare
# default `cmake`). A missing module is never TRIED: `module load cmake/4.0.3`
# on a machine without it (the ARM calculators) printed "Unable to locate a
# modulefile" even with 2>/dev/null, the module command reporting through the
# shell it evaluates into. `module is-avail` answers silently (Environment
# Modules >= 4.1, Lmod); `module -t avail` is the fallback for older ones.
# Without modules (workstation) the stand-in above fails every load quietly.
chunk_module_load_first() {
    local m
    for m in "${@:1:$#-1}"; do
        if module is-avail "$m" >/dev/null 2>&1 ||
            module -t avail "$m" 2>&1 | grep -qE "^${m//+/\\+}(\(.*\))?$"; then
            module load "$m"
            return
        fi
    done
    module load "${@: -1}"
}

# chunk_newest <tool>: the highest versioned <tool>-N on PATH (g++-16,
# clang++-22), else <tool> itself -- what a workstation without modules has.
# A version N.0.0 (no point release yet, e.g. clang 23.0.0) is
# skipped by default: the calculators do not have it yet, and the CLion
# `clang` toolchain points at the newest N.x.y (clang-22). So is a GCC
# snapshot, "(experimental)" (e.g. the toolchain PPA's g++-16 16.0.1).
# CHUNK_CLANGXX / CHUNK_GXX pick another one explicitly.
chunk_newest() {
    local tool=$1 cand
    for cand in $(compgen -c "$tool-" 2>/dev/null | grep -E "^${tool//+/\\+}-[0-9]+$" | sort -t- -k2 -n -r -u); do
        if ! "$cand" --version 2>/dev/null | head -1 | grep -qE 'version [0-9]+\.0\.0([^.0-9]|$)|\(trunk\)|\(experimental\)'; then
            echo "$cand"
            return
        fi
    done
    echo "$tool"
}

# Local compilers (the modules decide them at CEA): override with these.
if [ "$CHUNK_HAVE_MODULES" = false ]; then
    if [ -n "${CHUNK_LOCAL_GCC_DIR:-}" ]; then
        : "${CHUNK_GXX:=$CHUNK_LOCAL_GCC_DIR/bin/g++}"
    fi
    # RHEL-likes: the newest gcc-toolset before the system g++.
    if [ -z "${CHUNK_GXX:-}" ]; then
        CHUNK_GXX=$(ls -d /opt/rh/gcc-toolset-*/root/usr/bin/g++ 2>/dev/null | sort -V | tail -1)
        [ -n "$CHUNK_GXX" ] || CHUNK_GXX=$(chunk_newest g++)
    fi
    : "${CHUNK_CLANGXX:=$(chunk_newest clang++)}"
    # oneAPI: its setvars.sh puts icpx on PATH (sourced by compile_all.sh).
    : "${CHUNK_ONEAPI_SETVARS:=/opt/intel/oneapi/setvars.sh}"
    # nvhpc: the newest x.y release under the usual SDK root.
    if [ -z "${CHUNK_NVCXX:-}" ]; then
        CHUNK_NVCXX=$(ls -d /opt/nvidia/hpc_sdk/Linux_"$(uname -m)"/[0-9]*.[0-9]*/compilers/bin/nvc++ 2>/dev/null | sort -V | tail -1)
    fi
    export CHUNK_GXX CHUNK_CLANGXX CHUNK_ONEAPI_SETVARS CHUNK_NVCXX
fi

# chunk_newest_module <name>: the highest <name>/<ver> module available, or
# nothing (no such module, no modules).
chunk_newest_module() {
    module -t av "$1" 2>&1 | tr -s '[:space:]' '\n' | grep -oE "^$1/[0-9]+(\.[0-9]+)*" | sort -V -u | tail -1
}

# chunk_check_binutils <label> [warn]: print the as / ld the compiler will use
# and fail when, on aarch64 with modules, they are the system ones (warn: say
# so and go on -- clang assembles itself, only gcc needs the new as). RHEL 9's
# binutils is 2.35, too old for gcc 16 -mcpu=native on Grace: a binutils module
# that did not load left /usr/bin/as in PATH, and the build only died later on
# instructions the assembler does not know. Nothing checked off aarch64 (the
# x86 builds never loaded a binutils) or without modules (the system one is
# the only one).
chunk_check_binutils() {
    local as_path ld_path
    as_path=$(command -v as 2>/dev/null)
    ld_path=$(command -v ld 2>/dev/null)
    echo "[INFO] $1 binutils: as ${as_path:-none} ($(as --version 2>/dev/null | head -1)), ld ${ld_path:-none} ($(ld --version 2>/dev/null | head -1))"
    [ "$(uname -m)" = aarch64 ] && [ "$CHUNK_HAVE_MODULES" = true ] || return 0
    case "$as_path" in
        ''|/usr/bin/*|/bin/*)
            if [ "${2:-}" = warn ]; then
                echo "[WARN] $1: the system binutils (${as_path:-none}), no binutils module loaded"
                return 0
            fi
            echo "ERROR: $1: no binutils module loaded, the system assembler (${as_path:-none}) is too old for gcc 16 on aarch64" >&2
            echo "       binutils modules here: $(module -t av binutils 2>&1 | grep -oE '^binutils/[0-9.]+' | tr '\n' ' ')" >&2
            return 1 ;;
    esac
}

# chunk_ensure_ninja: make the ninja on PATH the newest one that runs here,
# after a `module load ninja`. Called again after each `module load ninja`,
# which puts the module's ninja back in front.
#  - A home shared by the x86 and the ARM nodes (/ccc/home) can hold an x86-64
#    ~/.local/bin/ninja ahead of the module's: on grace / gh200 every configure
#    then failed with "cannot execute binary file". A ninja that does not
#    answer --version is skipped.
#  - ~/.local/bin/ninja is tried even when PATH lacks it (a shell that did not
#    read .bash_profile, as in a ccc job: the module's 1.12, no jobserver).
#  - Of the ones that run, the newest wins (the first on PATH between equal
#    versions), and its directory goes first: a ~/.local/bin/ninja 1.13 rather
#    than the module's 1.11, for the shared jobserver.
#  - When that ninja is 1.13 or later and CHUNK_NINJA is unset, CHUNK_NINJA is
#    set to it, so the existing build dirs are configured with it too (their
#    cached CMAKE_MAKE_PROGRAM is the ninja of their first configure; each dir
#    that changes ninja rebuilds in full once). An explicit CHUNK_NINJA wins:
#    CHUNK_NINJA=<the module's ninja> keeps the old one.
# None runs: the error, return 1. No ninja at all (a --dryrun on a
# workstation): nothing changes, CMake says so at configure time, as before.
__CHUNK_NINJA_SAID=""
chunk_ensure_ninja() {
    local n v bad="" first best="" best_v="" major minor
    first=$(command -v ninja 2>/dev/null)
    for n in $( { type -a -P ninja ninja-build 2>/dev/null
                  [ -x "$HOME/.local/bin/ninja" ] && echo "$HOME/.local/bin/ninja"; } | awk '!seen[$0]++'); do
        v=$("$n" --version 2>/dev/null) && [ -n "$v" ] || { bad="$bad $n"; continue; }
        # Strictly newer only: between equal versions the first on PATH stays.
        if [ -z "$best" ] || [ "$(printf '%s\n%s\n' "$best_v" "$v" | sort -V | tail -1)" != "$best_v" ]; then
            best=$n best_v=$v
        fi
    done
    if [ -z "$best" ]; then
        [ -z "$first" ] && return 0
        echo "ERROR: no ninja that runs on $(uname -m) on PATH${bad:+ (not runnable:$bad)}; load a ninja module or install one for this architecture" >&2
        return 1
    fi
    if [ "$best" != "$first" ]; then
        PATH="$(dirname "$best"):$PATH"
        export PATH
        # Said once: the later `module load ninja` put the module's back each time.
        if [ "$__CHUNK_NINJA_SAID" != "$best" ]; then
            if [ -z "$first" ]; then
                echo "[ninja] using $best ($best_v)"
            elif "$first" --version >/dev/null 2>&1; then
                echo "[ninja] using $best ($best_v) rather than $first ($("$first" --version))"
            else
                echo "[ninja] $first does not run on $(uname -m) (another architecture's binary?): using $best ($best_v)"
            fi
            __CHUNK_NINJA_SAID=$best
        fi
    fi
    IFS=. read -r major minor _ <<< "$best_v"
    if [ -z "${CHUNK_NINJA:-}" ] && [[ "$major" =~ ^[0-9]+$ && "$minor" =~ ^[0-9]+$ ]] &&
       { [ "$major" -gt 1 ] || { [ "$major" -eq 1 ] && [ "$minor" -ge 13 ]; }; }; then
        CHUNK_NINJA=$best
        export CHUNK_NINJA
        echo "[ninja] CHUNK_NINJA=$best ($best_v): the build dirs are configured with it (shared jobserver)"
    fi
    return 0
}

# chunk_drop_dead_make_program <build-dir>: a cache that names a ninja which
# does not run here (configured by the x86 one above, or from another node)
# loses that entry, and CMake looks ninja up again on PATH.
chunk_drop_dead_make_program() {
    local cache="$1/CMakeCache.txt" prog
    [ -f "$cache" ] || return 0
    prog=$(sed -n 's/^CMAKE_MAKE_PROGRAM:[A-Z]*=//p' "$cache")
    [ -n "$prog" ] || return 0
    "$prog" --version >/dev/null 2>&1 && return 0
    echo "[ninja] $1: the cached CMAKE_MAKE_PROGRAM ($prog) does not run here: dropped"
    sed -i '/^CMAKE_MAKE_PROGRAM:/d' "$cache"
}

# chunk_gcc_toolchain_opt <form>: the libstdc++ option for clang-like drivers,
# or nothing when no toolchain dir is set (local: the driver's default).
#   flags -> -DCMAKE_CXX_FLAGS=--gcc-toolchain=<dir>   (icpx, nvc++)
#   cmake -> -DCHUNK_GCC_TOOLCHAIN_DIR=<dir>                  (clang, aocc)
chunk_gcc_toolchain_opt() {
    [ -z "$CHUNK_GCC_TOOLCHAIN_DIR" ] && return 0
    case $1 in
        flags) echo "-DCMAKE_CXX_FLAGS=--gcc-toolchain=$CHUNK_GCC_TOOLCHAIN_DIR" ;;
        cmake) echo "-DCHUNK_GCC_TOOLCHAIN_DIR=$CHUNK_GCC_TOOLCHAIN_DIR" ;;
    esac
}

# ── oneTBB ───────────────────────────────────────────────────────────────────
# The TBB bench of the std builds needs a oneTBB that CMake finds (TBBConfig.cmake)
# and that the programs load at run time. A user-installed one, under a path
# that names its user, is found here from the environment rather than written
# in the repository. TBBROOT set beforehand (vars.sh, spack load) wins.
# chunk_tbb_arch_ok <libdir>: its libtbb.so is an ELF of this machine.
# $CCCWORKDIR is shared by Grace (aarch64) and Milan (x86_64): a oneTBB built
# on one is visible on the other, and ld refuses it ("file in wrong format").
chunk_tbb_arch_ok() {
    local lib want got
    lib=$(ls "$1"/libtbb.so* 2>/dev/null | head -1)
    [ -n "$lib" ] || return 1
    case "$(uname -m)" in
        x86_64)  want=3e ;;
        aarch64) want=b7 ;;
        *)       return 0 ;;   # no check elsewhere
    esac
    got=$(od -An -tx1 -j18 -N1 "$lib" 2>/dev/null | tr -d ' \n')
    [ "$got" = "$want" ]
}

chunk_find_tbb() {
    local d l m
    m=$(uname -m)
    for d in "${CHUNK_TBB_DIR:-}" \
             ${CCCWORKDIR:+"$CCCWORKDIR/tbb-$m" "$CCCWORKDIR/tbb/$m" "$CCCWORKDIR/tbb"} \
             "$HOME/opt/tbb-$m" "$HOME"/opt/tbb* "$HOME"/opt/oneTBB* /opt/tbb*; do
        [ -n "$d" ] && [ -d "$d" ] || continue
        for l in lib64 lib; do
            [ -f "$d/$l/cmake/TBB/TBBConfig.cmake" ] || continue
            ls "$d/$l"/libtbb.so* >/dev/null 2>&1 || continue
            if chunk_tbb_arch_ok "$d/$l"; then
                echo "$d"
                return 0
            fi
            echo "[site] oneTBB $d: not built for $m, skipped" >&2
        done
    done
    return 1
}

# chunk_path_prepend <var> <dir>: <dir> in front of the colon list <var>, once.
chunk_path_prepend() {
    local var=$1 dir=$2
    case ":${!var:-}:" in
        *":$dir:"*) ;;
        *) export "$var=$dir${!var:+:${!var}}" ;;
    esac
}

if [ "${CHUNK_WITH_TBB:-}" != 0 ]; then
    if [ -z "${TBBROOT:-}" ]; then
        TBBROOT=$(chunk_find_tbb) || TBBROOT=""
    fi
    if [ -n "$TBBROOT" ]; then
        export TBBROOT
        chunk_path_prepend CMAKE_PREFIX_PATH "$TBBROOT"
        for _chunk_tbb_lib in lib64 lib; do
            [ -d "$TBBROOT/$_chunk_tbb_lib" ] && chunk_path_prepend LD_LIBRARY_PATH "$TBBROOT/$_chunk_tbb_lib"
        done
        unset _chunk_tbb_lib
    else
        unset TBBROOT
        # Else the system's oneTBB (libtbb-dev, tbb-devel): CMake finds it in
        # its default prefixes and ld.so loads it, nothing to export but the
        # switch itself (set_tbb_options reads CHUNK_WITH_TBB).
        if [ -z "${CHUNK_WITH_TBB:-}" ]; then
            for _chunk_tbb_cfg in "/usr/lib/$(uname -m)-linux-gnu" /usr/lib64 /usr/lib; do
                if [ -f "$_chunk_tbb_cfg/cmake/TBB/TBBConfig.cmake" ] && chunk_tbb_arch_ok "$_chunk_tbb_cfg"; then
                    export CHUNK_WITH_TBB=1 CHUNK_SYSTEM_TBB="$_chunk_tbb_cfg"
                    break
                fi
            done
            unset _chunk_tbb_cfg
        fi
    fi
fi

echo "[site] $CHUNK_SITE: sources $CHUNK_SRC_DIR, builds under $CHUNK_BUILD_ROOT, modules $CHUNK_HAVE_MODULES${CHUNK_GCC_TOOLCHAIN_DIR:+, libstdc++ from $CHUNK_GCC_TOOLCHAIN_DIR}${TBBROOT:+, oneTBB $TBBROOT}${CHUNK_SYSTEM_TBB:+, oneTBB of the system ($CHUNK_SYSTEM_TBB)}"
