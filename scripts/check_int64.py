#!/usr/bin/env python3
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""A 64-bit integer of the library is a std::int64_t, never a `long`.

`long` has 64 bits on 64-bit Linux and 32 on 64-bit Windows. Worse, on Linux
it IS std::int64_t: `std::max(n, 0L)` with a std::int64_t n compiles here and
nowhere else, and the compiler has nothing to say about it. Two checks:

1. The text of chunk/ and fast_allocators/ (the default, no compiler). `long`
   on its own, or a literal with the suffix `L` or `UL`, fails, unless a
   `long: <why>` comment stands on the line or on the line just above (a run
   of consecutive lines shares one): the type of somebody else's interface,
   such as sysconf() or the GOMP_* entry points. `long long` and `long double`
   are other types.

2. With --compile BUILD_DIR, the types as Windows has them: the library's
   sources and the validation harnesses of that build are compiled again
   (-fsyntax-only, nothing is written in BUILD_DIR), with a <bits/types.h> in
   which std::int64_t is `long long`. What mixed the two types no longer
   compiles. BUILD_DIR is a Ninja build directory configured with GCC or Clang
   on 64-bit glibc; anywhere else the check is skipped (exit 77).

Usage: scripts/check_int64.py [repo root] [--compile BUILD_DIR] [--jobs N]
(exit 1 on a violation, 77 when --compile cannot run here)
"""

import argparse
import concurrent.futures
import json
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

SKIPPED = 77
DIRS = ("chunk", "fast_allocators")
MARKER = re.compile(r"\blong: \S")
LITERAL = re.compile(r"\"(?:\\.|[^\"\\])*\"|(?<![0-9a-fA-F])'(?:\\.|[^'\\])+'")
OTHER_LONG = re.compile(r"\blong\s+long\b|\blong\s+double\b")
LONG = re.compile(r"\blong\b")
# An integer literal ending in L or UL: not LL, not a floating-point 1.0L or 1e3L.
LONG_LITERAL = re.compile(r"(?<![\w.'])(?:0[xX][0-9a-fA-F']+|0[bB][01']+|[0-9][0-9']*)(?:[uU][lL]|[lL][uU]?)(?!\w)")
PREPROCESSOR_IF = re.compile(r"\s*#\s*(?:el)?if\b")


def code_of(lines):
    """The code of each line: comments removed, literals emptied."""
    in_comment = False
    for line in lines:
        code = LITERAL.sub('""', line)
        if in_comment:
            _, closed, code = code.partition("*/")
            in_comment = not closed
        code = re.sub(r"/\*.*?\*/", " ", code).split("//", 1)[0]
        if "/*" in code:
            code, in_comment = code.split("/*", 1)[0], True
        yield code


def check_text(root):
    files = sorted(p for d in DIRS for p in (root / d).rglob("*") if p.suffix in (".h", ".cpp", ".in"))
    if not files:
        print(f"check_int64: no source file under {root}: not the repository's root?")
        return 1
    bad, allowed = [], 0
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        covered_prev = False  # the line just above is a `long` with a reason
        for i, code in enumerate(code_of(lines)):
            # The preprocessor computes in std::intmax_t: `__cplusplus >= 202002L` is right.
            literal = not PREPROCESSOR_IF.match(code) and LONG_LITERAL.search(code)
            if not LONG.search(OTHER_LONG.sub(" ", code)) and not literal:
                covered_prev = False
                continue
            covered_prev = bool(covered_prev or MARKER.search(lines[i]) or (i > 0 and MARKER.search(lines[i - 1])))
            if covered_prev:
                allowed += 1
            else:
                bad.append(f"{path.relative_to(root)}:{i + 1}: {lines[i].strip()}")
    if bad:
        print(f"check_int64: {len(bad)} line(s) with a `long`, whose size depends on the platform:")
        for entry in bad:
            print("  " + entry)
        print("Write std::int64_t (std::int64_t{0} for a literal), or say in a `long: <why>` comment "
              "which interface imposes it.")
        return 1
    print(f"check_int64: OK, {allowed} line(s) with a `long`, each with a reason")
    return 0


def windows_types(directory):
    """Writes under `directory` the <bits/types.h> of a 64-bit std::int64_t that
    is `long long`. False when the system's header is not glibc's 64-bit one."""
    for include in ("/usr/include/x86_64-linux-gnu", "/usr/include/aarch64-linux-gnu", "/usr/include"):
        header = pathlib.Path(include, "bits", "types.h")
        if header.is_file():
            break
    else:
        return False
    text, signed = re.subn(r"^typedef signed long int __int64_t;", "typedef signed long long int __int64_t;",
                           header.read_text(encoding="utf-8"), flags=re.M)
    text, unsigned = re.subn(r"^typedef unsigned long int __uint64_t;",
                             "typedef unsigned long long int __uint64_t;", text, flags=re.M)
    if signed != 1 or unsigned != 1:
        return False
    pathlib.Path(directory, "bits").mkdir()
    pathlib.Path(directory, "bits", "types.h").write_text(text, encoding="utf-8")
    pathlib.Path(directory, "probe.h").write_text(
        "#pragma once\n#include <cstdint>\n#include <type_traits>\n"
        "static_assert(std::is_same_v<std::int64_t, long long>, \"check_int64: the types were not replaced\");\n",
        encoding="utf-8")
    return True


def compile_commands(root, build):
    """(name, arguments, directory) of the library's units and of the validation
    harnesses in `build`, each at one chunk size. None without a Ninja build there."""
    try:
        out = subprocess.run(["ninja", "-t", "compdb"], cwd=build, capture_output=True, text=True, check=True).stdout
        entries = json.loads(out)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return None
    units, seen = [], set()
    for entry in entries:
        name, output = entry["file"], entry.get("output", "")
        if not name.endswith((".cpp", ".cxx")) or not output.endswith(".o"):
            continue
        source = pathlib.Path(entry["directory"], name)
        library = any(source.is_relative_to(root / d / "private") for d in DIRS) \
            or output.startswith(tuple(d + "/CMakeFiles/" for d in DIRS))
        # The harnesses are one unity unit per variant and chunk size: the types
        # are the same at every size, one is enough (they are the slow part).
        harness = "Unity" in name and output.startswith("examples/validation/CMakeFiles/")
        if not library and not harness:
            continue
        key = re.sub(r"_(?:\d+|dyn)(?=\.dir/)", "", output)
        if key in seen:
            continue
        seen.add(key)
        arguments, skip = [], False
        for word in shlex.split(entry["command"]):
            if skip or word in ("-o", "-MF", "-MT", "-MQ"):
                skip = not skip
            elif word not in ("-c", "-MD", "-MMD") and not word.startswith("-Werror"):
                arguments.append(word)
        # The compiler, past ccache and its settings.
        first = next(i for i, w in enumerate(arguments) if re.search(r"(?:g\+\+|clang\+\+|icpx|c\+\+)[-\d.]*$", w))
        units.append((output, arguments[first:], entry["directory"]))
    return units


def check_compile(root, build, jobs):
    with tempfile.TemporaryDirectory(prefix="check_int64.") as overlay:
        if not windows_types(overlay):
            print("check_int64: skipped, no 64-bit glibc <bits/types.h> here")
            return SKIPPED
        units = compile_commands(root, build)
        if units is None:
            print(f"check_int64: skipped, no Ninja build in {build}")
            return SKIPPED
        if not units:
            print(f"check_int64: {build} compiles nothing of the library: the wrong directory?")
            return 1

        def run(unit):
            name, arguments, directory = unit
            done = subprocess.run([arguments[0], "-isystem", overlay, "-include", overlay + "/probe.h", *arguments[1:],
                                   "-fsyntax-only", "-Wformat"], cwd=directory, capture_output=True, text=True)
            lines = [x for x in done.stderr.split("\n") if re.search(r"\berror:|\[-W(?:error=)?format", x)]
            return name, lines or ([done.stderr[-500:]] if done.returncode else [])

        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            failed = [(name, lines) for name, lines in pool.map(run, units) if lines]
    if failed:
        print(f"check_int64: {len(failed)} of {len(units)} unit(s) do not compile where std::int64_t is `long long`:")
        for name, lines in failed:
            print("  " + name)
            for line in lines[:10]:
                print("    " + line)
        return 1
    print(f"check_int64: OK, {len(units)} unit(s) compile where std::int64_t is `long long`")
    return 0


def main():
    parser = argparse.ArgumentParser(description="No `long` for a 64-bit integer in the library.")
    parser.add_argument("root", nargs="?", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    parser.add_argument("--compile", type=pathlib.Path, metavar="BUILD_DIR")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.compile:
        return check_compile(root, args.compile.resolve(), args.jobs)
    return check_text(root)


if __name__ == "__main__":
    sys.exit(main())
