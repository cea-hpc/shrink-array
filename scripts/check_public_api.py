#!/usr/bin/env python3
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""The public interface is the one scripts/public_api.txt freezes.

Four checks, against the tree:

1. Headers: the [chunk/...] sections of public_api.txt are exactly the headers
   of chunk/public/chunk/ outside internal/. A header added there, moved under
   internal/ or removed fails until the list says so -- an interface change,
   which CHANGELOG.md must record.
2. Names: every name of a section is still reachable from its header: its last
   component (`Array` for zero::Array, `init` for
   Runtime::init) is a word of the header or of a header it
   includes from chunk/ or fast_allocators/, directly or not, comments and
   strings left out. A public name removed or renamed fails, unless the word
   is still used for something else there: `init`, `size` or `compress` hardly
   can fail, a distinctive name does. The check does not compile anything: a name that
   moved to another header it includes still passes, which is what a program
   sees too.

The [not public] section lists the members of the public classes that name the
library's machinery; they must not appear in a header's section.

3. Examples: the programs under examples/ are what a user copies, so they
   include public headers only -- none under chunk/internal/ or
   fast_allocators/internal/. A program that needs one shows a name missing
   from the interface. INTERNAL_CLIENTS are the exceptions: the harnesses and
   the benchmarks, which look at the machinery on purpose.

4. Documentation: docs/api.md and docs/api_fr.md name every name of the list (its
   last component), and each call their tables show is in the list, but for
   NOT_OURS. The section of the former names is left out. The headers under
   OWN_PAGE (the GPU arrays) are experimental: the API pages name each header,
   not each of its names -- which still count as public for the calls of the tables.

Usage: scripts/check_public_api.py [repo root]   (exit 1 on a failure)
"""

import pathlib
import re
import sys

INCLUDE = re.compile(r'^\s*#\s*include\s*"((?:chunk|fast_allocators)/[^"]+)"', re.M)

# The programs of examples/ allowed to include internal headers (check 3).
INTERNAL_CLIENTS = (
    "examples/validation/",                       # the harnesses: white-box tests
    "examples/shrink_bench/",                     # the benchmark: counters, pools, ring log
    "examples/common/baseline_vector.h",          # the std::vector baseline: pmp::parallel_for, every backend
    "examples/access_cost/access_cost_pattern.cpp",  # the motif census walks the chunk list
    "examples/multi_mat/",                        # in_parallel_region, print_info_chunk: not public yet
)
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NOT_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)
INCLUDE_DIRS = ("chunk/public", "fast_allocators/public")

API_DOCS = ("docs/api.md", "docs/api_fr.md")
FORMER_NAMES = re.compile(r"^## (?:Names changed|Noms chang)", re.M)
CODE_SPAN = re.compile(r"`([^`]+)`")
CALL = re.compile(r"([A-Za-z_][\w:]*)\s*(?:<[^()]*?>)?\(")
# Calls in the tables that are the language's, the standard library's or a parameter's.
# b, c, on_uniform, on_elem: parameters of the device tables; data(): the caller's container.
NOT_OURS = {"operator", "sizeof", "double", "a", "op", "f", "b", "c", "on_uniform", "on_elem", "data"}
# md::: chunk/device/kokkos_mdspan*.h, experimental and not in public_api.txt.
NOT_OURS_PREFIXES = ("std::", "omp_", "md::")
# Experimental until 1.0 (public_api.txt): the API pages name the header.
OWN_PAGE = ("chunk/device/",)


def parse(path):
    sections, current = {}, None
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\[(.+)\]", line)
        if m:
            current = m.group(1)
            if current in sections:
                raise SystemExit("%s:%d: section [%s] twice" % (path, n, current))
            sections[current] = []
            continue
        if current is None:
            raise SystemExit("%s:%d: a name before the first section" % (path, n))
        sections[current] += line.split()
    return sections


def resolve(root, include):
    for d in INCLUDE_DIRS:
        p = root / d / include
        if p.exists():
            return p
        if p.with_name(p.name + ".in").exists():   # configure_file: build_options.h
            return p.with_name(p.name + ".in")
    return None


def reachable_words(root, header, cache):
    """The words of `header` and of every chunk/ or fast_allocators/ header it
    includes, transitively."""
    seen, todo, words = set(), [header], set()
    while todo:
        inc = todo.pop()
        if inc in seen:
            continue
        seen.add(inc)
        p = resolve(root, inc)
        if p is None:
            continue
        if p not in cache:
            text = p.read_text(encoding="utf-8", errors="replace")
            cache[p] = (set(WORD.findall(NOT_CODE.sub(" ", text))), INCLUDE.findall(text))
        w, incs = cache[p]
        words |= w
        todo += incs
    return words


def check_doc(rel, text, names, callable_names):
    """The disagreements of the API page @p text with the public names: every one of
    @p names is mentioned, every call of a table is one of @p callable_names."""
    bad, words, in_code = [], set(), False
    last = {n.split("::")[-1] for n in callable_names}
    former = FORMER_NAMES.search(text)
    for n, line in enumerate(text[:former.start() if former else len(text)].splitlines(), 1):
        if line.startswith("```"):
            in_code = not in_code
            continue
        for code in [line] if in_code else CODE_SPAN.findall(line):
            words.update(WORD.findall(code))
            if in_code or not line.startswith("|"):
                continue
            for call in CALL.findall(code):
                if call.split("::")[-1] not in last | NOT_OURS and not call.startswith(NOT_OURS_PREFIXES):
                    bad.append("%s:%d: %s() is not in public_api.txt" % (rel, n, call))
    bad += ["%s: %s is not mentioned" % (rel, n) for n in sorted(names) if n.split("::")[-1] not in words]
    return bad


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = pathlib.Path(args[0] if args else pathlib.Path(__file__).resolve().parent.parent).resolve()
    sections = parse(root / "scripts" / "public_api.txt")
    not_public = set(sections.pop("not public", []))
    bad = []

    on_disk = {"chunk/" + p.name for p in (root / "chunk/public/chunk").glob("*.h")}
    # chunk/device/: the GPU arrays. Only the headers public_api.txt lists are the interface
    # there (the per-variant names); the others are the implementation, experimental.
    device_on_disk = {"chunk/device/" + p.name for p in (root / "chunk/public/chunk/device").glob("*.h")}
    listed = set(sections)
    for h in sorted(on_disk - listed):
        bad.append("%s: a public header (outside internal/) that public_api.txt does not list" % h)
    for h in sorted(listed - on_disk - device_on_disk):
        bad.append("%s: listed in public_api.txt, but not a header of chunk/public/chunk/" % h)
    on_disk |= device_on_disk & listed

    cache = {}
    for header in sorted(listed & on_disk):
        words = reachable_words(root, header, cache)
        for name in sections[header]:
            last = name.split("::")[-1]
            if name in not_public or last in not_public:
                bad.append("%s: %s is in [not public]" % (header, name))
            elif last not in words:
                bad.append("%s: %s is not declared there any more" % (header, name))

    every = {n for section in sections.values() for n in section}
    own_page = sorted(h for h in sections if h.startswith(OWN_PAGE))
    names = {n for h, section in sections.items() if h not in own_page for n in section}
    for rel in API_DOCS:
        text = (root / rel).read_text(encoding="utf-8")
        bad += check_doc(rel, text, names, every)
        bad += ["%s: %s is not mentioned" % (rel, h) for h in own_page if h not in text]

    examples = root / "examples"
    for path in sorted(examples.rglob("*")):
        if path.suffix not in (".cpp", ".h", ".hpp") or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel.startswith(INTERNAL_CLIENTS):
            continue
        for inc in INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace")):
            if "/internal/" in inc:
                bad.append("%s: includes %s, an internal header (examples use the public ones)" % (rel, inc))

    total = sum(len(v) for v in sections.values())
    if bad:
        print("check_public_api: %d problem(s)" % len(bad))
        for b in bad:
            print("  " + b)
        print("  (an interface change: update scripts/public_api.txt and say so in CHANGELOG.md)")
        return 1
    print("check_public_api: OK, %d public headers, %d names" % (len(listed), total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
