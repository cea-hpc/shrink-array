#!/bin/sh
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
#
# archer_check.sh <clang++>: do ThreadSanitizer's reports on an OpenMP program
# mean something here? Only when libomp loads Archer (OMP_TOOL_LIBRARIES), which
# tells TSan of the regions' and barriers' synchronisation; when it does not,
# libomp says nothing and every region looks like a race. Three checks, with the
# caller's TSAN_OPTIONS and OMP_TOOL_LIBRARIES: Archer announces itself, a
# program synchronised by OpenMP alone gives no report, a racy one gives one.
set -eu
cxx=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cat > "$dir/t.cpp" <<'EOF'
int main(int argc, char**)
{
    int  shared = argc;
    long sum    = 0;
    for (int round = 0; round < 100; ++round)
    {
        ++shared; // written by the main thread, read by the team: ordered by the region's start
#pragma omp parallel num_threads(4) reduction(+ : sum)
        {
            sum += shared;
#pragma omp barrier
#pragma omp single
            ++shared; // ordered by the barrier before it and the one that ends the single
            sum += shared;
#ifdef RACY
#pragma omp barrier
            ++shared;
#endif
        }
    }
    return sum == 0 ? 1 : 0;
}
EOF
"$cxx" -g -O1 -fopenmp -fsanitize=thread "$dir/t.cpp" -o "$dir/clean"
"$cxx" -g -O1 -fopenmp -fsanitize=thread -DRACY "$dir/t.cpp" -o "$dir/racy"
if ! ARCHER_OPTIONS=verbose=1 "$dir/clean" > "$dir/clean.log" 2>&1; then
    cat "$dir/clean.log"
    echo "archer_check: a program without a race fails (is Archer loaded? OMP_TOOL_LIBRARIES=${OMP_TOOL_LIBRARIES:-})" >&2
    exit 1
fi
if ! grep -q "Archer detected OpenMP application with TSan" "$dir/clean.log"; then
    cat "$dir/clean.log"
    echo "archer_check: Archer did not announce itself (OMP_TOOL_LIBRARIES=${OMP_TOOL_LIBRARIES:-})" >&2
    exit 1
fi
if "$dir/racy" > "$dir/racy.log" 2>&1 || ! grep -q "ThreadSanitizer: data race" "$dir/racy.log"; then
    cat "$dir/racy.log"
    echo "archer_check: the race of the test program is not reported" >&2
    exit 1
fi
echo "archer_check: Archer is loaded, the race is reported, the clean program is not"
