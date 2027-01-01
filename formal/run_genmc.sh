#!/usr/bin/env bash
# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
# formal/run_genmc.sh -- run the reduced models under GenMC and compare with the expected verdicts.
#
#   ./run_genmc.sh [genmc options]        e.g. ./run_genmc.sh --imm
#
# Needs `genmc` on the PATH (https://github.com/MPI-SWS/genmc, built against LLVM 19+) and
# the clang GenMC was built with on the PATH too. Exit status: 0 if every verdict is as
# expected, 1 otherwise. One line per case: EXPECTED / ACTUAL / status.

set -u
cd "$(dirname "$0")"
GENMC=${GENMC:-genmc}
EXTRA=("$@")
fail=0

# run <expected: ok|error> <label> <genmc flags...> -- <cflags...> <file>
run() {
    local expected=$1 label=$2; shift 2
    local gflags=() cflags=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do gflags+=("$1"); shift; done
    shift
    cflags=("$@")
    local out
    out=$("$GENMC" --disable-estimation "${EXTRA[@]}" "${gflags[@]}" -- "${cflags[@]}" 2>&1)
    local actual
    if grep -q "No errors were detected" <<<"$out"; then
        actual=ok
    # GenMC's own verdict lines only: a model that does not compile, a missing file or an option
    # it refuses is "unknown", never the error a mutation expects ("error:", "ERROR:", "trace").
    # "Unordered writes", a warning: since GenMC 0.20, in-place revisiting (on by default) stops on it as on
    # an error, before the access it leads to (MUT_RELEASE_BEFORE_UNMARK, two passes).
    elif grep -qE '^(Error: |Error detected|Warning: Unordered writes)' <<<"$out"; then
        actual=error
    else
        actual=unknown
    fi
    local execs
    execs=$(grep -oE "complete executions explored: [0-9]+" <<<"$out" | grep -oE "[0-9]+$")
    local status=OK
    if [ "$actual" != "$expected" ]; then status=MISMATCH; fail=1; fi
    printf "%-58s expected %-5s actual %-7s (%s executions)  %s\n" "$label" "$expected" "$actual" "${execs:-?}" "$status"
    if [ "$status" = MISMATCH ] || [ "$actual" = unknown ]; then
        grep -E "Error|error|violation|Assertion|freed|WARNING|warning" <<<"$out" | head -5 | sed 's/^/        /'
    fi
}

M=writer_compressor.c

echo "== handshake 1: writer <-> compressor ($M) =="
# The protocol as in the source, every configuration: must pass.
run ok    "source, marks, buffer start"                      -- -DSHAPE_SYMMETRIC $M
run ok    "source, marks, constant start"                    -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT $M
run ok    "source, marks, 3 writers"                         -- -DSHAPE_SYMMETRIC -DNWRITERS=3 $M
run ok    "source, marks, constant start, 3 writers"         -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT -DNWRITERS=3 $M
# Liveness: with the marks, even an UNBOUNDED compressor wait terminates (F2).
run ok    "source, liveness, unbounded compressor wait"      --check-liveness -- -DSHAPE_SYMMETRIC $M
run ok    "source, liveness, constant start, unbounded wait" --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT $M
run ok    "source, liveness, constant start, 3 writers"      --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT -DNWRITERS=3 $M
run ok    "source, liveness, bounded wait (the library)"     --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT -DBOUNDED_COMPRESSOR_WAIT $M
run ok    "source, liveness, 5 writers, buffer start"        --check-liveness -- -DSHAPE_SYMMETRIC -DNWRITERS=5 $M
run ok    "source, liveness, 5 writers, constant start"      --check-liveness -- -DSHAPE_SYMMETRIC -DNWRITERS=5 -DINIT_CONSTANT $M

echo "-- mutations: each must be refused --"
run error "MUT_NO_CHECK2 (no look after the announce)"       -- -DSHAPE_SYMMETRIC -DMUT_NO_CHECK2 $M
run error "SHAPE_ASYMMETRIC_NAKED (asymmetric, no membarrier)" -- -DSHAPE_ASYMMETRIC_NAKED $M
run error "MUT_NO_FENCE_COMPRESSOR"                          -- -DSHAPE_SYMMETRIC -DMUT_NO_FENCE_COMPRESSOR $M
run error "MUT_WAIT_ON_HARD (the triangle of 5.3)"            --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT -DMUT_WAIT_ON_HARD $M
run error "MUT_RELAXED_MARK (section 5.3: acquire is load-bearing)" -- -DSHAPE_SYMMETRIC -DMUT_RELAXED_MARK $M
echo "-- the behaviour the model changed in the source (docs/formal_models.md, F2) --"
run error "MUT_MATERIALISE_WAIT_UNDER_FLAG (F2, before), unbounded wait" --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT -DMUT_MATERIALISE_WAIT_UNDER_FLAG $M
run ok    "MUT_MATERIALISE_WAIT_UNDER_FLAG, bounded wait: safe, stalls only" --check-liveness -- -DSHAPE_SYMMETRIC -DINIT_CONSTANT -DMUT_MATERIALISE_WAIT_UNDER_FLAG -DBOUNDED_COMPRESSOR_WAIT $M

M2=compressor_flush.c
echo "== handshake 2: compressor <-> deferred-write flush ($M2) =="
run ok    "source, 1 writer (deferred then flushed)"         --check-liveness -- $M2
run ok    "source, 2 writers"                                --check-liveness -- -DNWRITERS=2 $M2
run ok    "source, 3 writers"                                --check-liveness -- -DNWRITERS=3 $M2
echo "-- mutations: each must be refused --"
run error "MUT_NO_SECOND_LOOK (section 5.4: the lost replay)" -- -DMUT_NO_SECOND_LOOK $M2
run error "MUT_NO_SECOND_LOOK, 2 writers"                    -- -DMUT_NO_SECOND_LOOK -DNWRITERS=2 $M2
run error "MUT_NO_SECOND_LOOK, race detection off: the lost write itself" --disable-race-detection -- -DMUT_NO_SECOND_LOOK $M2
run error "MUT_NO_SECOND_LOOK + MUT_NO_POSTCHECK"            -- -DMUT_NO_SECOND_LOOK -DMUT_NO_POSTCHECK $M2
run error "MUT_FLUSH_NO_DRAIN (replay without draining the stealers)" -- -DMUT_FLUSH_NO_DRAIN $M2
echo "-- what the document says is NOT load-bearing: must still pass --"
run ok    "MUT_NO_FIRST_LOOK (the early-out 'pairs with nothing')" -- -DMUT_NO_FIRST_LOOK $M2
run ok    "MUT_NO_FIRST_LOOK, 2 writers"                     -- -DMUT_NO_FIRST_LOOK -DNWRITERS=2 $M2
run ok    "MUT_NO_POSTCHECK (post-store confirmation: a second line)" -- -DMUT_NO_POSTCHECK $M2
run ok    "MUT_NO_POSTCHECK, 2 writers"                      -- -DMUT_NO_POSTCHECK -DNWRITERS=2 $M2

M3=reader_reclaim.c
echo "== handshake 3: readers <-> buffer reclamation ($M3) =="
run ok    "source, 2 readers, one read each"                 --check-liveness -- $M3
run ok    "source, 3 readers"                                --check-liveness -- -DNREADERS=3 $M3
run ok    "source, 2 reads per reader"                       --check-liveness -- -DNREADS=2 $M3
run ok    "source, 3 reads per reader"                       --check-liveness -- -DNREADS=3 $M3
run ok    "source, 3 readers x 2 reads"                      --check-liveness -- -DNREADERS=3 -DNREADS=2 $M3
run ok    "source, overflow reader"                          --check-liveness -- -DOVERFLOW_READER $M3
run ok    "source, overflow reader, 2 reads"                 --check-liveness -- -DOVERFLOW_READER -DNREADS=2 $M3
run ok    "slot handoff, 2 readers, 1 slot"                  --check-liveness -- -DSLOT_HANDOFF $M3
run ok    "slot handoff, 2 readers, 1 slot, 2 reads"         --check-liveness -- -DSLOT_HANDOFF -DNREADS=2 $M3
run ok    "slot handoff, 3 readers, 2 slots"                 --check-liveness -- -DSLOT_HANDOFF -DNREADERS=3 -DNSLOTS=2 $M3
echo "-- mutations: each must be refused --"
run error "MUT_NO_GRACE (the hazard itself)"                 -- -DMUT_NO_GRACE $M3
run error "MUT_NO_HEAVY_BARRIER"                             -- -DMUT_NO_HEAVY_BARRIER $M3
run error "MUT_LEAVE_RELAXED (the even store must be release)" -- -DMUT_LEAVE_RELAXED $M3
run error "SHAPE_ASYMMETRIC_NAKED (reader without its fence)" -- -DSHAPE_ASYMMETRIC_NAKED $M3
run error "MUT_HANDOFF_RELAXED (slot given back and claimed)" --disable-ipr -- -DSLOT_HANDOFF -DMUT_HANDOFF_RELAXED $M3
run error "MUT_MARK_AFTER_ANNOUNCE (slot not walked)"         -- -DSLOT_HANDOFF -DMUT_MARK_AFTER_ANNOUNCE $M3
echo "-- the two behaviours the model changed in the source (F3, F4) --"
run error "MUT_ENTER_RELAXED, 2 reads (F3, before)"          -- -DNREADS=2 -DMUT_ENTER_RELAXED $M3
run ok    "MUT_ENTER_RELAXED, 1 read: the hole needs back-to-back reads" -- -DMUT_ENTER_RELAXED $M3
run ok    "MUT_WAIT_FOR_EVEN, 2 reads (the pass-side way out, not taken)" --check-liveness -- -DNREADS=2 -DMUT_WAIT_FOR_EVEN $M3
run error "MUT_OVERFLOW_NO_FENCE (F4, before)"               -- -DOVERFLOW_READER -DMUT_OVERFLOW_NO_FENCE $M3

M4=motif_offset.c
echo "== handshake 4: motif readers <-> rewrites of the offset slot ($M4) =="
run ok    "source, another motif"                            --check-liveness -- $M4
run ok    "source, the same motif (ABA)"                     --check-liveness -- -DTARGET_SAME_MOTIF $M4
run ok    "source, first constant"                           --check-liveness -- -DTARGET_FIRST_VALUE $M4
run ok    "source, second constant"                          --check-liveness -- -DTARGET_SECOND_VALUE $M4
run ok    "source, 3 reads"                                  --check-liveness -- -DNREADS=3 $M4
run ok    "source, 2 readers x 2 reads"                      --check-liveness -- -DNREADERS=2 -DNREADS=2 $M4
run ok    "source, 3 readers"                                --check-liveness -- -DNREADERS=3 $M4
run ok    "source, two passes (ABA through a constant)"      --check-liveness -- -DTWO_PASSES $M4
run ok    "source, two passes, 2 readers"                    --check-liveness -- -DTWO_PASSES -DNREADERS=2 $M4
echo "-- mutations: each must be refused --"
# On a constant target: towards a motif, the pass's first wait covers them too.
run error "MUT_SLOT_LOAD_RELAXED (the re-check needs acquire)" -- -DMUT_SLOT_LOAD_RELAXED -DTARGET_SECOND_VALUE $M4
run error "MUT_SLOT_STORE_RELAXED (the pass's store must be release)" -- -DMUT_SLOT_STORE_RELAXED -DTARGET_SECOND_VALUE $M4
run error "MUT_SLOT_LOAD_RELAXED, two passes"                -- -DMUT_SLOT_LOAD_RELAXED -DTWO_PASSES $M4
run error "MUT_CAS_BEFORE_SLOT (algo_pattern.md section 6: the slot first)" -- -DMUT_CAS_BEFORE_SLOT $M4
run error "MUT_NO_MOTIF_WAIT (two passes: the motif pass waits first)" -- -DTWO_PASSES -DMUT_NO_MOTIF_WAIT $M4
run error "MUT_NO_GRACE (calibration)"                       -- -DMUT_NO_GRACE $M4
echo "-- the behaviours the model changed in the source (F5) --"
run ok    "MUT_NO_RECHECK, another motif: the wait covers it" -- -DMUT_NO_RECHECK $M4
run error "MUT_NO_RECHECK, first constant (F5, before)"      -- -DMUT_NO_RECHECK -DTARGET_FIRST_VALUE $M4
run error "MUT_NO_RECHECK, second constant (F5, before)"     -- -DMUT_NO_RECHECK -DTARGET_SECOND_VALUE $M4
run ok    "MUT_NO_RECHECK, the same motif: harmless"         -- -DMUT_NO_RECHECK -DTARGET_SAME_MOTIF $M4
run error "MUT_SLOT_STORE_PLAIN, first constant (F5, before: reset())" -- -DMUT_SLOT_STORE_PLAIN -DTARGET_FIRST_VALUE $M4
run error "MUT_SLOT_STORE_PLAIN, second constant (F5, before: set_from_array())" -- -DMUT_SLOT_STORE_PLAIN -DTARGET_SECOND_VALUE $M4

M5=queue_handback.c

echo "== the pass's hand-back <-> candidate marking ($M5) =="
run ok    "source: the flag handed back (1 -> 2 -> 0/3)"        --check-liveness -- $M5
run ok    "source, W2 too (exclusion)"                          --check-liveness -- -DWITH_W2 $M5
echo "-- mutations: each must be refused --"
run error "MUT_OLD_HANDBACK (F6, before: unmark, then reset)"   -- -DMUT_OLD_HANDBACK $M5
run error "MUT_HANDBACK_AFTER_UNMARK (the window is back)"      -- -DMUT_HANDBACK_AFTER_UNMARK $M5
run error "MUT_WRITER_IGNORES_2 (nobody notes the write)"       -- -DMUT_WRITER_IGNORES_2 $M5
echo "-- two passes: the order of the hand-back (mark first, then flag) --"
run ok    "source, two passes (W's pass B after its push)"      --check-liveness -- -DTWO_PASSES $M5
run ok    "MUT_RELEASE_BEFORE_UNMARK, one pass: no claim to erase" -- -DMUT_RELEASE_BEFORE_UNMARK $M5
run error "MUT_RELEASE_BEFORE_UNMARK, two passes (B's claim erased)" -- -DTWO_PASSES -DMUT_RELEASE_BEFORE_UNMARK $M5

M6=range_edges.c

echo "== fill_range_mt's queueing filter: two ends of one chunk ($M6) =="
run ok    "source: a look, then fence and second look on a no"  -- $M6
echo "-- mutations: each must be refused --"
run error "MUT_ONE_LOOK (F7, before: store buffering)"          -- -DMUT_ONE_LOOK $M6
run error "MUT_FENCE_ONE_SIDE (both sides need the fence)"      -- -DMUT_FENCE_ONE_SIDE $M6
run error "MUT_RECHECK_NO_FENCE (the second look alone)"        -- -DMUT_RECHECK_NO_FENCE $M6

# The optimistic reads (chunk_config::optimistic_reads). Every case names its memory model:
# the dependency shape is the hardware's argument, so the verdict differs between models and the
# command line's model (EXTRA) is not applied here. Verdicts as found (2026-11-25, GenMC 0.20):
# correct under ARMv8 and TSO (the two targets), NOT under IMM nor RC11.
M7=optimistic_read.c
SAVED_EXTRA=("${EXTRA[@]}")
EXTRA=()
echo "== handshake 7: optimistic readers <-> buffer reclamation ($M7) =="
for model in --arm8 --tso; do
run ok    "source $model, 1 element (retry_after)"               --check-liveness $model -- $M7
run ok    "source $model, a block of 2 (fold + retry)"           --check-liveness $model -- -DNELEMS=2 $M7
run ok    "source $model, 2 readers x 2 reads"                   --check-liveness $model -- -DNREADERS=2 -DNREADS=2 $M7
run ok    "source $model, block of 2, 2 readers"                 --check-liveness $model -- -DNELEMS=2 -DNREADERS=2 $M7
run ok    "source $model, reused by another thread"              --check-liveness $model -- -DNELEMS=2 -DRECYCLER_THREAD $M7
run ok    "source $model, other thread, 2 readers x 2 reads"     --check-liveness $model -- -DRECYCLER_THREAD -DNREADERS=2 -DNREADS=2 $M7
done
echo "-- element_at's entry by dependency (ReadSection(DepEntry), chunk_config::optimistic_dep_entry) --"
for model in --arm8 --tso; do
run ok    "ENTRY_DEP $model"                                     --check-liveness $model -- -DENTRY_DEP $M7
run ok    "ENTRY_DEP $model, 2 readers x 2 reads"                --check-liveness $model -- -DENTRY_DEP -DNREADERS=2 -DNREADS=2 $M7
run ok    "ENTRY_DEP $model, other thread, 2 reads"              --check-liveness $model -- -DENTRY_DEP -DRECYCLER_THREAD -DNREADS=2 $M7
done
run error "MUT_ENTRY_NO_DEP --arm8 (values relaxed, no dependency)" --arm8 -- -DENTRY_DEP -DMUT_ENTRY_NO_DEP $M7
run ok    "MUT_ENTRY_NO_DEP --tso (load order kept on x86)"      --tso -- -DENTRY_DEP -DMUT_ENTRY_NO_DEP $M7
echo "-- mutations: each must be refused --"
for model in --arm8 --tso; do
run error "MUT_NO_RECHECK $model (no re-check)"     $model -- -DMUT_NO_RECHECK $M7
run error "MUT_BUMP_AFTER_RELEASE $model (recycle, then bump)"   $model -- -DMUT_BUMP_AFTER_RELEASE $M7
done
run error "MUT_RECHECK_UNORDERED --arm8 (no dependency, no fence)" --arm8 -- -DMUT_RECHECK_UNORDERED $M7
run error "MUT_ENTER_RELAXED --arm8 (entry load not acquire)"    --arm8 -- -DMUT_ENTER_RELAXED $M7
run error "MUT_FOLD_FIRST_ONLY --arm8 (block: element 0 only)"   --arm8 -- -DNELEMS=2 -DMUT_FOLD_FIRST_ONLY $M7
echo "-- TSO keeps load order: the ordering mutations are harmless on x86 --"
run ok    "MUT_RECHECK_UNORDERED --tso"                          --tso -- -DMUT_RECHECK_UNORDERED $M7
run ok    "MUT_ENTER_RELAXED --tso"                              --tso -- -DMUT_ENTER_RELAXED $M7
echo "-- x86's block reads (read_reclaim::fold_block false): an acquire fence before the re-check --"
run ok    "SHAPE_FENCE --tso (block of 2)"                       --tso -- -DSHAPE_FENCE -DNELEMS=2 $M7
run ok    "SHAPE_FENCE --tso, the block reused by another thread" --tso -- -DSHAPE_FENCE -DNELEMS=2 -DRECYCLER_THREAD $M7
echo "-- the limits: not a C11 (RC11) nor an IMM guarantee --"
run error "source --rc11 (a dependency orders nothing in C11)"   --rc11 -- -DNELEMS=2 $M7
run error "source --imm (nor in IMM, pass fence or not)"         --imm -- -DNELEMS=2 -DPASS_RELEASE_FENCE $M7
run error "SHAPE_FENCE --rc11 (reader fence alone: no writer fence)" --rc11 -- -DSHAPE_FENCE -DNELEMS=2 $M7
run ok    "SHAPE_FENCE + PASS_RELEASE_FENCE --rc11 (the C11 seqlock)" --rc11 -- -DSHAPE_FENCE -DPASS_RELEASE_FENCE -DNELEMS=2 $M7
run ok    "SHAPE_FENCE + PASS_RELEASE_FENCE --imm"               --imm -- -DSHAPE_FENCE -DPASS_RELEASE_FENCE -DNELEMS=2 $M7
run error "  ... but reused by another thread --rc11 (its stores need a release too)" --rc11 -- -DSHAPE_FENCE -DPASS_RELEASE_FENCE -DRECYCLER_THREAD -DNELEMS=2 $M7

M=rank_bound.c
run ok    "the rank bound read after the barrier --rc11"      --rc11 -- $M
run ok    "the rank bound read after the barrier --imm"       --imm -- $M
run error "MUT_BOUND_BEFORE_BARRIER"                          --rc11 -- -DMUT_BOUND_BEFORE_BARRIER $M
run error "MUT_NO_FENCE_COMPRESSOR (rank bound)"              --rc11 -- -DMUT_NO_FENCE_COMPRESSOR $M
EXTRA=("${SAVED_EXTRA[@]}")

M8=device_claim.c
echo "== device: the claim, its relaxed publication, Writer::write, the fallbacks ($M8) =="
# Case 1: assign() threads on one compressed chunk.
run ok    "2 assign, arena 1, unbounded wait"                 --check-liveness -- -DNO_SPAN $M8
run ok    "3 assign, arena 1, unbounded wait"                 --check-liveness -- -DNO_SPAN -DNASSIGN=3 $M8
run ok    "2 assign, arena 0 (every write appended)"          -- -DNO_SPAN -DARENA=0 $M8
run ok    "2 assign, zeroed constant"                         --check-liveness -- -DNO_SPAN -DZEROED $M8
# Case 2: assign() against a Writer::write of part of the same chunk.
run ok    "1 assign + span, arena 1"                          --check-liveness -- -DNASSIGN=1 $M8
run ok    "2 assign + span, arena 1 (the CAS loser parks)"    --check-liveness -- $M8
run ok    "2 assign + span, arena 2"                          --check-liveness -- -DARENA=2 $M8
run ok    "2 assign + span, arena 0 (fail() and appends)"     -- -DARENA=0 $M8
run ok    "2 assign + span, zeroed constant"                  --check-liveness -- -DZEROED $M8
# Case 3: the fallbacks -- a wait given up, the append-buffer full, a constant after an append.
run ok    "2 assign + span, wait given up at once"            -- -DSPIN_MAX=1 $M8
run ok    "3 assign, wait given up at once"                   -- -DNO_SPAN -DNASSIGN=3 -DSPIN_MAX=1 $M8
run ok    "2 assign, arena 0, append-buffer of 1 (overflow)"  -- -DNO_SPAN -DARENA=0 -DAPPCAP=1 $M8
run ok    "2 assign + span, arena 0, append-buffer of 1"      -- -DARENA=0 -DAPPCAP=1 $M8
run ok    "two writes (value, constant), arena 0"             -- -DNO_SPAN -DTWO_WRITES -DARENA=0 $M8
run ok    "two writes, arena 1, wait given up"                -- -DNO_SPAN -DTWO_WRITES -DSPIN_MAX=1 $M8
run ok    "two writes + span, arena 0"                        -- -DTWO_WRITES -DARENA=0 $M8
run ok    "two writes + span, zeroed, wait given up"          -- -DTWO_WRITES -DZEROED -DSPIN_MAX=1 $M8
# Case 4: a phase of two kernels -- an element written in each (keep_late, the vote after an append).
run ok    "two kernels, arena 0 (failed span then assign, append then the constant)" -- -DNASSIGN=1 -DTWO_KERNELS -DARENA=0 $M8
run ok    "two kernels, arena 1"                              --check-liveness -- -DNASSIGN=1 -DTWO_KERNELS $M8
run ok    "two kernels, arena 1, wait given up"               -- -DNASSIGN=1 -DTWO_KERNELS -DSPIN_MAX=1 $M8
run ok    "two kernels, zeroed constant, arena 0"             -- -DNASSIGN=1 -DTWO_KERNELS -DZEROED -DARENA=0 $M8
echo "-- mutations: each must be refused --"
run error "MUT_CLAIM_LOSS_AS_WIN (two publications)"          -- -DNO_SPAN -DARENA=2 -DMUT_CLAIM_LOSS_AS_WIN $M8
run error "MUT_SPAN_IGNORES_BUSY (claimed after the CAS)"     -- -DNASSIGN=1 -DMUT_SPAN_IGNORES_BUSY $M8
run error "MUT_NO_PARK (the CAS loser's buffer dropped)"      -- -DNASSIGN=1 -DARENA=2 -DMUT_NO_PARK $M8
run error "MUT_NO_WRITTEN_BIT (settle writes over it)"        -- -DNO_SPAN -DMUT_NO_WRITTEN_BIT $M8
run error "MUT_REPLAY_IGNORES_BITS (append replayed last)"    -- -DNO_SPAN -DTWO_WRITES -DSPIN_MAX=1 -DMUT_REPLAY_IGNORES_BITS $M8
run error "MUT_NO_APP_CHECK (the constant after an append)"   -- -DNO_SPAN -DTWO_WRITES -DARENA=0 -DMUT_NO_APP_CHECK $M8
run error "MUT_OVERFLOW_THROWS_EARLY (throw before replaying)"     -- -DNO_SPAN -DARENA=0 -DAPPCAP=1 -DMUT_OVERFLOW_THROWS_EARLY $M8
run error "MUT_SPAN_VOTE_IGNORES_APP (the constant voted away)" -- -DNASSIGN=1 -DTWO_KERNELS -DARENA=0 -DMUT_SPAN_VOTE_IGNORES_APP $M8
run error "MUT_NO_KEEP_LATE (the failed span written last)"   -- -DNASSIGN=1 -DTWO_KERNELS -DARENA=0 -DMUT_NO_KEEP_LATE $M8

exit $fail
