# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""An oracle's purge takes every reference file the bench writes, nothing else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench_runner import builds  # noqa: E402

# What shrink_bench leaves in an oracle directory: data_<array>_<k>.bin and its
# checksum, arr1_0..arr5_0 included, compressed copies, files of the arrays'
# former tab_* names, and the runner's completeness marker.
REFERENCE = ["data_array_point_5.bin", "data_array_point_5.bin_check_sum", "data_arr1_0_5.bin",
             "data_arr1_0_5.bin_check_sum", "data_array_bool_-1.bin", "data_array_int_3.bin.zst",
             "data_array_int_3.bin.bz2", "data_tab_point_5.bin", "data_tab1_0_5.bin_check_sum"]
# Not the bench's: kept.
OTHER = ["seed1000.txt", "data_notes.txt", "bench_output.log"]


def _oracle(tmp_path, marker=True):
    for name in REFERENCE + OTHER:
        (tmp_path / name).write_text("x")
    if marker:
        (tmp_path / builds.ORACLE_MARKER).write_text("generated\n")
    return tmp_path


def test_oracle_files_are_the_reference_files(tmp_path):
    d = _oracle(tmp_path)
    assert sorted(Path(f).name for f in builds.oracle_files(str(d))) == sorted(REFERENCE)


def test_purge_takes_the_reference_and_the_marker(tmp_path):
    d = _oracle(tmp_path)
    assert builds.purge_oracle(str(d)) == len(REFERENCE) + 1
    assert sorted(p.name for p in d.iterdir()) == sorted(OTHER)


def test_purge_without_a_marker(tmp_path):
    d = _oracle(tmp_path, marker=False)
    assert builds.purge_oracle(str(d)) == len(REFERENCE)
    assert sorted(p.name for p in d.iterdir()) == sorted(OTHER)
