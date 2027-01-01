# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""bench_runner/phases/fuzz.py: the verdict on the two runs' long_val_sum."""
import types

import pytest

from bench_runner.phases import fuzz

LINE = "k : 33 val_sum = 1.5 long_val_sum = {} cv_val_sum = (0,0)"


@pytest.mark.parametrize("seq, omp, verdict", [
    ("7", "7", None),
    ("7", "8", "FUZZ_CHECKSUM"),
    (None, "7", "FUZZ_NO_CHECKSUM"),
    ("7", None, "FUZZ_NO_CHECKSUM"),
])
def test_checksum_verdict(tmp_path, monkeypatch, seq, omp, verdict):
    exe = tmp_path / "bench"
    exe.write_text("#!/bin/bash\n"
                   f"if [ \"$OMP_NUM_THREADS\" = 1 ]; then echo '{LINE.format(seq) if seq else ''}'\n"
                   f"else echo '{LINE.format(omp) if omp else ''}'; fi\n")
    exe.chmod(0o755)
    monkeypatch.setattr(fuzz, "resolve_exe", lambda *a: str(exe))
    monkeypatch.setattr(fuzz, "skip_variant_on_config", lambda *a: False)
    args = types.SimpleNamespace(fuzz_cases=1, fuzz_threads=[2], variants=["zero@256"], configs=["cfg"],
                                 build_root=str(tmp_path), output_dir=str(tmp_path), timeout=30,
                                 timeout_per_thread=0, errors_log=str(tmp_path / "errors.log"))
    errors = []
    assert fuzz.run_fuzz_phase(args, None, errors) == (0 if verdict else 1, 1)
    assert [e.split(":")[0] for e in errors] == ([verdict] if verdict else [])
