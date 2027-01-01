# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""bench_and_test.py and the configurations compile_all.sh builds a few binaries of."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bench_runner.builds import skip_variant_on_config
from bench_runner.settings import CONFIG_ONLY_VARIANTS, DEFAULT_CONFIGS, built_selection

ROOT = Path(__file__).resolve().parents[3]
REGION_END = "cmake-build-omp-gnu-region-end"
AUTOMATIC = "cmake-build-omp-gnu-automatic-phases"


def test_only_the_built_variants_are_looked_for():
    assert REGION_END in DEFAULT_CONFIGS
    assert not skip_variant_on_config("zero_any@256", REGION_END)
    assert not skip_variant_on_config("vector", REGION_END)
    for var in ("zero@256", "zero_or_value@256", "zero_any@1024", "zero_any@dyn", "std_alloc@256", "tbb_zero_any@256"):
        assert skip_variant_on_config(var, REGION_END), var
    assert not skip_variant_on_config("zero@256", "cmake-build-omp-gnu")


@pytest.mark.parametrize("config", sorted(CONFIG_ONLY_VARIANTS))
def test_the_list_is_the_targets_of_compile_all(config):
    script = (ROOT / "scripts" / "compile_all_gnu.sh").read_text()
    assert config in DEFAULT_CONFIGS
    call = re.search(re.escape(config) + r".*?\n((?: +shrink_bench_\S+(?: shrink_bench_\S+)*)\n)", script, re.S)
    built = {t[len("shrink_bench_omp_"):] for t in call.group(1).split()}
    wanted = set()
    for var in CONFIG_ONLY_VARIANTS[config]:
        wanted |= {var.replace("@", "_")} if "@" in var else {var + "_check", var + "_perf"}
    assert built == wanted


def test_built_selection():
    assert built_selection("cmake-build-omp-gnu", None, None) is None
    assert built_selection(REGION_END, None, None) == [("zero_any", "256")]
    assert built_selection(AUTOMATIC, None, None) == [("zero_any", "256"), ("zero_or_value", "256")]
    assert built_selection(AUTOMATIC, ["zero_or_value"], None) == [("zero_or_value", "256")]
    assert built_selection(AUTOMATIC, None, ["dyn"]) == []


def _stress(root, *options):
    env = {k: v for k, v in os.environ.items() if k != "CHUNK_BUILD_ROOT"}
    return subprocess.run([sys.executable, str(ROOT / "python" / "multi_launch_stress.py"), "--build-root", str(root),
                           "--runs", "2", "--max_threads", "2", "--allow-stale-ref", *options],
                          cwd=root, env=env, capture_output=True, text=True, timeout=60)


def test_stress_runs_what_a_partly_built_configuration_has(tmp_path):
    for config, names in ((REGION_END, ["zero_any_256"]), (AUTOMATIC, ["zero_any_256", "zero_or_value_256"])):
        directory = tmp_path / config / "examples" / "shrink_bench"
        directory.mkdir(parents=True)
        for name in [*names, "vector_check"]:
            exe = directory / f"shrink_bench_omp_{name}"
            exe.write_text("#!/bin/sh\nexit 0\n")
            exe.chmod(0o755)
    done = _stress(tmp_path, "--builds", "omp-gnu-region-end,omp-gnu-automatic-phases")
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"{REGION_END}: 1 binary(ies): shrink_bench_omp_zero_any_256" in done.stdout
    assert f"{AUTOMATIC}: 2 binary(ies): shrink_bench_omp_zero_any_256, shrink_bench_omp_zero_or_value_256" in done.stdout
    assert "not found" not in done.stdout
    # A size it has no binary of: refused, as before.
    assert _stress(tmp_path, "--builds", "omp-gnu-region-end", "--size", "dyn").returncode != 0


@pytest.mark.parametrize("config, phases", [(REGION_END, "between"), (AUTOMATIC, "auto")])
def test_the_mode_of_each_configuration(config, phases):
    """An unknown -D is ignored by CMake: a renamed option would build the default mode."""
    script = (ROOT / "scripts" / "compile_all_gnu.sh").read_text()
    options = re.search(re.escape(config) + r"[^\n]*\n([^\n]*)", script).group(1)
    assert f"-DCHUNK_PHASES:STRING={phases} " in options
    assert "set(CHUNK_PHASES " in (ROOT / "chunk" / "CMakeLists.txt").read_text()
