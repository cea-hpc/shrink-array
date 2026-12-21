# Copyright 2026 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
"""bench_and_test.py and the configurations compile_all.sh builds a few binaries of."""
import re
from pathlib import Path

from bench_runner.builds import skip_variant_on_config
from bench_runner.settings import CONFIG_ONLY_VARIANTS, DEFAULT_CONFIGS

ROOT = Path(__file__).resolve().parents[3]
REGION_END = "cmake-build-omp-gnu-region-end"


def test_only_the_built_variants_are_looked_for():
    assert REGION_END in DEFAULT_CONFIGS
    assert not skip_variant_on_config("zero_any@256", REGION_END)
    assert not skip_variant_on_config("vector", REGION_END)
    for var in ("zero@256", "zero_or_value@256", "zero_any@1024", "zero_any@dyn", "std_alloc@256", "tbb_zero_any@256"):
        assert skip_variant_on_config(var, REGION_END), var
    assert not skip_variant_on_config("zero@256", "cmake-build-omp-gnu")


def test_the_list_is_the_targets_of_compile_all():
    script = (ROOT / "scripts" / "compile_all_gnu.sh").read_text()
    call = re.search(re.escape(REGION_END) + r".*?\n((?: +shrink_bench_\S+(?: shrink_bench_\S+)*)\n)", script, re.S)
    built = {t[len("shrink_bench_omp_"):] for t in call.group(1).split()}
    wanted = set()
    for var in CONFIG_ONLY_VARIANTS[REGION_END]:
        wanted |= {var.replace("@", "_")} if "@" in var else {var + "_check", var + "_perf"}
    assert built == wanted
