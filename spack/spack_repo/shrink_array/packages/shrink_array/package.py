# Copyright 2026-2027 CEA (www.cea.fr)
# SPDX-License-Identifier: Apache-2.0
from spack_repo.builtin.build_systems.cmake import CMakePackage

from spack.package import *  # the convention of every Spack recipe


def _valid_chunk_size(x):
    """What the library accepts (is_valid_chunk_size): a power of two or a multiple of 64."""
    return x.isdigit() and int(x) > 0 and (int(x) % 64 == 0 or int(x) & (int(x) - 1) == 0)


class ShrinkArray(CMakePackage):
    """Compressed arrays for C++ HPC codes: used like a std::vector, they take
    less memory when large parts of them hold the same value -- zero, or a few
    repeated values. An array is cut into chunks of S elements; a uniform chunk
    keeps no buffer of its own. Arrays of 10^9 elements, written from OpenMP
    threads -- or, with threads=std, from std::threads or TBB.

    Installs one library per variant and chunk size, found with
    find_package(shrink_array): shrink_array::zero_<S>, shrink_array::zero_or_value_<S>,
    shrink_array::zero_any_<S> (static S), shrink_array::<variant>_dyn (runtime S),
    shrink_array::<variant> (the first static size). The names of the versions
    before 0.3.0, find_package(chunk) and chunk::chunk_<variant>_<S>, are still
    provided, deprecated."""

    homepage = "https://github.com/cea-hpc/shrink-array"
    git = "https://github.com/cea-hpc/shrink-array.git"

    maintainers("phil12692")

    license("Apache-2.0")

    # Branches first (Spack's convention): develop (merged into main at each
    # release), main (the last release and what follows), cpp23 (C++23); then
    # the releases, newest first (tags, each with its commit). The repository
    # starts at 0.3.0: the earlier releases are not installable.
    version("develop", branch="develop")
    version("main", branch="main")
    version("cpp23", branch="cpp23")
    version("0.5.0", tag="v0.5.0", commit="28139e83978481e4563cd0e36a83d85b0e36e61f")
    version("0.4.1", tag="v0.4.1", commit="39ada62ace0a2c7c1656a55af2693383fe2676a6")
    version("0.4.0", tag="v0.4.0", commit="799d890b1a09128b9e162de9c251c3f734df8191")
    version("0.3.0", tag="v0.3.0", commit="8a12749107c602549b2f11df6a1010d176381578")

    variant(
        "threads",
        default="openmp",
        values=("openmp", "std", "serial"),
        multi=False,
        description="Threading backend of the libraries (CHUNK_THREADS): openmp; std, "
        "std::jthread workers of the library's own, for programs whose threads are "
        "std::threads or TBB; serial",
    )
    variant(
        "tbb",
        default=False,
        description="With +examples and threads=std: also the TBB bench and the TBB adaptor's "
        "validation (CHUNK_WITH_TBB). The libraries never link TBB: a TBB program includes "
        "chunk/tbb_adaptor.h and links TBB itself",
    )
    variant(
        "sizes",
        default="256,1024",
        values=_valid_chunk_size,
        multi=True,
        description="Static chunk sizes, each a power of two or a multiple of 64: one library "
        "per variant and size (shrink_array::zero_any_256, ...); "
        "the smallest is the one of the bare shrink_array::<variant> targets",
    )
    variant(
        "dyn",
        default=True,
        description="Also a runtime-size library per variant (shrink_array::<variant>_dyn): "
        "adaptive re-chunk",
    )
    variant(
        "fast_alloc",
        default=True,
        description="The fast_allocators slab allocator for the chunk buffers "
        "(off: the standard allocator)",
    )
    variant("stats", default=False, description="Collect compression statistics (CHUNK_STATS)")
    variant(
        "second_value_indexed",
        default=False,
        description="zero_any: second values as 4-byte identifiers "
        "(less memory, about +3% write time)",
    )
    variant(
        "checks",
        default=False,
        description="Runtime invariant checks in an optimised build (CHUNK_CHECK_OPTIM)",
    )
    variant(
        "examples",
        default=False,
        description="Also build the examples, benchmarks and validation harnesses (not installed)",
    )

    depends_on("cxx", type="build")
    # C: the reduced models of formal/, built with the tests only.
    depends_on("c", type="build")
    depends_on("cmake@3.20:", type="build")
    depends_on("tbb", when="+tbb")
    # GCC 12's libstdc++ has no <format>: {fmt}, header-only, in the installed
    # headers too.
    depends_on("fmt@8.1:", when="%gcc@12")
    # shrink_bench compresses its reference data (find_package(BZip2 REQUIRED));
    # with libzstd, much faster (SHRINK_BENCH_ZSTD, found when present).
    depends_on("bzip2", when="+examples")
    depends_on("zstd", when="+examples")
    # The source checks registered as tests (scripts/check_*.py) and the scripts
    # the validation runs.
    # 3.9: str.removesuffix in scripts/check_docs.py (pyproject.toml says the same).
    depends_on("python@3.9:", type="test")
    # threads=openmp: the OpenMP runtime is the compiler's own (libgomp, libomp,
    # libiomp5), found by find_package(OpenMP). No package to depend on: a
    # Clang without libomp fails at configure, with CMake's message.

    # Linux only: membarrier, madvise, mincore, /proc.
    requires("platform=linux", msg="shrink-array relies on Linux system calls and /proc")

    # C++20 on main and develop (GCC 12, for the library alone, and Clang 18 are the oldest tested),
    # C++23 on cpp23 (deducing this: GCC 14; std::expected of libstdc++: Clang 19).
    conflicts("%gcc@:11", msg="shrink-array needs GCC 12 or later")
    conflicts("%gcc@12", when="@:0.5.0", msg="shrink-array 0.5.0 and before need GCC 13 or later")
    conflicts("%gcc@12", when="+examples", msg="the examples need GCC 13 or later (<format>)")
    conflicts("%gcc@:13", when="@cpp23", msg="the cpp23 branch needs GCC 14 or later (C++23)")
    conflicts("%clang@:17", msg="shrink-array needs Clang 18 or later")
    conflicts("%clang@:18", when="@cpp23", msg="the cpp23 branch needs Clang 19 or later (std::expected)")
    conflicts("%nvhpc", when="@cpp23", msg="nvc++ has no C++23")
    conflicts("+tbb", when="~examples", msg="+tbb builds TBB examples only: add +examples")
    conflicts("+tbb", when="threads=openmp", msg="the TBB examples need threads=std")
    conflicts("+tbb", when="threads=serial", msg="the TBB examples need threads=std")

    def cmake_args(self):
        spec = self.spec
        # Spack 1.0 hands over the default of a variant checked by a function as
        # one value, "256,1024".
        sizes = sorted(",".join(spec.variants["sizes"].value).split(","), key=int)
        threads = spec.variants["threads"].value
        args = [
            # CHUNK_OPENMP for every backend; CHUNK_THREADS (which sets it to
            # match) for the std one, below.
            self.define("CHUNK_OPENMP", threads == "openmp"),
            self.define("CHUNK_STATIC_SIZES", ";".join(sizes)),
            self.define("CHUNK_DEFAULT_SIZE", sizes[0]),
            self.define_from_variant("CHUNK_BUILD_DYN", "dyn"),
            self.define("CHUNK_STD_ALLOC", spec.satisfies("~fast_alloc")),
            self.define_from_variant("CHUNK_STATS", "stats"),
            self.define_from_variant("CHUNK_SECOND_VALUE_INDEXED", "second_value_indexed"),
            self.define_from_variant("CHUNK_CHECK_OPTIM", "checks"),
            self.define_from_variant("SHRINK_ARRAY_BUILD_EXAMPLES", "examples"),
            self.define("SHRINK_ARRAY_BUILD_TESTS", self.run_tests),
            # The target is the spec's: Spack's compiler wrapper passes its
            # -march=. Without this the project adds -march=native (-mcpu=native,
            # -tp=host) after it, and the package only runs on the build host's
            # CPU.
            self.define("CHUNK_NATIVE_TUNING", False),
            # The compiler and standard library Spack chose: no libc++ switch,
            # no mold, no Intel libm.
            self.define("CHUNK_USE_LIBCXX", False),
            self.define("CHUNK_USE_MOLD", "OFF"),
            self.define("SHRINK_INTEL_LIBM", False),
            # Nothing from the caller's environment: no --gcc-toolchain= taken
            # from $CHUNK_GCC_TOOLCHAIN_DIR (another libstdc++ than the spec's),
            # no ccache wrapped around Spack's compiler wrapper.
            self.define("CHUNK_GCC_TOOLCHAIN_DIR", ""),
            self.define("CHUNK_USE_CCACHE", "OFF"),
        ]
        if threads == "std":
            args.append(self.define("CHUNK_THREADS", "std"))
        if spec.satisfies("+tbb"):
            args.append(self.define("CHUNK_WITH_TBB", True))
        return args
