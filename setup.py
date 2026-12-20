"""Build script for the optional C++ engine (`polygym._core`).

All package metadata lives in pyproject.toml; this file only declares the extension. The extension is optional:
without a C++17 compiler (or with POLYGYM_NO_CPP=1) the package installs as pure Python and
`make_engine(backend="auto")` uses the Python engine.
"""
import glob
import os
import sys

from setuptools import setup

ext_modules = []
cmdclass = {}
if os.environ.get("POLYGYM_NO_CPP", "") != "1":
    try:
        from pybind11.setup_helpers import Pybind11Extension, build_ext
    except ImportError:          # pybind11 missing: pure-Python install
        Pybind11Extension = None
    if Pybind11Extension is not None:
        if sys.platform == "win32":
            flags, link_flags = ["/O2", "/fp:precise", "/W3"], []
        else:
            # Bit-exact float32/float64 maths: no FMA contraction, no fast-math. -pthread: VecEngine's thread pool
            # (std::thread needs libpthread on glibc before 2.34, as in manylinux images).
            flags = ["-O3", "-ffp-contract=off", "-fno-fast-math", "-fvisibility=hidden", "-pthread"]
            link_flags = ["-pthread"]
        ext = Pybind11Extension(
            "polygym._core",
            sorted(glob.glob(os.path.join("cpp", "src", "*.cpp"))),
            include_dirs=[os.path.join("cpp", "src")],
            cxx_std=17,
            extra_compile_args=flags,
            extra_link_args=link_flags,
        )
        # A failed compile leaves a working pure-Python install, except when building release wheels
        # (POLYGYM_REQUIRE_CPP=1), where it must fail loudly.
        ext.optional = os.environ.get("POLYGYM_REQUIRE_CPP", "") != "1"
        ext_modules.append(ext)
        cmdclass["build_ext"] = build_ext

setup(ext_modules=ext_modules, cmdclass=cmdclass)
