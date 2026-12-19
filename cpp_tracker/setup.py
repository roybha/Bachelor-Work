"""
Збірка C++ модуля mytracker:
python setup.py build_ext --inplace
"""

import glob
import sys
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

extra_compile_args = ["/O2"] if sys.platform == "win32" else ["-03"]
sources = sorted(glob.glob("src/*.cpp"))

ext = Pybind11Extension(
    "mytracker",
    sources,
    include_dirs=["include"],
    cxx_std=17,
    extra_compile_args=extra_compile_args,
)

setup(
    name="mytracker",
    version="0.1.0",
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
)