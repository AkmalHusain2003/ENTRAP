import numpy as np
from Cython.Build import cythonize
from Cython.Compiler import Options
from setuptools import setup

Options.docstrings = False
Options.annotate = False

COMPILER_DIRECTIVES = {
    "language_level": "3",
    "boundscheck": False,
    "wraparound": False,
    "nonecheck": False,
    "cdivision": True,
    "embedsignature": False,
    "initializedcheck": False,
}

PYX_MODULES = [
    "entrap/_core.pyx",
    "entrap/_tda_distance.pyx",
    "entrap/_tda_entropy.pyx",
    "entrap/_tda_mst.pyx",
    "entrap/_tda_dynamic.pyx",
    "entrap/intrinsic_dim.pyx",
    "entrap/tda.pyx",
    "entrap/utils.pyx",
    "entrap/memory.pyx",
    "entrap/tracker.pyx",
    "entrap/dek.pyx",
    "entrap/engine.pyx",
    "entrap/results.pyx",
    "entrap/estimator.pyx",
]

extensions = cythonize(
    PYX_MODULES,
    build_dir="build/cython",
    compiler_directives=COMPILER_DIRECTIVES,
    include_path=[np.get_include()],
    nthreads=0,
)

if __import__("sys").platform == "win32":
    compile_args = ["/O2"]
    link_args = []
else:
    compile_args = ["-O2", "-std=c99", "-fno-math-errno", "-fno-trapping-math"]
    link_args = ["-lm"]

for extension in extensions:
    extension.include_dirs = [np.get_include()]
    extension.extra_compile_args = compile_args
    extension.extra_link_args = link_args

setup(
    ext_modules=extensions,
    exclude_package_data={"": ["*.pyx", "*.pxd", "*.c", "*.cpp"]},
    options={"build_ext": {"parallel": 2}},
    zip_safe=False,
)
