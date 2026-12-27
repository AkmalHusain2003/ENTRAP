import numpy as np
from Cython.Build import cythonize
from Cython.Compiler import Options
from setuptools import find_packages, setup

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
    "entrap/core/kernels.pyx",
    "entrap/core/utils.pyx",
    "entrap/core/memory.pyx",
    "entrap/tda/distance.pyx",
    "entrap/tda/entropy.pyx",
    "entrap/tda/mst.pyx",
    "entrap/tda/dynamic.pyx",
    "entrap/tda/api.pyx",
    "entrap/clustering/hdbscan/core_distance.pyx",
    "entrap/clustering/hdbscan/mutual_reachability.pyx",
    "entrap/clustering/hdbscan/mst.pyx",
    "entrap/clustering/hdbscan/hierarchy.pyx",
    "entrap/clustering/hdbscan/condensed_tree.pyx",
    "entrap/clustering/hdbscan/stability.pyx",
    "entrap/clustering/hdbscan/selection.pyx",
    "entrap/clustering/hdbscan/labeling.pyx",
    "entrap/estimation/intrinsic_dimension.pyx",
    "entrap/estimation/density_equalization.pyx",
    "entrap/pipeline/engine.pyx",
    "entrap/pipeline/results.pyx",
    "entrap/pipeline/tracker.pyx",
    "entrap/estimator.pyx",
]

extensions = cythonize(
    PYX_MODULES,
    build_dir="build/cython",
    compiler_directives=COMPILER_DIRECTIVES,
    include_path=[np.get_include(), "."],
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
    packages=find_packages(include=["entrap", "entrap.*"]),
    ext_modules=extensions,
    exclude_package_data={"": ["*.pyx", "*.pxd", "*.c", "*.cpp"]},
    options={"build_ext": {"parallel": 2}},
    zip_safe=False,
)
