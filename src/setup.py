"""
setup.py
========
Build script for the ``filters_cython`` native extension module.

This script uses ``setuptools`` and ``Cython.Build.cythonize`` to
transpile ``filters_cython.pyx`` to C and compile it into a platform-
specific shared library (``.so`` on Linux/macOS, ``.pyd`` on Windows).

Usage
-----
Compile the extension in-place (places the ``.so`` / ``.pyd`` next to
``filters_cython.pyx`` so Python can import it directly)::

    python setup.py build_ext --inplace

The compiled file will be named something like::

    filters_cython.cpython-311-x86_64-linux-gnu.so   (Linux)
    filters_cython.cpython-311-darwin.so              (macOS)
    filters_cython.cp311-win_amd64.pyd                (Windows)

After building, import the module normally::

    from filters_cython import gaussian_filter_cython

Compiler directives
-------------------
The directives below are passed via ``compiler_directives`` rather than
hard-coded in the ``.pyx`` header so they can be overridden here without
editing the source file.  ``annotate=True`` generates an HTML file
(``filters_cython.html``) that highlights which Python interactions remain
in the compiled code (yellow = Python overhead, white = pure C).

Requirements
------------
- Python >= 3.10
- Cython  >= 3.0
- NumPy   >= 1.24
- A C compiler (GCC on Linux/macOS, MSVC or MinGW on Windows)

Author  : Diego
Course  : High Performance Computing
Program : Data Engineering — 7th Quadrimester
School  : Universidad Politecnica de Yucatan (UPY)
Date    : March 2026
"""

from setuptools import setup, find_packages
from Cython.Build import cythonize
import numpy as np

# ---------------------------------------------------------------------------
# Extension source
# ---------------------------------------------------------------------------

_PYX_SOURCE: str = "filters_cython.pyx"

# ---------------------------------------------------------------------------
# Cython compiler directives
# ---------------------------------------------------------------------------
# These match the in-file directives but are declared here so they can be
# changed for debugging without touching the .pyx source.

_COMPILER_DIRECTIVES: dict[str, object] = {
    "language_level": "3",      # Target Python 3 semantics.
    "boundscheck":    False,     # No index bounds checking in inner loops.
    "wraparound":     False,     # No negative-index wrap-around.
    "cdivision":      True,      # Standard C integer division (no ZeroDivisionError check).
    "nonecheck":      False,     # No None-check on typed memoryviews.
    "profile":        False,     # Disable cProfile hooks (set True to profile Cython code).
}

# ---------------------------------------------------------------------------
# setup() call
# ---------------------------------------------------------------------------

setup(
    name="image_filters_cython",
    version="1.0.0",
    description="Cython-compiled image filters for High Performance Computing — UPY Unit 2",
    author="Diego",
    packages=find_packages(),
    ext_modules=cythonize(
        _PYX_SOURCE,
        compiler_directives=_COMPILER_DIRECTIVES,
        annotate=True,          # Generates filters_cython.html annotation report.
    ),
    include_dirs=[np.get_include()],  # Required for NumPy C headers (numpy/arrayobject.h).
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "Cython>=3.0",
    ],
)
