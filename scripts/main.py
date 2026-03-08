"""
main.py
=======
Benchmark runner for the Image Processing Unit 2 assignment.

Project layout expected
-----------------------
::

    EA2_U2/
    ├── src/                  <- filter modules + Cython extension
    │   ├── filters_pure_python.py
    │   ├── filters_numpy.py
    │   ├── filters_cython.pyx
    │   └── setup.py
    ├── scripts/
    │   └── main.py           <- THIS FILE
    ├── assets/
    │   └── test_image.png    <- input image (auto-generated if missing)
    ├── output/               <- all output images (auto-created if missing)
    ├── report/
    ├── requirements.txt
    └── README.md

All paths are resolved relative to this file's location using
``pathlib.Path``, so the script works correctly regardless of the
working directory from which it is invoked.

This script orchestrates the full experiment:

1.  Resolves the project directory layout from ``__file__``.
2.  Loads (or generates) a grayscale test image into ``assets/``.
3.  Runs all three filters (Gaussian, Sobel, Median) using each of the
    three implementations: Pure Python, NumPy, and Cython.
4.  Measures wall-clock execution time for every combination.
5.  Saves all nine filtered output images to ``output/``.
6.  Produces two summary figures in ``output/``:
    - ``comparison_grid.png`` — side-by-side visual comparison.
    - ``timing_chart.png``    — grouped bar chart of execution times.
7.  Prints a formatted performance table to stdout.

Prerequisites
-------------
- ``src/filters_pure_python.py``  — no build step required.
- ``src/filters_numpy.py``        — no build step required.
- ``src/filters_cython`` compiled extension.  Build with::

      cd src
      python setup.py build_ext --inplace

  If the Cython module is not found the script continues without it and
  marks the Cython column as unavailable in the summary table.

Usage
-----
From anywhere on the system::

    python scripts/main.py

With a custom input image::

    python scripts/main.py path/to/image.png

Author  : Diego
Course  : High Performance Computing
Program : Data Engineering — 7th Quadrimester
School  : Universidad Politecnica de Yucatan (UPY)
Date    : March 2026
"""

from __future__ import annotations

import sys
import time
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray
import matplotlib
import matplotlib.pyplot as plt

# Use a non-interactive backend so the script works in headless environments
# (remote servers, CI pipelines) without requiring a display.
matplotlib.use("Agg")

# ===========================================================================
# Project-layout resolution  (all paths derived from __file__)
# ===========================================================================

#: Absolute path of this file: EA2_U2/scripts/main.py
_SCRIPTS_DIR: Path = Path(__file__).resolve().parent

#: Project root: EA2_U2/
_PROJECT_ROOT: Path = _SCRIPTS_DIR.parent

#: Source modules live in EA2_U2/src/
_SRC_DIR: Path = _PROJECT_ROOT / "src"

#: Input images live in EA2_U2/assets/
_ASSETS_DIR: Path = _PROJECT_ROOT / "assets"

#: All output images are written to EA2_U2/output/
_OUTPUT_DIR: Path = _PROJECT_ROOT / "output"

# Make sure the output and assets directories exist before anything else runs.
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Add src/ to sys.path so the filter modules can be imported without
# installing them as a package.
# ---------------------------------------------------------------------------
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ---------------------------------------------------------------------------
# Local imports  (resolved from src/ via the sys.path insertion above)
# ---------------------------------------------------------------------------

from filters_pure_python import (       # noqa: E402
    load_image_as_gray_list,
    save_gray_list_as_image,
    gaussian_filter as gaussian_pure,
    sobel_filter    as sobel_pure,
    median_filter   as median_pure,
)
from filters_numpy import (             # noqa: E402
    load_image_as_array,
    save_array_as_image,
    gaussian_filter as gaussian_numpy,
    sobel_filter    as sobel_numpy,
    median_filter   as median_numpy,
)

# Cython module is optional; the script degrades gracefully if it has not
# been compiled yet.
try:
    from filters_cython import (        # noqa: E402
        gaussian_filter_cython as gaussian_cython,
        sobel_filter_cython    as sobel_cython,
        median_filter_cython   as median_cython,
    )
    CYTHON_AVAILABLE: bool = True
except ImportError:
    CYTHON_AVAILABLE = False
    print(
        "[WARNING] Cython extension not found.\n"
        f"          Build it with:  cd {_SRC_DIR}  &&  python setup.py build_ext --inplace\n"
        "          Cython results will be skipped.\n"
    )

# ===========================================================================
# Constants
# ===========================================================================

#: Default test-image side-length in pixels.
_DEFAULT_IMAGE_SIZE: int = 256

#: Random seed for synthetic test-image generation (ensures reproducibility).
_RNG_SEED: int = 42

#: DPI used when saving visualisation figures.
_FIGURE_DPI: int = 130

# ===========================================================================
# Type aliases
# ===========================================================================

ImageArray = NDArray[np.float64]
PixelGrid  = list[list[int]]

# ===========================================================================
# Data structures
# ===========================================================================


@dataclass
class TimingResult:
    """Execution-time record for one filter / implementation pair.

    Attributes:
        implementation: Human-readable implementation name
            (e.g. ``"Pure Python"``).
        filter_name:    Filter name (``"Gaussian"``, ``"Sobel"``,
            ``"Median"``).
        elapsed:        Wall-clock execution time in seconds.
    """

    implementation: str
    filter_name:    str
    elapsed:        float


@dataclass
class BenchmarkSuite:
    """Collection of TimingResult records for the entire benchmark run.

    Attributes:
        results: All recorded TimingResult instances, in insertion order.
    """

    results: list[TimingResult] = field(default_factory=list)

    def add(self, implementation: str, filter_name: str, elapsed: float) -> None:
        """Append one timing record.

        Args:
            implementation: Implementation label.
            filter_name:    Filter label.
            elapsed:        Wall-clock time in seconds.
        """
        self.results.append(TimingResult(implementation, filter_name, elapsed))

    def get_times(self, implementation: str) -> list[float]:
        """Return filter times for *implementation* in canonical order.

        Args:
            implementation: Implementation label to look up.

        Returns:
            ``[t_gaussian, t_sobel, t_median]`` or an empty list if
            *implementation* has no recorded results.
        """
        canonical_order = ["Gaussian", "Sobel", "Median"]
        times_by_filter: dict[str, float] = {
            r.filter_name: r.elapsed
            for r in self.results
            if r.implementation == implementation
        }
        return [times_by_filter[fn] for fn in canonical_order if fn in times_by_filter]


# ===========================================================================
# Test-image generator
# ===========================================================================


def generate_synthetic_test_image(
    filepath: Path,
    size: int = _DEFAULT_IMAGE_SIZE,
) -> Path:
    """Create and save a synthetic grayscale test image to *filepath*.

    The image combines three distinct features so every filter produces a
    visible, representative result:

    * **Horizontal gradient** — tests gradual intensity transitions.
    * **Solid rectangles** with sharp edges — produces strong Sobel responses.
    * **Salt-and-pepper noise** — gives the Median filter noise to remove.

    Args:
        filepath: Destination path (parent directory must exist).
        size:     Side-length of the square image in pixels.

    Returns:
        *filepath*, allowing the result to be chained directly into an
        image-loading call.
    """
    from PIL import Image

    rng    = np.random.default_rng(_RNG_SEED)
    canvas = np.zeros((size, size), dtype=np.uint8)

    # Horizontal gradient (intensity proportional to column index).
    for col in range(size):
        canvas[:, col] = int(col / size * 200)

    # Solid rectangles with well-defined, sharp edges.
    canvas[40:90,   40:120] = 240
    canvas[100:160, 80:200] = 60
    canvas[180:240, 20:100] = 180

    # Salt-and-pepper noise (≈ 6.7 % of pixels corrupted).
    n_noise:    int     = size * size // 15
    noise_rows: NDArray = rng.integers(0, size, n_noise)
    noise_cols: NDArray = rng.integers(0, size, n_noise)
    midpoint:   int     = n_noise // 2
    canvas[noise_rows[:midpoint], noise_cols[:midpoint]] = 255  # salt
    canvas[noise_rows[midpoint:], noise_cols[midpoint:]] = 0    # pepper

    Image.fromarray(canvas).save(filepath)
    print(f"[INFO] Generated test image : '{filepath}'  ({size} x {size} px)")
    return filepath


# ===========================================================================
# Benchmark utilities
# ===========================================================================


def _run_timed(
    func: Callable,
    *args,
    label: str = "",
    tag:   str = "",
) -> tuple[object, float]:
    """Execute *func*, measure its wall-clock duration, log it, and return both.

    Args:
        func:   Callable to benchmark.
        *args:  Positional arguments forwarded to *func*.
        label:  Filter name for the printed log line.
        tag:    Implementation label for the printed log line.

    Returns:
        ``(result, elapsed_seconds)`` where *result* is the filter output
        and *elapsed_seconds* is the wall-clock duration as a ``float``.
    """
    start:   float = time.perf_counter()
    result         = func(*args)
    elapsed: float = time.perf_counter() - start
    print(f"  [{tag}]  {label:<12}  {elapsed:.6f} s")
    return result, elapsed


def _arr_from_list(grid: PixelGrid) -> ImageArray:
    """Convert a 2-D Python list to a float64 NumPy array.

    Args:
        grid: Row-major 2-D list of integer pixel values.

    Returns:
        2-D ``float64`` NumPy array of the same shape and values.
    """
    return np.array(grid, dtype=np.float64)


def _out(filename: str) -> str:
    """Return the full string path for an output file in ``_OUTPUT_DIR``.

    Centralises all output-path construction so that changing ``_OUTPUT_DIR``
    is the only edit needed to redirect all outputs.

    Args:
        filename: Bare filename (e.g. ``"comparison_grid.png"``).

    Returns:
        Absolute path string inside ``_OUTPUT_DIR``.
    """
    return str(_OUTPUT_DIR / filename)


# ===========================================================================
# Visualisation
# ===========================================================================


def save_comparison_grid(
    original: ImageArray,
    panels:   list[tuple[str, ImageArray]],
    output_path: str,
) -> None:
    """Save a horizontal strip showing the original image and filter outputs.

    Args:
        original:    2-D float64 array of the original grayscale image.
        panels:      List of ``(title, array)`` pairs, one per filter output.
        output_path: Full destination path for the PNG figure.
    """
    n_cols: int = 1 + len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    fig.suptitle("Image Processing — Filter Comparison", fontsize=14, weight="bold")

    axes[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original", fontsize=10)
    axes[0].axis("off")

    for ax, (title, arr) in zip(axes[1:], panels):
        display = np.clip(arr, 0, 255).astype(np.uint8)
        ax.imshow(display, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=_FIGURE_DPI)
    plt.close(fig)
    print(f"[INFO] Saved comparison grid  : '{output_path}'")


def save_timing_bar_chart(
    suite:       BenchmarkSuite,
    output_path: str,
) -> None:
    """Save a grouped bar chart comparing execution times across implementations.

    The y-axis uses a logarithmic scale so short Cython bars remain visible
    next to the much taller Pure Python bars.

    Args:
        suite:       BenchmarkSuite containing all timing records.
        output_path: Full destination path for the PNG figure.
    """
    filter_names:    list[str] = ["Gaussian", "Sobel", "Median"]
    implementations: list[str] = list(dict.fromkeys(
        r.implementation for r in suite.results
    ))  # Preserve insertion order, deduplicate.
    n_impl:    int     = len(implementations)
    x:         NDArray = np.arange(len(filter_names))
    bar_width: float   = 0.22
    palette:   list[str] = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, impl in enumerate(implementations):
        times: list[float] = suite.get_times(impl)
        if not times:
            continue
        offset: float = (i - n_impl / 2 + 0.5) * bar_width
        bars = ax.bar(
            x + offset, times, bar_width,
            label=impl,
            color=palette[i % len(palette)],
        )
        for bar, t in zip(bars, times):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.15,
                f"{t:.4f}s",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_yscale("log")
    ax.set_xlabel("Filter", fontsize=12)
    ax.set_ylabel("Execution Time (seconds, log scale)", fontsize=11)
    ax.set_title(
        "Execution Time Comparison: Pure Python vs NumPy vs Cython",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(filter_names, fontsize=12)
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=_FIGURE_DPI)
    plt.close(fig)
    print(f"[INFO] Saved timing chart     : '{output_path}'")


def _print_performance_table(suite: BenchmarkSuite) -> None:
    """Print a formatted ASCII performance summary table to stdout.

    Args:
        suite: BenchmarkSuite containing all recorded timing results.
    """
    filter_names = ["Gaussian", "Sobel", "Median"]
    sep = "=" * 72

    print(f"\n{sep}")
    print(f"{'PERFORMANCE SUMMARY':^72}")
    print(sep)

    has_cython = CYTHON_AVAILABLE and bool(suite.get_times("Cython"))
    header = (
        f"  {'Filter':<12}"
        f"  {'Pure Python':>14}"
        f"  {'NumPy':>12}"
    )
    if has_cython:
        header += f"  {'Cython':>10}  {'Speedup (Py/Cy)':>16}"
    print(header)
    print("-" * 72)

    py_times: list[float] = suite.get_times("Pure Python")
    np_times: list[float] = suite.get_times("NumPy")
    cy_times: list[float] = suite.get_times("Cython") if has_cython else []

    for i, fname in enumerate(filter_names):
        row = (
            f"  {fname:<12}"
            f"  {py_times[i]:>12.6f} s"
            f"  {np_times[i]:>10.6f} s"
        )
        if has_cython:
            speedup = py_times[i] / cy_times[i] if cy_times[i] > 0 else float("inf")
            row += f"  {cy_times[i]:>8.6f} s  {speedup:>14.1f}x"
        print(row)

    print(sep)


# ===========================================================================
# Entry point
# ===========================================================================


def main(image_path: str | None = None) -> None:
    """Run the complete benchmark experiment.

    Args:
        image_path: Path to the input image.  If ``None`` or the path does
            not exist, a synthetic test image is generated in ``assets/``.
    """
    # ── Resolve input image ──────────────────────────────────────────────────
    default_asset: Path = _ASSETS_DIR / "test_image.png"

    if image_path is not None and Path(image_path).exists():
        resolved_image: Path = Path(image_path).resolve()
    elif default_asset.exists():
        resolved_image = default_asset
    else:
        resolved_image = generate_synthetic_test_image(default_asset)

    print(f"\n[INFO] Project root  : '{_PROJECT_ROOT}'")
    print(f"[INFO] Input image   : '{resolved_image}'")
    print(f"[INFO] Output folder : '{_OUTPUT_DIR}'\n")

    # ── Load image in both formats needed by the two API styles ─────────────
    pixels_list, width, height = load_image_as_gray_list(str(resolved_image))
    image_arr: ImageArray       = load_image_as_array(str(resolved_image))
    print(f"[INFO] Dimensions    : {width} x {height} pixels\n")

    suite:  BenchmarkSuite              = BenchmarkSuite()
    panels: list[tuple[str, ImageArray]] = []

    # ── Pure Python ──────────────────────────────────────────────────────────
    print("--- Pure Python ---")
    pg, tpg = _run_timed(gaussian_pure, pixels_list, width, height,
                         label="Gaussian", tag="Pure Python")
    ps, tps = _run_timed(sobel_pure,    pixels_list, width, height,
                         label="Sobel",    tag="Pure Python")
    pm, tpm = _run_timed(median_pure,   pixels_list, width, height,
                         label="Median",   tag="Pure Python")

    suite.add("Pure Python", "Gaussian", tpg)
    suite.add("Pure Python", "Sobel",    tps)
    suite.add("Pure Python", "Median",   tpm)

    save_gray_list_as_image(pg, _out("out_pure_gaussian.png"))
    save_gray_list_as_image(ps, _out("out_pure_sobel.png"))
    save_gray_list_as_image(pm, _out("out_pure_median.png"))

    panels += [
        ("Pure Python\nGaussian", _arr_from_list(pg)),
        ("Pure Python\nSobel",    _arr_from_list(ps)),
        ("Pure Python\nMedian",   _arr_from_list(pm)),
    ]

    # ── NumPy ────────────────────────────────────────────────────────────────
    print("\n--- NumPy ---")
    ng, tng = _run_timed(gaussian_numpy, image_arr, label="Gaussian", tag="NumPy")
    ns, tns = _run_timed(sobel_numpy,    image_arr, label="Sobel",    tag="NumPy")
    nm, tnm = _run_timed(median_numpy,   image_arr, label="Median",   tag="NumPy")

    suite.add("NumPy", "Gaussian", tng)
    suite.add("NumPy", "Sobel",    tns)
    suite.add("NumPy", "Median",   tnm)

    save_array_as_image(ng, _out("out_numpy_gaussian.png"))
    save_array_as_image(ns, _out("out_numpy_sobel.png"))
    save_array_as_image(nm, _out("out_numpy_median.png"))

    panels += [
        ("NumPy\nGaussian", ng),
        ("NumPy\nSobel",    ns),
        ("NumPy\nMedian",   nm),
    ]

    # ── Cython ───────────────────────────────────────────────────────────────
    if CYTHON_AVAILABLE:
        print("\n--- Cython ---")
        cg, tcg = _run_timed(gaussian_cython, image_arr, label="Gaussian", tag="Cython")
        cs, tcs = _run_timed(sobel_cython,    image_arr, label="Sobel",    tag="Cython")
        cm, tcm = _run_timed(median_cython,   image_arr, label="Median",   tag="Cython")

        suite.add("Cython", "Gaussian", tcg)
        suite.add("Cython", "Sobel",    tcs)
        suite.add("Cython", "Median",   tcm)

        save_array_as_image(cg, _out("out_cython_gaussian.png"))
        save_array_as_image(cs, _out("out_cython_sobel.png"))
        save_array_as_image(cm, _out("out_cython_median.png"))

        panels += [
            ("Cython\nGaussian", cg),
            ("Cython\nSobel",    cs),
            ("Cython\nMedian",   cm),
        ]

    # ── Summary table ────────────────────────────────────────────────────────
    _print_performance_table(suite)

    # ── Visualisation figures ────────────────────────────────────────────────
    # Comparison grid shows only NumPy outputs (representative + clean figure).
    numpy_panels = [(t, a) for t, a in panels if "NumPy" in t]
    save_comparison_grid(image_arr, numpy_panels, _out("comparison_grid.png"))
    save_timing_bar_chart(suite, _out("timing_chart.png"))

    print(f"\n[INFO] All outputs saved to '{_OUTPUT_DIR}'")
    print("[INFO] Done.")


if __name__ == "__main__":
    _image_arg: str | None = sys.argv[1] if len(sys.argv) > 1 else None
    main(_image_arg)
