"""
filters_pure_python.py
======================
Pure-Python implementations of three classical image-processing filters.

No external libraries are used in the filter logic — only the Python
standard library (``math``, ``time``).  Pillow is used *solely* for image
I/O and is imported lazily inside the I/O helpers so the filter functions
themselves remain completely dependency-free.

This module serves as the **performance baseline** for comparison against
the NumPy and Cython implementations.

Filters
-------
gaussian_filter
    3 x 3 weighted-average blurring for noise reduction.
sobel_filter
    Gradient-magnitude edge detection (Kx and Ky convolutions).
median_filter
    Non-linear neighbourhood median for impulse-noise removal.

Typical usage
-------------
Run this module directly to benchmark all three filters::

    python filters_pure_python.py [image_path]

Or import the individual filter functions::

    from filters_pure_python import gaussian_filter, sobel_filter, median_filter

Author  : Arturo
Course  : High Performance Computing
Program : Data Engineering — 7th Quadrimester
School  : Universidad Politecnica de Yucatan (UPY)
Date    : March 2026
"""

from __future__ import annotations

import math
import sys
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Avoid a hard runtime dependency on Pillow for the filter logic.
    from PIL import Image as _PILImage  # noqa: F401

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # I/O helpers
    "load_image_as_gray_list",
    "save_gray_list_as_image",
    # Filters
    "gaussian_filter",
    "sobel_filter",
    "median_filter",
]

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

#: 2-D list of integer pixel values in the range [0, 255].
PixelGrid = list[list[int]]

# ---------------------------------------------------------------------------
# Kernel constants
# ---------------------------------------------------------------------------
# All kernels are plain Python lists so this module stays import-free.
# Values follow the standard definitions (Gonzalez & Woods, 2018).

#: Standard 3 x 3 Gaussian smoothing kernel (unnormalized integer weights).
GAUSSIAN_KERNEL: PixelGrid = [
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1],
]

#: Sum of all weights in GAUSSIAN_KERNEL; used as the normalization divisor.
GAUSSIAN_KERNEL_SUM: int = 16

#: Sobel kernel that computes the horizontal image gradient (Gx).
SOBEL_KERNEL_X: PixelGrid = [
    [-1,  0,  1],
    [-2,  0,  2],
    [-1,  0,  1],
]

#: Sobel kernel that computes the vertical image gradient (Gy).
SOBEL_KERNEL_Y: PixelGrid = [
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1],
]

# ---------------------------------------------------------------------------
# Pixel-value bounds  (8-bit grayscale)
# ---------------------------------------------------------------------------

_PIXEL_MIN: int = 0    # Minimum valid grayscale intensity.
_PIXEL_MAX: int = 255  # Maximum valid grayscale intensity (2^8 - 1).

# ---------------------------------------------------------------------------
# Kernel geometry
# ---------------------------------------------------------------------------

_DEFAULT_KERNEL_SIZE: int = 3
_DEFAULT_KERNEL_PAD:  int = _DEFAULT_KERNEL_SIZE // 2  # = 1

# ===========================================================================
# I/O helpers
# ===========================================================================


def load_image_as_gray_list(filepath: str) -> tuple[PixelGrid, int, int]:
    """Load an image file and return it as a 2-D list of grayscale values.

    Opens the image with Pillow, converts it to 8-bit grayscale (mode
    ``"L"``), and unpacks the flat pixel sequence into a row-major nested
    list.

    Args:
        filepath: Path to the source image (any format Pillow can decode,
            e.g. PNG, JPEG, BMP, TIFF).

    Returns:
        A three-element tuple ``(pixels, width, height)``:

        * ``pixels``  — list of *height* rows, each a list of *width*
          integers in [0, 255].
        * ``width``   — image width in pixels.
        * ``height``  — image height in pixels.

    Raises:
        FileNotFoundError: If *filepath* does not exist on disk.
        OSError: If Pillow cannot decode the file.

    Example:
        >>> pixels, w, h = load_image_as_gray_list("photo.jpg")
        >>> print(f"{w}x{h} loaded.  Top-left pixel = {pixels[0][0]}")
        512x512 loaded.  Top-left pixel = 143
    """
    from PIL import Image

    img: _PILImage = Image.open(filepath).convert("L")
    width, height = img.size
    flat: list[int] = list(img.getdata())

    # Reshape flat sequence into a row-major 2-D list.
    pixels_2d: PixelGrid = [
        flat[row * width : (row + 1) * width]
        for row in range(height)
    ]
    return pixels_2d, width, height


def save_gray_list_as_image(pixels_2d: PixelGrid, filepath: str) -> None:
    """Persist a 2-D grayscale pixel grid to an image file.

    Pixel values are clamped to [0, 255] before saving so that any
    out-of-range values produced by filter arithmetic do not cause Pillow
    to raise an error.

    Args:
        pixels_2d: Row-major 2-D list of integer grayscale values.
        filepath:  Destination path.  The file format is inferred from the
            extension (e.g. ``".png"``, ``".jpg"``).

    Raises:
        ValueError: If *pixels_2d* is empty or contains rows of unequal
            length.
        OSError: If the file cannot be written to disk.
    """
    from PIL import Image

    if not pixels_2d or not pixels_2d[0]:
        raise ValueError("pixels_2d must be a non-empty 2-D list.")

    height: int = len(pixels_2d)
    width:  int = len(pixels_2d[0])

    # Flatten and clamp in a single comprehension pass.
    flat: list[int] = [
        max(_PIXEL_MIN, min(_PIXEL_MAX, int(v)))
        for row in pixels_2d
        for v in row
    ]

    img: _PILImage = Image.new("L", (width, height))
    img.putdata(flat)
    img.save(filepath)


# ===========================================================================
# Private helpers
# ===========================================================================


def _clamp_pixel(value: int) -> int:
    """Saturate *value* to the valid 8-bit grayscale range [0, 255].

    Args:
        value: Raw integer that may be outside [0, 255] after convolution.

    Returns:
        The saturated integer in [0, 255].
    """
    return max(_PIXEL_MIN, min(_PIXEL_MAX, value))


def _fill_border(
    source: PixelGrid,
    destination: PixelGrid,
    pad: int,
    width: int,
    height: int,
) -> None:
    """Copy the *pad*-pixel border from *source* into *destination* in place.

    Filters that operate on interior pixels only leave border positions
    uninitialized (zero).  Copying the original border values preserves
    image dimensions and avoids a black frame artefact in the output.

    Args:
        source:      Original pixel grid (read-only).
        destination: Output pixel grid (mutated in place).
        pad:         Number of border pixels to copy on each side; for a
            3 x 3 kernel this is 1.
        width:       Image width in pixels.
        height:      Image height in pixels.
    """
    # Top and bottom rows.
    for col in range(width):
        for p in range(pad):
            destination[p][col]              = source[p][col]
            destination[height - 1 - p][col] = source[height - 1 - p][col]

    # Left and right columns.
    for row in range(height):
        for p in range(pad):
            destination[row][p]              = source[row][p]
            destination[row][width - 1 - p]  = source[row][width - 1 - p]


# ===========================================================================
# Gaussian filter
# ===========================================================================


def gaussian_filter(
    pixels: PixelGrid,
    width: int,
    height: int,
) -> PixelGrid:
    """Apply a 3 x 3 Gaussian blur to a grayscale image.

    Every interior pixel is replaced by the weighted average of its 3 x 3
    neighbourhood, normalised by the kernel sum::

        K = (1/16) * [[1, 2, 1],
                      [2, 4, 2],
                      [1, 2, 1]]

    The weights are derived from Pascal's triangle and approximate a
    2-D Gaussian distribution with sigma ≈ 0.85.  Higher-frequency noise
    (including Gaussian noise) is attenuated because the filter is a
    low-pass operation in the frequency domain.

    Border pixels (the outermost row/column on each side) are copied from
    the original so the output has the same dimensions as the input without
    introducing zero-padding artefacts.

    Complexity: O(H * W * k²) where k = 3 (kernel side-length).

    Args:
        pixels: Row-major 2-D list of 8-bit grayscale values.
        width:  Number of columns  (must equal ``len(pixels[0])``).
        height: Number of rows     (must equal ``len(pixels)``).

    Returns:
        A new PixelGrid of identical dimensions containing the blurred image.

    Example:
        >>> pixels, w, h = load_image_as_gray_list("noisy.png")
        >>> blurred = gaussian_filter(pixels, w, h)
        >>> save_gray_list_as_image(blurred, "blurred.png")
    """
    output: PixelGrid = [[0] * width for _ in range(height)]

    for row in range(_DEFAULT_KERNEL_PAD, height - _DEFAULT_KERNEL_PAD):
        for col in range(_DEFAULT_KERNEL_PAD, width - _DEFAULT_KERNEL_PAD):
            weighted_sum: int = 0

            for kr in range(_DEFAULT_KERNEL_SIZE):
                for kc in range(_DEFAULT_KERNEL_SIZE):
                    # Map kernel position to absolute pixel coordinates.
                    src_row: int = row + kr - _DEFAULT_KERNEL_PAD
                    src_col: int = col + kc - _DEFAULT_KERNEL_PAD
                    weighted_sum += pixels[src_row][src_col] * GAUSSIAN_KERNEL[kr][kc]

            # Integer division keeps the result in the integer domain.
            output[row][col] = _clamp_pixel(weighted_sum // GAUSSIAN_KERNEL_SUM)

    _fill_border(pixels, output, _DEFAULT_KERNEL_PAD, width, height)
    return output


# ===========================================================================
# Sobel filter
# ===========================================================================


def sobel_filter(
    pixels: PixelGrid,
    width: int,
    height: int,
) -> PixelGrid:
    """Apply the Sobel edge-detection operator to a grayscale image.

    Two separate 3 x 3 convolutions are performed — one with the horizontal
    kernel Kx and one with the vertical kernel Ky — and the gradient
    magnitude is computed per pixel::

        Gx = pixels * Kx        (horizontal gradient)
        Gy = pixels * Ky        (vertical gradient)
        G  = sqrt(Gx² + Gy²)   (gradient magnitude)

    Regions with large G values correspond to sharp intensity transitions,
    i.e. edges between objects or background regions.

    Border pixels are set to zero because a full 3 x 3 neighbourhood cannot
    be computed at the image boundary.

    Kernels::

        Kx = [[-1,  0,  1],     Ky = [[-1, -2, -1],
               [-2,  0,  2],           [ 0,  0,  0],
               [-1,  0,  1]]           [ 1,  2,  1]]

    Complexity: O(H * W * k²).

    Args:
        pixels: Row-major 2-D list of 8-bit grayscale values.
        width:  Image width in pixels.
        height: Image height in pixels.

    Returns:
        A new PixelGrid containing the gradient-magnitude image, with each
        value clamped to [0, 255].  Strong edges appear bright (close to
        255); flat regions appear dark (close to 0).
    """
    output: PixelGrid = [[0] * width for _ in range(height)]

    for row in range(_DEFAULT_KERNEL_PAD, height - _DEFAULT_KERNEL_PAD):
        for col in range(_DEFAULT_KERNEL_PAD, width - _DEFAULT_KERNEL_PAD):
            gradient_x: int = 0
            gradient_y: int = 0

            for kr in range(_DEFAULT_KERNEL_SIZE):
                for kc in range(_DEFAULT_KERNEL_SIZE):
                    src_row: int    = row + kr - _DEFAULT_KERNEL_PAD
                    src_col: int    = col + kc - _DEFAULT_KERNEL_PAD
                    pixel_val: int  = pixels[src_row][src_col]

                    gradient_x += pixel_val * SOBEL_KERNEL_X[kr][kc]
                    gradient_y += pixel_val * SOBEL_KERNEL_Y[kr][kc]

            # Euclidean magnitude; math.sqrt is exact for float inputs.
            magnitude: int = int(math.sqrt(gradient_x ** 2 + gradient_y ** 2))
            output[row][col] = _clamp_pixel(magnitude)

    # Border pixels stay 0 — no reliable gradient at the image boundary.
    return output


# ===========================================================================
# Median filter
# ===========================================================================


def median_filter(
    pixels: PixelGrid,
    width: int,
    height: int,
    kernel_size: int = _DEFAULT_KERNEL_SIZE,
) -> PixelGrid:
    """Apply a median filter to remove impulse (salt-and-pepper) noise.

    Each pixel is replaced by the **median** value of its
    ``kernel_size x kernel_size`` neighbourhood.

    Unlike the Gaussian filter, the median is a non-linear operation that is
    insensitive to extreme outliers.  A single bright or dark noise pixel
    in a 3 x 3 window occupies only 1 out of 9 sorted positions and
    therefore does *not* affect the median.  This makes the filter highly
    effective at removing salt-and-pepper noise while preserving edge
    sharpness.

    Border pixels within ``kernel_size // 2`` rows/columns of the edge are
    copied unchanged to maintain image dimensions.

    Complexity: O(H * W * k² * log(k²)), where the log factor comes from
    Python's Timsort applied to the k²-element neighbourhood list.

    Args:
        pixels:      Row-major 2-D list of 8-bit grayscale values.
        width:       Image width in pixels.
        height:      Image height in pixels.
        kernel_size: Side-length of the square neighbourhood window.
            Must be a positive odd integer.  Default is 3.

    Returns:
        A new PixelGrid with impulse noise removed.

    Raises:
        ValueError: If *kernel_size* is even or less than 1.

    Example:
        >>> noisy,  w, h = load_image_as_gray_list("noisy.png")
        >>> cleaned = median_filter(noisy, w, h, kernel_size=3)
        >>> save_gray_list_as_image(cleaned, "clean.png")
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be a positive odd integer; received {kernel_size}."
        )

    pad: int = kernel_size // 2
    output: PixelGrid = [[0] * width for _ in range(height)]

    for row in range(pad, height - pad):
        for col in range(pad, width - pad):
            # Collect all pixel values in the neighbourhood into a flat list.
            neighbourhood: list[int] = [
                pixels[row + kr - pad][col + kc - pad]
                for kr in range(kernel_size)
                for kc in range(kernel_size)
            ]
            # Timsort is O(n log n); for n = 9 this is effectively constant time.
            neighbourhood.sort()
            # Middle element of the sorted list is the median.
            output[row][col] = neighbourhood[len(neighbourhood) // 2]

    _fill_border(pixels, output, pad, width, height)
    return output


# ===========================================================================
# Benchmark utility
# ===========================================================================


def _run_and_time(
    func,
    *args,
    label: str = "",
    tag: str = "Pure Python",
) -> tuple[PixelGrid, float]:
    """Execute a filter, measure its wall-clock duration, and return both.

    Uses ``time.perf_counter`` for sub-millisecond resolution.

    Args:
        func:   Callable to benchmark.
        *args:  Positional arguments forwarded to *func*.
        label:  Filter name string for the printed output line.
        tag:    Implementation label printed in the prefix.

    Returns:
        ``(result, elapsed_seconds)`` where *result* is the filter output
        and *elapsed_seconds* is the wall-clock time as a float.
    """
    start: float = time.perf_counter()
    result: PixelGrid = func(*args)
    elapsed: float = time.perf_counter() - start
    print(f"  [{tag}]  {label:<12}  {elapsed:.6f} s")
    return result, elapsed


# ===========================================================================
# Entry point
# ===========================================================================


def _main(image_path: str) -> None:
    """Benchmark all three filters on *image_path* and save outputs.

    This function is called when the module is run directly from the
    command line.

    Args:
        image_path: Path to the input image file.
    """
    print(f"\n[Pure Python] Loading image: '{image_path}'")
    pixels, width, height = load_image_as_gray_list(image_path)
    print(f"  Dimensions : {width} x {height} pixels\n")

    print("[Pure Python] Running filters...")
    gauss_result,  t_gauss  = _run_and_time(
        gaussian_filter, pixels, width, height, label="Gaussian"
    )
    sobel_result,  t_sobel  = _run_and_time(
        sobel_filter, pixels, width, height, label="Sobel"
    )
    median_result, t_median = _run_and_time(
        median_filter, pixels, width, height, label="Median"
    )

    output_paths = {
        "Gaussian": "out_pure_gaussian.png",
        "Sobel":    "out_pure_sobel.png",
        "Median":   "out_pure_median.png",
    }
    save_gray_list_as_image(gauss_result,  output_paths["Gaussian"])
    save_gray_list_as_image(sobel_result,  output_paths["Sobel"])
    save_gray_list_as_image(median_result, output_paths["Median"])

    print("\n[Pure Python] Outputs saved:")
    for name, path in output_paths.items():
        print(f"  {name:<10} -> {path}")

    total: float = t_gauss + t_sobel + t_median
    print(f"\n[Pure Python] Total elapsed : {total:.6f} s")


if __name__ == "__main__":
    _image_path: str = sys.argv[1] if len(sys.argv) > 1 else "test_image.png"
    _main(_image_path)
