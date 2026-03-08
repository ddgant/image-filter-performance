"""
filters_numpy.py
================
NumPy-vectorised implementations of three classical image-processing filters.

Each filter delegates the heavy arithmetic to NumPy's compiled C/BLAS
routines by replacing explicit Python pixel loops with broadcast array
operations.  The result is a significant speed-up over the pure-Python
baseline while keeping the code readable and close to the mathematical
formulation.

Filters
-------
gaussian_filter
    3 x 3 Gaussian blur implemented via a sliding-window accumulation;
    each of the 9 kernel iterations is a full (H, W) vectorised operation.
sobel_filter
    Gradient-magnitude edge detection using two vectorised convolution passes
    followed by ``np.hypot`` for the per-element Euclidean norm.
median_filter
    Non-linear neighbourhood median using ``np.lib.stride_tricks.sliding_window_view``
    to construct a zero-copy patch tensor, then ``np.median`` over the patch axis.

Typical usage
-------------
Run this module directly to benchmark all three filters::

    python filters_numpy.py [image_path]

Or import individual filters::

    from filters_numpy import gaussian_filter, sobel_filter, median_filter

Author  : Roselyn
Course  : High Performance Computing
Program : Data Engineering — 7th Quadrimester
School  : Universidad Politecnica de Yucatan (UPY)
Date    : March 2026
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from PIL import Image as _PILImage  # noqa: F401

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # I/O helpers
    "load_image_as_array",
    "save_array_as_image",
    # Filters
    "gaussian_filter",
    "sobel_filter",
    "median_filter",
]

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

#: 2-D NumPy array of float64 pixel values used throughout this module.
ImageArray = NDArray[np.float64]

# ---------------------------------------------------------------------------
# Kernel constants
# ---------------------------------------------------------------------------

#: Standard 3 x 3 Gaussian kernel (normalized float weights).
GAUSSIAN_KERNEL: ImageArray = np.array(
    [[1, 2, 1],
     [2, 4, 2],
     [1, 2, 1]],
    dtype=np.float64,
) / 16.0  # Divide once at import time; reused across all filter calls.

#: Sobel kernel for the horizontal image gradient (Gx direction).
SOBEL_KERNEL_X: ImageArray = np.array(
    [[-1,  0,  1],
     [-2,  0,  2],
     [-1,  0,  1]],
    dtype=np.float64,
)

#: Sobel kernel for the vertical image gradient (Gy direction).
SOBEL_KERNEL_Y: ImageArray = np.array(
    [[-1, -2, -1],
     [ 0,  0,  0],
     [ 1,  2,  1]],
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Pixel-value bounds  (8-bit grayscale)
# ---------------------------------------------------------------------------

_PIXEL_MIN: float = 0.0
_PIXEL_MAX: float = 255.0

# ---------------------------------------------------------------------------
# Kernel geometry
# ---------------------------------------------------------------------------

_DEFAULT_KERNEL_SIZE: int = 3
_DEFAULT_KERNEL_PAD:  int = _DEFAULT_KERNEL_SIZE // 2  # = 1


# ===========================================================================
# I/O helpers
# ===========================================================================


def load_image_as_array(filepath: str) -> ImageArray:
    """Load an image and return it as a 2-D float64 NumPy array.

    The image is opened with Pillow, converted to 8-bit grayscale
    (mode ``"L"``), and then wrapped in a NumPy array with dtype
    ``float64`` so that filter arithmetic can proceed without overflow.

    Args:
        filepath: Path to the source image (any Pillow-supported format).

    Returns:
        A 2-D NumPy array of shape ``(H, W)`` and dtype ``float64``,
        with values in [0.0, 255.0].

    Raises:
        FileNotFoundError: If *filepath* does not exist.
        OSError: If Pillow cannot decode the file.

    Example:
        >>> image = load_image_as_array("photo.png")
        >>> print(image.shape, image.dtype)
        (512, 512) float64
    """
    from PIL import Image

    img: _PILImage = Image.open(filepath).convert("L")
    return np.array(img, dtype=np.float64)


def save_array_as_image(image: ImageArray, filepath: str) -> None:
    """Clip a float64 array to [0, 255], cast to uint8, and save as an image.

    Args:
        image:    2-D NumPy array of shape ``(H, W)`` with float64 values.
        filepath: Destination path; file format is inferred from the extension.

    Raises:
        ValueError: If *image* is not a 2-D array.
        OSError:    If the file cannot be written.
    """
    from PIL import Image

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2-D array, got shape {image.shape}."
        )

    uint8_image = np.clip(image, _PIXEL_MIN, _PIXEL_MAX).astype(np.uint8)
    Image.fromarray(uint8_image).save(filepath)


# ===========================================================================
# Private helpers
# ===========================================================================


def _vectorised_convolve2d(
    image: ImageArray,
    kernel: ImageArray,
) -> ImageArray:
    """Compute the 2-D convolution of *image* with *kernel* using broadcasting.

    Instead of a single Python loop over all (H * W) pixels, this function
    iterates only over the ``k_h * k_w = 9`` kernel positions.  At each
    position the entire image slice is multiplied by the scalar kernel weight
    — a (H, W) vectorised operation executed entirely in C by NumPy.

    Only "valid" output pixels are accumulated (i.e. those whose full kernel
    neighbourhood lies within the image).  The output array is initialised to
    zero, so border pixels retain the value 0 unless the caller fills them
    in afterwards.

    Args:
        image:  2-D float64 array of shape ``(H, W)``.
        kernel: 2-D float64 kernel array of shape ``(k_h, k_w)``.

    Returns:
        2-D float64 array of shape ``(H, W)`` containing the convolution result.
        Interior pixels hold the weighted sum; border pixels are 0.
    """
    k_h, k_w = kernel.shape
    H,   W   = image.shape
    pad_h:  int = k_h // 2
    pad_w:  int = k_w // 2

    # Allocate the output once; border pixels remain 0.
    output: ImageArray = np.zeros((H, W), dtype=np.float64)

    for kr in range(k_h):
        for kc in range(k_w):
            # Determine the source and destination index ranges for this
            # kernel offset — one NumPy slice per kernel element.
            src_row_start: int = kr
            src_row_end:   int = H - (k_h - 1 - kr)
            src_col_start: int = kc
            src_col_end:   int = W - (k_w - 1 - kc)

            output[pad_h : H - pad_h, pad_w : W - pad_w] += (
                image[src_row_start:src_row_end, src_col_start:src_col_end]
                * kernel[kr, kc]
            )

    return output


# ===========================================================================
# Gaussian filter
# ===========================================================================


def gaussian_filter(image: ImageArray) -> ImageArray:
    """Apply a 3 x 3 Gaussian blur to a grayscale image array.

    The convolution accumulates 9 vectorised multiply-add operations — one
    per kernel element — rather than iterating over every pixel, giving a
    substantial speed-up over the pure-Python baseline.

    The kernel used is::

        K = (1/16) * [[1, 2, 1],
                      [2, 4, 2],
                      [1, 2, 1]]

    Args:
        image: 2-D float64 array of shape ``(H, W)`` with values in [0, 255].

    Returns:
        2-D float64 array of the same shape containing the blurred image.
        Border pixels are 0 (handled upstream by the caller or main script).

    Example:
        >>> img = load_image_as_array("noisy.png")
        >>> blurred = gaussian_filter(img)
        >>> save_array_as_image(blurred, "blurred.png")
    """
    return _vectorised_convolve2d(image, GAUSSIAN_KERNEL)


# ===========================================================================
# Sobel filter
# ===========================================================================


def sobel_filter(image: ImageArray) -> ImageArray:
    """Apply the Sobel edge-detection operator to a grayscale image array.

    Two vectorised convolution passes compute the horizontal gradient Gx and
    the vertical gradient Gy.  ``np.hypot`` then computes the per-element
    Euclidean norm — itself a vectorised C call — to produce the final
    gradient-magnitude image::

        G = sqrt(Gx² + Gy²)

    Args:
        image: 2-D float64 array of shape ``(H, W)`` with values in [0, 255].

    Returns:
        2-D float64 array of the same shape containing the gradient-magnitude
        image, clipped to [0, 255].  Strong edges appear bright; flat regions
        appear dark.
    """
    gradient_x: ImageArray = _vectorised_convolve2d(image, SOBEL_KERNEL_X)
    gradient_y: ImageArray = _vectorised_convolve2d(image, SOBEL_KERNEL_Y)

    # np.hypot(a, b) is equivalent to sqrt(a^2 + b^2) but avoids overflow
    # for large intermediate values and is slightly faster than manual squaring.
    magnitude: ImageArray = np.hypot(gradient_x, gradient_y)
    return np.clip(magnitude, _PIXEL_MIN, _PIXEL_MAX)


# ===========================================================================
# Median filter
# ===========================================================================


def median_filter(
    image: ImageArray,
    kernel_size: int = _DEFAULT_KERNEL_SIZE,
) -> ImageArray:
    """Apply a median filter to remove impulse (salt-and-pepper) noise.

    Uses ``numpy.lib.stride_tricks.sliding_window_view`` to build a
    zero-copy 4-D view of all overlapping ``kernel_size x kernel_size``
    patches (shape ``(H, W, k, k)``), then calls ``np.median`` over the
    flattened patch axis in a single vectorised call.

    No Python loop over individual pixels is required; the entire operation
    is dispatched to NumPy's C back-end.

    Border handling: the image is padded with ``mode="reflect"`` before
    building the windows, so border pixels receive a valid median from
    mirrored edge values rather than being set to zero.

    Args:
        image:       2-D float64 array of shape ``(H, W)`` with values in
            [0, 255].
        kernel_size: Side-length of the square neighbourhood window.
            Must be a positive odd integer.  Default is 3.

    Returns:
        2-D float64 array of the same shape as *image*, with impulse noise
        removed.

    Raises:
        ValueError: If *kernel_size* is even or less than 1.

    Example:
        >>> noisy = load_image_as_array("noisy.png")
        >>> clean = median_filter(noisy, kernel_size=3)
        >>> save_array_as_image(clean, "clean.png")
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be a positive odd integer; received {kernel_size}."
        )

    H, W = image.shape
    pad: int = kernel_size // 2

    # Reflect-pad so border pixels get a full neighbourhood.
    padded: ImageArray = np.pad(image, pad, mode="reflect")

    # sliding_window_view returns a zero-copy view of shape (H, W, k, k).
    windows: ImageArray = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_size, kernel_size)
    )

    # Flatten the k x k patch axis and compute the median in one C call.
    # windows.reshape(H, W, -1) has shape (H, W, k*k).
    return np.median(windows.reshape(H, W, -1), axis=2)


# ===========================================================================
# Benchmark utility
# ===========================================================================


def _run_and_time(
    func,
    *args,
    label: str = "",
    tag: str = "NumPy",
) -> tuple[ImageArray, float]:
    """Execute a filter, measure wall-clock time, and return both.

    Args:
        func:   Filter callable to benchmark.
        *args:  Positional arguments forwarded to *func*.
        label:  Filter name string for the printed output line.
        tag:    Implementation label printed in the prefix.

    Returns:
        ``(result, elapsed_seconds)`` where *result* is the filter output
        and *elapsed_seconds* is the wall-clock duration.
    """
    start: float = time.perf_counter()
    result: ImageArray = func(*args)
    elapsed: float = time.perf_counter() - start
    print(f"  [{tag}]  {label:<12}  {elapsed:.6f} s")
    return result, elapsed


# ===========================================================================
# Entry point
# ===========================================================================


def _main(image_path: str) -> None:
    """Benchmark all three filters on *image_path* and save outputs.

    Args:
        image_path: Path to the input image file.
    """
    print(f"\n[NumPy] Loading image: '{image_path}'")
    image: ImageArray = load_image_as_array(image_path)
    print(f"  Dimensions : {image.shape[1]} x {image.shape[0]} pixels\n")

    print("[NumPy] Running filters...")
    gauss_result,  t_gauss  = _run_and_time(
        gaussian_filter, image, label="Gaussian"
    )
    sobel_result,  t_sobel  = _run_and_time(
        sobel_filter, image, label="Sobel"
    )
    median_result, t_median = _run_and_time(
        median_filter, image, label="Median"
    )

    output_paths = {
        "Gaussian": "out_numpy_gaussian.png",
        "Sobel":    "out_numpy_sobel.png",
        "Median":   "out_numpy_median.png",
    }
    save_array_as_image(gauss_result,  output_paths["Gaussian"])
    save_array_as_image(sobel_result,  output_paths["Sobel"])
    save_array_as_image(median_result, output_paths["Median"])

    print("\n[NumPy] Outputs saved:")
    for name, path in output_paths.items():
        print(f"  {name:<10} -> {path}")

    total: float = t_gauss + t_sobel + t_median
    print(f"\n[NumPy] Total elapsed : {total:.6f} s")


if __name__ == "__main__":
    _image_path: str = sys.argv[1] if len(sys.argv) > 1 else "test_image.png"
    _main(_image_path)
