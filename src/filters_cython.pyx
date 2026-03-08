# filters_cython.pyx
"""
filters_cython.pyx
==================
Cython implementations of three classical image-processing filters.

Cython transpiles this file to C, which is then compiled to a native
shared library (``.so`` / ``.pyd``).  The resulting extension module runs
at near-C speed while remaining callable from Python with the same
interface as ``filters_numpy.py``.

Key Cython optimisations applied
---------------------------------
``# cython: boundscheck=False``
    Disables Python-level index bounds checking inside inner loops;
    the caller is responsible for passing arrays of the expected shape.
``# cython: wraparound=False``
    Disables negative-index (wrap-around) support, allowing LLVM/GCC to
    generate tighter assembly for array accesses.
``# cython: cdivision=True``
    Skips the Python ZeroDivisionError check on integer divisions,
    matching standard C division semantics.
``cdef np.ndarray[double, ndim=2]``
    Typed memoryviews replace generic Python objects so NumPy array
    indexing compiles to direct pointer arithmetic.
``from libc.math cimport sqrt``
    Calls the C standard-library ``sqrt`` directly, bypassing the Python
    math module's attribute lookup and boxing overhead.
``nogil`` (on ``_insertion_sort``)
    Releases the Global Interpreter Lock inside the C-level sort helper,
    enabling future multi-threaded use with ``prange``.

Filters
-------
gaussian_filter_cython
    Hardcoded 3 x 3 Gaussian kernel; inner loop compiled to C.
sobel_filter_cython
    Hardcoded Kx / Ky kernels; gradient magnitude via C ``sqrt``.
median_filter_cython
    C-array neighbourhood; C-level insertion sort (optimal for k² ≤ 81).

Build
-----
Compile from the project root with::

    python setup.py build_ext --inplace

Then import normally::

    from filters_cython import gaussian_filter_cython

Author  : Diego
Course  : High Performance Computing
Program : Data Engineering — 7th Quadrimester
School  : Universidad Politecnica de Yucatan (UPY)
Date    : March 2026
"""

# ---------------------------------------------------------------------------
# Compiler directives  (must appear before any other statements)
# ---------------------------------------------------------------------------
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport numpy as np
from libc.math cimport sqrt

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

#: C-level type for double-precision 2-D NumPy arrays.
ctypedef np.float64_t DTYPE_t

# ---------------------------------------------------------------------------
# Pixel-value bounds  (8-bit grayscale)
# ---------------------------------------------------------------------------

cdef double PIXEL_MIN = 0.0
cdef double PIXEL_MAX = 255.0

# ---------------------------------------------------------------------------
# Kernel geometry
# ---------------------------------------------------------------------------

cdef int KERNEL_SIZE = 3   # Side-length of all default 3 x 3 kernels.
cdef int KERNEL_PAD  = 1   # Half-size = KERNEL_SIZE // 2.

# ===========================================================================
# Private C helpers
# ===========================================================================

cdef inline double _clamp(double value) nogil:
    """Saturate *value* to the valid 8-bit grayscale range [0.0, 255.0].

    Declared ``inline`` so the compiler can substitute the body at every call
    site, eliminating function-call overhead in the inner loops.

    Args:
        value: Raw double that may be outside [0, 255] after convolution.

    Returns:
        The value saturated to [0.0, 255.0].
    """
    if value < PIXEL_MIN:
        return PIXEL_MIN
    if value > PIXEL_MAX:
        return PIXEL_MAX
    return value


cdef void _insertion_sort(double* arr, int n) nogil:
    """Sort a small C array of *n* doubles in ascending order in place.

    Insertion sort is optimal for small, fixed-size inputs (k² = 9 for a
    3 x 3 kernel) because it has minimal overhead and benefits from the
    near-sorted state of neighbouring windows in natural images.

    Declared with ``nogil`` so it can be called from a future parallel
    ``prange`` loop without holding the Python GIL.

    Args:
        arr: Pointer to the first element of the C array to sort.
        n:   Number of elements in the array (should be kernel_size²).
    """
    cdef int i, j
    cdef double key

    for i in range(1, n):
        key = arr[i]
        j   = i - 1
        # Shift elements greater than *key* one position to the right.
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j         -= 1
        arr[j + 1] = key


# ===========================================================================
# Gaussian filter
# ===========================================================================

cpdef np.ndarray[DTYPE_t, ndim=2] gaussian_filter_cython(
    np.ndarray[DTYPE_t, ndim=2] image,
):
    """Apply a 3 x 3 Gaussian blur using a Cython-compiled inner loop.

    The kernel weights are stored in a C stack-allocated array, eliminating
    Python attribute lookups inside the loop.  All arithmetic is performed
    on C ``double`` values with typed memoryview accesses.

    Kernel::

        K = (1/16) * [[1, 2, 1],
                      [2, 4, 2],
                      [1, 2, 1]]

    Border pixels are copied from *image* so the output retains the same
    dimensions without zero-padding artefacts.

    Args:
        image: 2-D float64 NumPy array of shape ``(H, W)``.

    Returns:
        2-D float64 NumPy array of the same shape containing the blurred image.
    """
    cdef int H = image.shape[0]
    cdef int W = image.shape[1]
    cdef np.ndarray[DTYPE_t, ndim=2] output = np.zeros((H, W), dtype=np.float64)

    # Hardcode kernel as a C stack array — no Python object overhead.
    cdef double kernel[3][3]
    kernel[0][0] = 1.0 / 16.0;  kernel[0][1] = 2.0 / 16.0;  kernel[0][2] = 1.0 / 16.0
    kernel[1][0] = 2.0 / 16.0;  kernel[1][1] = 4.0 / 16.0;  kernel[1][2] = 2.0 / 16.0
    kernel[2][0] = 1.0 / 16.0;  kernel[2][1] = 2.0 / 16.0;  kernel[2][2] = 1.0 / 16.0

    cdef int    row, col, kr, kc
    cdef double weighted_sum

    for row in range(KERNEL_PAD, H - KERNEL_PAD):
        for col in range(KERNEL_PAD, W - KERNEL_PAD):
            weighted_sum = 0.0
            for kr in range(KERNEL_SIZE):
                for kc in range(KERNEL_SIZE):
                    weighted_sum += (
                        image[row + kr - KERNEL_PAD, col + kc - KERNEL_PAD]
                        * kernel[kr][kc]
                    )
            output[row, col] = _clamp(weighted_sum)

    # Copy border pixels from the original to preserve image dimensions.
    output[0,   :] = image[0,   :]
    output[H-1, :] = image[H-1, :]
    output[:,   0] = image[:,   0]
    output[:, W-1] = image[:, W-1]

    return output


# ===========================================================================
# Sobel filter
# ===========================================================================

cpdef np.ndarray[DTYPE_t, ndim=2] sobel_filter_cython(
    np.ndarray[DTYPE_t, ndim=2] image,
):
    """Apply the Sobel edge-detection operator using a Cython-compiled loop.

    Both Kx and Ky convolutions are accumulated in the same inner loop to
    avoid a second pass over the image.  The gradient magnitude is computed
    with the C standard library ``sqrt``, which has zero Python overhead.

    Kernels::

        Kx = [[-1,  0,  1],     Ky = [[-1, -2, -1],
               [-2,  0,  2],           [ 0,  0,  0],
               [-1,  0,  1]]           [ 1,  2,  1]]

    Border pixels are set to 0 (no reliable gradient at the image boundary).

    Args:
        image: 2-D float64 NumPy array of shape ``(H, W)``.

    Returns:
        2-D float64 NumPy array of the same shape containing the gradient-
        magnitude image, with values clamped to [0, 255].
    """
    cdef int H = image.shape[0]
    cdef int W = image.shape[1]
    cdef np.ndarray[DTYPE_t, ndim=2] output = np.zeros((H, W), dtype=np.float64)

    # Hardcode both Sobel kernels as C stack arrays.
    cdef double kx[3][3]
    kx[0][0] = -1.0;  kx[0][1] =  0.0;  kx[0][2] =  1.0
    kx[1][0] = -2.0;  kx[1][1] =  0.0;  kx[1][2] =  2.0
    kx[2][0] = -1.0;  kx[2][1] =  0.0;  kx[2][2] =  1.0

    cdef double ky[3][3]
    ky[0][0] = -1.0;  ky[0][1] = -2.0;  ky[0][2] = -1.0
    ky[1][0] =  0.0;  ky[1][1] =  0.0;  ky[1][2] =  0.0
    ky[2][0] =  1.0;  ky[2][1] =  2.0;  ky[2][2] =  1.0

    cdef int    row, col, kr, kc
    cdef double gradient_x, gradient_y, pixel_val, magnitude

    for row in range(KERNEL_PAD, H - KERNEL_PAD):
        for col in range(KERNEL_PAD, W - KERNEL_PAD):
            gradient_x = 0.0
            gradient_y = 0.0

            for kr in range(KERNEL_SIZE):
                for kc in range(KERNEL_SIZE):
                    pixel_val   = image[row + kr - KERNEL_PAD, col + kc - KERNEL_PAD]
                    gradient_x += pixel_val * kx[kr][kc]
                    gradient_y += pixel_val * ky[kr][kc]

            # C math.h sqrt — no Python boxing or GIL acquisition.
            magnitude            = sqrt(gradient_x * gradient_x + gradient_y * gradient_y)
            output[row, col]     = _clamp(magnitude)

    # Border pixels remain 0 — no reliable gradient at the image edge.
    return output


# ===========================================================================
# Median filter
# ===========================================================================

cpdef np.ndarray[DTYPE_t, ndim=2] median_filter_cython(
    np.ndarray[DTYPE_t, ndim=2] image,
    int kernel_size = 3,
):
    """Apply a median filter using a Cython-compiled inner loop.

    A fixed-size C stack array holds the ``kernel_size²`` neighbourhood
    values for each pixel.  ``_insertion_sort`` sorts this array in C with
    no Python overhead; the middle element is then the exact median.

    Border pixels within ``kernel_size // 2`` rows/columns of the edge are
    copied from the original to maintain image dimensions.

    Maximum supported kernel size: 9 x 9 (neighbourhood array size = 81).

    Args:
        image:       2-D float64 NumPy array of shape ``(H, W)``.
        kernel_size: Side-length of the square neighbourhood window.
            Must be a positive odd integer ≤ 9.  Default is 3.

    Returns:
        2-D float64 NumPy array of the same shape with impulse noise removed.
    """
    cdef int H   = image.shape[0]
    cdef int W   = image.shape[1]
    cdef int pad = kernel_size // 2
    cdef int n   = kernel_size * kernel_size  # Total elements per neighbourhood.

    cdef np.ndarray[DTYPE_t, ndim=2] output = np.zeros((H, W), dtype=np.float64)

    # Stack-allocated C array — supports up to 9 x 9 kernels (n ≤ 81).
    cdef double neighbourhood[81]
    cdef int    row, col, kr, kc, idx, p

    for row in range(pad, H - pad):
        for col in range(pad, W - pad):
            # Populate the neighbourhood C array.
            idx = 0
            for kr in range(kernel_size):
                for kc in range(kernel_size):
                    neighbourhood[idx] = image[row + kr - pad, col + kc - pad]
                    idx += 1

            # Sort in place with the C-level insertion sort.
            _insertion_sort(neighbourhood, n)

            # Middle element of the sorted array is the exact median.
            output[row, col] = neighbourhood[n // 2]

    # Copy border pixels from the original to preserve image dimensions.
    for col in range(W):
        for p in range(pad):
            output[p,         col] = image[p,         col]
            output[H - 1 - p, col] = image[H - 1 - p, col]

    for row in range(H):
        for p in range(pad):
            output[row,     p      ] = image[row,     p      ]
            output[row, W - 1 - p  ] = image[row, W - 1 - p  ]

    return output
