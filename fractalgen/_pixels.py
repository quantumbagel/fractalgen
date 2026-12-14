"""Strict, independent pixel transforms. No fastmath or parallel workqueue.

Unlike chaotic orbit kernels, these have no feedback and use only IEEE
arithmetic, so compiled code can be reused across isolated batch workers.
"""

import numpy as np
from numba import njit


@njit(nogil=True, cache=True, boundscheck=True)
def expand(colors, labels):
    h, w = labels.shape
    rgb = np.empty((h, w, 3), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            k = labels[y, x]
            for c in range(3):
                rgb[y, x, c] = colors[k, c]
    return rgb


@njit(nogil=True, cache=True, boundscheck=True)
def shade_basins(colors, brightness, radial, roots, steps):
    h, w = roots.shape
    rgb = np.empty((h, w, 3), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            i = int(steps[y, x])
            value = min(max(brightness[i] * radial[y, x], 0.0), 1.0)
            for c in range(3):
                rgb[y, x, c] = colors[roots[y, x], i, c] * value
    return rgb


@njit(nogil=True, cache=True)
def escape_labels(values, escaped, lo, hi):
    """Bin a large field without another selected vector or intp bincount copy."""
    labels = np.zeros(values.shape, dtype=np.uint16)
    counts = np.zeros(4096, dtype=np.float64)
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            if escaped[y, x]:
                t = (values[y, x] - lo) / (hi - lo)
                i = int(min(max(t, 0.0), 1.0) * 4095) if t > 0 else 0
                labels[y, x] = i + 1
                counts[i] += 1
    return labels, counts


@njit(nogil=True, cache=True)
def quantize(values):
    result = np.empty(values.size, dtype=np.uint8)
    for i in range(values.size):
        value = np.rint(values[i] * 255.0)
        result[i] = min(value, 255.0) if value > 0 else 0
    return result


@njit(nogil=True, cache=True)
def hsv(hue, saturation, value):
    h, w = hue.shape
    rgb = np.empty((h, w, 3), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            u = hue[y, x]
            if not 0.0 <= u < 1.0:
                u = u % 1.0
            u *= 6.0
            i = int(u) if np.isfinite(u) else 4  # NumPy's nonfinite int32 sentinel % 6
            f = u - i
            s = min(max(saturation[y, x], 0.0), 1.0)
            v = min(max(value[y, x], 0.0), 1.0)
            p = v * (1.0 - s)
            q = v * (1.0 - f * s)
            t = v * (1.0 - (1.0 - f) * s)
            if i == 0 or i == 6:
                r, g, b = v, t, p
            elif i == 1:
                r, g, b = q, v, p
            elif i == 2:
                r, g, b = p, v, t
            elif i == 3:
                r, g, b = p, q, v
            elif i == 4:
                r, g, b = t, p, v
            else:
                r, g, b = v, p, q
            rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2] = r, g, b
    return rgb


@njit(nogil=True, cache=True)
def uniform(stops, values):
    n = len(stops) - 1
    out = np.empty((values.size, 3), dtype=np.float64)
    for k in range(values.size):
        pos = min(max(values[k], 0.0), 1.0) * n
        i = min(int(pos), n - 1) if pos > 0 else 0
        f = pos - i
        for c in range(3):
            out[k, c] = stops[i, c] * (1.0 - f) + stops[i + 1, c] * f
    return out
