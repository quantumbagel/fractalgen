"""Serial, render-local kernels for the reaction generators."""

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def topple_centered(grid, max_iter):
    """Match row-major in-place sweeps on a square, initially center-only pile."""
    n = grid.shape[0]
    center = n // 2
    grains = grid[center, center]
    if grains < 4 or max_iter <= 0:
        return grid

    # In a sweep, up/left send their new transfers, down/right their old
    # ones. Thus cells on d = y + x are independent and can run together.
    # Reflection across y = x is exact even on even-sized grids. Store only
    # x >= y, indexed by (x - y) // 2, with a one-cell halo on each side.
    height = np.zeros((2 * n + 1, n // 2 + 3), dtype=np.int32)
    sent = np.zeros_like(height)
    height[2 * center + 1, 1] = grains
    for _ in range(max_iter):
        transfers = 0
        for d in range(2 * n - 1):
            row = d + 1
            width = min(d, 2 * n - 2 - d) // 2 + 1
            # Neighbor distances are one smaller and one larger. After
            # halving, one keeps the index and the other shifts by +/-1.
            shift = 2 * (d % 2) - 1
            for i in range(1, width + 1):
                value = (
                    height[row, i]
                    + sent[row - 1, i]
                    + sent[row - 1, i + shift]
                    + sent[row + 1, i]
                    + sent[row + 1, i + shift]
                )
                height[row, i] = value & 3
                sent[row, i] = value >> 2
                transfers += value >> 2
            sent[row, 0] = sent[row, 1]  # mirror at x = y; outer halo stays zero
        if transfers == 0:
            break

    # When capped mid-relaxation, down/right have already sent grains
    # back to this cell since its last visit. Include them without toppling.
    for y in range(n):
        for x in range(y, n):
            row = y + x + 1
            i = (x - y) // 2 + 1
            shift = 2 * ((x - y) % 2) - 1
            value = height[row, i] + sent[row + 1, i] + sent[row + 1, i + shift]
            grid[y, x] = grid[x, y] = value
    return grid


@njit(nogil=True, cache=True)
def shade_uniform(stops, t, gain, bg):
    """Fuse Palette.sample's uniform-stop path with mixing, without fastmath."""
    h, w = t.shape
    rgb = np.empty((h, w, 3), dtype=np.float64)
    n = len(stops) - 1
    for y in range(h):
        for x in range(w):
            pos = min(max(t[y, x], 0.0), 1.0) * n
            # Don't convert a NaN tone to an unchecked array index.
            i = min(int(pos), n - 1) if pos > 0.0 else 0
            f = pos - i
            weight = gain[y, x]
            for c in range(3):
                color = stops[i, c] * (1.0 - f) + stops[i + 1, c] * f
                value = color * weight
                if bg is not None:
                    value = bg[c] * (1.0 - weight) + value
                rgb[y, x, c] = min(max(value, 0.0), 1.0)
    return rgb
