"""Blend two pictures in one pass, without frame-sized temporaries.

Same arithmetic as :func:`fractalgen.blend.blend`, in the same order and without
fastmath, so every value equals the clipped numpy version exactly.
"""

from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit

from . import _pixels, parallel
from .blend import BLEND_MODES, blend

# The position is the kernel's mode number, also in composite() of web/fields.js.
_MODES = (
    "normal",
    "multiply",
    "screen",
    "overlay",
    "soft_light",
    "add",
    "difference",
    "lighten",
    "darken",
)
_UFUNCS = {"lighten": np.maximum, "darken": np.minimum}

# Pixels per kernel call. Also bounds the copies of inputs that need converting.
_STRIP_PIXELS = 131_072
# Channel values whose alpha is computed ahead, few enough for the L1 cache.
_BLOCK = 3 * 1024


@njit(nogil=True, cache=True)
def _clip(x):
    return min(max(x, 0.0), 1.0)


@njit(nogil=True, cache=True)
def _over(base, mixed, alpha):
    return _clip(base * (1.0 - alpha) + mixed * alpha)


@njit(nogil=True, cache=True)
def _blend_block(base, top, alpha, mode, out):
    # One loop per mode: a branch on the mode inside a shared loop stops SIMD.
    n = out.size
    if mode == 0:
        for i in range(n):
            out[i] = _over(base[i], top[i], alpha[i])
    elif mode == 1:
        for i in range(n):
            out[i] = _over(base[i], _clip(base[i]) * top[i], alpha[i])
    elif mode == 2:
        for i in range(n):
            out[i] = _over(
                base[i], 1.0 - (1.0 - _clip(base[i])) * (1.0 - top[i]), alpha[i]
            )
    elif mode == 3:
        for i in range(n):
            a, b = _clip(base[i]), top[i]
            mixed = 2.0 * a * b if a < 0.5 else 1.0 - 2.0 * (1.0 - a) * (1.0 - b)
            out[i] = _over(base[i], mixed, alpha[i])
    elif mode == 4:
        for i in range(n):
            a, b = _clip(base[i]), top[i]
            out[i] = _over(base[i], (1.0 - 2.0 * b) * a * a + 2.0 * b * a, alpha[i])
    elif mode == 5:
        for i in range(n):
            out[i] = _over(base[i], _clip(base[i]) + top[i], alpha[i])
    elif mode == 6:
        for i in range(n):
            out[i] = _over(base[i], abs(_clip(base[i]) - top[i]), alpha[i])
    elif mode == 7:
        for i in range(n):
            out[i] = _over(base[i], max(_clip(base[i]), top[i]), alpha[i])
    else:
        for i in range(n):
            out[i] = _over(base[i], min(_clip(base[i]), top[i]), alpha[i])


@njit(nogil=True, cache=True)
def _composite_kernel(base, top, mask, mix, mode, out):
    """Fill ``out`` from flat, equally long RGB arrays; ``mask`` may be None."""
    alpha = np.full(min(_BLOCK, out.size), mix)
    for start in range(0, out.size, _BLOCK):
        stop = min(start + _BLOCK, out.size)
        if mask is not None:
            for i in range(0, stop - start, 3):
                j = start + i
                luma = 0.2126 * mask[j] + 0.7152 * mask[j + 1] + 0.0722 * mask[j + 2]
                alpha[i] = alpha[i + 1] = alpha[i + 2] = _clip(luma) * mix
        _blend_block(base[start:stop], top[start:stop], alpha, mode, out[start:stop])


def _mode_number(mode: str) -> int | None:
    """The kernel's number for ``mode``, or None if a plugin added or replaced it."""
    fn = BLEND_MODES.get(mode)
    if mode in _UFUNCS:
        builtin = fn is _UFUNCS[mode]
    else:
        builtin = mode in _MODES and getattr(fn, "__module__", None) == blend.__module__
    # A function under two names means one built-in was assigned to another's name.
    unique = list(BLEND_MODES.values()).count(fn) == 1
    return _MODES.index(mode) if builtin and unique else None


def _flat(picture: np.ndarray, rows: slice) -> np.ndarray:
    """Some rows as contiguous float64, copied only if they are not already."""
    flat = np.require(picture[rows], np.float64, "CA").reshape(-1)
    # numba compiles read-only and writable arrays separately. This is a new view,
    # so the caller's array keeps its flag.
    flat.flags.writeable = False
    return flat


def _composite_numpy(
    base: np.ndarray, top: np.ndarray, mode: str, mix: float, mask: np.ndarray | None
) -> np.ndarray:
    """Whole frames, since a plugin's formula need not work pixel by pixel."""
    alpha: np.ndarray | float = mix
    if mask is not None:
        rgb = mask.astype(np.float64, copy=False)
        alpha = (
            np.clip(
                0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2],
                0.0,
                1.0,
            )
            * mix
        )
    # Private copies, in case the formula works in place.
    mixed = blend(np.array(base, np.float64), np.array(top, np.float64), alpha, mode)
    return np.ascontiguousarray(np.clip(mixed, 0.0, 1.0), dtype=np.float64)


def composite(
    base: np.ndarray,
    top: np.ndarray,
    mode: str,
    mix: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """``top`` blended over ``base`` as a new float64 RGB picture, clipped to 0..1.

    ``mix`` is the coverage of ``top``, multiplied by the clipped luminance of the
    RGB picture ``mask`` if there is one. All pictures are finite (H, W, 3) arrays;
    dtypes other than float64 are converted before any arithmetic.
    """
    base, top = np.asarray(base), np.asarray(top)
    mask = None if mask is None else np.asarray(mask)
    if base.ndim != 3 or base.shape[2] != 3:
        raise ValueError(f"base must have shape (H, W, 3), got {base.shape}")
    for name, picture in (("top", top), ("mask", mask)):
        if picture is not None and picture.shape != base.shape:
            raise ValueError(
                f"{name} must have the shape of base, {base.shape}, got {picture.shape}"
            )
    mix = float(mix)
    number = _mode_number(mode)
    if number is None:
        return _composite_numpy(base, top, mode, mix, mask)

    out = np.empty(base.shape, dtype=np.float64)
    if not out.size:
        return out
    # web/fields.py installs the browser's kernel next to the other pixel kernels.
    kernel = getattr(_pixels, "composite", _composite_kernel)
    height, width = base.shape[:2]
    step = max(1, _STRIP_PIXELS // width)
    starts = range(0, height, step)

    def strip(first: int) -> None:
        rows = slice(first, first + step)
        weights = None if mask is None else _flat(mask, rows)
        kernel(
            _flat(base, rows),
            _flat(top, rows),
            weights,
            mix,
            number,
            out[rows].reshape(-1),
        )

    threads = min(parallel.WORKERS, len(starts))
    if threads > 1:
        threads = min(threads, get_num_threads())
    parallel.share(strip, starts, threads)
    return out
