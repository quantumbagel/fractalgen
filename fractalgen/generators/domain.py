"""Domain coloring and Pickover popcorn field fractals.

Domain functions w = f(z) are pluggable: ``register_domain(name, fn, defaults=...)``
from Python, or from TOML::

    [domain.blossom]
    w = "(z**5 - a) / (z**2 + 0.5j)"
    params = { a = 1.0 }

then ``params = { kind = "blossom", expr_params = { a = 2.0 } }`` in a recipe. A
one-off ``expr = "..."`` param works too, without registering anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from numba import get_num_threads

from .. import fieldcache, parallel, progress
from ..color import histogram_index, hsv_to_rgb
from ..context import _strip_bounds
from ..expr import compile_expr
from ..loader import section
from ..params import to_complex
from ..registry import Registry
from .base import generator


@dataclass(frozen=True)
class DomainFn:
    name: str
    fn: Callable[..., np.ndarray]
    description: str = ""
    defaults: dict[str, Any] = field(default_factory=dict)


DOMAIN: Registry[DomainFn] = Registry("domain-coloring function")

# Smallest strip worth a thread, and the size from which hsv_to_rgb is compiled.
_MIN_STRIP_PIXELS = 65536


def register_domain(
    name: str,
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    description: str = "",
    defaults: dict[str, Any] | None = None,
    replace: bool = False,
) -> DomainFn:
    """Register ``fn(z, **params) -> w``; ``defaults`` are its tunable params."""
    return DOMAIN.register(name, DomainFn(name, fn, description, dict(defaults or {})), replace=replace)


def _rational(z: np.ndarray) -> np.ndarray:
    return (z**2 - 1.0) / (z**2 + z + 1.0)


def _sin(z: np.ndarray) -> np.ndarray:
    return np.sin(z)


def _exp_inv(z: np.ndarray) -> np.ndarray:
    return np.exp(1.0 / (z + 1e-6))


def _poly(z: np.ndarray) -> np.ndarray:
    return z**5 - z + 0.2


for _name, _fn, _desc in (
    ("rational", _rational, "(z^2-1)/(z^2+z+1)"),
    ("sin", _sin, "sin(z)"),
    ("exp_inv", _exp_inv, "exp(1/z)"),
    ("poly", _poly, "z^5 - z + 0.2"),
):
    register_domain(_name, _fn, description=_desc)


@section("domain")
def _domain_section(name: str, table: dict[str, Any], source: str, replace: bool) -> None:
    t = dict(table)
    expr = str(t.pop("w"))
    defaults = {k: to_complex(v) if isinstance(v, (list, str)) else v for k, v in dict(t.pop("params", None) or {}).items()}
    desc = str(t.pop("description", expr))
    if t:
        raise ValueError(f"unknown domain keys {sorted(t)} (put parameters in `params = {{...}}`)")
    compiled = compile_expr(expr, variables=["z"], params=sorted(defaults))
    register_domain(name, lambda z, **kw: compiled(z, **kw), description=desc, defaults=defaults, replace=replace)


def _eval_domain(
    zr: np.ndarray,
    zi: np.ndarray,
    kind: str,
    expr: str | None,
    expr_params: dict[str, Any],
) -> np.ndarray:
    z = zr + 1j * zi
    if expr:
        fn = compile_expr(expr, variables=["z"], params=sorted(expr_params))
        return fn(z, **expr_params)
    d = DOMAIN.get(kind)
    unknown = set(expr_params) - set(d.defaults)
    if unknown:
        raise ValueError(f"domain function {kind!r} has no params {sorted(unknown)} (has {sorted(d.defaults)})")
    return d.fn(z, **{**d.defaults, **expr_params})


def _infinite_magnitude_rgb(
    *,
    contour_lo: float,
    contour_hi: float,
    checker_lo: float,
    mag_scale: float,
    sat_lo: float,
    sat_hi: float,
) -> np.ndarray:
    """HSV color of |w| → ∞: mid contour, no checker oscillation, phase 0."""
    ridges = contour_lo + 0.5 * contour_hi
    v = float(np.clip(ridges * checker_lo * mag_scale, 0.0, 1.0))
    s = float(np.clip(sat_lo + sat_hi, 0.35, 1.0))
    return hsv_to_rgb(np.array([0.5]), np.array([s]), np.array([v]))[0]


def _color_domain(
    w: np.ndarray,
    *,
    contour_lo: float,
    contour_hi: float,
    contour_period: float,
    checker_scale: float,
    checker_lo: float,
    checker_hi: float,
    mag_pow: float,
    mag_scale: float,
    sat_lo: float,
    sat_hi: float,
    sat_mag_scale: float,
) -> np.ndarray:
    if not np.isfinite(float(contour_period)) or float(contour_period) <= 0.0:
        raise ValueError(f"contour_period must be > 0, got {contour_period!r}")
    finite = np.isfinite(w)
    all_finite = np.all(finite)
    w_work = w if all_finite else np.where(finite, w, 1.0)
    mag = np.abs(w_work)
    phase = np.angle(w_work)
    h = (phase + np.pi) / (2.0 * np.pi)
    logm = np.log(mag + 1e-12)
    ridges = contour_lo + contour_hi * (
        0.5 + 0.5 * np.cos(2.0 * np.pi * logm / contour_period)
    )
    checker = checker_lo + checker_hi * np.sign(
        np.sin(checker_scale * w_work.real) * np.sin(checker_scale * w_work.imag)
    )
    brightness = mag**mag_pow
    v = np.clip(
        ridges * checker * (brightness / (1.0 + brightness) * mag_scale), 0.0, 1.0
    )
    s = np.clip(sat_lo + sat_hi * (1.0 - 1.0 / (1.0 + mag * sat_mag_scale)), 0.35, 1.0)
    rgb = hsv_to_rgb(h, s, v)
    # Finding the bad pixels costs far more than learning there are none.
    if all_finite and np.all(np.isfinite(rgb)):
        return rgb
    fill = (~finite) | ~np.all(np.isfinite(rgb), axis=-1)
    if np.any(fill):
        inf_rgb = _infinite_magnitude_rgb(
            contour_lo=contour_lo,
            contour_hi=contour_hi,
            checker_lo=checker_lo,
            mag_scale=mag_scale,
            sat_lo=sat_lo,
            sat_hi=sat_hi,
        )
        rgb[fill] = inf_rgb
    return rgb


def _paint_strips(
    ctx, strips: int, threads: int, paint: Callable[[slice], np.ndarray]
) -> np.ndarray:
    """Float64 RGB frame from ``paint(rows)``, with the row strips shared by ``threads``.

    ``paint`` must treat every pixel independently.
    """
    bounds = _strip_bounds(ctx.height, strips)
    rgb = np.empty((ctx.height, ctx.width, 3), dtype=np.float64)
    done = progress.units(len(bounds))

    def strip(job: tuple[int, tuple[int, int]]) -> None:
        i, (y0, y1) = job
        rgb[y0:y1] = paint(slice(y0, y1))
        done[i] = 1

    parallel.share(strip, enumerate(bounds), threads)
    return rgb


@generator(
    "domain_color",
    owns_rgb=True,
    choices={"kind": DOMAIN.names},
    category="domain",
    uses_view=True,
    param_docs={
        "kind": "Which built-in function to paint. Ignored when you write your own formula.",
        "expr": "Your own formula in z. Overrides the built-in function.",
        "expr_params": "Values for the names used in your formula.",
        "contour_lo": "Base brightness of the rings.",
        "contour_hi": "How strong the rings are.",
        "contour_period": "Spacing of the rings. Lower packs them tighter.",
        "checker_scale": "How many grid squares to draw.",
        "checker_lo": "Base brightness of the grid.",
        "checker_hi": "How strong the grid squares are.",
        "mag_pow": "How quickly brightness changes with size. Lower is flatter.",
        "mag_scale": "Overall brightness.",
        "sat_lo": "Color strength near the zeros.",
        "sat_hi": "Extra color strength near the poles.",
        "sat_mag_scale": "How quickly the color strengthens toward the poles.",
    },
    ranges={
        "contour_lo": (0.2, 0.9),
        "contour_hi": (0.1, 0.8),
        "contour_period": (0.1, 2.0),
        "checker_scale": (1.0, 20.0),
        "checker_lo": (0.5, 1.0),
        "checker_hi": (0.0, 0.5),
        "mag_pow": (0.05, 0.8),
        "mag_scale": (0.5, 3.0),
        "sat_lo": (0.3, 0.9),
        "sat_hi": (0.1, 0.8),
        "sat_mag_scale": (0.2, 3.0),
    },
)
def domain_color(
    ctx,
    *,
    kind: str = "rational",
    expr: str | None = None,
    expr_params: dict | None = None,
    contour_lo: float = 0.55,
    contour_hi: float = 0.45,
    contour_period: float = 0.6931471805599453,
    checker_scale: float = 6.0,
    checker_lo: float = 0.88,
    checker_hi: float = 0.12,
    mag_pow: float = 0.15,
    mag_scale: float = 1.35,
    sat_lo: float = 0.55,
    sat_hi: float = 0.4,
    sat_mag_scale: float = 1.0,
):
    """A complex function painted as color: hue shows direction and brightness shows size."""
    if not np.isfinite(float(contour_period)) or float(contour_period) <= 0.0:
        raise ValueError(f"contour_period must be > 0, got {contour_period!r}")
    kw = dict(expr_params or {})
    options = {
        "contour_lo": contour_lo,
        "contour_hi": contour_hi,
        "contour_period": contour_period,
        "checker_scale": checker_scale,
        "checker_lo": checker_lo,
        "checker_hi": checker_hi,
        "mag_pow": mag_pow,
        "mag_scale": mag_scale,
        "sat_lo": sat_lo,
        "sat_hi": sat_hi,
        "sat_mag_scale": sat_mag_scale,
    }
    # Whole rows per strip, none below _MIN_STRIP_PIXELS. The browser has one worker.
    fit = ctx.height // -(-_MIN_STRIP_PIXELS // ctx.width)
    threads = min(parallel.WORKERS, fit)
    if threads > 1:
        threads = min(threads, get_num_threads())
    strips = max(ctx.n_strips, fit)

    # Plugins can depend on the entire input plane. Only split the known
    # elementwise functions, and check the function itself in case of replacement.
    if not expr and any(
        DOMAIN.get(kind).fn is fn for fn in (_rational, _sin, _exp_inv, _poly)
    ):

        def tile(x, y):
            return _color_domain(_eval_domain(x, y, kind, expr, kw), **options)

        if threads > 1:
            return _paint_strips(
                ctx,
                strips,
                threads,
                lambda rows: tile(*ctx.view.plane(ctx.width, ctx.height, rows=rows)),
            )
        from dataclasses import replace

        strips = max(ctx.n_strips, (ctx.pixels + 262143) // 262144)
        return replace(ctx, n_strips=strips).plane_strips(tile)
    w = _eval_domain(*ctx.plane(), kind, expr, kw)
    # Coloring is elementwise whatever made w. Other dtypes may not give float64 RGB.
    if (
        threads > 1
        and type(w) is np.ndarray
        and w.dtype == np.complex128
        and w.shape == (ctx.height, ctx.width)
    ):
        return _paint_strips(
            ctx, strips, threads, lambda rows: _color_domain(w[rows], **options)
        )
    return _color_domain(w, **options)


@generator(
    "popcorn",
    category="domain",
    uses_view=True,
    param_docs={
        "steps": "How many times each point is warped. More gives more intricate waves but is slower.",
        "hstep": "Strength of each warp. Too high and it breaks up.",
        "saturation": "Color strength.",
        "val_lo": "Lifts the darkest areas.",
        "val_hi": "How bright the highlights get.",
        "val_gamma": "Lower values brighten the midtones.",
    },
    ranges={
        "steps": (5, 120, 1),
        "hstep": (0.01, 0.2),
        "saturation": (0.2, 1.0),
        "val_lo": (0.0, 0.5),
        "val_hi": (0.3, 1.0),
        "val_gamma": (0.2, 2.0),
    },
)
def popcorn(
    ctx,
    *,
    steps: int = 40,
    hstep: float = 0.05,
    saturation: float = 0.62,
    val_lo: float = 0.18,
    val_hi: float = 0.82,
    val_gamma: float = 0.75,
):
    """Pickover's popcorn: rippling waves warped into each other."""
    from .. import kernels

    def run(a, b):
        return kernels.popcorn_kernel(
            np.ascontiguousarray(a, dtype=np.float64),
            np.ascontiguousarray(b, dtype=np.float64),
            int(steps),
            float(hstep),
            progress.units(a.shape[0]),
        )

    key = fieldcache.ctx_key(ctx, "popcorn", steps=steps, hstep=hstep)
    dx, dy = fieldcache.cached(key, lambda: ctx.plane_strips(run), owned=True)
    ang = (np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi)
    mag = np.sqrt(dx * dx + dy * dy)
    v = histogram_index(np.log1p(mag), np.isfinite(mag))
    v = val_lo + val_hi * np.power(v, val_gamma)
    return hsv_to_rgb(ang, np.full_like(ang, saturation), v)
