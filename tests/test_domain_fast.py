"""Threaded domain coloring must match the one-thread path bit for bit."""

import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

import fractalgen as fg
from fractalgen import parallel, progress
from fractalgen.generators import domain

W, H = 641, 421  # odd, and enough pixels for several strips

OPTIONS = {
    "contour_lo": 0.55,
    "contour_hi": 0.45,
    "contour_period": 0.6931471805599453,
    "checker_scale": 6.0,
    "checker_lo": 0.88,
    "checker_hi": 0.12,
    "mag_pow": 0.15,
    "mag_scale": 1.35,
    "sat_lo": 0.55,
    "sat_hi": 0.4,
    "sat_mag_scale": 1.0,
}


def color_reference(w):
    """The coloring as first written: one pass, always building the fill mask."""
    o = OPTIONS
    finite = np.isfinite(w)
    w_work = np.where(finite, w, 1.0)
    mag = np.abs(w_work)
    h = (np.angle(w_work) + np.pi) / (2.0 * np.pi)
    logm = np.log(mag + 1e-12)
    ridges = o["contour_lo"] + o["contour_hi"] * (
        0.5 + 0.5 * np.cos(2.0 * np.pi * logm / o["contour_period"])
    )
    checker = o["checker_lo"] + o["checker_hi"] * np.sign(
        np.sin(o["checker_scale"] * w_work.real)
        * np.sin(o["checker_scale"] * w_work.imag)
    )
    b = mag ** o["mag_pow"]
    v = np.clip(ridges * checker * (b / (1.0 + b) * o["mag_scale"]), 0.0, 1.0)
    s = np.clip(
        o["sat_lo"] + o["sat_hi"] * (1.0 - 1.0 / (1.0 + mag * o["sat_mag_scale"])),
        0.35,
        1.0,
    )
    rgb = fg.hsv_to_rgb(h, s, v)
    keys = ("contour_lo", "contour_hi", "checker_lo", "mag_scale", "sat_lo", "sat_hi")
    rgb[~finite | ~np.isfinite(rgb).all(axis=-1)] = domain._infinite_magnitude_rgb(
        **{k: o[k] for k in keys}
    )
    return rgb


class DomainFastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fg.bootstrap()

    def setUp(self):
        # Use real threads on any machine, whatever its core count.
        pool = ThreadPoolExecutor(4)
        self.addCleanup(pool.shutdown)
        for target, name, value in (
            (parallel, "WORKERS", 4),
            (parallel, "_pool", pool),
            (domain, "get_num_threads", lambda: 4),
        ):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        caught = warnings.catch_warnings()
        caught.__enter__()
        self.addCleanup(caught.__exit__, None, None, None)
        warnings.simplefilter("ignore", RuntimeWarning)

    def assertSameBits(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def render(self, *, workers=4, size=(W, H), n_strips=1, view=None, **params):
        ctx = fg.RenderContext(*size, view=view or fg.View(), n_strips=n_strips)
        with (
            patch.object(parallel, "WORKERS", workers),
            patch.object(domain, "_paint_strips", wraps=domain._paint_strips) as fn,
        ):
            rgb = domain.domain_color(ctx, **params)
        return rgb, fn.call_count

    def test_threads_match_one_worker(self):
        views = (
            fg.View(half_width=1.4),
            fg.View(center=0.3 - 0.7j, half_width=0.01, rotation=33.0),
            fg.View(half_width=0.002),  # exp(1/z) overflows here
        )
        for params in (
            {"kind": "rational"},
            {"kind": "sin"},
            {"kind": "exp_inv"},
            {"kind": "poly", "mag_pow": 0.4, "contour_period": 0.3},
            {"expr": "sin(1/z)"},
        ):
            for view in views:
                for n_strips in (1, 7):
                    with self.subTest(params=params, view=view, n_strips=n_strips):
                        kw = {"view": view, "n_strips": n_strips, **params}
                        fast, used = self.render(**kw)
                        serial, unused = self.render(workers=1, **kw)
                        self.assertEqual((used, unused), (1, 0))
                        self.assertSameBits(fast, serial)
                        self.assertTrue(np.isfinite(fast).all())

    def test_color_matches_reference_with_and_without_bad_pixels(self):
        rng = np.random.default_rng(5)
        clean = rng.normal(size=(300, 300)) + 1j * rng.normal(size=(300, 300))
        clean[0, :4] = [0, -0.0, 1e-320, -1e300j]
        dirty = clean.copy()
        dirty[7, :5] = [np.inf, np.nan, complex(1, np.inf), complex(np.nan, 2), -np.inf]
        huge = clean.copy()
        huge[9, 3] = 1.5e308 + 1.5e308j  # finite, but its magnitude is not
        for w in (clean, dirty, huge, dirty[:9], huge[:12]):
            before = w.copy()
            self.assertSameBits(domain._color_domain(w, **OPTIONS), color_reference(w))
            self.assertSameBits(w, before)

    def test_small_frames_stay_on_the_calling_thread(self):
        for size in ((1, 1), (1, 9), (17, 1), (320, 180), (200_000, 1)):
            for kind in ("sin", "exp_inv"):
                rgb, used = self.render(size=size, kind=kind, n_strips=3)
                self.assertEqual(rgb.shape, (size[1], size[0], 3))
                self.assertEqual(used, 0)

    def test_plugins_see_the_whole_plane_once_on_the_calling_thread(self):
        calls = []

        def centered(z):
            calls.append((z.shape, threading.current_thread()))
            return z - z.mean()

        def real(z):
            return np.abs(z)

        def single(z):
            return z.astype(np.complex64)

        for fn, threaded in ((centered, 1), (real, 0), (single, 0)):
            entry = domain.DomainFn("sin", fn)
            # Replacing a built-in must not inherit its tiling.
            with patch.object(domain.DOMAIN, "get", lambda _name, entry=entry: entry):
                fast, used = self.render(kind="sin")
                serial, _ = self.render(workers=1, kind="sin")
            self.assertEqual(used, threaded)
            self.assertSameBits(fast, serial)
        self.assertEqual(calls, [((H, W), threading.current_thread())] * 2)

    def test_errors_and_errstate_reach_the_caller(self):
        with self.assertRaisesRegex(ValueError, "has no params"):
            self.render(kind="sin", expr_params={"a": 1.0})
        seen = []

        def paint(rows):
            seen.append(np.geterr()["over"])
            return np.zeros((rows.stop - rows.start, W, 3))

        with np.errstate(over="raise"):
            domain._paint_strips(fg.RenderContext(W, H), 40, 4, paint)
        self.assertEqual(seen, ["raise"] * 40)
        with np.errstate(over="raise"), self.assertRaises(FloatingPointError):
            self.render(kind="exp_inv", view=fg.View(half_width=0.002))

    def test_busy_pool_cannot_deadlock(self):
        expected, _ = self.render(workers=1, kind="poly")
        release = threading.Event()
        blockers = [parallel._executor().submit(release.wait, 30) for _ in range(4)]
        try:
            rgb, used = self.render(kind="poly")
            self.assertFalse(any(b.done() for b in blockers))
        finally:
            release.set()
        self.assertEqual(used, 1)
        self.assertSameBits(rgb, expected)

    def test_progress_fills_the_current_span(self):
        with progress.tracking() as tracker:
            with progress.span(0.0, 0.5):
                self.render(kind="sin")
                self.assertAlmostEqual(tracker.fraction, 0.5)
            self.assertAlmostEqual(tracker.fraction, 0.5)


if __name__ == "__main__":
    unittest.main()
