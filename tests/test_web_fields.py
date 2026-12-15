"""Compare the installed browser kernels with native Numba, using Node only in tests."""

import shutil
import sys
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import fractalgen
from fractalgen import _pixels, generators, kernels
from fractalgen.generators import _reaction_kernels
from tools.web_test_bridge import Exports
from tools.web_test_bridge import node_call as run_node
from web import fields

node_call = partial(run_node, "fields")


@unittest.skipUnless(shutil.which("node"), "Node required for JS parity tests")
class WebFieldTests(unittest.TestCase):
    def setUp(self):
        self.web = SimpleNamespace(sandpile_topple=kernels.sandpile_topple)
        self.pixels = SimpleNamespace()
        self.reaction = SimpleNamespace()
        with (
            patch.dict(sys.modules, web_buffers=SimpleNamespace(call=node_call)),
            patch.object(fractalgen, "_pixels", self.pixels),
            patch.object(generators, "_reaction_kernels", self.reaction),
        ):
            fields.install(self.web, Exports())
        self.assertIs(self.web.sandpile_topple, kernels.sandpile_topple)
        self.rng = np.random.default_rng(12345)

    def compare(self, actual, expected, tol=0):
        if isinstance(expected, tuple):
            self.assertIsInstance(actual, tuple)
            for a, b in zip(actual, expected, strict=True):
                self.compare(a, b, tol)
        elif isinstance(expected, np.ndarray):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)
        else:
            self.assertEqual(actual, expected)

    def check_kernel(self, name, *args, tol=0):
        native = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        expected = getattr(kernels, name)(*native)
        result = getattr(self.web, name)(*args)
        self.compare(result, expected, tol)
        # Includes in-place output, ping-pong buffers, progress and input preservation.
        for actual, want in zip(args, native, strict=True):
            self.compare(actual, want, tol)
        return result

    def test_gray_scott(self):
        for field, steps, shape in [
            (False, 0, (3, 5)),
            (False, 7, (6, 9)),
            (True, 6, (7, 4)),
            (True, 1, (1, 5)),
        ]:
            with self.subTest(field=field, steps=steps):
                u, v = self.rng.random((2, *shape))
                u = u[:, ::-1]
                f, k = self.rng.random((2, *shape)) * 0.1 if field else (0.04, 0.065)
                flags = np.zeros(2 * steps + 2, np.uint8)
                out = self.check_kernel(
                    "gray_scott_field_kernel" if field else "gray_scott_kernel",
                    u,
                    v,
                    f,
                    k,
                    steps,
                    0.16,
                    0.08,
                    1.25,
                    flags[::2],
                    tol=1e-14,
                )
                self.assertEqual(out[0] is u, steps % 2 == 0)
                self.assertEqual(out[1] is v, steps % 2 == 0)
                np.testing.assert_array_equal(flags[1::2], 0)

    def test_physarum(self):
        x, y, hd = self.rng.random((3, 58))[:, ::2]
        self.check_kernel(
            "physarum_steps",
            x * 11,
            y * 7,
            hd,
            self.rng.random((11, 7)).T,
            0.66,
            0.37,
            16.5,
            1.2,
            0.7,
            6,
            117,
            np.zeros(6, np.uint8),
            tol=1e-13,
        )
        # Identical agents, equal left/right sensors above forward: force the hash.
        trail = np.zeros((5, 5))
        trail[1, 2] = trail[3, 2] = 2
        self.check_kernel(
            "physarum_steps",
            np.full(32, 2.5),
            np.full(32, 2.5),
            np.zeros(32),
            trail,
            np.pi / 2,
            0.5,
            1.0,
            1.0,
            0.2,
            1,
            1337133713,
            np.zeros(1, np.uint8),
            tol=1e-14,
        )

    def test_poincare(self):
        for h, w, p, q, folds in [
            (18, 24, 7, 3, 20),
            (20, 12, 5, 4, 4),
            (5, 5, 3, 3, 0),
        ]:
            self.check_kernel(
                "poincare_kernel", h, w, p, q, folds, np.zeros(h, np.uint8), tol=1e-11
            )

    def test_scatter_and_deposit(self):
        a, b = np.zeros((2, 5, 12), np.float32)[:, :, ::2]
        self.check_kernel(
            "scatter_add2",
            a,
            b,
            np.array([1, 1, 4, 1]),
            np.array([2, 2, 5, 2], np.int32),
            np.array([1e10, -1e10, 3, 0.125]),
        )
        self.check_kernel(
            "deposit_kernel",
            a,
            b,
            np.array([-1.1, -1, 0, 1, 4]),
            np.array([1.0, 1, 0, -1, 1]),
            -1.0,
            1.0,
            -1.0,
            1.0,
            0.125,
        )

    def test_histogram(self):
        xe = np.array([-1.5, 0, 0, 0.25, 2.0])
        ye = np.array([0.0, 1.0, 3.0])
        x = np.array([-2, -1.5, 0, 0.25, 2, 2.01, 0, 0.8])
        y = np.array([1.0, 0, 1, 2, 3, 1, 4, -1])
        out = self.check_kernel("histogram2d_counts", x[::-1], y[::-1], xe, ye)
        self.compare(out, np.histogram2d(x, y, bins=(xe, ye))[0])

    def test_splat_bokeh(self):
        self.check_kernel(
            "splat_bokeh",
            np.zeros((9, 13, 3)),
            np.array([-0.7, 6, 12.4, 8, 3, 5.0]),
            np.array([2.0, 3, 0, 7, 3, 1]),
            np.array([0.0, 0.85, 3, 50, 1, 0]),
            0.0,
            1.0,
            *self.rng.random((4, 6)),
            np.array([1.0, 0.5, 1, 1, 0, 1]),
            tol=1e-14,
        )

    def test_nonfinite_coordinates_are_skipped(self):
        # Follow the explicit isfinite guards: fastmath can optimize them away
        # and turn NaN into a spurious deposit at zero on some CPUs.
        x = np.array([np.nan, np.inf, 0.0])
        y = np.array([0.0, 0.0, -np.inf])
        a, b = np.zeros((2, 5, 6))
        self.web.deposit_kernel(a, b, x, y, -1.0, 1.0, -1.0, 1.0, 0.5)
        np.testing.assert_array_equal(a, 0)
        np.testing.assert_array_equal(b, 0)
        img = np.zeros((5, 6, 3))
        self.web.splat_bokeh(img, x, y, np.arange(3.0), 0.0, 1.0, *np.ones((5, 3)))
        np.testing.assert_array_equal(img, 0)

    def test_topple_centered(self):
        for n, grains, cap in [
            (1, 11, 1),
            (4, 3, 10),
            (6, 82, 0),
            (8, 128, 1),
            (11, 2**31 - 1, 17),
            (16, 512, 2000),
            (17, 578, 36),
        ]:
            with self.subTest(n=n, cap=cap):
                g = np.zeros((n, n), np.int32).T
                g[n // 2, n // 2] = grains
                expected = _reaction_kernels.topple_centered(g.copy(), cap)
                self.assertIs(self.reaction.topple_centered(g, cap), g)
                self.compare(g, expected)

    def test_pixel_lookups(self):
        colors = self.rng.random((4, 7, 3))
        labels = self.rng.integers(28, size=(9, 6), dtype=np.uint16)
        lut = colors.reshape(-1, 3)
        self.compare(self.pixels.expand(lut, labels), _pixels.expand(lut, labels))
        args = (
            colors,
            self.rng.random(7),
            self.rng.random(labels.shape) * 2,
            (labels // 7).astype(np.int32),
            (labels % 7).astype(float),
        )
        self.compare(self.pixels.shade_basins(*args), _pixels.shade_basins(*args))

    def test_escape_labels_and_quantization(self):
        v = np.array(
            [
                [-np.inf, -0.1, 0, 0.5, 1, np.inf, np.nan],
                [0.5 / 255, 1.5 / 255, 2.5 / 255, 3.5 / 255, 0.6, 0.8, 1.1],
            ]
        )
        mask = np.ones_like(v, dtype=bool)
        mask[1, ::2] = False
        args = (v, mask, np.float64(0), np.float64(1))
        self.compare(self.pixels.escape_labels(*args), _pixels.escape_labels(*args))
        self.compare(self.pixels.quantize(v.ravel()), _pixels.quantize(v.ravel()))

    def test_color_transforms(self):
        t, s, v = self.rng.uniform(-0.5, 1.5, (3, 7, 11))
        t[0, :7] = [0, 0.25, 0.5, 0.75, 1, np.nan, np.inf]
        self.compare(self.pixels.hsv(t, s, v), _pixels.hsv(t, s, v))
        stops = self.rng.random((5, 3))[::-1]
        self.compare(
            self.pixels.uniform(stops, t.ravel()), _pixels.uniform(stops, t.ravel())
        )
        for bg in (None, self.rng.random(3)):
            args = (stops, t, s, bg)
            self.compare(
                self.reaction.shade_uniform(*args),
                _reaction_kernels.shade_uniform(*args),
            )
