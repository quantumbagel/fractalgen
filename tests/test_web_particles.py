"""Compare installed particle wrappers + the ES module with the native kernels."""

import shutil
import sys
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fractalgen import kernels
from tools.web_test_bridge import Exports
from tools.web_test_bridge import node_call as run_node
from web import particles

KEY = np.uint64(0xFEDCBA9876543211)
AFF = (1.31, -0.42, 2.3, 0.28, 1.16, 1.7)
node_call = partial(run_node, "particles")


@unittest.skipUnless(shutil.which("node"), "Node required for JS parity tests")
class WebParticleTests(unittest.TestCase):
    def setUp(self):
        self.web = SimpleNamespace()
        with patch.dict(sys.modules, web_buffers=SimpleNamespace(call=node_call)):
            particles.install(self.web, Exports())
        self.rng = np.random.default_rng(93)

    def compare(self, name, *args, atol=2e-12):
        # Compare returned arrays AND every in-place update, starting with the
        # same nonzero data. Leave any strided views on the browser side.
        ref = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        expected = getattr(kernels, name)(*ref)
        actual = getattr(self.web, name)(*args)
        self.assertIs(type(actual), type(expected))
        if not isinstance(actual, tuple):
            actual, expected = (actual,), (expected,)
        for got, want in zip((*args, *actual), (*ref, *expected), strict=True):
            if isinstance(want, np.ndarray):
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(got.dtype, want.dtype)
                if want.dtype.kind == "f":
                    np.testing.assert_allclose(got, want, atol=atol, rtol=0)
                else:
                    np.testing.assert_array_equal(got, want)
        return actual

    def test_seed_helpers(self):
        for z in (np.uint64(0), KEY, np.uint64(2**64 - 1)):
            self.assertEqual(int(self.web._mix64(z)), int(kernels._mix64(z)))
        for key in (KEY, np.uint64(int(KEY) - 1)):
            for i in (0, 73, 1023, 1024, 2**32 + 9):
                self.assertEqual(
                    self.web._rand01(key, i, 1 << 40), kernels._rand01(key, i, 1 << 40)
                )
            t = (1 << 40) + 1
            self.assertEqual(self.web._rand01(key, 0, t), kernels._rand01(key, 0, t))
        args = (13, -0.31, 0.8, KEY, 34, 177)
        np.testing.assert_allclose(
            self.web._flame_variation(*args),
            kernels._flame_variation(*args),
            atol=1e-15,
        )

    def test_flame_variations_and_continuation(self):
        n = 320
        x, y = self.rng.uniform(-0.6, 0.6, (2, n))
        col = np.zeros(n)
        coefs = np.tile([0.6, -0.1, 0.09, 0.7, -0.1, -0.2], (21, 1))
        weights = np.eye(21)
        cum, colors = np.arange(1, 22) / 21, np.arange(21) / 20
        out = np.zeros((3, 1, n))
        self.compare(
            "flame_chunk",
            x,
            y,
            col,
            0,
            1,
            coefs,
            weights,
            cum,
            colors,
            1.0,
            1,
            KEY,
            *out,
        )
        np.testing.assert_allclose(np.unique(col), colors)
        # Mix variations and rotations; a huge linear transform exercises both
        # deterministic reset draws. Continue with the previous final walkers.
        coefs[0, 4] = 2e9
        weights[1:3] = 0
        weights[1, [1, 3, 13]] = [0.2, 0.3, 0.5]
        weights[2, [14, 19]] = [0.25, 0.75]
        for t0, steps in ((1, 6), (7, 9)):
            out = np.zeros((3, steps, n))
            self.compare(
                "flame_chunk",
                x,
                y,
                col,
                t0,
                steps,
                coefs[:3],
                weights[:3],
                np.array([0.1, 0.6, 1.0]),
                colors[:3],
                0.39,
                5,
                KEY,
                *out,
                atol=2e-11,
            )
            np.testing.assert_array_equal(out[:, -1], [x, y, col])

    def test_splat_rgb(self):
        base = np.full((4, 12, 4), 0.125)
        x = np.array([-0.51, -0.5, 0, 0.1, 1.5, 5.49, 5.5])
        c = np.array([1, -3, 0.125, 0.75, 0.875, 2, 0.5])
        lut = self.rng.random((5, 3))[::-1]
        self.compare(
            "splat_rgb", base[:, ::2], x, x * 0, c, lut, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0
        )
        np.testing.assert_array_equal(base[:, 1::2], 0.125)

    def test_buddhabrot_escape_and_replay(self):
        for kind in (0, 2, 3, 4, 6, 7, 8):
            with self.subTest(kind=kind):
                cr, ci, esc = self.compare(
                    "buddhabrot_escape",
                    96,
                    KEY,
                    2**32 - 29,
                    -2.0,
                    1.0,
                    -1.5,
                    1.5,
                    48,
                    4.0,
                    kind,
                )
                keep = esc > 0
                steps = esc[keep]
                offsets = np.cumsum(steps + 1) - steps
                pix = np.full(offsets[-1] + steps[-1], -33, np.int64)
                self.compare(
                    "buddhabrot_orbits",
                    cr[keep],
                    ci[keep],
                    steps,
                    offsets,
                    kind,
                    *AFF,
                    6,
                    4,
                    pix,
                )
                self.assertIn(-1, pix)
        # With the unit window all 53 random bits are directly observable.
        self.compare(
            "buddhabrot_escape", 1024, KEY, 2**40, 0.0, 1.0, 0.0, 1.0, 0, 4.0, 0, atol=0
        )

    def test_buddhabrot_channels(self):
        pix = np.array([1, -1, 1, 2, 0, 5, 1, -1, 4], np.int64)
        steps = np.array([4, 0, 2, 3], np.int64)
        offsets = np.array([0, 4, 4, 6], np.int64)
        for nch in (3, 62):
            mask = np.array([5, 0, 2, (1 << (nch - 1)) | 1], np.int64)
            self.compare(
                "buddhabrot_splat", np.full((nch, 6), 1.5), pix, steps, offsets, mask
            )

    def test_symplectic_orbits_and_tiles(self):
        x = np.array([0.0, -0.3, 1.2, 4.5, 0.25])
        y = np.array([0.0, -0.2, 0.27, 0.41, 0.9])
        for kind, box in (
            (0, [0, 2 * np.pi, 0, 2 * np.pi]),
            (1, [-1.0, 1.0, -1.0, 1.0]),
        ):
            ox, oy = np.zeros((2, len(x), 15))
            self.compare(
                "symplectic_orbits", x, y, 15, kind, 0.41, np.array(box), 9, ox, oy
            )
            if kind == 1:
                self.assertTrue(np.isnan(ox[3]).all())
            else:
                self.compare(
                    "splat_periodic",
                    np.ones((8, 11, 4)),
                    ox,
                    oy,
                    self.rng.random((len(x), 3)),
                    2 * np.pi,
                    -1,
                    2,
                    -2,
                    1,
                    *AFF,
                )

    def test_caustics_and_edge_splats(self):
        inv = np.array([0.2, -0.1, 0.05, 0.1, 0.2, 0.15])
        waves = np.array([[2.0, -1.0, 0.3, 0.2, 0.0], [-3.0, 1.0, 0.4, 0.73, 9.0]])
        drops = np.array([[0.1, 0.3, 2.0, 0.2, 0.6], [-0.6, 0.7, 1.5, 0.8, 0.2]])
        ox, oy = np.zeros((2, 3, 8, 14))
        for tab in (drops[:0], drops):
            self.compare(
                "caustic_rays",
                -1,
                3,
                -2,
                5,
                2,
                inv,
                np.array(AFF),
                waves,
                tab,
                np.array([0.9, 0.0, 1.1]),
                ox,
                oy,
            )
        dens = np.full((4, 6), 0.75)
        self.compare("splat_bilinear", dens, ox[0], oy[0], 0.25)
        px = np.array([[-1, -0.5, 0, 5.75], [6, 3.5, 1.25, 0]])
        py = np.array([[0, -0.5, 3.8, 2], [0, 4, -0.25, 1]])
        self.compare("splat_bilinear", dens, px, py, 0.625)
