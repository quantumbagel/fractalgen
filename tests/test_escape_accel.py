"""The quadratic fast loop in escape_kernel rounds exactly like the general loop."""

from __future__ import annotations

import unittest

import numpy as np

from fractalgen import kernels
from fractalgen.view import View

SEAHORSE = -0.743643887037151 + 0.13182590420533j
GENERAL = -1  # an unknown kind runs z*z + c through the general loop


def escape(x, y, max_iter, kind, c=0j):
    done = np.zeros(len(x), np.uint8)
    result = kernels.escape_kernel(x, y, max_iter, kind, c.real, c.imag, 0.0, done)
    assert done.all()
    return result


def plane(half_width, rotation, w=96, h=54):
    view = View(center=SEAHORSE, half_width=half_width, rotation=rotation)
    return [np.ascontiguousarray(a, dtype=np.float64) for a in view.plane(w, h)]


class EscapeAccelTests(unittest.TestCase):
    def test_mandelbrot_is_bit_identical_to_the_general_loop(self):
        for half_width, rotation in ((1.8, 0), (0.0018, 0), (0.0018, 37.5), (1e-9, 23)):
            x, y = plane(half_width, rotation)
            for max_iter in (0, 1, 2, 7, 8, 9, 24, 25, 3000):
                with self.subTest(
                    half_width=half_width, rotation=rotation, max_iter=max_iter
                ):
                    fast = escape(x, y, max_iter, kernels.KIND["mandelbrot"])
                    general = escape(x, y, max_iter, GENERAL)
                    for a, b in zip(fast, general):
                        np.testing.assert_array_equal(a, b)

    def test_julia_follows_the_general_loop(self):
        # From z = c, a Julia orbit is the Mandelbrot orbit of c one step later. These
        # points escape late, so one different rounding moves the count visibly.
        x, y = plane(1e-9, 23, 16, 9)
        n, esc = escape(x, y, 5001, GENERAL)
        self.assertGreater(esc.mean(), 0.9)
        self.assertGreater(np.median(n[esc == 1]), 500)
        for i in np.ndindex(x.shape):
            c = complex(x[i], y[i])
            jn, jesc = escape(
                x[i].reshape(1, 1), y[i].reshape(1, 1), 5000, kernels.KIND["julia"], c
            )
            self.assertEqual(jesc[0, 0], esc[i])
            if esc[i]:
                self.assertAlmostEqual(jn[0, 0] + 1.0, n[i], delta=1e-11)


if __name__ == "__main__":
    unittest.main()
