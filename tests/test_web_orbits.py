"""Exercise the installed Python wrappers and the actual browser ES module via Node."""

import cmath
import inspect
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
from web import orbits

node_call = partial(run_node, "orbits")


@unittest.skipUnless(shutil.which("node"), "Node required for JS parity tests")
class WebOrbitTests(unittest.TestCase):
    def setUp(self):
        self.web = SimpleNamespace(escape_kernel_generic=kernels.escape_kernel_generic)
        with patch.dict(sys.modules, web_buffers=SimpleNamespace(call=node_call)):
            orbits.install(self.web, Exports())
        rng = np.random.default_rng(137)
        self.x, self.y = rng.uniform(-1.6, 1.6, (2, 7, 18))[:, :, ::2]

    def check_kernel(self, name, *args, atol=1e-12):
        h = args[0].shape[0]
        # Run the original Python body without Numba's fastmath reassociation.
        reference = inspect.unwrap(getattr(kernels, name))
        expected = reference(*args, np.zeros(h, np.uint8))
        flags = np.zeros(2 * h, np.uint8)
        actual = getattr(self.web, name)(*args, flags[::2])
        np.testing.assert_array_equal(flags[::2], 1)
        np.testing.assert_array_equal(flags[1::2], 0)
        self.assertIs(type(actual), type(expected))
        if not isinstance(expected, tuple):
            expected, actual = (expected,), (actual,)
        for got, want in zip(actual, expected, strict=True):
            self.assertEqual(got.dtype, want.dtype)
            self.assertEqual(got.shape, want.shape)
            self.assertTrue(got.flags.c_contiguous)
            if got.dtype.kind == "f":
                np.testing.assert_allclose(got, want, rtol=0, atol=atol)
            else:
                np.testing.assert_array_equal(got, want)

    def test_escape_all_kinds(self):
        self.assertIs(self.web.escape_kernel_generic, kernels.escape_kernel_generic)
        self.x[0, :6] = [0, -1, -2, 0.25, 2, 100]
        self.y[0, :6] = 0
        for formula, kind in kernels.KIND.items():
            with self.subTest(formula=formula):
                self.check_kernel(
                    "escape_kernel", self.x, self.y, 80, kind, -0.56, 0.22, -0.5
                )

    def test_sine_julia(self):
        def sine(z, c, prev, k):
            return c * cmath.sin(z)

        with patch.dict(sys.modules, web_buffers=SimpleNamespace(call=node_call)):
            orbits.install(self.web, Exports(), sine)
        self.check_kernel(
            "escape_kernel_generic",
            self.x,
            self.y,
            18,
            sine,
            True,
            1 + 0.3j,
            0.0,
            2500.0,
            0.0,
        )

    def test_traps(self):
        self.x[0, :4] = [0, 0.5, -2, 3]
        self.y[0, :4] = 0
        for trap in range(4):
            with self.subTest(trap=trap):
                self.check_kernel("orbit_trap_kernel", self.x, self.y, 60, trap)

    def test_newton(self):
        self.check_kernel("newton_kernel", self.x, self.y, 5, 35, 1e-7)
        self.x[0, :2] = [0, 1]
        self.y[0, :2] = 0
        self.check_kernel("newton_kernel", self.x, self.y, 4, 3, 1e-6)

    def test_lyapunov(self):
        seq = np.array([0, 1, 1, 0, 1], np.uint8)[::-1]
        self.check_kernel("lyapunov_kernel", self.x + 3, self.y + 3, seq, 11, 32)
        self.check_kernel("lyapunov_kernel", self.x, self.y, seq, 2, 0)

    def test_popcorn(self):
        self.x[0, 0] = np.nan
        self.check_kernel("popcorn_kernel", self.x / 5, self.y / 5, 16, 0.016)

    def test_poly_newton(self):
        coeffs = np.array([1, 0.4j, -2 + 0.25j, 2], np.complex128)
        deriv = np.polyder(coeffs)
        self.check_kernel(
            "poly_newton_kernel",
            self.x,
            self.y,
            coeffs.real,
            coeffs.imag,
            deriv.real,
            deriv.imag,
            40,
            1e-6,
        )

    def test_pendulum(self):
        magnets = np.array([[1, 0], [-0.5, 0.86], [-0.5, -0.86]])
        self.check_kernel(
            "pendulum_kernel",
            self.x,
            self.y,
            *magnets.T,
            120,
            0.025,
            0.2,
            0.1,
            1.2,
            0.03,
            atol=0,
        )

    def test_no_iterations_preserves_input_dtypes(self):
        x = self.x.astype(np.float32).T
        y = self.y.astype(np.float32).T
        done = np.zeros(len(x), np.uint8)
        with patch.dict(
            sys.modules, web_buffers=SimpleNamespace(call=self.check_buffers)
        ):
            orbits.install(self.web, Exports())
        out = self.web.lyapunov_kernel(x, y, np.array([0, 1], np.int8), 0, 0, done)
        np.testing.assert_array_equal(out, 0)
        np.testing.assert_array_equal(done, 1)

    def check_buffers(self, name, h, w, a, b, seq, warmup, samples, flags, out):
        self.assertEqual(
            (a.dtype, b.dtype, seq.dtype), (np.float32, np.float32, np.int8)
        )
        node_call(name, h, w, a, b, seq, warmup, samples, flags, out)
