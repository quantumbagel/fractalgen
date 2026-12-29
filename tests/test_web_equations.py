"""Formula Studio's browser kernel against the native one, via Node."""

import math
import shutil
import sys
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fractalgen import equation_kernel as ek
from fractalgen.equations import parse_equation
from tools.web_test_bridge import Exports
from tools.web_test_bridge import node_call as run_node
from web import orbits

node_call = partial(run_node, "orbits")
native = ek.equation_kernel  # before any install replaces it


@unittest.skipUnless(shutil.which("node"), "Node required for JS parity tests")
class WebEquationTests(unittest.TestCase):
    def setUp(self):
        # install patches the shared module: put the native kernel back afterwards.
        restore = patch.object(ek, "equation_kernel", native)
        restore.start()
        self.addCleanup(restore.stop)
        modules = patch.dict(sys.modules, web_buffers=SimpleNamespace(call=node_call))
        with modules:
            orbits.install(SimpleNamespace(), Exports(), equations=ek)
        self.web = ek.equation_kernel
        self.assertIsNot(self.web, native)
        self.ci, self.cr = np.mgrid[-1.7:1.7:13j, -1.9:1.7:23j]

    def check(self, source, cr=None, ci=None, atol=0.0, **options):
        """Compare both kernels and return the browser's (count, escaped)."""
        cr = self.cr if cr is None else np.atleast_2d(cr)
        ci = self.ci if ci is None else np.atleast_2d(ci)
        if isinstance(source, str):
            equation = parse_equation(source)
            program = equation.program
            sliders = {"a": 1.25, "b": -0.6}
            values = equation.values({n: sliders[n] for n in equation.names})
        else:
            program, values = source, np.empty(0)
        degree = options.get("degree", 0.0)
        args = (
            cr,
            ci,
            options.get("max_iter", 60),
            program,
            values,
            options.get("julia", False),
            options.get("jc", 0.3 - 0.4j),
            options.get("k", 0.7),
            options.get("bailout", 2.0) ** 2,
            math.log(degree) if degree > 1 else 0.0,
        )
        want = native(*args, np.zeros(len(cr), np.uint8))
        flags = np.zeros(2 * len(cr), np.uint8)
        got = self.web(*args, flags[::2])
        np.testing.assert_array_equal(flags[::2], 1)
        np.testing.assert_array_equal(flags[1::2], 0)
        for a, b in zip(got, want, strict=True):
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        np.testing.assert_array_equal(got[1], want[1], err_msg=str(source))
        np.testing.assert_allclose(
            got[0], want[0], rtol=0, atol=atol, err_msg=str(source)
        )
        return got

    def point(self, source, z=0j, **options):
        options.setdefault("julia", True)
        count, escaped = self.check(source, [z.real], [z.imag], **options)
        return count[0, 0], escaped[0, 0]

    def test_arithmetic_is_exact(self):
        for source in (
            *(f"0.5*z^{power} + c" for power in range(1, 9)),
            "z*c - zp*k + n/50",
            "n/50 - z*0.5",
            "a - z",
            "-(z + b)*i + c",
            "fold(z) - fold(im(c)) + conj(k)*im(k)",
            "a/(z + 3) + c",
            "(z + i)/(b*i - 4*conj(z) + 9)",
            "z/(1 + n) + 1/(k + 3)",
            "(z^2 + c)/(z - 1.5)",
            "a",
            "z",
            "zp",
            "c",
            "zp + c",
            "z^2 + re(c) + k*zp",
        ):
            for julia in (False, True):
                with self.subTest(source=source, julia=julia):
                    self.check(source, julia=julia, bailout=6.0)

    def test_transcendental_functions(self):
        # Engines may differ from libm in the last bit, so keep the orbits short.
        for source in (
            "exp(z*0.3) + c - 1",
            "cos(z) - a*sin(c)",
            "exp(-re(z)) + sin(im(z)) + i*cos(k)",
            "abs(z)*conj(z) + abs(k - 1)*c",
            "c*sin(z)",
        ):
            for julia in (False, True):
                with self.subTest(source=source, julia=julia):
                    self.check(
                        source,
                        julia=julia,
                        max_iter=12,
                        bailout=6.0,
                        degree=2.0,
                        atol=1e-9,
                    )

    def test_quadratic_paths_match_native_and_general_path(self):
        # Adding zero avoids the special path but leaves every finite result alone.
        for source in (
            "z^2 + c",
            "c + z^2",
            "z*z + c",
            "conj(z)^2 + c",
            "fold(z)^2 + c",
        ):
            for options in (
                {"julia": False},
                {"julia": True, "jc": -0.7269 + 0.1889j},
                {"bailout": 30.0, "max_iter": 7},
                {"bailout": 1.1},
            ):
                with self.subTest(source=source, **options):
                    options = {"max_iter": 300, "degree": 2.0, **options}
                    special = self.check(source, atol=1e-12, **options)
                    general = self.check(source + " + 0", atol=1e-12, **options)
                    for a, b in zip(special, general, strict=True):
                        np.testing.assert_array_equal(a, b)

    def test_smoothing(self):
        for source, degree in (("z^3 + c", 3.0), ("z^4 + a*c", 4.0)):
            for bailout in (2.0, 1e3):
                with self.subTest(source=source, bailout=bailout):
                    self.check(source, degree=degree, bailout=bailout, atol=1e-12)
        # 1e200 is finite but its square is not, which clamps the count to zero.
        huge = (("z", 0.0), ("const", 1e180), ("mul", 0.0), ("c", 0.0), ("add", 0.0))
        options = {"julia": True, "jc": 0j, "degree": 2.0, "bailout": 1e25}
        self.check(huge, [1e20, 1e30], [0.0, 0.0], atol=1e-12, **options)

    def test_iteration_numbering(self):
        self.assertEqual(self.point("10/(1 + 1000*(n - 3)^2)"), (5, 1))
        self.assertEqual(self.point("zp + 3", 1 + 0j), (2, 1))
        self.assertEqual(self.point("zp + 1", 1.5 + 0j), (3, 1))
        for max_iter, want in ((0, (0, 0)), (1, (0, 0)), (2, (2, 1))):
            self.assertEqual(self.point("z + 3", max_iter=max_iter), want)
        self.assertEqual(self.point("z", 2 + 0j), (0, 0))  # strictly greater

    def test_cycles(self):
        for source in ("-zp", "z", "z^2 + c", "zp"):
            with self.subTest(source=source):
                got = self.point(source, 1 + 0j, jc=0j, max_iter=10**9)
                self.assertEqual(got, (0, 0))
        # Exactly zero for 30 steps, but n keeps changing.
        source = "(abs(n - 30) + n - 30)*2"
        self.assertEqual(self.point(source, max_iter=100), (33, 1))

    def test_division_by_zero(self):
        for source in (
            "1/z",
            "z/(c - c)",
            "0/z",
            "abs(1/z)",
            "im(1/re(z))",
            "1/(1/z)",
            "z^8/0",
        ):
            for max_iter in (1, 50):
                with self.subTest(source=source, max_iter=max_iter):
                    got = self.point(source, max_iter=max_iter, degree=2.0)
                    self.assertEqual(got, (1, 1))
        for max_iter, want in ((4, (0, 0)), (5, (5, 1)), (50, (5, 1))):
            got = self.point("z - 1/(n - 4)", max_iter=max_iter, bailout=100.0)
            self.assertEqual(got, want)
        # Lanes that divide by zero leave while their neighbours carry on.
        x = np.tile([0.0, 1.0, 0.5, 2.0, 0.0], 60)
        for source in ("1/(z - 1) + c", "z/re(z) - 1", "(z + i)/z"):
            with self.subTest(source=source):
                self.check(source, x, 0 * x, julia=True, jc=0j, bailout=9.0)

    def test_nonfinite_values(self):
        for source, first in (
            ("exp(1000*(n - 2))", 4),
            ("exp(1000*(n - 2)) - exp(1000*(n - 2))", 4),
            ("sin(1000*i*(n - 2))", 1),
            ("cos(z + 1000*i*(n - 2))", 1),
        ):
            for max_iter in (first, 50):
                with self.subTest(source=source, max_iter=max_iter):
                    got = self.point(
                        source, max_iter=max_iter, bailout=10.0, degree=2.0
                    )
                    self.assertEqual(got, (first, 1))
        bad = [math.nan, math.inf, -math.inf, 0.0, 1e200]
        for source in ("z^2 + c", "z^2 + c + 0", "z*c", "abs(z) + c", "1/z + c"):
            for julia in (False, True):
                for max_iter in (0, 1, 9):
                    with self.subTest(source=source, julia=julia, max_iter=max_iter):
                        options = {"julia": julia, "max_iter": max_iter, "degree": 2.0}
                        self.check(source, bad, bad[::-1], **options)

    def test_input_layouts(self):
        # Wider than one batch, with strided, read-only and narrower inputs.
        x = np.linspace(-2, 1, 1200, dtype=np.float32).reshape(4, 300)
        x.flags.writeable = False
        self.check("z^3 + c", x[:, ::-1], x[:, ::2].repeat(2, axis=1))
        for shape in ((0, 5), (3, 0)):
            self.check("z^3 + c", np.empty(shape), np.empty(shape))

    def test_longest_program(self):
        source = "+".join(["z^8/9"] * 25)
        self.assertEqual(self.point(source, 0.1 + 0j), (0, 0))

    def test_rejects_bad_arguments(self):
        good = {
            "cr": np.zeros((2, 2)),
            "ci": np.zeros((2, 2)),
            "max_iter": 5,
            "program": (("z", 0.0),),
            "values": np.empty(0),
            "julia": False,
            "jc": 0j,
            "k": 0.0,
            "bailout2": 4.0,
            "log_degree": 0.0,
            "done": np.zeros(2, np.uint8),
        }
        for changes in (
            {"ci": np.zeros((2, 3))},
            {"cr": np.zeros(2), "ci": np.zeros(2)},
            {"done": np.zeros(1, np.uint8)},
            {"bailout2": math.nan},
            {"bailout2": math.inf},
            {"bailout2": 1.0, "log_degree": 0.7},
            {"program": ()},
            {"program": (("z", 0.0), ("tan", 0.0))},
            {"program": (("param", 0.0),)},
            {"program": (("z", 0.0), ("pow", 9.0))},
        ):
            with self.subTest(changes=changes):
                messages = []
                for kernel in (native, self.web):
                    with self.assertRaises(ValueError) as caught:
                        kernel(**{**good, **changes})
                    messages.append(str(caught.exception))
                self.assertEqual(*messages)

    def test_javascript_checks_programs_too(self):
        x, flags = np.zeros((1, 1)), np.zeros(1, np.uint8)
        for program, message in (
            ("{}", "Invalid equation program"),
            ("[]", "postfix"),
            ('[["add", 0]]', "postfix"),
            ('[["z", 0], ["c", 0]]', "postfix"),
            ('[["z", 0], ["constructor", 0]]', "opcode"),
            ('[["param", 1]]', "param"),
            ('[["param", "length"]]', "param"),
            ('[["const", "1"]]', "const"),
            ('[["z", 0], ["pow", 2.5]]', "power"),
            ("[" + ",".join(['["z", 0]'] * 129) + "]", "Invalid equation program"),
            ("globalThis", "JSON"),
        ):
            with (
                self.subTest(program=program),
                self.assertRaisesRegex(AssertionError, message),
            ):
                node_call(
                    "equationKernel",
                    1,
                    1,
                    x,
                    x,
                    5,
                    program,
                    np.zeros(1),
                    False,
                    0.0,
                    0.0,
                    0.0,
                    4.0,
                    0.0,
                    flags,
                    np.empty((1, 1)),
                    np.empty((1, 1), np.uint8),
                )
