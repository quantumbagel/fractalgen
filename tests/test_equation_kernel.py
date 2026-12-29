"""Formula Studio's compiled kernel: parity, invalid values, code reuse and safety."""

from __future__ import annotations

import cmath
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from fractalgen import equation_kernel as ek
from fractalgen import kernels, parallel
from fractalgen.equations import parse_equation

# The generic kernel's own source without fastmath. The steps below spell out real
# arithmetic because numba shares one compiled complex product per process, built with
# its first caller's flags: after any fastmath kernel, even strict z*z rounds differently.
strict_generic = njit(kernels.escape_kernel_generic.__wrapped__.py_func)


@njit
def _square(z, c, zp, k):
    x, y = z.real, z.imag
    return complex(x * x - y * y + c.real, x * y + y * x + c.imag)


@njit
def _cubic(z, c, zp, k):
    x, y = z.real, z.imag
    u, v = x * x - y * y, x * y + y * x
    return complex(x * u - y * v + c.real, x * v + y * u + c.imag)


@njit
def _phoenix(z, c, zp, k):
    x, y = z.real, z.imag
    return complex(x * x - y * y + c.real + k * zp.real, x * y + y * x + k * zp.imag)


@njit
def _sine(z, c, zp, k):
    u, v = math.sin(z.real) * math.cosh(z.imag), math.cos(z.real) * math.sinh(z.imag)
    return complex(c.real * u - c.imag * v, c.real * v + c.imag * u)


@njit
def _rational(z, c, zp, k):
    x, y = z.real, z.imag
    u, v = x * x - y * y + c.real, x * y + y * x + c.imag
    x -= 1.5
    if abs(x) >= abs(y):
        r = y / x
        d = x + y * r
        return complex((u + v * r) / d, (v - u * r) / d)
    r = x / y
    d = x * r + y
    return complex((u * r + v) / d, (v * r - u) / d)


@njit
def _ship(z, c, zp, k):
    return _square(complex(abs(z.real), abs(z.imag)), c, zp, k)


@njit
def _huge(z, c, zp, k):
    return complex(z.real * 1e180 + c.real, z.imag * 1e180 + c.imag)


UNARY = {
    "neg": lambda a: -a,
    "sin": cmath.sin,
    "cos": cmath.cos,
    "exp": cmath.exp,
    "abs": abs,
    "conj": lambda a: a.conjugate(),
    "re": lambda a: a.real,
    "im": lambda a: a.imag,
    "fold": lambda a: complex(abs(a.real), abs(a.imag)),
}
BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
}


def interpret(program, values, variables):
    stack = []
    for opcode, argument in program:
        if opcode in variables:
            stack.append(complex(variables[opcode]))
        elif opcode == "const":
            stack.append(complex(argument))
        elif opcode == "param":
            stack.append(complex(values[int(argument)]))
        elif opcode == "pow":
            stack.append(math.prod([stack.pop()] * int(argument), start=1 + 0j))
        elif opcode in UNARY:
            stack.append(complex(UNARY[opcode](stack.pop())))
        else:
            right = stack.pop()
            stack.append(BINARY[opcode](stack.pop(), right))
    (result,) = stack
    return result


def reference(source, pixel, sliders, *, max_iter, julia, jc, k, bailout):
    """Direct transcription of the contract in Python, without cycle detection."""
    equation = parse_equation(source)
    values = equation.values(sliders)
    z, c = (pixel, jc) if julia else (0j, pixel)
    zp = 0j
    for n in range(max_iter):
        if abs(z) > bailout:
            return n + 1.0, 1
        try:
            new = interpret(
                equation.program,
                values,
                {"z": z, "c": c, "zp": zp, "k": k, "n": n, "i": 1j},
            )
        except (ZeroDivisionError, OverflowError):
            return n + 1.0, 1
        if not cmath.isfinite(new):
            return n + 1.0, 1
        z, zp = new, z
    return 0.0, 0


def grid(height=48, width=64, extent=2.0):
    ci, cr = np.mgrid[-extent : extent : height * 1j, -extent : extent : width * 1j]
    return np.ascontiguousarray(cr), np.ascontiguousarray(ci)


def call(**changes):
    arguments = {
        "cr": np.zeros((2, 2)), "ci": np.zeros((2, 2)), "max_iter": 5, "program": (("z", 0.0),),
        "values": np.zeros(1), "julia": False, "jc": 0j, "k": 0.0, "bailout2": 4.0, "log_degree": 0.0,
        "done": np.zeros(2, np.uint8), **changes,
    }  # fmt: skip
    return ek.equation_kernel(**arguments)


class EquationKernelTests(unittest.TestCase):
    def render(
        self,
        source,
        cr,
        ci,
        *,
        max_iter=80,
        bailout=2.0,
        degree=0.0,
        sliders=None,
        **options,
    ):
        equation = parse_equation(source)
        done = np.zeros(cr.shape[0], np.uint8)
        count, escaped = call(
            cr=cr, ci=ci, max_iter=max_iter, program=equation.program, values=equation.values(sliders or {}),
            bailout2=bailout**2, log_degree=math.log(degree) if degree else 0.0, done=done, **options,
        )  # fmt: skip
        self.assertEqual((count.dtype, escaped.dtype), (np.float64, np.uint8))
        self.assertEqual((count.shape, escaped.shape), (cr.shape, cr.shape))
        self.assertTrue(done.all() and np.isfinite(count).all())
        return count, escaped

    def check_point(self, expected, source, z=0j, julia=True, **options):
        with self.subTest(source=source, z=z, **options):
            count, escaped = self.render(
                source,
                np.array([[z.real]]),
                np.array([[z.imag]]),
                julia=julia,
                **options,
            )
            self.assertEqual((count[0, 0], escaped[0, 0]), expected)

    def test_matches_generic_kernel(self):
        cr, ci = grid()
        for source, step, degree, bailout, max_iter, julia, jc, k in (
            ("z^2 + c", _square, 2.0, 2.0, 80, False, 0j, 0.0),
            ("z^2 + c", _square, 2.0, 2.0, 80, True, -0.7269 + 0.1889j, 0.0),
            ("z^2 + c", _square, 2.0, 30.0, 7, False, 0j, 0.0),
            ("z^3 + c", _cubic, 3.0, 2.0, 80, False, 0j, 0.0),
            ("z^2 + re(c) + k*zp", _phoenix, 2.0, 2.0, 80, True, 0.5667 + 0j, -0.5),
            ("c*sin(z)", _sine, 0.0, 50.0, 80, True, 1 + 0.3j, 0.0),
            ("(z^2 + c)/(z - 1.5)", _rational, 0.0, 4.0, 80, False, 0j, 0.0),
            ("fold(z)^2 + c", _ship, 2.0, 2.0, 80, False, 0j, 0.0),
        ):
            with self.subTest(source=source, julia=julia, bailout=bailout):
                count, escaped = self.render(
                    source,
                    cr,
                    ci,
                    max_iter=max_iter,
                    bailout=bailout,
                    degree=degree,
                    julia=julia,
                    jc=jc,
                    k=k,
                )
                log_degree = math.log(degree) if degree else 0.0
                expected, mask = strict_generic(
                    cr,
                    ci,
                    max_iter,
                    step,
                    julia,
                    jc,
                    k,
                    bailout**2,
                    log_degree,
                    np.zeros(len(cr), np.uint8),
                )
                self.assertTrue(escaped.any())
                np.testing.assert_array_equal(escaped, mask)
                # Orbits agree exactly; only the final logarithms may round differently.
                np.testing.assert_allclose(count, expected, rtol=0, atol=1e-12)

    def test_huge_finite_escape_matches_generic_kernel(self):
        cr = np.array([[1e20, 1e30]])  # the first reaches 1e200, whose square overflows
        ci, done, log2 = np.zeros_like(cr), np.zeros(1, np.uint8), math.log(2)
        program = parse_equation("a*z + c").program
        got = call(cr=cr, ci=ci, max_iter=20, program=program, values=np.array([1e180]), julia=True,
                   bailout2=1e50, log_degree=log2, done=done)  # fmt: skip
        expected = strict_generic(cr, ci, 20, _huge, True, 0j, 0.0, 1e50, log2, done)
        np.testing.assert_allclose(got[0], expected[0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(got[1], expected[1])

    def test_every_operation_matches_reference(self):
        cr, ci = grid(9, 11, 1.7)
        options = {"max_iter": 12, "jc": 0.3 - 0.4j, "k": 0.7, "bailout": 6.0}
        for source in (
            *(f"0.5*z^{power} + c" for power in range(1, 9)),
            "z*c - zp*k + n/50",
            "n/50 - z*0.5",
            "a - z",
            "-(z + b)*i + c",
            "exp(z*0.3) + c - 1",
            "cos(z) - a*sin(c)",
            "exp(-re(z)) + sin(im(z)) + i*cos(k)",
            "abs(z)*conj(z) + abs(k - 1)*c",
            "fold(z) - fold(im(c)) + conj(k)*im(k)",
            "a/(z + 3) + c",
            "(z + i)/(b*i - 4*conj(z) + 9)",
            "z/(1 + n) + 1/(k + 3)",
            "a",
            "zp + c",
        ):
            names = parse_equation(source).names
            sliders = {
                name: value
                for name, value in (("a", 1.25), ("b", -0.6))
                if name in names
            }
            for julia in (False, True):
                with self.subTest(source=source, julia=julia):
                    got = self.render(
                        source, cr, ci, julia=julia, sliders=sliders, **options
                    )
                    pixels = (cr + 1j * ci).ravel().tolist()
                    expected = [
                        reference(source, p, sliders, julia=julia, **options)
                        for p in pixels
                    ]
                    np.testing.assert_array_equal(
                        np.column_stack([a.ravel() for a in got]), expected
                    )

    def test_n_is_zero_based_and_zp_starts_at_zero(self):
        # z becomes 10 on the step where n == 3, and is seen at the next check.
        self.check_point((5.0, 1), "10/(1 + 1000*(n - 3)^2)")
        self.check_point((2.0, 1), "zp + 3", z=1 + 0j)
        self.check_point((3.0, 1), "zp + 1", z=1.5 + 0j)  # 1.5, 1, 2.5

    def test_cycle_check(self):
        for source in ("z", "-zp"):
            self.check_point((0.0, 0), source, z=1 + 0j, max_iter=10**9)
        # Zero for 30 steps: with n in the formula, a repeated state is not a cycle.
        self.check_point((33.0, 1), "(abs(n - 30) + n - 30)*2")
        self.check_point((43.0, 1), "exp(n - 40)")

    def test_escape_is_only_seen_at_the_next_check(self):
        self.check_point((0.0, 0), "z + 3", max_iter=1)
        self.check_point((2.0, 1), "z + 3", max_iter=2)
        self.check_point((1.0, 1), "z", z=3 + 0j, max_iter=1)
        self.check_point((0.0, 0), "z", z=2 + 0j)  # strictly greater

    def test_division_by_zero_escapes_at_once(self):
        for source in (
            "1/z",
            "z/(c - c)",
            "0/z",
            "abs(1/z)",
            "im(1/re(z))",
            "1/(1/z)",
            "z^8/0",
        ):
            for max_iter, degree in ((1, 0.0), (1, 2.0), (50, 0.0), (50, 2.0)):
                self.check_point((1.0, 1), source, max_iter=max_iter, degree=degree)
        for max_iter, expected in ((4, (0.0, 0)), (5, (5.0, 1)), (50, (5.0, 1))):
            self.check_point(
                expected, "z - 1/(n - 4)", max_iter=max_iter, bailout=100.0
            )

    def test_nonfinite_values_use_the_plain_count(self):
        for source, first in (
            ("exp(1000*(n - 2))", 4),
            ("exp(1000*(n - 2)) - exp(1000*(n - 2))", 4),
            ("sin(1000*i*(n - 2))", 1),
            ("cos(z + 1000*i*(n - 2))", 1),
        ):
            for max_iter, degree in ((first, 0.0), (first, 2.0), (50, 0.0), (50, 2.0)):
                self.check_point(
                    (first, 1), source, max_iter=max_iter, degree=degree, bailout=10.0
                )
        for bad in (math.nan, math.inf):
            self.check_point((1.0, 1), "z^2 + c", z=complex(bad, 0), degree=2.0)
            self.check_point(
                (1.0, 1), "z^2 + c", z=complex(0, bad), julia=False, degree=2.0
            )

    def test_numbers_and_sliders_reuse_compiled_code(self):
        self.assertLessEqual(ek._compile.cache_info().maxsize, 64)
        ek._compile.cache_clear()
        cr, ci = grid(8, 8)
        images = {
            self.render(f"z^2 + {number}*c + a*zp", cr, ci, sliders={"a": a})[
                0
            ].tobytes()
            for a in (0.0, 0.1, -0.3)
            for number in (1, 1.5)
        }
        self.assertEqual(len(images), 6)
        self.render(
            "z^2 + 2*c + b*zp",
            cr,
            ci,
            julia=True,
            max_iter=9,
            k=2.0,
            bailout=9.0,
            degree=2.0,
        )
        self.assertEqual(ek._compile.cache_info().misses, 1)
        self.render("z^3 + 2*c + b*zp", cr, ci)
        self.assertEqual(ek._compile.cache_info().misses, 2)

    def test_source_is_independent_of_names_and_numbers(self):
        structure, constants = ek._split(parse_equation("q*z^2 + 123.456*c").program, 1)
        other, _ = ek._split(parse_equation("b*z^2 + 7*c").program, 1)
        self.assertEqual(ek._source(structure), ek._source(other))
        np.testing.assert_array_equal(constants, [123.456])

    def test_concurrent_first_use_compiles_once(self):
        ek._compile.cache_clear()
        cr, ci = grid(32, 32)
        barrier = threading.Barrier(4)

        def work(_):
            barrier.wait()
            return self.render("z^2 + c - a*im(zp)", cr, ci, sliders={"a": 0.1})[0]

        with ThreadPoolExecutor(4) as pool:
            first, *rest = pool.map(work, range(4))
        for other in rest:
            np.testing.assert_array_equal(first, other)
        self.assertEqual(ek._compile.cache_info().misses, 1)

    def test_works_from_inside_a_saturated_shared_pool(self):
        cr, ci = grid(64, 16)
        expected = self.render("z^2 + c", cr, ci)[0]
        submit = parallel._executor().submit
        for job in [
            submit(self.render, "z^2 + c", cr, ci) for _ in range(parallel.WORKERS * 3)
        ]:
            np.testing.assert_array_equal(job.result(timeout=60)[0], expected)

    def test_rejects_untrusted_programs(self):
        ek._compile.cache_clear()
        z, c, add = ("z", 0.0), ("c", 0.0), ("add", 0.0)
        for message, *programs in (
            ("postfix", (), (add,), (z, c), (z, c, add, ("mul", 0.0))),
            ("opcode", (z, ("__import__('os')", 0.0)), (z, ("tan", 0.0))),
            (
                "parameter",
                *((("param", bad),) for bad in (1.0, -1.0, 0.5, "0]; import os")),
            ),
            ("power", *((z, ("pow", bad)) for bad in (0.0, 9.0, 2.5, math.nan))),
            ("128", (z,) + (("neg", 0.0),) * 128),
        ):
            for program in programs:
                with (
                    self.subTest(program=program[:4]),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    call(program=program)
        self.assertEqual(ek._compile.cache_info().misses, 0)

    def test_rejects_bad_arguments(self):
        for message, changes in (
            ("matching", {"ci": np.zeros((2, 3))}),
            ("matching", {"cr": np.zeros(2), "ci": np.zeros(2)}),
            ("flags", {"done": np.zeros(1, np.uint8)}),
            ("bailout2", {"bailout2": math.nan}),
            ("bailout2", {"bailout2": math.inf}),
            ("bailout2", {"bailout2": 1.0, "log_degree": 0.7}),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, message),
            ):
                call(**changes)

    def test_accepts_strided_readonly_and_empty_input(self):
        cr, ci = grid(20, 20)
        expected = self.render("z^2 + c", cr[::2, ::2].copy(), ci[::2, ::2].copy())[0]
        cr.flags.writeable = ci.flags.writeable = False
        np.testing.assert_array_equal(
            self.render("z^2 + c", cr[::2, ::2], ci[::2, ::2])[0], expected
        )
        self.render("z^2 + c", cr, ci)
        for shape in ((0, 5), (3, 0)):
            self.render("z^2 + c", np.empty(shape), np.empty(shape))

    def test_longest_program_compiles(self):
        source = "+".join(["z^8/9"] * 25)
        self.assertGreater(len(parse_equation(source).program), 120)
        self.check_point((0.0, 0), source, z=0.1 + 0j)


if __name__ == "__main__":
    unittest.main()
