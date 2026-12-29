"""Formula Studio parser: opcode contract, slider values and rejection of unsafe input."""

from __future__ import annotations

import cmath
import dataclasses
import math
import operator
import unittest
import warnings

import numpy as np

from fractalgen import equations
from fractalgen.equations import (
    MAX_ABS_VALUE,
    MAX_DEPTH,
    MAX_LENGTH,
    Equation,
    parse_equation,
)

BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}
UNARY = {
    "neg": operator.neg,
    "sin": cmath.sin,
    "cos": cmath.cos,
    "exp": cmath.exp,
    "abs": lambda v: complex(abs(v)),
    "conj": lambda v: v.conjugate(),
    "re": lambda v: complex(v.real),
    "im": lambda v: complex(v.imag),
    "fold": lambda v: complex(abs(v.real), abs(v.imag)),
}
VARS = {
    "z": 0.3 - 0.7j,
    "c": -0.4 + 0.6j,
    "zp": 0.1 + 0.2j,
    "k": 0.5 - 0.1j,
    "n": 3 + 0j,
}


def run(equation: Equation, **sliders: float) -> complex:
    """Reference stack machine for the postfix contract."""
    values = equation.values(sliders)
    stack: list[complex] = []
    for opcode, value in equation.program:
        if opcode == "const":
            stack.append(complex(value))
        elif opcode == "i":
            stack.append(1j)
        elif opcode in VARS:
            stack.append(VARS[opcode])
        elif opcode == "param":
            stack.append(complex(values[int(value)]))
        elif opcode == "pow":
            stack.append(stack.pop() ** int(value))
        elif opcode in UNARY:
            stack.append(UNARY[opcode](stack.pop()))
        else:
            right = stack.pop()
            stack.append(BINARY[opcode](stack.pop(), right))
        if len(stack) > MAX_DEPTH:
            raise AssertionError("program exceeded the documented stack bound")
    (result,) = stack
    return result


class ProgramTests(unittest.TestCase):
    def test_exact_postfix(self):
        equation = parse_equation("z^2 + b*c - a")
        self.assertEqual(equation.names, ("a", "b"))
        self.assertEqual(
            equation.program,
            (
                ("z", 0.0),
                ("pow", 2.0),
                ("param", 1.0),
                ("c", 0.0),
                ("mul", 0.0),
                ("add", 0.0),
                ("param", 0.0),
                ("sub", 0.0),
            ),
        )
        self.assertTrue(all(type(value) is float for _, value in equation.program))

    def test_names_and_constants(self):
        cases = {
            **{name: (name, 0.0) for name in ("z", "c", "zp", "k", "n", "i")},
            "j": ("i", 0.0),
            "pi": ("const", math.pi),
            "e": ("const", math.e),
            "1.5e-3": ("const", 0.0015),
            ".5": ("const", 0.5),
            "007": ("const", 7.0),
        }
        for source, instruction in cases.items():
            with self.subTest(source=source):
                self.assertEqual(parse_equation(source), Equation((instruction,), ()))

    def test_functions(self):
        for name in ("sin", "cos", "exp", "abs", "conj", "re", "im", "fold"):
            with self.subTest(name=name):
                self.assertEqual(
                    parse_equation(f"{name}(z)").program, (("z", 0.0), (name, 0.0))
                )

    def test_powers(self):
        for power in range(1, 9):
            for symbol in ("^", "**"):
                with self.subTest(power=power, symbol=symbol):
                    program = parse_equation(f"z{symbol}{power}").program
                    self.assertEqual(program, (("z", 0.0), ("pow", float(power))))

    def test_precedence_and_meaning(self):
        z, c, zp, k, n = VARS.values()
        a, b = 2.0, 3.0
        cases = {
            "-z^2": -(z**2),
            "(-z)^2": (-z) ** 2,
            "z - c - k": z - c - k,
            "z / c / k": z / c / k,
            "z / (c / k)": z / (c / k),
            "2*z^3 + c": 2 * z**3 + c,
            "z*-c": z * -c,
            "(z^2)^3": z**6,
            "fold(z)^2 + c": complex(abs(z.real), abs(z.imag)) ** 2 + c,
            "conj(z)^2 + c + k*zp": z.conjugate() ** 2 + c + k * zp,
            "sin(z)*exp(i*pi*n)": cmath.sin(z) * cmath.exp(1j * math.pi * n),
            "a*re(c) - b*im(c)": a * c.real - b * c.imag,
            "z^2\n  + c": z**2 + c,
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                equation = parse_equation(source)
                sliders = {"a": a, "b": b} if equation.names else {}
                self.assertAlmostEqual(run(equation, **sliders), expected, places=12)

    def test_equation_is_immutable_and_hashable(self):
        equation = parse_equation("z^2 + c")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            equation.names = ("a",)
        self.assertEqual(hash(equation), hash(parse_equation("z**2+c")))

    def test_cache_is_shared_and_bounded(self):
        self.assertIs(parse_equation("z^2 + c"), parse_equation("  z^2  +  c "))
        limit = equations._parse.cache_info().maxsize
        for index in range(limit + 10):
            parse_equation(f"z + {index}")
        self.assertEqual(equations._parse.cache_info().currsize, limit)


class ValuesTests(unittest.TestCase):
    def test_ordered_with_zero_defaults(self):
        equation = parse_equation("t*z + a + m")
        self.assertEqual(equation.names, ("a", "m", "t"))
        values = equation.values({"t": 2, "a": np.float32(0.5)})
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(values.tolist(), [0.5, 0.0, 2.0])
        values[:] = 9
        self.assertEqual(equation.values({}).tolist(), [0.0, 0.0, 0.0])

    def test_empty_without_sliders(self):
        values = parse_equation("z^2 + c").values({})
        self.assertEqual((values.shape, values.dtype), ((0,), np.float64))

    def test_limit_is_inclusive(self):
        for value in (MAX_ABS_VALUE, -MAX_ABS_VALUE):
            with self.subTest(value=value):
                self.assertEqual(
                    parse_equation("a*z").values({"a": value}).tolist(), [value]
                )

    def test_bad_numbers(self):
        equation = parse_equation("a*z")
        too_big = (MAX_ABS_VALUE * 1.01, -1e300, 10**400)
        for value in (
            math.nan,
            math.inf,
            -math.inf,
            *too_big,
            "1",
            None,
            True,
            1j,
            [1.0],
        ):
            label = f"{type(value).__name__} {str(value)[:12]}"
            with (
                self.subTest(value=label),
                self.assertRaisesRegex(ValueError, "Slider 'a'"),
            ):
                equation.values({"a": value})

    def test_unknown_keys(self):
        with self.assertRaisesRegex(ValueError, r"Unknown slider\(s\) 'b'.*sliders: a"):
            parse_equation("a*z").values({"a": 1.0, "b": 1.0})
        with self.assertRaisesRegex(ValueError, "sliders: none"):
            parse_equation("z").values({"z": 1.0, 3: 1.0})


class RejectionTests(unittest.TestCase):
    def assert_rejected(self, source, message=""):
        with self.subTest(source=source), self.assertRaisesRegex(ValueError, message):
            parse_equation(source)

    def test_mistakes_get_actionable_messages(self):
        cases = {
            "": "empty",
            "  \n": "empty",
            None: "must be text",
            "2z": "Missing operator between '2' and 'z'",
            "2e": "Missing operator between '2' and 'e'",
            "2i": "Missing operator",
            "z c": "Missing operator",
            "z(c)": "Missing operator",
            "(z)(c)": "Missing operator",
            "1.2.3": "Missing operator",
            "sine(z)": "did you mean 'sin'",
            "Z^2": "use 'z'",
            "Sin(z)": "use 'sin'",
            "A*z": "use 'a'",
            "zc": "products need",
            "alpha*z": "Sliders are single letters",
            "sin z": "needs parentheses",
            "z + sin": "needs parentheses",
            "sin()": "exactly one value",
            "|z|": r"abs\(z\)",
            "[z]": "use parentheses",
            "sin(z, c)": "Unsupported character ','",
            "(z": "missing 1 closing",
            "z)": "without a matching",
            "z)+(c": "without a matching",
            "()": "Unsupported syntax",
            "z +": "every operator",
            "z // c": "every operator",
            "z *^ 2": "every operator",
            "+z": r"leading '\+'",
            "1e7*z": "too large",
            "1e999": "too large",
        }
        for source, message in cases.items():
            self.assert_rejected(source, message)

    def test_bad_powers(self):
        for exponent in (
            "0",
            "9",
            "-1",
            "2.0",
            "2.5",
            "c",
            "a",
            "2^2",
            "(1+1)",
            "99999999",
        ):
            self.assert_rejected(f"z^{exponent}", "whole numbers from 1 to 8")

    def test_python_syntax_outside_the_grammar(self):
        sources = (
            "__import__('os')",
            "z.real",
            "(z).__class__",
            "eval(z)",
            "lambda: z",
            "z if c else k",
            "z and c",
            "not z",
            "None",
            "True",
            "z == c",
            "z % 2",
            "z @ c",
            "~z",
            "(a := z)",
            "z; c",
            "z # c",
            "'z'",
            "f'{z}'",
            "1_000",
            "0x10",
            "1j",
            "sin(*z)",
            "sin(**z)",
            "sin(x=z)",
            "\uff5a + c",
            "\u0663*z",
            "z\x00",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for source in sources:
                self.assert_rejected(source)


class LimitTests(unittest.TestCase):
    def test_slider_count(self):
        self.assertEqual(parse_equation("a+b+d+f+g+h+l+m").names, tuple("abdfghlm"))
        with self.assertRaisesRegex(ValueError, "9 sliders"):
            parse_equation("a+b+d+f+g+h+l+m+o")

    def test_size_boundaries(self):
        self.assertEqual(parse_equation("z".ljust(MAX_LENGTH)).program, (("z", 0.0),))
        self.assertEqual(
            len(parse_equation("-" * (MAX_DEPTH - 1) + "z").program), MAX_DEPTH
        )

    def test_oversized_formulas(self):
        group = "(" + "+".join("z" * 20) + ")"
        cases = {
            "characters long": "z".ljust(MAX_LENGTH + 1),
            "nested parentheses": "(" * 100 + "z" + ")" * 100,
            "levels": "-" * MAX_DEPTH + "z",
            "operations": "*".join([group] * 4),
        }
        for message, source in cases.items():
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                parse_equation(source)

    def test_right_nesting_stays_within_the_stack_bound(self):
        depth = MAX_DEPTH - 1
        equation = parse_equation("z+(" * depth + "z" + ")" * depth)
        self.assertAlmostEqual(run(equation), VARS["z"] * MAX_DEPTH, places=12)


if __name__ == "__main__":
    unittest.main()
