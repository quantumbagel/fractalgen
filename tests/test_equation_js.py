"""The studio's formula checker and mutations (gui/static/js/equation.js), run in Node.

``fractalgen.equations`` is the reference: both parsers must accept the same text
and turn it into the same program.
"""

import json
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fractalgen.equations import MAX_DEPTH, MAX_LENGTH, MAX_OPS, parse_equation

SOURCE = (
    Path(__file__).resolve().parents[1] / "fractalgen/gui/static/js/equation.js"
).read_text(encoding="utf-8")

# Replaces Math.random with a seeded generator, so a failure can be reproduced.
SEEDED = """
let state = 0;
const seed = (value) => { state = value >>> 0; };
Math.random = () => {
  state = (state + 0x6D2B79F5) >>> 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
"""

VALID = [
    "z^2 + c",
    "z**2+c",
    "-z^2",
    "(-z)^2",
    "--z^2",
    "-z*c",
    "-(z*c)",
    "z*-c",
    "z - -c",
    "z - c - k",
    "z - (c - k)",
    "z / c / k",
    "z / (c / k)",
    "z/c*k",
    "(z^2)^3",
    "z^(2)",
    "z^((8))",
    "z^02",
    "z^1",
    "sin (z)^2",
    "-sin(-z)",
    "fold(z)^2 - fold(z) + c",
    "abs(re(z^2)) + i*im(z^2) + c",
    "conj(z)^2 + c + k*zp + n",
    "j*pi*e*i",
    "007 + 01.50 + .5 + 5. + 1.5e-3 + 2E+3 + 1.e2 + 0",
    "1000000*z",
    "b*z + a*c + t",
    "a+b+d+f+g+h+l+m",
    "z\n^2\t+\u00a0c\u3000",
    "z\x1c+\x85c",
    "z" + " " * (MAX_LENGTH - 1),
    "-" * (MAX_DEPTH - 1) + "z",
    "(" * MAX_DEPTH + "z" + ")" * MAX_DEPTH,
    "z+(" * (MAX_DEPTH - 1) + "z" + ")" * (MAX_DEPTH - 1),
    "+".join("z" * MAX_DEPTH),
]

# Formula, then what the message has to say. Positions count from 1.
INVALID = [
    ("", "empty"),
    (" \n", "empty"),
    ("2z", "Missing operator between '2' and 'z' at position 2"),
    ("2e", "Missing operator"),
    ("z c", "position 3.*'\\*'"),
    ("z(c)", "Missing operator"),
    ("(z)(c)", "Missing operator between '\\)' and '\\('"),
    ("1.2.3", "Missing operator"),
    ("z + sine(z)", "'sine' at position 5; did you mean 'sin'"),
    ("Z^2", "use 'z'"),
    ("c + Sin(z)", "position 5.*use 'sin'"),
    ("zc", "products need '\\*'"),
    ("alpha*z", "Sliders are single letters"),
    ("tan(z)", "Unknown name 'tan'.*functions are sin, cos"),
    ("sin z", "'sin' needs parentheses at position 1"),
    ("z + sin", "needs parentheses at position 5"),
    ("sin()", "exactly one value"),
    ("|z|", "write abs\\(z\\)"),
    ("[z]", "use parentheses"),
    ("sin(z, c)", "',' at position 6"),
    ("z^2 + (c", "missing 1 closing.*position 7"),
    ("z)", "without a matching '\\(' at position 2"),
    ("z)+(c", "without a matching"),
    ("()", "Empty parentheses"),
    ("z +", "value after '\\+' at position 3"),
    ("(z + ) * c", "before '\\)' at position 6"),
    ("*z", "before '\\*' at position 1"),
    ("z // c", "before '/' at position 4"),
    ("z * * 2", "before '\\*' at position 5"),
    ("z *^ 2", "every operator"),
    ("+z", "leading '\\+'.*position 1"),
    ("z*(+c)", "leading '\\+'.*position 4"),
    ("1e7*z", "too large at position 1"),
    ("z + 1000000.5", "too large at position 5"),
    ("1e999", "too large"),
    *(
        (f"z^{power}", "whole numbers from 1 to 8")
        for power in [
            "0",
            "9",
            "-1",
            "2.0",
            "1e0",
            "c",
            "a",
            "2^2",
            "(1+1)",
            "sin(2)",
            "pi",
            "99999999",
        ]
    ),
    ("a+b+d+f+g+h+l+m+o", "more than 8 sliders"),
    ("z" + " " * MAX_LENGTH, "257 characters long; the limit is 256"),
    ("(" * 33 + "z" + ")" * 33, "nested parentheses"),
    ("-" * MAX_DEPTH + "z", "32 levels"),
    ("+".join("z" * (MAX_DEPTH + 1)), "32 levels"),
    ("*".join(["(" + "+".join("z" * 20) + ")"] * 4), "128 operations"),
    ("z.real", "'\\.' at position 2"),
    ("(z).constructor", "Unsupported character"),
    ("constructor", "Unknown name"),
    ("__proto__", "Unknown name"),
    ("toString()", "Unknown name"),
    ("eval(z)", "Unknown name 'eval'"),
    ("alert`z`", "Unknown name"),
    ("1_000", "Unknown name '_000'"),
    ("0x10", "Unknown name 'x10'"),
    ("z % 2", "'%' at position 3"),
    ("z; c", "';' at position 2"),
    ("'z'", "Unsupported character"),
    ("\uff5a + c", "Unsupported character"),
    ("\u0663*z", "Unsupported character"),
    ("z\ufeff", "U\\+FEFF at position 2"),
    ("z\0", "U\\+0000 at position 2"),
    ("z + \U0001f600", "\U0001f600' at position 5"),
]

TEMPLATES = [
    "z^2 + c",
    "fold(z)^2 + c",
    "fold(z)^2 - fold(z) + c",
    "conj(z)^2 + c",
    "z^2 + re(c) + k*zp",
    "abs(re(z^2)) + i*im(z^2) + c",
    "z^3 + c",
    "z^4 + c",
    "c*sin(z)",
]
AWKWARD = [
    "-z^2",
    "z",
    "2",
    "a",
    "z^8+c",
    "1/z",
    "exp(exp(z))",
    "a*z^2 + b*c - d*zp",
    "a+b+d+f+g+h+l+m",
    "-" * (MAX_DEPTH - 1) + "z",
    "(((z)))^(2) - (-c)",
    "z^2+c" + "+0.001*z*c" * 20,
]


def python_result(source):
    """``[names, program]`` in the shape Node reports, or None when invalid."""
    try:
        equation = parse_equation(source)
    except ValueError:
        return None
    return [list(equation.names), [list(item) for item in equation.program]]


def compute(source, z, c, zp, k, n, slider=1.0):
    """Reference evaluation of a formula on complex arrays."""
    equation = parse_equation(source)
    leaves = {"z": z, "c": c, "zp": zp, "k": k, "n": n, "i": 1j}
    unary = {
        "neg": np.negative,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "abs": np.abs,
        "conj": np.conj,
        "re": np.real,
        "im": np.imag,
        "fold": lambda v: np.abs(np.real(v)) + 1j * np.abs(np.imag(v)),
    }
    binary = {
        "add": np.add,
        "sub": np.subtract,
        "mul": np.multiply,
        "div": np.divide,
    }
    stack = []
    for opcode, value in equation.program:
        if opcode in leaves:
            stack.append(np.broadcast_to(leaves[opcode], z.shape).astype(complex))
        elif opcode in ("const", "param"):
            constant = value if opcode == "const" else slider
            stack.append(np.full(z.shape, constant, complex))
        elif opcode == "pow":
            stack.append(stack.pop() ** int(value))
        elif opcode in unary:
            stack.append(unary[opcode](stack.pop()).astype(complex))
        else:
            right = stack.pop()
            stack.append(binary[opcode](stack.pop(), right))
    return stack[0]


def escape_counts(source, julia, steps=40):
    """Plain escape times over a whole-set view; ``steps`` means it never escaped."""
    y, x = np.mgrid[-1.5:1.5:40j, -2.0:1.6:48j]
    pixels = x + 1j * y
    z, c = (pixels, np.full_like(pixels, julia)) if julia else (0 * pixels, pixels)
    zp = 0 * pixels
    counts = np.full(pixels.shape, steps)
    with np.errstate(all="ignore"):
        for n in range(steps):
            escaped = ~(np.abs(z) <= 2)
            counts[escaped & (counts == steps)] = n
            z = np.where(escaped, np.nan, z)
            z, zp = compute(source, z, c, zp, -0.5, n), z
    return counts


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
class EquationJsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        # The copy also exposes the parser's program; the shipped module keeps it private.
        (cls.root / "equation.mjs").write_text(
            SOURCE + "\nexport { parse, print };\n", encoding="utf-8"
        )

    def node(self, body, data=None):
        """Run ``body`` with the module as ``m`` and ``data``; return what it returns."""
        script = (
            "import { readFileSync } from 'node:fs';\n"
            "import * as m from './equation.mjs';\n"
            f"{SEEDED}\n"
            "const data = JSON.parse(readFileSync(0, 'utf8'));\n"
            "const attempt = (f) => { try { return f(); } catch (e) {"
            " return { error: e.message, plain: e.constructor === Error }; } };\n"
            f"const result = (() => {{ {body} }})();\n"
            "console.log(JSON.stringify(result));"
        )
        (self.root / "run.mjs").write_text(script, encoding="utf-8")
        proc = subprocess.run(
            ["node", "run.mjs"],
            cwd=self.root,
            input=json.dumps(data),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def programs(self, sources):
        results = self.node(
            "return data.map((s) => attempt(() => {"
            " const p = m.parse(s); return [p.names, p.program]; }));",
            sources,
        )
        return [None if isinstance(r, dict) else r for r in results]

    def assert_parity(self, sources):
        for source, got in zip(sources, self.programs(sources), strict=True):
            want = python_result(source)
            if got != want:
                self.fail(f"{source!r}\nPython: {want}\nJS:     {got}")

    def mutate(self, sources, seeds=1, count=6):
        """``{source: [mutations for each seed]}``."""
        results = self.node(
            "return data.sources.map((s) => Array.from({ length: data.seeds },"
            " (_, i) => { seed(i + 1); return m.mutations(s, data.count); }));",
            {"sources": sources, "seeds": seeds, "count": count},
        )
        return dict(zip(sources, results, strict=True))

    def test_module_is_self_contained_and_never_runs_text(self):
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", SOURCE, flags=re.DOTALL)
        for banned in (
            r"\beval\b",
            r"\bFunction\s*\(",
            r"\bimport\b",
            r"\bdocument\b",
            r"\bwindow\b",
        ):
            self.assertIsNone(re.search(banned, code), banned)
        self.assertEqual(
            re.findall(r"^export function (\w+)", SOURCE, re.MULTILINE),
            ["analyzeEquation", "mutations"],
        )

    def test_valid_formulas_match_python(self):
        for source in VALID + TEMPLATES + AWKWARD:
            self.assertIsNotNone(python_result(source), source)
        self.assert_parity(VALID + TEMPLATES + AWKWARD)

    def test_invalid_formulas_say_what_to_fix(self):
        sources = [source for source, _ in INVALID]
        results = self.node(
            "return data.map((s) => attempt(() => m.analyzeEquation(s)));", sources
        )
        for (source, message), result in zip(INVALID, results, strict=True):
            with self.subTest(source=source):
                self.assertIsNone(python_result(source))
                self.assertIsInstance(result, dict)
                self.assertTrue(result["plain"])
                self.assertRegex(result["error"], message)

    def test_analyze_returns_sorted_slider_names(self):
        got = self.node(
            "return data.map(m.analyzeEquation);",
            ["t*z + a + m*a", "z^2 + c + k*zp + n*i*j*e*pi"],
        )
        self.assertEqual(got, [["a", "m", "t"], []])

    def test_non_text_is_rejected(self):
        got = self.node(
            "return [undefined, null, 2, ['z'], {}].flatMap((s) =>"
            " [attempt(() => m.analyzeEquation(s)), attempt(() => m.mutations(s))]);"
        )
        for result in got:
            self.assertIn("must be text", result["error"])

    def test_random_formulas_match_python(self):
        rng = random.Random(7)
        leaves = [
            "z",
            "c",
            "zp",
            "k",
            "n",
            "i",
            "j",
            "e",
            "pi",
            "a",
            "b",
            "t",
            "2",
            "0.5",
            ".25",
            "3.",
            "1e-3",
            "007",
        ]
        functions = ["sin", "cos", "exp", "abs", "conj", "re", "im", "fold"]

        def formula(depth):
            if depth == 0 or rng.random() < 0.15:
                return rng.choice(leaves)
            kind = rng.randrange(6)
            inside = formula(depth - 1)
            if kind == 0:
                return f"{rng.choice(functions)}({inside})"
            if kind == 1:
                return f"-{inside}"
            if kind == 2:
                return f"({inside}){rng.choice(['^', '**', ' ^ '])}{rng.randint(1, 8)}"
            if kind == 3:
                return f"({inside})"
            return inside + rng.choice(["+", " - ", "*", " / "]) + formula(depth - 1)

        grown = [formula(rng.randint(1, 6)) for _ in range(1500)]
        pieces = [*leaves, *functions, *"+-*/^()()()", "**", " ", "9", "zz", "$"]
        noise = ["".join(rng.choices(pieces, k=rng.randint(1, 7))) for _ in range(3000)]
        damaged = []
        for source in grown:
            spot = rng.randrange(len(source))
            damaged.append(
                source[:spot] + rng.choice(["", *pieces]) + source[spot + 1 :]
            )
        sources = grown + noise + damaged
        valid = sum(python_result(source) is not None for source in sources)
        self.assertGreater(valid, 1000)
        self.assertGreater(len(sources) - valid, 1000)
        self.assert_parity(sources)

    def test_printing_keeps_the_program(self):
        sources = VALID + TEMPLATES + AWKWARD
        printed = self.node(
            "return data.map((s) => m.print(m.parse(s).tree));", sources
        )
        for source, text in zip(sources, printed, strict=True):
            self.assertEqual(python_result(text), python_result(source), text)

    def test_mutations_are_valid_distinct_and_new(self):
        rng = np.random.default_rng(3)
        z, c, zp = rng.uniform(-1, 1, (3, 16)) + 1j * rng.uniform(-1, 1, (3, 16))
        for source, runs in self.mutate(TEMPLATES + AWKWARD, seeds=8).items():
            for made in runs:
                self.assertLessEqual(len(made), 6)
                self.assertEqual(len(set(made)), len(made))
                values = []
                for text in [source, *made]:
                    with self.subTest(source=source, text=text):
                        equation = parse_equation(text)
                        self.assertLessEqual(len(text), MAX_LENGTH)
                        self.assertLessEqual(len(equation.program), MAX_OPS)
                        with np.errstate(all="ignore"):
                            value = compute(text, z, c, zp, 0.7, 3, slider=0.8)
                        for other in values:
                            self.assertFalse(
                                np.allclose(value, other, rtol=1e-9, atol=0)
                            )
                        values.append(value)
                for text in made:
                    self.assertIn(("z", 0.0), parse_equation(text).program)
                    # No new sliders appear: their value would be a guess.
                    self.assertLessEqual(
                        set(parse_equation(text).names),
                        set(parse_equation(source).names),
                    )

    def test_every_template_gets_a_full_varied_set(self):
        for source, runs in self.mutate(TEMPLATES, seeds=8).items():
            with self.subTest(source=source):
                self.assertEqual([len(made) for made in runs], [6] * 8)
                self.assertGreater(len({text for made in runs for text in made}), 24)
        everything = " ".join(
            text
            for made in self.mutate(["z^2 + c"], seeds=20)["z^2 + c"]
            for text in made
        )
        for feature in ("^3", "conj(", "fold(", "sin(", "cos(", "exp(", "zp", "c^2"):
            self.assertIn(feature, everything)

    def test_mutations_keep_escaping(self):
        steps = 40
        for julia in (None, -0.7269 + 0.1889j):
            for runs in self.mutate(TEMPLATES[:-1], seeds=4).values():
                for text in (text for made in runs for text in made):
                    with self.subTest(text=text, julia=julia):
                        counts = escape_counts(text, julia, steps)
                        self.assertLess(np.mean(counts == steps), 0.85)
                        self.assertGreater(np.mean(counts > 3), 0.03)
                        self.assertGreaterEqual(len(np.unique(counts)), 4)

    def test_repeated_evolution_stays_valid_and_short(self):
        chains = self.node(
            "return [1, 2, 3, 4].map((s) => { seed(s); const chain = ['z^2 + c'];"
            " for (let i = 0; i < 40; i++) {"
            " const next = m.mutations(chain.at(-1), 1)[0];"
            " if (!next) break; chain.push(next); } return chain; });"
        )
        for chain in chains:
            self.assertEqual(len(chain), 41)
            for text in chain:
                parse_equation(text)
                self.assertLessEqual(len(text), 120)

    def test_count_is_respected_and_capped(self):
        got = self.node(
            "seed(1); return [0, 1, 3, 2.9, -4, NaN, '2', 1e9].map("
            "(n) => m.mutations('z^2 + c', n).length).concat(m.mutations('z^2 + c').length);"
        )
        self.assertEqual(got, [0, 1, 3, 2, 0, 0, 2, 24, 6])

    def test_mutations_vary_between_calls(self):
        first, second = self.mutate(["z^2 + c"], seeds=2)["z^2 + c"]
        self.assertNotEqual(first, second)

    def test_mutating_an_invalid_formula_explains_why(self):
        result = self.node("return attempt(() => m.mutations('z^2 + foo'));")
        self.assertRegex(result["error"], "Unknown name 'foo' at position 7")


if __name__ == "__main__":
    unittest.main()
