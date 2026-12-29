"""Compiled Formula Studio kernels: what gets compiled, what is reused, same results.

These invariants keep the browser renderer fast without depending on clock speed.
"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from fractalgen import equation_kernel as ek
from fractalgen.equations import parse_equation

native = ek.equation_kernel
ORBITS = (Path(__file__).resolve().parents[1] / "web/orbits.js").as_uri()
ECHO = "z^2 + c + 0.1*a*zp + 0.05*b*conj(z)"

# One worker's lifetime: every request goes to the same module instance. Views sit
# inside larger buffers, as in the Pyodide heap, and must not be written around.
NODE = """
import { readFileSync } from 'node:fs';
let compiled = 0;
const Module = WebAssembly.Module;
WebAssembly.Module = class extends Module {
  constructor(bytes) { super(bytes); compiled++; }
};
const { equationKernel } = await import(process.argv[1]);
const guarded = (Type, data) => {
  const all = new Type(data.length + 2).fill(7);
  all.set(data, 1);
  return all;
};
const inner = (all) => all.subarray(1, all.length - 1);
const { h, w, cr, ci, requests } = JSON.parse(readFileSync(0, 'utf8'));
const blank = new Array(h * w).fill(5);
const results = requests.map(([maxIter, program, values, ...rest]) => {
  const inputs = [cr, ci, values].map((data) => guarded(Float64Array, data));
  const outputs = [guarded(Uint8Array, new Array(h).fill(0)), guarded(Float64Array, blank), guarded(Uint8Array, blank)];
  const before = JSON.stringify(inputs.map((all) => [...all])), start = compiled;
  const [r, i, numbers] = inputs.map(inner);
  equationKernel(h, w, r, i, maxIter, JSON.stringify(program), numbers, ...rest, ...outputs.map(inner));
  return {
    compiled: compiled - start,
    intact: before === JSON.stringify(inputs.map((all) => [...all]))
      && outputs.every((all) => all[0] === 7 && all[all.length - 1] === 7),
    outputs: outputs.map((all) => [...inner(all)]),
  };
});
console.log(JSON.stringify(results));
"""


@unittest.skipUnless(shutil.which("node"), "Node required for JS kernel tests")
class CompiledEquationTests(unittest.TestCase):
    def render(self, *requests, exact=True):
        """Render (source, sliders) pairs in one worker; return the modules compiled by each.

        Results must equal the native ones, unless exact is false: engines may differ
        from libm in the last bit of sin, cos and exp.
        """
        # More pixels than a batch, and not a multiple of it.
        ci, cr = np.mgrid[-1.3:1.3:21j, -1.7:1.5:53j]
        calls = []
        for source, sliders in requests:
            equation = parse_equation(source)
            calls.append((equation.program, equation.values(sliders)))
        payload = {
            "h": cr.shape[0],
            "w": cr.shape[1],
            "cr": cr.ravel().tolist(),
            "ci": ci.ravel().tolist(),
            "requests": [
                (120, program, list(map(float, values)), True, -0.8, 0.156, 0.3, 4.0, 0.0)
                for program, values in calls
            ],
        }
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", NODE, ORBITS],
            input=json.dumps(payload, allow_nan=False),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        results = json.loads(proc.stdout)
        for request, call, result in zip(requests, calls, results, strict=True):
            with self.subTest(request=request):
                self.assertTrue(result["intact"])
                done, counts, escaped = result["outputs"]
                np.testing.assert_array_equal(done, 1)
                if exact:
                    flags = np.zeros(len(cr), np.uint8)
                    want = native(
                        cr, ci, 120, *call, True, -0.8 + 0.156j, 0.3, 4.0, 0.0, flags
                    )
                    np.testing.assert_array_equal(counts, want[0].ravel())
                    np.testing.assert_array_equal(escaped, want[1].ravel())
        return [result["compiled"] for result in results]

    def test_numbers_and_sliders_reuse_the_compiled_formula(self):
        compiled = self.render(
            (ECHO, {"a": 0.15, "b": 0.5}),
            (ECHO, {"a": 0.15, "b": 0.5}),
            (ECHO, {"a": -0.9, "b": 1.7}),
            (ECHO.replace("0.05", "0.3"), {"a": 0.15, "b": 0.5}),
            # The same structure with the sliders swapped.
            (
                ECHO.replace("*a", "*b").replace("*b*conj", "*a*conj"),
                {"a": 0.2, "b": 1.0},
            ),
            (ECHO.replace("^2", "^3"), {"a": 0.15, "b": 0.5}),
        )
        self.assertEqual(compiled, [1, 0, 0, 0, 0, 1])

    def test_only_formulas_that_gain_are_compiled(self):
        compiled = self.render(
            ("z^2 + c", {}),  # has its own loop
            ("z^2 + c + 0.01*n", {}),
            ("(z^3 + c)/(z - 1.5)", {}),
            ("abs(z)*z + c + 0.1*re(z)", {}),
        )
        self.assertEqual(compiled, [0, 1, 1, 1])
        calls = (("c*sin(z)", {}), ("cos(z) + c", {}), ("exp(z) + c", {}))
        self.assertEqual(self.render(*calls, exact=False), [0, 0, 0])

    def test_cache_is_bounded_and_keeps_recent_formulas(self):
        def formula(i):  # 40 different structures
            return f"z^{2 + i % 7} + c" + " + 0.01*z" * (1 + i // 7), {}

        first = [formula(i) for i in range(32)]
        compiled = self.render(
            *first,
            formula(0),  # now the most recent
            formula(32),  # evicts formula 1
            formula(0),
            formula(1),
        )
        self.assertEqual(compiled, [1] * 32 + [0, 1, 0, 1])


if __name__ == "__main__":
    unittest.main()
