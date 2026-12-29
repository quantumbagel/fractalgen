"""Formula Studio on WebGPU: routing, generated WGSL and parity on a real adapter."""

import base64
import json
import math
import shutil
import subprocess
import unittest
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from fractalgen import View, kernels
from fractalgen import equation_kernel as ek
from fractalgen.equations import parse_equation
from web.acceleration import Accelerator, GPUError

MODULE = (Path(__file__).resolve().parents[1] / "web/gpu_orbits.js").as_uri()
SLIDERS = {"a": 1.25, "b": -0.6}
native = ek.equation_kernel
KERNELS = ("escape_kernel", "newton_kernel", "gray_scott_kernel", "physarum_steps")

# Runs real equation requests on a real device, all validation errors included.
DENO = """
const { createEquations } = await import(Deno.args[0]);
const device = await (await navigator.gpu.requestAdapter()).requestDevice();
const equations = createEquations(device);
const args = JSON.parse(await new Response(Deno.stdin.readable).text())
  .map((arg) => arg?.data === undefined ? arg : new Float64Array(Uint8Array.fromBase64(arg.data).buffer));
device.pushErrorScope('validation');
const packed = await equations(...args);
const error = await device.popErrorScope();
if (error) throw new Error(error.message);
console.log(new Uint8Array(packed.buffer).toBase64());
"""

# Enough of a device to observe caching, limits and dispatches without a GPU.
FAKE = """
const { createEquations, equationShader } = await import(process.argv[1]);
globalThis.GPUBufferUsage = { UNIFORM: 1, STORAGE: 2, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 16 };
globalThis.GPUMapMode = { READ: 1 };
const log = { shaders: [], bands: [], uniforms: [], live: 0 };
const device = {
  limits: { maxStorageBufferBindingSize: 2 ** 27, maxBufferSize: 2 ** 28, maxComputeWorkgroupsPerDimension: 65535 },
  queue: { submit() {}, writeBuffer(b, o, data) { if (data instanceof ArrayBuffer) log.uniforms.push([...new Float32Array(data, 32, 16)]); } },
  createShaderModule: ({ code }) => { log.shaders.push(code); return {}; },
  createComputePipelineAsync: async () => ({ getBindGroupLayout() {} }),
  createBuffer: ({ size }) => { log.live++; return { destroy() { log.live--; }, async mapAsync() {}, unmap() {}, getMappedRange: () => new ArrayBuffer(size) }; },
  createBindGroup: ({ entries }) => { log.bands.push([entries[1].resource.offset, entries[1].resource.size]); },
  createCommandEncoder: () => ({ copyBufferToBuffer() {}, finish() {},
    beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }) }),
};
const equations = createEquations(device);
const render = (program, { size = 256, iterations = 50, values = [0.5] } = {}) => equations(size, size, iterations,
  JSON.stringify(program), false, 0.1, 0.2, 0.3, 2, 0.7, values, new Float64Array(size * size), new Float64Array(size * size));
"""


def node(script):
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", FAKE + script, MODULE],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)


@lru_cache
def has_gpu():
    if not shutil.which("deno"):
        return False
    probe = "Deno.exit((await navigator.gpu?.requestAdapter()) ? 0 : 1)"
    command = ["deno", "eval", "--unstable-webgpu", probe]
    try:
        return not subprocess.run(
            command, capture_output=True, check=False, timeout=30
        ).returncode
    except subprocess.TimeoutExpired:
        return False


def deno_compute(op, *args):
    assert op == "equation"
    payload = [
        {"data": base64.b64encode(arg.astype(np.float64).tobytes()).decode()}
        if isinstance(arg, np.ndarray)
        else arg
        for arg in args
    ]
    proc = subprocess.run(
        ["deno", "eval", "--unstable-webgpu", DENO, MODULE],
        input=json.dumps(payload, allow_nan=False),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return base64.b64decode(proc.stdout)


class EquationCase(unittest.TestCase):
    """Accelerates a stand-in module, so the shared kernel is never replaced."""

    def install(self, compute):
        self.cpu = Mock(side_effect=native)
        self.module = SimpleNamespace(equation_kernel=self.cpu, _split=ek._split)
        api = SimpleNamespace(**dict.fromkeys(KERNELS))
        self.gpu = Accelerator(api, compute, self.module)
        self.gpu.mode = "auto"
        self.cr, self.ci = View(rotation=28).plane(301, 221)

    def arguments(self, source, **options):
        equation = parse_equation(source)
        degree = options.pop("degree", 2.0)
        return {
            "cr": self.cr,
            "ci": self.ci,
            "max_iter": 60,
            "program": equation.program,
            "values": equation.values({n: SLIDERS[n] for n in equation.names}),
            "julia": False,
            "jc": 0.3 - 0.4j,
            "k": 0.7,
            "bailout2": 4.0,
            "log_degree": math.log(degree) if degree > 1 else 0.0,
            "done": np.zeros(len(self.cr), np.uint8),
            **options,
        }


class RoutingTests(EquationCase):
    def setUp(self):
        self.compute = Mock()
        self.install(self.compute)
        self.field = np.ones((*self.cr.shape, 2), np.float32)
        self.compute.return_value = self.field

    def render(self, source="z^2 + a*c + 0.1", **options):
        return self.module.equation_kernel(**self.arguments(source, **options))

    def test_request_has_plain_scalars_and_separate_numbers(self):
        self.render(bailout2=np.float64(9.0))
        op, w, h, *params, values, x, y = self.compute.call_args.args
        self.assertEqual((op, w, h), ("equation", 301, 221))
        self.assertEqual([type(p) for p in params], [int, str, bool, *[float] * 5])
        self.assertEqual(params[-2], 3.0)
        self.assertEqual(
            json.loads(params[1]),
            [
                ["z", 0],
                ["pow", 2],
                ["value", 0],
                ["c", 0],
                ["mul", 0],
                ["add", 0],
                ["value", 1],
                ["add", 0],
            ],
        )
        np.testing.assert_array_equal(values, [1.25, 0.1])
        np.testing.assert_array_equal((x, y), (self.cr, self.ci))

    def test_only_uncertain_points_are_replayed(self):
        self.field[2, 0, 0] = self.field[-1, -1, 0] = -1
        count, escaped = self.render()
        self.assertEqual((count.dtype, escaped.dtype), (np.float64, np.uint8))
        want, _ = native(**self.arguments("z^2 + a*c + 0.1"))
        self.assertEqual(self.cpu.call_args.args[0].shape, (1, 2))
        self.assertEqual((count[2, 0], count[-1, -1]), (want[2, 0], want[-1, -1]))
        self.assertEqual((count[0, 0], self.gpu.refined), (1, 2))

    def test_unsupported_requests_use_the_original_kernel(self):
        for source, options in (
            ("sin(z) + c", {}),
            ("exp(z) + c", {}),
            ("cos(z) + c", {}),
            ("z^2 + c", {"max_iter": 0}),
            ("z^2 + c", {"max_iter": 5001}),
            ("z^2 + c", {"bailout2": 1.0, "degree": 1.0}),
            ("z^2 + c", {"bailout2": 1e8}),
            ("z^2 + c", {"degree": 1.001}),
            ("z^2 + c", {"k": math.nan}),
            ("z^2 + c", {"jc": complex(math.inf, 0)}),
            ("z^2 + c", {"cr": self.cr * 1e-7 - 0.74, "ci": self.ci * 1e-7}),
            ("z^2 + c", {"cr": self.cr[:9], "ci": self.ci[:9]}),
        ):
            with self.subTest(
                source=source, **{k: str(v)[:20] for k, v in options.items()}
            ):
                self.cpu.reset_mock()
                self.render(source, **options)
                self.cpu.assert_called_once()
        self.gpu.mode = "cpu"
        self.render()
        self.compute.assert_not_called()

    def test_invalid_requests_raise_the_original_errors(self):
        for options in (
            {"program": (("z", 0.0), ("tan", 0.0))},
            {"program": (("param", 5.0),)},
            {"program": (("z", 0.0), ("pow", 9.0))},
            {"program": ()},
            {"done": np.zeros(1, np.uint8)},
            {"bailout2": math.nan},
            {"ci": np.zeros((2, 2))},
        ):
            with self.subTest(options=str(options)):
                messages = []
                for kernel in (native, self.module.equation_kernel):
                    with self.assertRaises(ValueError) as caught:
                        kernel(**self.arguments("z", **options))
                    messages.append(str(caught.exception))
                self.assertEqual(*messages)
        self.compute.assert_not_called()

    def test_adapter_limits_and_failures(self):
        self.compute.return_value = None
        self.render()
        self.cpu.assert_called_once()
        self.assertFalse(self.gpu.used)
        self.compute.side_effect = RuntimeError("device lost")
        with self.assertRaisesRegex(GPUError, "device lost"):
            self.render()

    def test_shared_kernel_is_hooked_only_when_explicitly_installed(self):
        saved = {name: getattr(kernels, name) for name in KERNELS}
        with (
            patch.multiple(kernels, **saved),
            patch.object(ek, "equation_kernel", native),
        ):
            Accelerator(SimpleNamespace(**saved), self.compute)
            Accelerator(kernels, self.compute)
            self.assertIs(ek.equation_kernel, native)

            def browser_kernel():
                """Stands in for the kernel web/orbits.py installs."""

            ek.equation_kernel = browser_kernel
            Accelerator(SimpleNamespace(**saved), self.compute)
            self.assertIs(ek.equation_kernel, browser_kernel)
            accelerator = Accelerator(kernels, self.compute, equations=ek)
            self.assertEqual(ek.equation_kernel, accelerator.equation)
            self.assertIs(accelerator.cpu_equation, browser_kernel)
        self.assertIs(ek.equation_kernel, native)


@unittest.skipUnless(shutil.which("node"), "Node required for shader generator tests")
class ShaderTests(unittest.TestCase):
    def test_programs_are_checked_before_they_reach_the_shader(self):
        bad = (
            {},
            [],
            [["add", 0]],
            [["z", 0], ["c", 0]],
            [["constructor", 0]],
            [["sin", 0]],
            [["z", 0], ["z; discard", 0]],
            [["value", "0].x + p.values[1"]],
            [["value", 72]],
            [["value", -1]],
            [["value", 0.5]],
            [["z", 0], ["pow", 9]],
            [["z", 0], ["pow", "2"]],
            [["z", 0]] * 129,
        )
        messages = node(
            f"console.log(JSON.stringify({json.dumps(bad)}"
            ".map((p) => { try { equationShader(p); return ''; } catch (e) { return e.message; } })));"
        )
        for program, message in zip(bad, messages, strict=True):
            with self.subTest(program=str(program)[:60]):
                self.assertRegex(message, "Invalid|postfix|Unsupported")

    def test_pipelines_are_bounded_and_ignore_numbers(self):
        log = node("""
const power = (n) => [['z', 0], ...Array(n).fill(['neg', 0]), ['value', 0], ['add', 0]];
await render(power(0), { values: [0.5] });
await render(power(0), { values: [-7.25] });
const reused = log.shaders.length;
for (let n = 1; n < 32; n++) await render(power(n));
await render(power(0));   // still cached, now the most recent
await render(power(32));  // evicts power(1)
await render(power(0));
const kept = log.shaders.length;
await render(power(1));
console.log(JSON.stringify({ reused, kept, final: log.shaders.length, live: log.live,
  same: log.shaders[0].includes('7.25'), values: log.uniforms.slice(0, 2).map((u) => u[8]) }));
""")
        self.assertEqual(log["values"], [0.5, -7.25])
        self.assertFalse(log["same"])
        self.assertEqual((log["reused"], log["kept"], log["final"]), (1, 33, 34))
        self.assertEqual(log["live"], 0)

    def test_long_renders_are_split_and_limits_respected(self):
        log = node("""
await render([['z', 0], ['pow', 2], ['c', 0], ['add', 0]], { size: 1000, iterations: 5000 });
const bands = log.bands;
device.limits.maxStorageBufferBindingSize = 1000;
const refused = await render([['z', 0]]) === undefined;
console.log(JSON.stringify({ bands, refused }));
""")
        self.assertTrue(log["refused"])
        self.assertGreater(len(log["bands"]), 1)
        end = 0
        for offset, size in log["bands"]:
            self.assertEqual((offset, offset % 256), (end, 0))
            end += size
        self.assertEqual(end, 8_000_000)


@unittest.skipUnless(has_gpu(), "Deno with a WebGPU adapter required")
class HardwareTests(EquationCase):
    def setUp(self):
        self.install(deno_compute)

    def check(self, source, refined=0.4, **options):
        """Compare with the native kernel; ``refined`` caps the replayed share."""
        want, want_escaped = native(**self.arguments(source, **options))
        arguments = self.arguments(source, **options)
        self.gpu.used, self.gpu.refined = False, 0
        got, escaped = self.module.equation_kernel(**arguments)
        self.assertTrue(self.gpu.used)
        self.assertTrue(arguments["done"].all())
        np.testing.assert_array_equal(escaped, want_escaped)
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-3)
        self.assertLessEqual(self.gpu.refined / got.size, refined)

    def test_polynomials_folds_sliders_and_memory(self):
        for source in (
            "z^2 + c",
            "z^3 + a*c",
            "z^8 + c",
            "conj(z)^2 + c",
            "fold(z)^2 + c",
            "fold(z)^2 - z + c",
            "z^2 + re(c) + k*zp",
            "abs(re(z^2)) + i*im(z^2) + c",
            "a*z*(1 - z) + b*c",
            "z^2 + c + n/50",
            "abs(z)*z + c*pi/4",
        ):
            for julia in (False, True):
                with self.subTest(source=source, julia=julia):
                    self.check(source, julia=julia)

    def test_division_and_constant_steps(self):
        for source in (
            "z^2 + c/(z^2 + 3)",
            "(z^3 + c)/(a*z + 4)",
            "1/z + c",
            "z",
            "zp",
            "a",
        ):
            for julia in (False, True):
                with self.subTest(source=source, julia=julia):
                    self.check(source, refined=1.0, julia=julia)

    def test_overflow_is_replayed(self):
        for source in ("z^8*1000000^3 + c", "(z*1000000)^8 + c", "1/(z - z) + c"):
            with self.subTest(source=source):
                self.check(source, refined=1.0, bailout2=1e6)

    def test_smoothing_and_bailouts(self):
        for degree, bailout2 in ((1.0, 4.0), (2.0, 1.21), (2.0, 1e6), (3.0, 100.0)):
            with self.subTest(degree=degree, bailout2=bailout2):
                self.check("z^3 + c", degree=degree, bailout2=bailout2)

    def test_many_iterations(self):
        self.check("z^2 + c", max_iter=2000)
        # Large enough to be split into several submissions.
        self.cr, self.ci = View(rotation=28).plane(960, 540)
        self.check("z^2 + c/(z^2 + 3)", max_iter=5000)


if __name__ == "__main__":
    unittest.main()
