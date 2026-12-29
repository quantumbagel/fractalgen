"""Formula Studio's parameter and Julia explorers (gui/static/js/explore.js), run in Node."""

import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fractalgen.equation_kernel import equation_kernel
from fractalgen.equations import parse_equation
from fractalgen.view import View

STATIC = Path(__file__).resolve().parents[1] / "fractalgen/gui/static"


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
class ExploreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for name in ("js", "vendor"):
            shutil.copytree(STATIC / name, cls.root / name)
        (cls.root / "package.json").write_text('{"type": "module"}')

    def run_js(self, body, data=None):
        """Run ``body`` with the module as ``m`` and ``data``; return what it returns."""
        script = (
            "import { readFileSync } from 'node:fs';"
            "const m = await import('./js/explore.js');"
            "const data = JSON.parse(readFileSync(0, 'utf8'));"
            "const drain = (rows) => { for (;;) { const r = rows.next(); if (r.done) return r.value; } };"
            f"const result = await (async () => {{ {body} }})();"
            "console.log(JSON.stringify(result));"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=self.root,
            input=json.dumps(data),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_axes_are_what_the_equation_reads(self):
        cases = [
            ({"equation": "z^2 + c"}, []),
            ({"equation": "z^2 + c", "julia_mode": True}, ["c.re", "c.im"]),
            ({"equation": "b*z^2 + a", "julia_mode": True}, ["a", "b"]),
            (
                {"equation": "a*z^2 + c + k*zp", "julia_mode": True},
                ["a", "c.re", "c.im", "k"],
            ),
            ({"equation": "a*z^2 + c + k*zp", "julia_mode": False}, ["a", "k"]),
        ]
        got = self.run_js(
            "return data.map(m.axesFor);", [params for params, _ in cases]
        )
        self.assertEqual(got, [want for _, want in cases])

    def test_picked_axes_stay_different_and_available(self):
        got = self.run_js(
            "const axes = ['a', 'b', 'k'];"
            "return [[], ['b', 'a'], ['k', 'k'], ['gone', 'a'], ['b', 'gone']].map((p) => m.pickAxes(axes, p));"
        )
        self.assertEqual(
            got, [["a", "b"], ["b", "a"], ["k", "a"], ["b", "a"], ["b", "a"]]
        )

    def test_steps_keep_the_current_value_and_the_limits(self):
        exact, small, zero, large = self.run_js(
            "return [m.around(-0.72691234567, 'c.re'), m.around(1, 'a', 0.2), m.around(0, 'k'), m.around(1e6, 'a')];"
        )
        self.assertEqual(exact, [-0.826912, -0.72691234567, -0.626912])
        self.assertEqual(small, [0.95, 1, 1.05])
        self.assertEqual(zero, [-0.2, 0, 0.2])
        self.assertEqual(large, [750000, 1e6, 1e6])

    def test_placing_values_leaves_the_original_alone(self):
        params = {
            "equation": "a*z^2 + c",
            "coefficients": {"a": 1, "b": 2},
            "c": [0.1, 0.2],
            "k": -0.5,
        }
        got = self.run_js(
            "return [m.place(data, ['a', 'c.im'], [3, 4]), m.place(data, ['c.re', 'k'], [5, 6]), data];",
            params,
        )
        self.assertEqual(
            got,
            [
                {**params, "coefficients": {"a": 3, "b": 2}, "c": [0.1, 4]},
                {**params, "c": [5, 0.2], "k": 6},
                params,
            ],
        )

    def test_adopting_is_one_undo_step(self):
        got = self.run_js(
            """
            globalThis.setTimeout = () => 0; // no preview render
            const { S, resetHistory, undo } = await import('./js/store.js');
            const params = { equation: 'a*z^2 + c', coefficients: { a: 1 }, c: [0.1, 0.2], k: -0.5 };
            S.catalog = { tone_ops: [] };
            S.aspects = [{ id: 'screen', w: 16, h: 9 }];
            S.state = { params, view: { center: [0, 0], half_width: 2 }, post: [], layers: [] };
            S.baseline = structuredClone(S.state);
            resetHistory();
            m.adopt(['a', 'c.re'], [2, 0.3]);
            const used = structuredClone(S.state.params), steps = S.history.undo.length;
            m.adopt(['a', 'c.re'], [3, 0.4]); // at once, but still a step of its own
            const again = S.history.undo.length;
            undo();
            const back = structuredClone(S.state.params);
            undo();
            return { used, steps, again, back, first: S.state.params, left: S.history.undo.length };
            """
        )
        start = {
            "equation": "a*z^2 + c",
            "coefficients": {"a": 1},
            "c": [0.1, 0.2],
            "k": -0.5,
        }
        used = {**start, "coefficients": {"a": 2}, "c": [0.3, 0.2]}
        self.assertEqual(
            got,
            {
                "used": used,
                "steps": 1,
                "again": 2,
                "back": used,
                "first": start,
                "left": 0,
            },
        )

    def test_sketches_match_the_renderer(self):
        w, h, max_iter = 48, 27, 40
        base = {
            "max_iter": max_iter,
            "c": [-0.7269, 0.1889],
            "k": -0.5,
            "julia_mode": False,
            "bailout": 2,
            "degree": 2,
            "coefficients": {},
        }
        view = {"center": [-0.5, 0.1], "half_width": 1.8, "rotation": 0, "fit": "fill"}
        cases = [
            ({**base, "equation": "z^2 + c"}, view),
            (
                {
                    **base,
                    "equation": "a*z^3 + c + b*zp",
                    "coefficients": {"a": 1.2, "b": 0.3},
                    "degree": 3,
                },
                {**view, "rotation": 30, "fit": "cover"},
            ),
            (
                {**base, "equation": "z^2 + c + k*zp", "julia_mode": True},
                {**view, "center": [0, 0]},
            ),
            (
                {
                    **base,
                    "equation": "c*sin(z) + 0.1/z",
                    "julia_mode": True,
                    "bailout": 50,
                    "degree": 1,
                },
                {**view, "half_width": 4, "fit": "contain"},
            ),
            (
                {**base, "equation": "exp(z)*c + 0.01*n", "bailout": 1e6},
                {**view, "half_width": 6},
            ),
        ]
        results = self.run_js(
            "return data.cases.map(([p, v]) => [...drain(m.trace(p, v,"
            " m.sketchExtents(v, data.w / data.h, data.w / data.h), data.w, data.h))]);",
            {"cases": cases, "w": w, "h": h},
        )
        for (params, frame), counts in zip(cases, results, strict=True):
            with self.subTest(equation=params["equation"]):
                equation = parse_equation(params["equation"])
                x, y = View.from_dict(frame).plane(w, h)
                want, escaped = equation_kernel(
                    x,
                    y,
                    max_iter,
                    equation.program,
                    equation.values(params["coefficients"]),
                    params["julia_mode"],
                    complex(*params["c"]),
                    params["k"],
                    params["bailout"] ** 2,
                    math.log(params["degree"]),
                    np.zeros(h, np.uint8),
                )
                got = np.array(counts).reshape(h, w)
                self.assertGreater(escaped.sum(), 100)
                # Rounding may tip a chaotic orbit or two, but no more than that.
                close = np.where(escaped == 1, np.abs(got - want) < 1e-6, got == -1)
                self.assertGreater(close.mean(), 0.995)

    def test_sketches_show_the_middle_of_the_frame(self):
        view = {"half_width": 2, "fit": "fill"}
        tall, wide = self.run_js(
            "return [m.sketchExtents(data, 0.5, 0.75), m.sketchExtents(data, 3, 1.5)];",
            view,
        )
        self.assertEqual(tall, [2, 2 / 0.75])
        np.testing.assert_allclose(wide, [1, 2 / 3])

    def test_colors(self):
        got = self.run_js(
            """
            const counts = Float64Array.of(-1, 1, 2, 3, 4);
            const plain = { gamma: 1, interior: [1, 0, 0] };
            return [
              m.paint(counts, plain, ['000000', '#ffffff']),
              m.paint(counts, plain, ['000000', '0000ff', 'ffffff'], [0, 0.25, 1]),
              m.paint(counts, { ...plain, coloring: 'smooth', density: 0.25 }, ['000000', 'ffffff']),
              m.paint(counts, plain, null),
            ].map((pixels) => Array.from({ length: 5 }, (_, i) => [...pixels.slice(i * 4, i * 4 + 4)]));
            """
        )
        grey = lambda *levels: [[v, v, v, 255] for v in levels]
        red = [[255, 0, 0, 255]]
        self.assertEqual(got[0], red + grey(64, 128, 191, 255))
        self.assertEqual(
            got[1],
            red
            + [[0, 0, 255, 255], [85, 85, 255, 255], [170, 170, 255, 255], [255] * 4],
        )
        self.assertEqual(got[2], red + grey(64, 128, 191, 0))
        self.assertEqual(got[3], got[0])

    def test_sketching_goes_in_order_and_stops_when_stale(self):
        got = self.run_js(
            """
            const look = { view: { center: [0, 0] }, extents: [2, 1], stops: null, positions: null,
              params: { equation: 'a*z^2 + b', coefficients: { a: 1, b: 0 } } };
            const grid = () => ({ ids: ['a', 'b'], width: 8, height: 4,
              cells: [[1, 0], [1, 5], [2, 0]].map((values) => ({ values, pixels: null })) });
            const seen = async (alive) => {
              const g = grid(), log = [];
              await m.sketch(g, look, () => alive(log), () => log.push(g.cells.filter((c) => c.pixels).length));
              return { log, blank: g.cells.map((c) => c.blank ?? null) };
            };
            const real = performance.now;
            const all = await seen(() => true);
            let t = 0;
            performance.now = () => (t += 100); // every row is its own slice
            const stale = await seen((log) => log.length < 1);
            performance.now = real;
            const never = await seen(() => false);
            return [all, stale, never, look.params.coefficients];
            """
        )
        self.assertEqual(got[0], {"log": [1, 2, 3], "blank": [True, False, True]})
        self.assertEqual(got[1], {"log": [1], "blank": [True, None, None]})
        self.assertEqual(got[2], {"log": [], "blank": [None, None, None]})
        self.assertEqual(got[3], {"a": 1, "b": 0})

    def test_julia_picker_starts_from_what_is_on_screen(self):
        c, deep = [-0.7269, 0.1889], [-0.743643887, 0.131825904]
        near, wide = (
            {"center": deep, "half_width": 0.0018},
            {"center": [-0.55, 0], "half_width": 1.85},
        )
        cases = [
            ({"c": c}, near, deep),
            ({"c": c, "julia_mode": True}, near, c),
            ({"c": c}, wide, c),
            ({"c": [1e300, -1e300]}, wide, [17.6, -17.6]),
            ({"c": [None, "1"]}, wide, [0, 0]),
            ({"c": "oops"}, wide, [0, 0]),
            ({}, wide, [0, 0]),
        ]
        got = self.run_js(
            "return data.map(([p, v]) => m.startAt(p, v));",
            [case[:2] for case in cases],
        )
        for start, (*_, want) in zip(got, cases, strict=True):
            np.testing.assert_allclose(start, want)

    def test_julia_framing_replaces_only_views_that_would_not_show_it(self):
        deep = {
            "center": [-0.74, 0.13],
            "half_width": 0.0018,
            "rotation": 30,
            "fit": "cover",
        }
        good = {"center": [0, 0.05], "half_width": 1.45, "rotation": 20, "fit": "cover"}
        far = {**good, "center": [9, 0]}
        on = {"julia_mode": True, "bailout": 2}
        fresh = {"center": [0, 0], "half_width": 2.5, "rotation": 0, "fit": "fill"}
        cases = [
            ({"bailout": 2}, deep, 2, fresh),
            ({"bailout": 2}, good, 2, fresh),  # framed for the map of c, not for z
            (on, deep, 2, fresh),
            (on, far, 2, fresh),
            (on, good, 2, good),
            (on, deep, 0.5, {**fresh, "half_width": 1.25}),
            ({**on, "bailout": 50}, deep, 2, {**fresh, "half_width": 5}),
            ({**on, "bailout": "x"}, deep, 2, fresh),
        ]
        got = self.run_js(
            "return data.map(([p, v, a]) => m.juliaView(p, v, a));",
            [case[:3] for case in cases],
        )
        self.assertEqual(got, [case[3] for case in cases])

    def test_using_a_julia_constant_is_one_undo_step(self):
        params = {"equation": "z^2 + c", "c": [0.1, 0.2], "julia_mode": False}
        view = {"center": [-0.74, 0.13], "half_width": 0.0018}
        got = self.run_js(
            """
            globalThis.setTimeout = () => 0; // no preview render
            const { S, resetHistory, undo } = await import('./js/store.js');
            S.catalog = { tone_ops: [] };
            S.aspects = [{ id: 'screen', w: 16, h: 9 }];
            S.state = { ...structuredClone(data), post: [], layers: [] };
            S.baseline = structuredClone(S.state);
            resetHistory();
            const look = () => structuredClone({ params: S.state.params, view: S.state.view });
            m.adoptJulia([-0.8, 0.156], { center: [0, 0], half_width: 2 });
            const used = look(), steps = S.history.undo.length;
            undo();
            return [used, steps, look()];
            """,
            {"params": params, "view": view},
        )
        used = {
            "params": {**params, "c": [-0.8, 0.156], "julia_mode": True},
            "view": {"center": [0, 0], "half_width": 2},
        }
        self.assertEqual(got, [used, 1, {"params": params, "view": view}])

    def test_live_sketches_skip_to_the_newest_and_cancel(self):
        got = self.run_js(
            """
            const log = [], waiting = [];
            const show = m.latestOnly(async (look, alive) => {
              log.push(`start ${look.id}`);
              await new Promise((resolve) => waiting.push(resolve));
              log.push(`${alive() ? 'end' : 'cancel'} ${look.id}`);
            });
            const finish = async () => { waiting.shift()?.(); await new Promise((r) => setTimeout(r)); };
            for (const id of [1, 2, 3]) show({ id, base: 'a' });
            await finish(); // 1 still shows, then 3 without 2
            show({ id: 4, base: 'b' });
            await finish(); // another equation, so 3 is no use
            show(null);
            await finish(); // closed
            show({ id: 5, base: 'b' });
            await finish();
            return log;
            """
        )
        self.assertEqual(
            got,
            [
                "start 1",
                "end 1",
                "start 3",
                "cancel 3",
                "start 4",
                "cancel 4",
                "start 5",
                "end 5",
            ],
        )

    def test_malformed_shared_values_still_sketch(self):
        good = {"equation": "a*z^2 + c", "coefficients": {"a": 1}, "julia_mode": True}
        junk = {
            "c": ["x", None],
            "k": {},
            "max_iter": "many",
            "bailout": None,
            "degree": "two",
            "density": "x",
            "gamma": [],
            "interior": None,
        }
        got = self.run_js(
            """
            return data.map((params) => {
              const counts = drain(m.trace(params, { center: [0, 0] }, [2, 2], 16, 16));
              return [[...counts], [...m.paint(counts, params, 'oops', 'oops')]];
            });
            """,
            [
                good,
                {**good, **junk},
                {**good, "coefficients": "oops", "interior": "red"},
            ],
        )
        self.assertEqual(got[1], got[0])  # as if the bad values were left out
        self.assertEqual({len(pixels) for _, pixels in got}, {16 * 16 * 4})
        self.assertGreater(len(set(got[0][0])), 4)


if __name__ == "__main__":
    unittest.main()
