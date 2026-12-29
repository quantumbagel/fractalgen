"""The graph view's wiring, edits and layout (gui/static/js/graph.js), run in Node."""

import json
import shutil
import subprocess
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

from fractalgen.gui import server as gui

STATIC = Path(__file__).resolve().parents[1] / "fractalgen/gui/static"

# A page with the real catalog and store. Rendering is never answered: these tests end first.
PAGE = """
import { readFileSync } from 'node:fs';
const input = JSON.parse(readFileSync(0, 'utf8'));
globalThis.window = { devicePixelRatio: 1, screen: { width: 1600, height: 900 } };
globalThis.history = { replaceState() {} };
globalThis.location = { hash: '' };
const store = await import('./js/store.js');
const graph = await import('./js/graph.js');
const { setTransport } = await import('./js/util.js');
setTransport(() => new Promise(() => {}));
const { S } = store;
S.catalog = input.catalog;
store.buildAspects();
const load = (state) => { S.state = store.normalizeState(structuredClone(state)); S.baseline = structuredClone(S.state); store.resetHistory(); };
const layer = (id, more = {}) => ({ id, type: 'text', text: id, fill: 'ffffff', ...more });
const fx = (id, op = 'vignette', more = {}) => ({ id, op, value: 0.3, ...more });
load(input.state);
S.state.layers = [layer('a'), layer('b')];
S.state.post = [fx('x'), fx('y', 'contrast')];
store.resetHistory();
const ids = () => graph.buildGraph().flow.map((n) => n.id);
const link = (from, to) => { const { node, index, error, same } = graph.connect(graph.buildGraph(), from, to);
                             return error ? 'error' : same ? 'same' : [node.id, index]; };
"""


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for name in ("js", "vendor"):
            shutil.copytree(STATIC / name, cls.root / name)
        (cls.root / "package.json").write_text('{"type": "module"}')
        cls.page = {
            "catalog": gui.catalog(),
            "state": gui.recipe_state("julia_dragon", 64, 36),
        }

    def run_js(self, script, **data):
        """What ``script`` leaves in ``out``."""
        proc = subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                PAGE
                + script
                + "\nprocess.stdout.write(JSON.stringify(out), () => process.exit());",
            ],
            cwd=self.root,
            input=json.dumps({**self.page, **data}),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode:
            raise AssertionError(proc.stderr)
        return json.loads(proc.stdout)

    def test_blocks_follow_the_renderer(self):
        # recipe.py renders apply_post(apply_layers(rgb, layers), post).
        out = self.run_js("""
          const g = graph.buildGraph();
          const out = [g.nodes.map((n) => n.id), g.wires.map((w) => [w.from, w.to, w.port])];
        """)
        flow = ["color", "layer:a", "layer:b", "fx:x", "fx:y", "output"]
        self.assertEqual(out[0], ["frame", "parameters", "generator", *flow])
        self.assertEqual(
            out[1],
            [
                ["frame", "generator", 0],
                ["parameters", "generator", 1],
                ["generator", "color", 0],
                *([a, b, 0] for a, b in pairwise(flow)),
            ],
        )

    def test_code_preserves_surviving_node_and_discovers_new_coefficient(self):
        out = self.run_js("""
          const next = structuredClone(S.state);
          next.layers = [{type: 'text', text: 'b', fill: 'ffffff'}];
          next.params.equation = 'z^2 + a*c';
          next.params.coefficients = null;
          store.applySourceState(next);
          const a = graph.parameterRows().rows.find(r => r.spec.label === 'a');
          const out = [S.state.layers[0].id, a.value];
          a.set(0.75);
          out.push(S.state.params.coefficients.a);
          store.undo(); store.undo();
          out.push(S.state.layers.map(l => l.id), S.state.params.equation);
        """)
        self.assertEqual(out, ["b", 0, 0.75, ["a", "b"], ""])

    def test_cutouts_also_read_the_picture(self):
        out = self.run_js("""
          S.state.layers = [layer('a'), layer('b', { fill: undefined }), layer('c', { fill: 'fractal', enabled: false })];
          const g = graph.buildGraph();
          const out = [g.wires.filter((w) => w.fill).map((w) => [w.from, w.to]), g.nodes.filter((n) => n.off).map((n) => n.id)];
        """)
        self.assertEqual(out, [[["color", "layer:b"]], ["layer:c"]])

    def test_every_generator_has_a_graph(self):
        out = self.run_js("""
          const out = Object.keys(S.catalog.generators).map((name) => {
            load(store.blankState(name));
            const { nodes } = graph.buildGraph();
            const { rows, more } = graph.parameterRows();
            return [name, nodes.map((n) => n.id), rows.every((r) => Number.isFinite(r.value)), rows.length + more];
          });
        """)
        for name, nodes, finite, _ in out:
            with self.subTest(name):
                view = self.page["catalog"]["generators"][name]["uses_view"]
                self.assertEqual("frame" in nodes, view)
                self.assertEqual(
                    nodes[-4:], ["parameters", "generator", "color", "output"]
                )
                self.assertTrue(finite)

    def test_connections(self):
        cases = {
            ("fx:y", "fx:x"): ["fx:x", 1],  # x now reads y
            ("fx:x", "output"): ["fx:x", 1],
            ("layer:b", "layer:a"): ["layer:a", 1],
            ("color", "layer:b"): ["layer:b", 0],
            ("layer:b", "fx:y"): ["fx:y", 0],
            ("color", "layer:a"): "same",
            ("frame", "generator"): "same",
            ("fx:x", "layer:a"): "error",  # layers are drawn first
            ("layer:a", "fx:x"): "error",  # would run an effect before layer b
            ("layer:a", "output"): "error",
            ("color", "output"): "error",  # skips blocks
            ("color", "fx:x"): "error",
            ("generator", "fx:x"): "error",
            ("frame", "color"): "error",
            ("output", "color"): "error",
            ("fx:x", "generator"): "error",
            ("fx:x", "fx:x"): "error",
            ("gone", "fx:x"): "error",
        }
        out = self.run_js(
            "const out = input.links.map(([a, b]) => link(a, b));", links=list(cases)
        )
        self.assertEqual(dict(zip(cases, out)), cases)

    def test_every_allowed_connection_is_what_results(self):
        out = self.run_js("""
          const all = graph.buildGraph().nodes.map((n) => n.id), out = [];
          const { layers, post } = structuredClone(S.state);
          for (const from of all) for (const to of all) {
            Object.assign(S.state, structuredClone({ layers, post }));
            const g = graph.buildGraph();
            const { node, index } = graph.connect(g, from, to);
            if (!node) continue;
            (node.list === 'post' ? store.reorderEffect : store.reorderLayer)(node.item.id, index);
            out.push([from, to, graph.buildGraph().wires.some((w) => w.from === from && w.to === to)]);
          }
        """)
        self.assertGreater(len(out), 4)
        self.assertEqual([row for row in out if not row[2]], [])

    def test_inserting_is_one_undo_step(self):
        out = self.run_js("""
          const out = [];
          const add = (option, after) => {
            const before = ids(), steps = S.history.undo.length;
            const id = graph.insertBlock(option, after);
            const now = ids(), was = now[now.indexOf(id) - 1];
            const added = S.history.undo.length - steps;
            store.undo();
            out.push([was, added, JSON.stringify(ids()) === JSON.stringify(before)]);
          };
          const effect = { list: 'post', name: 'bloom' }, shape = { list: 'layers', name: 'shape' };
          add(effect, 'layer:b'); add(effect, 'fx:x'); add(effect, null); add(effect, 'color');
          add(shape, 'color'); add(shape, 'layer:a'); add(shape, null); add(shape, 'fx:x');
        """)
        self.assertEqual(
            [row[0] for row in out],
            [
                "layer:b",
                "fx:x",
                "fx:y",
                "fx:y",  # not possible after color, so it goes last
                "color",
                "layer:a",
                "layer:b",
                "layer:b",
            ],
        )
        self.assertEqual([row[1:] for row in out], [[1, True]] * len(out))

    def test_equations_come_from_the_catalog(self):
        out = self.run_js("""
          S.catalog.formula_templates.tricorn.source = 'from the catalog';
          const of = (params) => graph.equationOf({ generator: 'escape_time', params });
          const out = [of({ formula: 'tricorn' }).source, of({ formula: 'plugin' }),
                       of({ formula: 'tricorn', equation: 'z^2 + a', julia_mode: true, bailout: 9 }),
                       graph.equationOf({ generator: 'newton', params: {} })];
        """)
        self.assertEqual(
            out,
            [
                "from the catalog",
                {},
                {"source": "z^2 + a", "julia": True, "bailout": 9},
                {},
            ],
        )

    def test_equation_sliders_are_parameters(self):
        out = self.run_js("""
          Object.assign(S.state.params, { equation: 'a*z^2 + b + c', coefficients: { b: 0.5, a: 0.15 }, julia_mode: true });
          const { rows } = graph.parameterRows();
          rows[0].set(0.4);
          rows[2].set(-0.7);
          const out = [rows.map((r) => r.spec.label), S.state.params.coefficients, S.state.params.c[0]];
          S.state.params.equation = 'a*z^2 + b + k';
          out.push(graph.parameterRows().rows.map((r) => r.spec.label));
        """)
        self.assertEqual(out[0], ["a", "b", "c real", "c imag"])
        self.assertEqual(out[1:3], [{"a": 0.4, "b": 0.5}, -0.7])
        self.assertEqual(out[3][:2], ["a", "b"])
        self.assertNotIn("c real", out[3])

    def test_the_chooser_offers_the_whole_registry(self):
        out = self.run_js("""
          const all = graph.blockOptions();
          const names = (q) => graph.search(all, q).map((o) => o.name);
          const out = [all.map((o) => o.name), names('blur')[0] ?? null, names('mirror horizontally'), names('zzz'),
                       all.filter((o) => o.file).map((o) => [o.name, o.file])];
        """)
        catalog = self.page["catalog"]
        want = {e["name"] for e in catalog["effects"]}
        want |= {t["name"] for t in catalog["layer_types"]}
        self.assertEqual(set(out[0]), want)
        self.assertEqual(out[1:], ["blur", ["flip_x"], [], [["image", "image"]]])

    def test_arranged_blocks_do_not_overlap(self):
        out = self.run_js("""
          const out = [];
          for (const extra of [0, 1, 5, 14]) for (const room of [{ w: 860, h: 640 }, { w: 350, h: 220 }, { w: 1400, h: 300 }]) {
            S.state.post = Array.from({ length: extra }, (_, i) => fx(`e${i}`));
            const { nodes } = graph.buildGraph();
            const at = graph.arrange(nodes, () => 180, room);
            const boxes = nodes.map((n) => at[n.id]);
            const clash = boxes.some((a, i) => boxes.some((b, j) => i < j && Math.abs(a.y - b.y) < 180 && Math.abs(a.x - b.x) < 168));
            out.push([boxes.length === nodes.length && boxes.every((b) => Number.isFinite(b.x + b.y)), clash]);
          }
        """)
        self.assertEqual(out, [[True, False]] * 12)

    def test_wires_run_from_port_to_port(self):
        out = self.run_js("""
          const box = (x, y) => ({ x, y, w: 168, h: 160 });
          const out = [[box(0, 0), box(300, 90)], [box(0, 0), box(0, 220)], [box(300, 400), box(0, 0)], [box(300, 0), box(0, 20)]]
            .map(([from, to]) => {
              const a = { x: from.x + 168, y: from.y + 24 }, b = { x: to.x, y: to.y + 24 };
              const curves = graph.route(a, b, from, to);
              const joined = curves.every((c, i) => !i || JSON.stringify(c[0]) === JSON.stringify(curves[i - 1][3]));
              return [JSON.stringify([curves[0][0], curves.at(-1)[3]]) === JSON.stringify([a, b]), joined, curves.length];
            });
        """)
        self.assertEqual(out, [[True, True, n] for n in (1, 3, 3, 3)])


if __name__ == "__main__":
    unittest.main()
