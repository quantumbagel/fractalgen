"""Branches in the graph view (gui/static/js/pipeline.js and graph.js), run in Node."""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from fractalgen.gui import server as gui
from fractalgen.gui import source
from fractalgen.recipe import RECIPES

STATIC = Path(__file__).resolve().parents[1] / "fractalgen/gui/static"
HISTORY = re.search(
    r"HISTORY_KEYS = \[(.*?)\]", (STATIC / "js/store.js").read_text(), re.DOTALL
)

# A page with the real catalog and store. Looks come from `input.looks`; rendering is never answered.
PAGE = """
import { readFileSync } from 'node:fs';
const input = JSON.parse(readFileSync(0, 'utf8'));
globalThis.window = { devicePixelRatio: 1, screen: { width: 1600, height: 900 } };
globalThis.history = { replaceState() {} };
globalThis.location = { hash: '' };
const store = await import('./js/store.js');
const graph = await import('./js/graph.js');
const pipe = await import('./js/pipeline.js');
const { setTransport } = await import('./js/util.js');
const { S } = store;
const asked = [];
setTransport((path) => {
  const name = new URL(path, 'http://x').searchParams.get('recipe');
  if (!name) return new Promise(() => {});
  asked.push(path);
  return Promise.resolve({ ok: true, json: async () => structuredClone(input.looks[name]) });
});
S.catalog = input.catalog;
store.buildAspects();
S.state = store.normalizeState(structuredClone(input.state));
S.baseline = structuredClone(S.state);
const source = (id) => ({ id, type: 'source', generator: 'newton' });
const effect = (id, input, op = 'vignette') => ({ id, type: 'effect', input, effect: { op, value: 0.3 } });
const blend = (id, input, top, more = {}) => ({ id, type: 'blend', input, top, mode: 'screen', mix: 0.5, ...more });
const use = (output, ...nodes) => { S.state.pipeline = nodes.length ? { nodes, output } : {}; store.resetHistory(); };
const refs = () => S.state.pipeline.nodes
  ? [Object.fromEntries(S.state.pipeline.nodes.map((n) => [n.id, ['input', 'top', 'mask'].filter((k) => k in n).map((k) => n[k])])),
     S.state.pipeline.output]
  : S.state.pipeline;
const failure = (run) => { try { run(); return null; } catch (e) { return e instanceof TypeError ? `TypeError: ${e.message}` : e.message; } };
// base -> soft -> mix -> out, with rings -> glow on top of mix and plane as its mask
const tree = () => use('out', source('rings'), source('plane'), effect('glow', 'rings'), effect('soft', 'base'),
                       blend('mix', 'soft', 'glow', { mask: 'plane' }), effect('out', 'mix'));
use('base');
"""


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for name in ("js", "vendor"):
            shutil.copytree(STATIC / name, cls.root / name)
        (cls.root / "package.json").write_text('{"type": "module"}')
        look = {
            **gui.recipe_state("julia_dragon", 64, 36),
            "params": {
                "power": 3,
                "gap": None,
                "deep": {"a": None, "b": 1},
                "list": [1, None],
            },
            "generator": "newton",
            "palette": None,
            "tone": {},
            "post": [{"op": "vignette", "value": 0.3}],
            "layers": [{"type": "text", "text": "HI"}],
            "pipeline": {
                "nodes": [{"id": "x", "type": "source", "generator": "newton"}],
                "output": "x",
            },
        }
        cls.page = {
            "catalog": gui.catalog(),
            "state": gui.recipe_state("julia_dragon", 64, 36),
            "looks": {"Odd look@v2": look, "blend": look, "base": look},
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
            timeout=60,
        )
        if proc.returncode:
            raise AssertionError(proc.stderr)
        return json.loads(proc.stdout)

    def test_validation(self):
        rings = {"id": "rings", "type": "source", "generator": "newton"}
        mix = {"id": "mix", "type": "blend", "input": "base", "top": "rings"}

        def soft(id, ref):
            return {"id": id, "type": "effect", "input": ref, "effect": {"op": "blur"}}

        def of(*nodes, output="base"):
            return {"nodes": list(nodes), "output": output}

        good = [
            None,
            {},
            {"nodes": []},
            of(),
            of(rings),
            of(rings, mix, output="mix"),
            of(mix, rings, output="mix"),  # any order
            of(rings, {**mix, "mask": "rings", "mode": "add", "mix": 0}, output="mix"),
            of(*[soft(f"n{i}", "base") for i in range(16)]),
        ]
        bad = {
            "object": [[], "x", 3],
            "list": [{"nodes": {}}, of(None), of("x")],
            "output": [
                of(rings, output="gone"),
                {"nodes": [rings]},
                of(output="mix"),
                of(rings, output=["base"]),
            ],
            "an id": [
                of({**rings, "id": ""}),
                of({**rings, "id": 3}),
                of({"type": "source"}),
            ],
            "main picture": [of({**rings, "id": "base"})],
            "Two": [of(rings, rings)],
            "a type": [
                of({**rings, "type": t})
                for t in ("magic", None, ["source"], "toString")
            ],
            "no valid input": [
                of(soft("a", "gone")),
                of(soft("a", None)),
                of(soft("a", ["base"])),
            ],
            "no valid top": [
                of({**mix, "top": "gone"}),
                of({k: v for k, v in mix.items() if k != "top"}),
            ],
            "no valid mask": [
                of(rings, {**mix, "mask": "gone"}),
                of(rings, {**mix, "mask": 3}),
            ],
            "generator": [
                of({"id": "a", "type": "source"}),
                of({**rings, "generator": 3}),
            ],
            "params": [of({**rings, "params": [1]})],
            "an effect": [
                of({**soft("a", "base"), "effect": e})
                for e in (None, {}, {"op": 3}, [])
            ],
            "mix must": [of(rings, {**mix, "mix": v}) for v in (-0.1, 1.1, "1")],
            "mode must": [of(rings, {**mix, "mode": 3})],
            "itself": [
                of(soft("a", "a")),
                of(soft("a", "b"), soft("b", "a")),
                of(rings, {**mix, "input": "a"}, soft("a", "mix")),
                of(rings, {**mix, "mask": "a"}, soft("a", "mix")),
            ],
            "16 blocks": [of(*[soft(f"n{i}", "base") for i in range(17)])],
            "4 added": [of(*[{**rings, "id": f"s{i}"} for i in range(5)])],
        }
        cases = [(word, p) for word, group in bad.items() for p in group]
        out = self.run_js(
            """const of = (list) => list.map((p) => failure(() => pipe.validatePipeline(p)));
               const out = [of(input.good), of(input.bad)];""",
            good=good,
            bad=[p for _, p in cases],
        )
        self.assertEqual(out[0], [None] * len(good))
        for (word, pipeline), message in zip(cases, out[1], strict=True):
            with self.subTest(word, pipeline=pipeline):
                self.assertIn(word, message or "accepted")
                self.assertNotIn("TypeError", message)

    def test_the_canvas_shows_the_branches(self):
        out = self.run_js("""
          tree();
          S.state.layers = [{ id: 'a', type: 'text', text: 'a' }];
          const g = graph.buildGraph();
          const out = [g.nodes.map((n) => n.id), g.flow.map((n) => n.id),
                       g.wires.slice(3).map((w) => [w.from, w.to, w.port, w.label ?? null]),
                       g.nodes.filter((n) => n.type === 'pipeline').every((n) => n.item === S.state.pipeline.nodes.find((m) => m.id === n.item.id))];
        """)
        self.assertEqual(out[0][:4], ["frame", "parameters", "generator", "color"])
        self.assertEqual(
            sorted(out[0][4:-2]),
            sorted(
                f"pipe:{n}" for n in ("rings", "plane", "glow", "soft", "mix", "out")
            ),
        )
        self.assertEqual(out[1], ["pipe:out", "layer:a", "output"])
        self.assertCountEqual(
            out[2],
            [
                ["pipe:rings", "pipe:glow", 0, None],
                ["color", "pipe:soft", 0, None],
                ["pipe:soft", "pipe:mix", 0, "Input"],
                ["pipe:glow", "pipe:mix", 1, "Top"],
                ["pipe:plane", "pipe:mix", 2, "Mask"],
                ["pipe:mix", "pipe:out", 0, None],
                ["pipe:out", "layer:a", 0, None],
                ["layer:a", "output", 0, None],
                ["pipe:out", "layer:a", 1, None],  # the cut-out shows the mix
            ],
        )
        self.assertTrue(out[3])

    def test_unused_blocks_are_marked(self):
        out = self.run_js("""
          const idle = () => graph.buildGraph().nodes.filter((n) => n.idle).map((n) => n.id).sort();
          const out = [idle()];
          tree(); out.push(idle());
          pipe.setOutput('glow'); out.push(idle());
          pipe.setOutput('base'); out.push(idle());
        """)
        self.assertEqual(out[:2], [[], []])
        self.assertEqual(
            out[2], ["color", "pipe:mix", "pipe:out", "pipe:plane", "pipe:soft"]
        )
        self.assertEqual(len(out[3]), 6)

    def test_a_broken_pipeline_does_not_break_the_page(self):
        out = self.run_js("""
          const out = [[1], { nodes: [effect('a', 'a')], output: 'a' }, null, undefined, 'x'].map((p) => {
            S.state.pipeline = p;
            return graph.buildGraph().flow.map((n) => n.id);
          });
        """)
        self.assertEqual(out, [["color", "output"]] * 5)

    def test_blending_a_look(self):
        out = self.run_js("""
          const out = [await pipe.addLook('Odd look@v2'), structuredClone(S.state.pipeline), asked];
          out.push(await pipe.addLook('blend'), refs(), await pipe.addLook('base'), refs()[1]);
        """)
        self.assertEqual(out[0], "blend")
        self.assertEqual(
            out[1],
            {
                "nodes": [
                    {
                        "id": "odd_look_v2",
                        "type": "source",
                        "generator": "newton",
                        "params": {"power": 3, "deep": {"b": 1}},
                        "view": self.page["looks"]["blend"]["view"],
                    },
                    {
                        "id": "blend",
                        "type": "blend",
                        "input": "base",
                        "top": "odd_look_v2",
                        "mode": "screen",
                        "mix": 0.5,
                    },
                ],
                "output": "blend",
            },
        )
        self.assertIn("recipe=Odd%20look%40v2&w=", out[2][0])
        self.assertEqual(out[3], "blend_3")  # the look itself took blend_2
        self.assertEqual(
            out[4],
            [
                {
                    "odd_look_v2": [],
                    "blend": ["base", "odd_look_v2"],
                    "blend_2": [],
                    "blend_3": ["blend", "blend_2"],
                },
                "blend_3",
            ],
        )
        self.assertEqual(out[5:], ["blend_4", "blend_4"])

    def test_every_look_becomes_a_node_the_server_accepts(self):
        looks = {name: gui.recipe_state(name, 64, 36) for name in RECIPES}
        out = self.run_js(
            """const out = {};
               for (const name of Object.keys(input.looks)) { use('base'); await pipe.addLook(name); out[name] = S.state.pipeline; }""",
            looks=looks,
        )
        self.assertEqual(set(out), set(looks))
        for name, pipeline in out.items():
            with self.subTest(name):
                self.assertNotIn("null", json.dumps(pipeline))
                source._check_pipeline(pipeline)
                node = pipeline["nodes"][0]
                self.assertEqual(node["generator"], looks[name]["generator"])
                self.assertLessEqual({"post", "layers", "pipeline"} & set(node), set())

    def test_limits_leave_the_look_alone(self):
        out = self.run_js("""
          const out = [pipe.lookLimit()];
          for (let i = 0; i < 4; i++) await pipe.addLook('blend');
          const full = structuredClone(S.state.pipeline);
          out.push(pipe.lookLimit(), await pipe.addLook('blend').catch((e) => e.message), asked.length);
          for (let i = 8; i < 16; i++) pipe.addEffectNode('base', 'blur');
          const most = structuredClone(S.state.pipeline);
          out.push(failure(() => pipe.addEffectNode('base', 'blur')), JSON.stringify(most) === JSON.stringify(S.state.pipeline), most.nodes.length);
        """)
        self.assertIsNone(out[0])
        self.assertIn("4 added", out[1])
        self.assertEqual(out[2:4], [out[1], 4])  # refused before asking for the look
        self.assertIn("16 blocks", out[4])
        self.assertEqual(out[5:], [True, 16])

    def test_a_look_that_arrives_late_is_dropped(self):
        out = self.run_js("""
          const adding = pipe.addLook('blend');
          store.loadGenerator('newton');
          const out = [await adding, S.state.pipeline ?? null];
        """)
        self.assertEqual(
            out, [None, {}]
        )  # Normalized state explicitly clears inherited branches.

    def test_effects_go_in_place(self):
        out = self.run_js("""
          const start = () => use('mix', source('rings'), effect('side', 'rings'), blend('mix', 'base', 'rings', { mask: 'rings' }));
          const out = [];
          use('base'); out.push(pipe.addEffectNode('base', 'bloom'), refs(), S.state.pipeline.nodes[0].effect);
          start(); out.push(pipe.addEffectNode('rings', 'blur'), refs());
          start(); pipe.addEffectNode('rings', 'blur', { id: 'mix', key: 'top' }); out.push(refs());
          start(); out.push(pipe.addEffectNode('mix', 'blur'), refs());
          start(); out.push(failure(() => pipe.addEffectNode('gone', 'blur')), failure(() => pipe.addEffectNode('base', 'gone')),
                            failure(() => pipe.addEffectNode('base', 'blur', { id: 'mix', key: 'top' })), refs());
        """)
        bloom = next(e for e in self.page["catalog"]["effects"] if e["name"] == "bloom")
        self.assertEqual(
            out[:3],
            [
                "bloom",
                [{"bloom": ["base"]}, "bloom"],
                {"op": "bloom", **bloom["start"]},
            ],
        )
        before = [
            {"rings": [], "side": ["rings"], "mix": ["base", "rings", "rings"]},
            "mix",
        ]
        self.assertEqual(out[3], "blur")
        self.assertEqual(
            out[4],
            [
                {
                    "rings": [],
                    "blur": ["rings"],
                    "side": ["blur"],
                    "mix": ["base", "blur", "blur"],
                },
                "mix",
            ],
        )
        self.assertEqual(
            out[5],
            [
                {
                    "rings": [],
                    "side": ["rings"],
                    "blur": ["rings"],
                    "mix": ["base", "blur", "rings"],
                },
                "mix",
            ],
        )
        self.assertEqual(out[6:8], ["blur", [{**before[0], "blur": ["mix"]}, "blur"]])
        self.assertTrue(all(out[8:11]))
        self.assertEqual(out[11], before)

    def test_removing_joins_up_the_rest(self):
        out = self.run_js("""
          const out = {};
          for (const id of ['soft', 'glow', 'plane', 'rings', 'mix', 'out']) { tree(); out[id] = [pipe.removeNode(id), ...refs()]; }
          use('mix', source('a'), blend('mix', 'base', 'a'));
          out.look = [pipe.removeNode('a'), refs()];
          use('mix', source('a'), source('b'), blend('mix', 'a', 'b'));
          out.under = [pipe.removeNode('a'), refs()];
          out.unknown = failure(() => pipe.removeNode('gone'));
        """)
        full = {
            "rings": [],
            "plane": [],
            "glow": ["rings"],
            "soft": ["base"],
            "mix": ["soft", "glow", "plane"],
            "out": ["mix"],
        }

        def without(*ids, **changed):
            return {k: changed.get(k, v) for k, v in full.items() if k not in ids}

        self.assertEqual(
            out["soft"], ["base", without("soft", mix=["base", "glow", "plane"]), "out"]
        )
        self.assertEqual(
            out["glow"],
            ["rings", without("glow", mix=["soft", "rings", "plane"]), "out"],
        )
        self.assertEqual(
            out["plane"], ["out", without("plane", mix=["soft", "glow"]), "out"]
        )
        self.assertEqual(
            out["rings"], ["out", without("rings", "glow", "mix", out=["soft"]), "out"]
        )
        self.assertEqual(out["mix"], ["soft", without("mix", out=["soft"]), "out"])
        self.assertEqual(out["out"], ["mix", without("out"), "mix"])
        self.assertEqual(out["look"], ["base", {}])
        self.assertEqual(out["under"], ["b", [{"b": []}, "b"]])
        self.assertIn("gone", out["unknown"])

    def test_any_removal_leaves_a_valid_pipeline(self):
        out = self.run_js("""
          let seed = 7;
          const roll = (n) => { seed = (seed * 48271) % 2147483647; return seed % n; };
          const out = [];
          for (let round = 0; round < 300; round++) {
            const nodes = [], any = () => (nodes.length && roll(4) ? nodes[roll(nodes.length)].id : 'base');
            for (let i = 0; i < 2 + roll(9); i++) {
              const kind = roll(3), id = `n${i}`;
              if (kind === 0 && nodes.filter((n) => n.type === 'source').length < 4) nodes.push(source(id));
              else if (kind === 1) nodes.push(effect(id, any()));
              else nodes.push(blend(id, any(), any(), roll(2) ? { mask: any() } : {}));
            }
            use(any(), ...nodes);
            while (S.state.pipeline.nodes) {
              const { nodes } = S.state.pipeline, next = pipe.removeNode(nodes[roll(nodes.length)].id);
              const bad = failure(() => pipe.validatePipeline(S.state.pipeline));
              const known = next === 'base' || S.state.pipeline.nodes?.some((n) => n.id === next);
              if (bad || !known) out.push([bad, next]);
            }
          }
        """)
        self.assertEqual(out, [])

    def test_updating_a_node(self):
        out = self.run_js("""
          tree();
          const get = (id) => S.state.pipeline.nodes.find((n) => n.id === id);
          pipe.updateNode('mix', { mode: 'add', mix: 0.2, mask: null });
          pipe.setNodeEffect('glow', 'mix', 0.4); pipe.setNodeEffect('glow', 'enabled', false);
          const out = [get('mix'), get('glow').effect];
          pipe.setNodeEffect('glow', 'mix', 1); pipe.setNodeEffect('glow', 'enabled', true);
          out.push(get('glow').effect);
          const before = JSON.stringify(S.state.pipeline), steps = S.history.undo.length;
          out.push([() => pipe.updateNode('mix', { input: 'out' }), () => pipe.updateNode('mix', { top: null }), () => pipe.updateNode('mix', { id: 'x' }),
                    () => pipe.updateNode('gone', {}), () => pipe.updateNode('mix', { mix: 2 }), () => pipe.setOutput('gone')].map(failure));
          out.push(JSON.stringify(S.state.pipeline) === before && S.history.undo.length === steps);
        """)
        self.assertEqual(
            out[0],
            {
                "id": "mix",
                "type": "blend",
                "input": "soft",
                "top": "glow",
                "mode": "add",
                "mix": 0.2,
            },
        )
        self.assertEqual(
            out[1], {"op": "vignette", "value": 0.3, "mix": 0.4, "enabled": False}
        )
        self.assertEqual(out[2], {"op": "vignette", "value": 0.3})
        for message, word in zip(
            out[3],
            ("itself", "no valid top", "id", "gone", "mix must", "output"),
            strict=True,
        ):
            self.assertIn(word, message)
        self.assertTrue(out[4])  # a refused edit changes nothing

    def test_connections(self):
        cases = {
            ("color", "pipe:mix", 0): {
                "input": {"id": "mix", "key": "input", "ref": "base"}
            },
            ("pipe:rings", "pipe:mix", 1): {
                "input": {"id": "mix", "key": "top", "ref": "rings"}
            },
            ("pipe:glow", "pipe:mix", 2): {
                "input": {"id": "mix", "key": "mask", "ref": "glow"}
            },
            ("pipe:plane", "pipe:soft", 0): {
                "input": {"id": "soft", "key": "input", "ref": "plane"}
            },
            ("pipe:glow", "pipe:mix", 1): {"same": True},
            ("pipe:out", "layer:a", 0): {"same": True},
            ("pipe:mix", "layer:a", 0): {"output": "mix"},
            ("color", "layer:a", 0): {"output": "base"},
            ("pipe:out", "layer:b", 0): "move",
            ("pipe:out", "pipe:mix", 0): "loop",
            ("pipe:mix", "pipe:glow", 0): {"loop"} and "loop",
            ("pipe:mix", "pipe:mix", 0): "itself",
            ("color", "pipe:rings", 0): "no input",
            ("generator", "pipe:soft", 0): "colored first",
            ("frame", "pipe:soft", 0): "only feeds the generator",
            ("layer:a", "pipe:soft", 0): "before any layer",
            ("fx:x", "pipe:soft", 0): "before any layer",
            ("output", "pipe:soft", 0): "before any layer",
            ("pipe:mix", "layer:b", 0): "first block after the branches",
            ("pipe:mix", "output", 0): "first block after the branches",
            ("pipe:mix", "color", 0): "Color only reads",
            ("pipe:mix", "generator", 0): "feed the generator",
        }
        out = self.run_js(
            """tree();
               S.state.layers = ['a', 'b'].map((id) => ({ id, type: 'text', text: id, fill: 'ffffff' }));
               S.state.post = [{ id: 'x', op: 'vignette', value: 0.3 }];
               const out = input.links.map(([a, b, port]) => {
                 const { node, index, error, ...rest } = graph.connect(graph.buildGraph(), a, b, port);
                 return error ?? (node ? ['move', node.id, index] : rest);
               });""",
            links=list(cases),
        )
        for (link, want), got in zip(cases.items(), out, strict=True):
            with self.subTest(link):
                if want == "move":
                    self.assertEqual(got, ["move", "layer:b", 0])
                elif isinstance(want, str):
                    self.assertIn(want, got)
                else:
                    self.assertEqual(got, want)

    def test_every_allowed_connection_is_what_results(self):
        out = self.run_js("""
          tree();
          const all = graph.buildGraph().nodes.map((n) => n.id), out = [];
          for (const from of all) for (const to of all) for (const port of [0, 1, 2]) {
            tree();
            const { input, output } = graph.connect(graph.buildGraph(), from, to, port);
            if (input) pipe.updateNode(input.id, { [input.key]: input.ref });
            else if (output) pipe.setOutput(output);
            else continue;
            const wired = graph.buildGraph().wires.some((w) => w.from === from && w.to === to && (output || w.port === port));
            out.push([from, to, port, wired]);
          }
        """)
        self.assertGreater(len(out), 15)
        self.assertEqual([row for row in out if not row[3]], [])

    def test_layers_and_effects_still_follow_everything(self):
        out = self.run_js("""
          tree();
          const before = JSON.stringify(S.state.pipeline);
          graph.insertBlock({ list: 'post', name: 'bloom' }, 'pipe:out');
          graph.insertBlock({ list: 'layers', name: 'shape' }, 'pipe:out');
          graph.insertBlock({ list: 'post', name: 'blur' });
          const out = [graph.buildGraph().flow.map((n) => n.item?.op || n.item?.type || n.id), JSON.stringify(S.state.pipeline) === before];
        """)
        self.assertEqual(out, [["effect", "shape", "bloom", "blur", "output"], True])

    def test_branches_are_laid_out_left_to_right(self):
        out = self.run_js("""
          const out = [];
          const looks = (n) => use(n ? `b${n}` : 'base', ...Array.from({ length: n }, (_, i) => [source(`s${i + 1}`), blend(`b${i + 1}`, i ? `b${i}` : 'base', `s${i + 1}`)]).flat());
          for (const setup of [tree, () => looks(1), () => looks(4)]) for (const extra of [0, 6]) for (const room of [{ w: 860, h: 640 }, { w: 350, h: 220 }]) {
            setup();
            S.state.post = Array.from({ length: extra }, (_, i) => ({ id: `e${i}`, op: 'vignette', value: 0.3 }));
            const { nodes, wires } = graph.buildGraph();
            const at = graph.arrange(nodes, () => 200, room);
            const clash = nodes.some((a, i) => nodes.some((b, j) => i < j && Math.abs(at[a.id].y - at[b.id].y) < 200 && Math.abs(at[a.id].x - at[b.id].x) < 208));
            const back = wires.filter((w) => w.input && at[w.to].x <= at[w.from].x);
            out.push([nodes.every((n) => Number.isFinite(at[n.id].x + at[n.id].y)), clash, back.length]);
          }
          looks(4);
          const at = graph.arrange(graph.buildGraph().nodes, () => 200, { w: 860, h: 640 });
          out.push(['color', 'pipe:b1', 'pipe:b2', 'pipe:b3', 'pipe:b4'].map((id) => at[id].y));
          // an effect on the way to the top of a blend sits between color and that blend
          use('mix', source('rings'), effect('glow', 'rings'), blend('mix', 'base', 'glow'));
          const side = graph.arrange(graph.buildGraph().nodes, () => 200, { w: 860, h: 640 });
          out.push(side['pipe:glow'].y >= side.color.y + 200 && side['pipe:mix'].y === side.color.y);
        """)
        self.assertEqual(out[:-2], [[True, False, 0]] * 12)
        self.assertEqual(
            len(set(out[-2])), 1, "the main picture runs in a straight line"
        )
        self.assertTrue(out[-1], "no other branch covers that line")

    @unittest.skipUnless(
        HISTORY and '"pipeline"' in HISTORY[1],
        "store.js does not keep the pipeline in its history yet",
    )
    def test_edits_undo_in_one_step(self):
        out = self.run_js("""
          const out = [];
          const step = async (run) => {
            const before = JSON.stringify(S.state.pipeline), steps = S.history.undo.length;
            await run();
            const added = S.history.undo.length - steps;
            store.undo();
            out.push([added, JSON.stringify(S.state.pipeline) === before]);
          };
          await step(() => pipe.addLook('blend'));
          tree();
          await step(() => pipe.addLook('blend'));
          await step(() => pipe.addEffectNode('rings', 'blur'));
          await step(() => pipe.removeNode('rings'));
          await step(() => pipe.setOutput('base'));
          await step(() => { for (const mix of [0.1, 0.2, 0.3]) pipe.updateNode('mix', { mix }); });
        """)
        self.assertEqual(out, [[1, True]] * 6)


if __name__ == "__main__":
    unittest.main()
