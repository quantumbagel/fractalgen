"""The inspector for branch blocks (gui/static/js/branch.js), drawn and used in Node."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fractalgen.gui import server as gui
from fractalgen.gui import source
from fractalgen.recipe import RECIPES

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_studio_ui import DOM  # the document that Preact draws into

STATIC = Path(__file__).resolve().parents[1] / "fractalgen/gui/static"

# The panel for the node `shown`, which follows onSelect the way the workspace does.
PAGE = """
import { readFileSync } from 'node:fs';
const input = JSON.parse(readFileSync(0, 'utf8'));
globalThis.window = { devicePixelRatio: 1, screen: { width: 1600, height: 900 } };
globalThis.history = { replaceState() {} };
globalThis.location = { hash: '' };
globalThis.localStorage = { getItem: () => null, setItem() {} };
El.prototype.blur = function () { fire(this, 'blur', {}, false); };
const store = await import('./js/store.js');
const pipe = await import('./js/pipeline.js');
const { BranchPanel } = await import('./js/branch.js');
const { setTransport } = await import('./js/util.js');
const { html, render } = await import('./vendor/preact-htm.js');
setTransport(() => new Promise(() => {}));
const { S } = store;
S.catalog = input.catalog;
store.buildAspects();
S.state = store.normalizeState(structuredClone(input.state));
S.baseline = structuredClone(S.state);

const src = (id, generator = 'newton', more = {}) => ({ id, type: 'source', generator, ...more });
const effect = (id, input, op = 'vignette') => ({ id, type: 'effect', input, effect: { op, value: 0.3 } });
const blend = (id, input, top, more = {}) => ({ id, type: 'blend', input, top, mode: 'screen', mix: 0.5, ...more });
const get = (id) => S.state.pipeline.nodes?.find((n) => n.id === id);
const wait = () => new Promise((resolve) => setTimeout(resolve, 15));
let page, shown, picked = [];
const show = async (id, output, ...nodes) => {
  if (page) render(null, page);
  if (nodes.length) S.state.pipeline = { nodes, output };
  page = new El('body'); shown = id; picked = []; S.ui.toasts = [];
  const Page = () => {
    store.useStore();
    return html`<${BranchPanel} node=${get(shown)} onSelect=${(block) => { picked.push(block); shown = block.slice(5); }} />`;
  };
  render(html`<${Page} />`, page);
  await wait();
};
const fields = () => page.querySelectorAll('.field');
const labels = () => page.querySelectorAll('.field-label').map((n) => n.text);
const field = (label) => fields().find((n) => n.querySelector('.field-label').text === label);
const select = (title) => page.querySelectorAll('select').find((n) => n.attrs.title === title);
const options = (title) => select(title).querySelectorAll('option').map((n) => n.value || n.attrs.value || '');
const choose = async (title, value) => { const el = select(title); el.value = value; fire(el, 'change'); await wait(); };
const put = async (el, value, event = 'change') => { el.value = String(value); fire(el, event); await wait(); };
const number = (label, i = 0) => field(label).querySelectorAll('input').filter((n) => (n.type || n.attrs.type) === 'number')[i];
const toggle = async (label, on) => { const el = field(label).querySelector('input'); el.checked = on; fire(el, 'change'); await wait(); };
const button = (label) => page.querySelectorAll('button').find((n) => n.text.trim() === label);
const click = async (label) => { fire(button(label), 'click'); await wait(); };
const open = async (title) => { fire(page.querySelectorAll('.section-head').find((n) => n.querySelector('h3').text === title), 'click'); await wait(); };
const equation = async (text) => {
  const box = page.querySelector('textarea');
  box.value = text; fire(box, 'input'); await wait();
  fire(page.querySelector('textarea'), 'keydown', { key: 'Enter' }); await wait();
};
const errors = () => S.ui.toasts.filter((t) => t.kind === 'error').map((t) => t.text);
// base -> soft -> mix -> out, with rings -> glow on top of mix
const tree = () => ['out', src('rings'), effect('glow', 'rings'), effect('soft', 'base'),
                    blend('mix', 'soft', 'glow'), effect('out', 'mix', 'contrast')];
"""


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
class BranchInspectorTests(unittest.TestCase):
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
                DOM
                + PAGE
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
            raise AssertionError(proc.stderr[-1500:])
        return json.loads(proc.stdout)

    def test_blend(self):
        out = self.run_js("""
          await show('mix', ...tree());
          const out = [options('Input'), options('Mask'), select('Input').querySelectorAll('option').map((n) => n.text)];
          await choose('Mask', 'rings'); out.push(get('mix').mask);
          await choose('Mask', ''); out.push('mask' in get('mix'));
          await click('Swap'); out.push([get('mix').input, get('mix').top]);
          await choose('Mode', 'soft_light');
          await put(number('Mix'), 7); out.push([get('mix').mode, get('mix').mix]);
          await choose('Top', 'base'); await choose('Input', 'base');
          out.push([get('mix').input, get('mix').top, button('Swap').disabled ?? button('Swap').attrs.disabled], errors());
        """)
        # neither the blend itself nor "out", which is made from it
        self.assertCountEqual(out[0], ["base", "rings", "glow", "soft"])
        self.assertCountEqual(out[1], ["", *out[0]])
        self.assertIn("Vignette (glow)", out[2])  # two blocks share that title
        self.assertIn("Rings", out[2])
        self.assertEqual(out[3:5], ["rings", False])
        self.assertEqual(out[5], ["glow", "soft"])
        self.assertEqual(out[6], ["soft_light", 1])
        self.assertEqual(out[7][:2], ["base", "base"])
        self.assertIn(out[7][2], (True, "true"))
        self.assertEqual(out[8], [])

    def test_effect(self):
        out = self.run_js("""
          await show('glow', ...tree());
          const out = [options('Input'), labels()];
          await put(number('Vignette'), 0.6); await put(number('Mix'), 0.4);
          await toggle('Enabled', false); out.push(get('glow').effect, labels());
          await toggle('Enabled', true); await put(number('Mix'), 3); out.push(get('glow').effect);
          await put(number('Mix'), -3); out.push(get('glow').effect.mix);
          await choose('Input', 'soft'); out.push(get('glow').input, errors());
        """)
        self.assertCountEqual(out[0], ["base", "rings", "soft"])
        self.assertEqual(out[1], ["Input", "Enabled", "Vignette", "Mix"])
        self.assertEqual(
            out[2], {"op": "vignette", "value": 0.6, "mix": 0.4, "enabled": False}
        )
        self.assertEqual(out[3], ["Input", "Enabled"])
        self.assertEqual(out[4], {"op": "vignette", "value": 0.6})
        self.assertEqual(out[5:], [0, "soft", []])

    def test_actions(self):
        out = self.run_js("""
          const ids = () => S.state.pipeline.nodes?.map((n) => n.id).sort() ?? [];
          await show('glow', ...tree());
          const out = [];
          await click('Use as output'); out.push(S.state.pipeline.output, !!button('This is the output'));
          await choose('Add an effect after this block', 'blur');
          out.push(picked, get('blur').input, S.state.pipeline.output, labels().includes('Softness'));
          await show('mix', ...tree()); await click('Remove');
          out.push([picked, ids(), get('out').input, S.ui.toasts.length]);
          await show('rings', ...tree()); await click('Remove');
          out.push([picked, ids(), S.ui.toasts.map((t) => t.text)]);
          await show('soft', 'soft', effect('soft', 'base')); await click('Remove');
          out.push([picked, S.state.pipeline]);
          await show('n0', 'n0', ...Array.from({ length: 16 }, (_, i) => effect(`n${i}`, 'base')));
          await choose('Add an effect after this block', 'blur');
          out.push([picked, ids().length, errors(), select('Add an effect after this block').value]);
          await show('n1'); out.push(page.text.includes('Unused'));
        """)
        self.assertEqual(out[:2], ["glow", True])
        self.assertEqual(out[2:6], [["pipe:blur"], "glow", "blur", True])
        self.assertEqual(
            out[6], [["pipe:soft"], ["glow", "out", "rings", "soft"], "soft", 0]
        )
        self.assertEqual(out[7][:2], [["pipe:out"], ["out", "soft"]])
        self.assertIn("Vignette, Mix", out[7][2][0])
        self.assertEqual(out[8], [["color"], {}])
        self.assertEqual(out[9][:2], [[], 16])
        self.assertIn("16 blocks", out[9][2][0])
        self.assertEqual(out[9][3], "")
        self.assertTrue(out[10])

    def test_generator_settings(self):
        out = self.run_js("""
          const main = JSON.stringify([S.state.palette, S.state.view, S.state.params, S.state.tone]);
          await show('a', 'a', src('a', 'orbit_trap', { view: { zoom: 2 } }));
          await open('Frame'); await open('Exposure');
          const out = [Number(number('Zoom').value)];
          await put(number('Zoom'), 0); await put(number('Center', 1), 0.25); await put(number('Rotation'), 30);
          await click('Cover');
          await put(number('Black point'), 0.2); out.push(get('a').view, get('a').tone);
          await put(number('Black point'), 0); out.push('tone' in get('a'));
          fire(page.querySelector('.palette-current'), 'click'); await wait();
          fire(page.querySelectorAll('.pal').find((n) => n.text.trim() === 'ember'), 'click'); await wait();
          out.push(get('a').palette);
          await show('m', 'm', src('m', 'map_attractor', { params: { coeffs: { a: 9 } } }));
          out.push(Number(number('a').value));
          await put(number('a'), 1.5); out.push(get('m').params);
          const via = S.catalog.generators.map_attractor.params.find((p) => p.name === 'map');
          await choose('', via.choices.find((c) => c !== via.default)); out.push(Object.keys(get('m').params));
          out.push(JSON.stringify([S.state.palette, S.state.view, S.state.params, S.state.tone]) === main, errors());
          await show('n', 'n', src('n', 'newton')); out.push(!!page.querySelector('.palette-current'));
        """)
        self.assertEqual(out[0], 0.5)
        self.assertEqual(
            out[1],
            {"half_width": 1e-14, "center": [0, 0.25], "rotation": 30, "fit": "cover"},
        )
        self.assertEqual(out[2:5], [{"black": 0.2}, False, "ember"])
        self.assertEqual(out[5:7], [9, {"coeffs": {"a": 1.5}}])
        self.assertEqual(out[7], ["map"])  # the old map's coefficients are gone
        self.assertEqual(out[8:10], [True, []])  # and the main look is as it was
        self.assertFalse(out[10])  # newton picks its own colors

    def test_equations(self):
        out = self.run_js("""
          await show('j', 'j', src('j', 'escape_time', { params: { formula: 'julia', c: '-0.8+0.156j' } }));
          const out = [page.querySelector('textarea').value, field('Julia constant').querySelector('input').value];
          await equation('z^2 + a*c'); out.push(structuredClone(S.state.pipeline));
          await put(number('a'), 0.5);
          await open('More settings'); await put(number('Escape radius'), 0.2);
          out.push(structuredClone(S.state.pipeline), errors());
          await equation('z^2 + '); out.push(get('j').params.equation, errors().length, page.querySelector('textarea').value);
          await choose('Formula', 'mandelbrot'); out.push(get('j').params, page.querySelector('textarea').value);
        """)
        template = self.page["catalog"]["formula_templates"]["julia"]
        self.assertEqual(out[:2], [template["source"], "-0.8+0.156j"])
        applied = out[2]["nodes"][0]["params"]
        self.assertEqual(applied["equation"], "z^2 + a*c")
        self.assertEqual(applied["coefficients"], {"a": 1})
        self.assertEqual(applied["julia_mode"], template["julia"])
        self.assertEqual(applied["c"], "-0.8+0.156j")
        tuned = out[3]["nodes"][0]["params"]
        self.assertEqual((tuned["coefficients"], tuned["bailout"]), ({"a": 0.5}, 1.01))
        for pipeline in out[2:4]:
            source._check_pipeline(pipeline)
        self.assertEqual(out[4], [])
        self.assertEqual(out[5:8], ["z^2 + a*c", 1, "z^2 + "])  # refused, still there
        self.assertEqual(out[8], {"formula": "mandelbrot", "c": "-0.8+0.156j"})
        self.assertEqual(
            out[9], self.page["catalog"]["formula_templates"]["mandelbrot"]["source"]
        )

    def test_every_generator_and_look_can_be_inspected(self):
        looks = {name: gui.recipe_state(name, 64, 36) for name in RECIPES}
        out = self.run_js(
            """const out = [];
               const check = async (name, node) => {
                 await show('x', 'x', node);
                 for (const title of ['Frame', 'More settings', 'Exposure'])
                   if (page.querySelectorAll('h3').some((n) => n.text === title)) await open(title);
                 const bad = page.querySelectorAll('input').some((n) => /NaN|undefined/.test(n.value));
                 if (bad || !button('Remove')) out.push(name);
               };
               for (const name of Object.keys(S.catalog.generators)) await check(name, src('x', name));
               for (const [name, { generator, palette, params, view, tone }] of Object.entries(input.looks))
                 await check(name, src('x', generator, { palette, params, view, tone }));
               await check('missing', src('x', 'gone'));
               await check('missing effect', effect('x', 'base', 'gone'));""",
            looks=looks,
        )
        self.assertEqual(out, [])


if __name__ == "__main__":
    unittest.main()
