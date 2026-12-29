"""Formula Studio's editor logic (gui/static/js/studio.js), run in Node."""

import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fractalgen import kernels
from fractalgen.equation_kernel import equation_kernel
from fractalgen.equations import parse_equation
from fractalgen.generators.escape import FORMULAS
from fractalgen.gui import server as gui

STATIC = Path(__file__).resolve().parents[1] / "fractalgen/gui/static"

# The studio with the real catalog and store. Rendering is never answered: these tests end first.
SETUP = """
import { readFileSync } from 'node:fs';
const input = JSON.parse(readFileSync(0, 'utf8'));
globalThis.window = { devicePixelRatio: 1, screen: { width: 1600, height: 900 } };
globalThis.history = { replaceState() {} };
globalThis.location = { hash: '' };
const stored = new Map(Object.entries(input.stored || {}));
globalThis.localStorage = { getItem: (k) => stored.get(k) ?? null, setItem: (k, v) => stored.set(k, v) };
const store = await import('./js/store.js');
const studio = await import('./js/studio.js');
const { setTransport } = await import('./js/util.js');
setTransport(() => new Promise(() => {}));
const { S } = store;
S.catalog = input.catalog;
store.buildAspects();
const load = (params = {}) => {
  S.state = store.normalizeState(structuredClone(input.state));
  Object.assign(S.state.params, params);
  S.baseline = structuredClone(S.state);
  store.resetHistory();
};
load();
"""

# Just enough of a document for Preact to draw into, and for a test to click and type in.
# It goes before SETUP, because Preact looks for requestAnimationFrame when it is imported.
DOM = """
class El {
  constructor(tag, text) {
    Object.assign(this, { localName: tag, data: text, nodeType: tag ? 1 : 3, childNodes: [], attrs: {}, on: {},
                          style: {}, value: '', className: '', selectionStart: 0, selectionEnd: 0 });
  }
  get firstChild() { return this.childNodes[0] || null; }
  get nextSibling() { return this.parentNode?.childNodes[this.parentNode.childNodes.indexOf(this) + 1] || null; }
  get all() { return this.childNodes.flatMap((n) => [n, ...n.all]); }
  get text() { return this.localName ? this.childNodes.map((n) => n.text).join('') : this.data; }
  insertBefore(node, before) {
    node.parentNode?.removeChild(node);
    this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, node);
    node.parentNode = this;
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  removeChild(node) { this.childNodes.splice(this.childNodes.indexOf(node), 1); node.parentNode = null; }
  setAttribute(k, v) { if (k === 'class') this.className = String(v); else this.attrs[k] = String(v); }
  removeAttribute(k) { if (k === 'class') this.className = ''; else delete this.attrs[k]; }
  addEventListener(type, f) { this.on[type] = f; }
  removeEventListener(type) { delete this.on[type]; }
  contains(node) { return node === this || this.all.includes(node); }
  matches(s) {
    return s[0] === '.' ? this.className.split(' ').includes(s.slice(1)) : s[0] === '#' ? this.id === s.slice(1) || this.attrs.id === s.slice(1)
      : this.localName === s;
  }
  querySelectorAll(s) { return this.all.filter((n) => n.localName && n.matches(s)); }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
  setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; }
  focus() {
    const was = document.activeElement;
    if (was === this) return;
    document.activeElement = this;
    if (was) { fire(was, 'blur', {}, false); fire(was, 'focusout'); }
    fire(this, 'focus', {}, false); fire(this, 'focusin');
  }
}
// Preact looks for these to name an event. Browsers have none for focusin and focusout.
for (const type of ['click', 'input', 'change', 'select', 'keydown', 'keyup', 'focus', 'blur', 'toggle',
                    'pointerdown', 'pointerup', 'pointercancel', 'pointermove']) El.prototype[`on${type}`] = null;
function fire(target, type, more = {}, bubbles = true) {
  const e = { type, target, detail: 0, preventDefault() {}, stopPropagation() {}, ...more };
  for (let n = target; n; n = bubbles ? n.parentNode : null) {
    e.currentTarget = n;
    n.on[type]?.call(n, e);
  }
}
globalThis.document = {
  activeElement: null,
  createElement: (tag) => new El(tag),
  createElementNS: (_, tag) => new El(tag),
  createTextNode: (text) => new El(null, text),
};
globalThis.requestAnimationFrame = (f) => setTimeout(f);
globalThis.cancelAnimationFrame = clearTimeout;
"""

PAGE = """
const { html, render } = await import('./vendor/preact-htm.js');
const wait = (ms = 20) => new Promise((resolve) => setTimeout(resolve, ms));
let page = null;
const spec = S.catalog.generators.escape_time.params.find((p) => p.name === 'formula');
const mount = async (view) => {
  if (page) render(null, page);
  page = new El('body');
  const Page = () => { store.useStore(); return view(); };
  render(html`<${Page} />`, page);
  await wait();
};
const inline = () => html`<${studio.FormulaStudio} spec=${spec} inline=${true} />`;
const panel = () => html`<${studio.FormulaStudio} spec=${spec} />`;
const sliders = () => html`<${studio.FormulaParameters} />`;
const box = () => page.querySelector('textarea');
const button = (label) => page.querySelectorAll('button').find((b) => b.text.trim() === label || b.attrs['aria-label'] === label);
const click = async (label) => { fire(button(label), 'click'); await wait(); };
const type = async (text) => { box().value = text; box().setSelectionRange(text.length, text.length); fire(box(), 'input'); await wait(); };
const enter = async () => { fire(box(), 'keydown', { key: 'Enter' }); await wait(); };
const row = (name) => page.querySelectorAll('div').find((n) => n.attrs['aria-label'] === `Slider ${name}`);
const field = (label) => page.querySelectorAll('input').find((n) => n.attrs['aria-label'] === label);
const lit = () => [page.querySelectorAll('.studio-param').filter((n) => n.matches('.on')).map((n) => n.attrs['aria-label']),
                   page.querySelectorAll('mark').filter((n) => n.matches('.on')).map((n) => n.text)];
const message = () => page.querySelector('.studio-message')?.text.replace(/\\s+/g, ' ').trim();
"""


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
@unittest.skipUnless((STATIC / "js/equation.js").is_file(), "equation.js not present")
class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for name in ("js", "vendor"):
            shutil.copytree(STATIC / name, cls.root / name)
        (cls.root / "package.json").write_text('{"type": "module"}')
        cls.catalog = gui.catalog()
        cls.templates = cls.catalog["formula_templates"]
        cls.state = gui.recipe_state("mandelbrot_cosmic", 64, 36)

    @classmethod
    def run_script(cls, script, before="", **data):
        """What ``script`` leaves in ``out``."""
        proc = subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                before
                + SETUP
                + script
                + "\nprocess.stdout.write(JSON.stringify(out), () => process.exit());",
            ],
            cwd=cls.root,
            input=json.dumps({"catalog": cls.catalog, "state": cls.state, **data}),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode:
            raise AssertionError(proc.stderr[-1500:])  # not the minified line before it
        return json.loads(proc.stdout)

    @classmethod
    def run_js(cls, expression):
        return cls.run_script(f"const out = {expression};")

    @classmethod
    def run_page(cls, script, **data):
        return cls.run_script(PAGE + script, before=DOM, **data)

    def test_every_builtin_has_a_template_with_its_settings(self):
        builtin = {n for n in FORMULAS.names() if FORMULAS.get(n).kind_id is not None}
        self.assertLessEqual(builtin | {"sine_julia"}, set(self.templates))
        for name, t in self.templates.items():
            with self.subTest(name=name):
                formula = FORMULAS.get(name)
                self.assertEqual(t["julia"], formula.julia)
                self.assertEqual(t["bailout"], formula.bailout)

    def test_templates_match_the_builtin_kernel(self):
        ci, cr = np.mgrid[-1.6:1.6:61j, -2.1:1.3:83j]
        jc, k, max_iter = 0.5667 - 0.21j, -0.5, 40
        for name, t in self.templates.items():
            kind = FORMULAS.get(name).kind_id
            if kind is None:
                continue
            with self.subTest(name=name):
                want, want_escaped = kernels.escape_kernel(
                    cr, ci, max_iter, kind, jc.real, jc.imag, k, np.zeros(61, np.uint8)
                )
                got, escaped = equation_kernel(
                    cr,
                    ci,
                    max_iter,
                    parse_equation(t["source"]).program,
                    np.empty(0),
                    t["julia"],
                    jc,
                    k,
                    t["bailout"] ** 2,
                    math.log(t["degree"]),
                    np.zeros(61, np.uint8),
                )
                np.testing.assert_array_equal(escaped, want_escaped)
                # Counts differ only by the constant log(log(bailout)) term.
                inside = (want_escaped == 1) & (want > 1) & (want < max_iter - 1)
                self.assertGreater(inside.sum(), 100)
                offset = math.log(math.log(2)) / math.log(2)
                np.testing.assert_allclose((got - want)[inside], offset, atol=1e-6)

    def test_applying_keeps_settings_and_prunes_sliders(self):
        first = self.run_js(
            "studio.appliedParams({formula: 'phoenix', equation: ''}, 'a*z^2 + c', ['a'])"
        )
        self.assertEqual(
            first,
            {
                "equation": "a*z^2 + c",
                "coefficients": {"a": 1},
                "julia_mode": True,
                "bailout": 2,
                "degree": 2,
            },
        )
        again = self.run_js(
            "studio.appliedParams({formula: 'phoenix', equation: 'a*z + d', coefficients: {a: 0, d: 3},"
            " julia_mode: false, bailout: 9, degree: 1}, 'a*z + b', ['a', 'b'])"
        )
        self.assertEqual(
            again,
            {
                "equation": "a*z + b",
                "coefficients": {"a": 0, "b": 1},
                "julia_mode": False,
                "bailout": 9,
                "degree": 1,
            },
        )

    def test_constants_show_only_when_read(self):
        for params, want in (
            ({"formula": "mandelbrot"}, [False, False]),
            ({"formula": "julia"}, [True, False]),
            ({"formula": "phoenix"}, [True, True]),
            ({"formula": "some_plugin"}, [True, True]),
            ({"formula": "phoenix", "equation": "z^2 + c"}, [False, False]),
            (
                {"formula": "mandelbrot", "equation": "cos(z) + k", "julia_mode": True},
                [False, True],
            ),
            (
                {"formula": "mandelbrot", "equation": "z*c", "julia_mode": True},
                [True, False],
            ),
        ):
            with self.subTest(params=params):
                got = self.run_js(
                    f"['c', 'k'].map((n) => studio.usesParam(n, {json.dumps(params)}))"
                )
                self.assertEqual(got, want)

    def test_drafts(self):
        good, empty, long, broken = self.run_js(
            "['  a*z^2\\n + c ', ' ', 'z+'.repeat(200) + 'z', 'z^2 +'].map(studio.checkDraft)"
        )
        self.assertEqual(good, {"source": "a*z^2 + c", "names": ["a"], "error": None})
        for draft in (empty, long, broken):
            self.assertIsNone(draft["names"])
            self.assertTrue(draft["error"])
        self.assertIn("256", long["error"])

    def test_inserting_tokens(self):
        got = self.run_js(
            "[studio.insertToken('z + c', 0, 1, 'sin()'), studio.insertToken('z + ', 4, 4, 'sin()'),"
            " studio.insertToken('z', 1, 1, '^')]"
        )
        self.assertEqual(
            got,
            [
                {"text": "sin(z) + c", "caret": 6},
                {"text": "z + sin()", "caret": 8},
                {"text": "z^", "caret": 2},
            ],
        )

    def test_the_name_at_the_caret(self):
        got = self.run_js(
            "[[0], [1], [2], [6], [9], [0, 1], [0, 3]].map((at) => studio.nameAt('a*sin(z)', ...at))"
        )
        self.assertEqual(got, ["a", "a", "sin", "z", None, "a", None])

    def test_ranges_stretch_to_hold_the_value(self):
        got = self.run_js(
            "[studio.widen([-2, 2], 1.5, false), studio.widen([-2, 2], -3, false), studio.widen([0, 1], 3, true),"
            " studio.widen([-2, 2], 9e5, false)]"
        )
        self.assertEqual(got, [[-2, 2], [-6, 6], [0, 3], [-1e6, 1e6]])

    # ------------------------------------------------------------ components ----

    def test_inline_shows_every_catalog_equation_ready_to_edit(self):
        out = self.run_page("""
          S.catalog.formula_templates.tricorn.source = 'conj(z)^3 + c';
          const out = {};
          for (const formula of Object.keys(S.catalog.formula_templates)) {
            load({ formula });
            await mount(inline);
            out[formula] = [box().value, !!button('Apply'), !!button('Edit equation'), page.querySelectorAll('.studio-tokens').length];
          }
        """)
        want = {n: [t["source"], False, False, 0] for n, t in self.templates.items()}
        want["tricorn"][0] = "conj(z)^3 + c"
        self.assertEqual(out, want)

    def test_the_panel_version_still_opens_on_request(self):
        out = self.run_page("""
          await mount(panel);
          const out = [!!box()];
          await click('Edit equation');
          out.push(box().attrs.id || box().id, box().value, page.querySelectorAll('.studio-tokens').length, document.activeElement === box(),
                   !!page.querySelector('.studio-inline'));
          await click('Cancel');
          out.push(!!box(), document.activeElement === button('Edit equation'));
        """)
        self.assertEqual(
            out, [False, "studio-equation", "z^2 + c", 1, True, False, False, True]
        )

    def test_symbols_appear_when_asked_for(self):
        out = self.run_page("""
          await mount(inline);
          await click('Symbols');
          const out = [page.querySelectorAll('.studio-tokens').length];
          box().setSelectionRange(0, 1);
          await click('Insert sin()');
          out.push(box().value, box().selectionStart);
          await click('Symbols');
          out.push(page.querySelectorAll('.studio-tokens').length);
        """)
        self.assertEqual(out, [1, "sin(z)^2 + c", 6, 0])

    def test_edits_survive_switching_views(self):
        out = self.run_page("""
          const out = [], seen = () => out.push([box()?.value, S.state.params.equation, S.state.params.coefficients]);
          await mount(inline);
          await type('a*z^2 + b*c'); await enter(); seen();
          await mount(() => null);
          await mount(panel); seen();
          await type('a*z^3 + c');
          await mount(inline); seen();
          await click('Apply'); seen();
          store.undo(); await wait(); seen();
          await click('Back to mandelbrot'); seen();
        """)
        both = ["a*z^2 + b*c", {"a": 1, "b": 1}]
        self.assertEqual(
            out,
            [
                ["a*z^2 + b*c", *both],
                ["a*z^2 + b*c", *both],
                ["a*z^3 + c", *both],  # a draft is kept too, but not applied
                ["a*z^3 + c", "a*z^3 + c", {"a": 1}],
                ["a*z^2 + b*c", *both],
                ["z^2 + c", "", None],
            ],
        )

    def test_code_in_an_equation_is_only_an_error(self):
        out = self.run_page("""
          await mount(inline);
          const before = JSON.stringify(S.state.params), out = [];
          for (const text of ["z.constructor('globalThis.ran = 1')()", 'globalThis', '`${ran = 1}`', '<img src=x>']) {
            await type(text); await enter();
            out.push([JSON.stringify(S.state.params) === before, globalThis.ran ?? null, box().attrs['aria-invalid'],
                      message().endsWith(' The picture still shows the last equation that worked.')]);
          }
        """)
        self.assertEqual(out, [[True, None, "true", True]] * 4)

    def test_opaque_formulas(self):
        out = self.run_page("""
          const out = [];
          for (const missing of [false, true]) {
            if (missing) delete S.catalog.formula_templates; // an older server
            load({ formula: missing ? 'mandelbrot' : 'some_plugin' });
            await mount(inline);
            out.push([!!box(), message()]);
            await click('Write an equation');
            out.push([box().value, document.activeElement === box(), !!button('Apply'), S.state.params.equation]);
            await click('Cancel');
            out.push([!!box(), document.activeElement === button('Write an equation')]);
          }
          await click('Write an equation');
          await click('Apply');
          out.push(S.state.params.equation);
        """)
        for i, name in ((0, "some plugin"), (3, "mandelbrot")):
            self.assertEqual(
                out[i],
                [
                    False,
                    f"There is no equation to edit, because {name} is drawn by its own code.",
                ],
            )
            self.assertEqual(out[i + 1], ["z^2 + c", True, True, ""])
            self.assertEqual(out[i + 2], [False, True])
        self.assertEqual(out[6], "z^2 + c")

    def test_inline_keeps_mutations_and_explorers(self):
        out = self.run_page("""
          await mount(inline);
          const has = () => [!!button('Sketch nearby looks'), page.text.includes('Pick a Julia constant')];
          const out = [has()];
          await type('a*z^2 + b*c'); await enter(); out.push(has());
          await click('Try a mutation');
          out.push(S.state.params.equation !== 'a*z^2 + b*c', box().value === S.state.params.equation);
          await click('Undo mutation');
          out.push(S.state.params.equation, box().value);
        """)
        self.assertEqual(
            out,
            [[False] * 2, [True] * 2, True, True, "a*z^2 + b*c", "a*z^2 + b*c"],
        )

    def test_equation_and_sliders_point_at_each_other(self):
        out = self.run_page("""
          load({ equation: 'a*z^2 + b*a', coefficients: { a: 1, b: 2 } });
          await mount(() => html`<${studio.FormulaStudio} spec=${spec} inline=${true} /><${studio.FormulaParameters} />`);
          const out = [lit()];
          box().setSelectionRange(8, 8); box().focus(); await wait(); out.push(lit());
          box().setSelectionRange(3, 3); fire(box(), 'keyup'); await wait(); out.push(lit());
          row('a').querySelector('input').focus(); await wait(); out.push(lit());
          button('Symbols').focus(); await wait(); out.push(lit());
        """)
        self.assertEqual(
            out,
            [
                [[], []],
                [["Slider b"] * 2, ["b"]],  # in the studio, and in the parameter block
                [[], []],
                [["Slider a"] * 2, ["a", "a"]],
                [[], []],
            ],
        )

    def test_parameters_are_only_the_equation_sliders(self):
        out = self.run_page("""
          await mount(sliders);
          const out = [page.all.length];
          load({ equation: 'z^2 + c' }); await mount(sliders); out.push(page.all.length);
          load({ equation: 'a*z^2 + b*c', coefficients: { a: 1, b: 0.5 } });
          await mount(sliders);
          out.push(page.querySelectorAll('.studio-param').map((n) => n.attrs['aria-label']), !!box(), !!page.querySelector('select'));
          const [slide] = row('b').querySelectorAll('input');
          slide.value = '-1.25'; fire(slide, 'input'); await wait();
          out.push(S.state.params.coefficients);
          await click('Reset b to 0.5');
          out.push(S.state.params.coefficients, document.activeElement === row('b').querySelector('input'));
        """)
        self.assertEqual(
            out,
            [
                0,
                0,
                ["Slider a", "Slider b"],
                False,
                False,
                {"a": 1, "b": -1.25},
                {"a": 1, "b": 0.5},
                True,
            ],
        )

    def test_ranges_stay_in_the_browser(self):
        out = self.run_page("""
          load({ equation: 'a*z^2 + b*c', coefficients: { a: 1, b: 0.5 } });
          await mount(sliders);
          const before = JSON.stringify(store.stateForApi());
          const ends = (name) => { const { attrs, min, max } = row(name).querySelector('input'); return [Number(attrs.min ?? min), Number(attrs.max ?? max)]; };
          const put = async (label, value) => { const el = field(label); el.value = value; fire(el, 'change'); await wait(); };
          const out = [!!field('Min for a')];
          await click('Edit ranges');
          await put('Min for a', '0'); await put('Max for a', '1.5');
          out.push(ends('a'), ends('b'), JSON.parse(stored.get('fractalgen.ranges')));
          await put('Max for a', '-3');
          out.push(field('Max for a').attrs['aria-invalid'], ends('a'));
          await click('Use the default range for a');
          out.push(field('Max for a').attrs['aria-invalid'], ends('a'), stored.get('fractalgen.ranges'));
          out.push(JSON.stringify(store.stateForApi()) === before, S.history.undo.length);
        """)
        self.assertEqual(
            out,
            [
                False,
                [0, 1.5],
                [-2, 2],
                {"mandelbrot_cosmic/a": [0, 1.5]},
                "true",
                [0, 1.5],
                "false",
                [-2, 2],
                "{}",
                True,
                0,
            ],
        )

    def test_stored_ranges_are_checked(self):
        ranges = {
            f"mandelbrot_cosmic/{name}": value
            for name, value in zip(
                "abdfg", ([-1, 4], [4, 1], ["0", 1], [0, 1e9], {"0": 1})
            )
        }
        read = "const out = [...'abdfg'].map(studio.rangeOf);"
        got = self.run_script(read, stored={"fractalgen.ranges": json.dumps(ranges)})
        self.assertEqual(got, [[-1, 4], None, None, None, None])
        for broken in ("{", "null", "3", "[]"):
            with self.subTest(broken=broken):
                got = self.run_script(read, stored={"fractalgen.ranges": broken})
                self.assertEqual(got, [None] * 5)
