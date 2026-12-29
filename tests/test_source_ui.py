"""The code view's draft handling and TOML helpers (gui/static/js/source.js), run in Node."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from fractalgen.gui import server as gui
from fractalgen.gui.source import source_state, state_source
from fractalgen.recipe import RECIPES

STATIC = Path(__file__).resolve().parents[1] / "fractalgen/gui/static"

# A page whose requests are answered by hand, so a test decides what happens while one is pending.
PAGE = """
const { SourceSession } = await import('./js/source.js');
const { ApiError } = await import('./js/util.js');
const settle = () => new Promise((resolve) => setTimeout(resolve));
const page = { look: { recipe: 'one', zoom: 1 }, waiting: [], commits: [] };
const wait = (kind, state, source) => new Promise((resolve, reject) => {
  page.waiting.push({ kind, state, source, resolve, reject });
});
const s = new SourceSession({
  look: () => ({ key: JSON.stringify(page.look), name: page.look.recipe, state: { ...page.look } }),
  read: (state) => wait('read', state),
  check: (state, source) => wait('check', state, source),
  commit: (state) => { page.commits.push(state); page.look = state; },
  changed: () => {},
});
const answer = async (value) => {
  const request = page.waiting.shift();
  if (value instanceof Error) request.reject(value); else request.resolve(value);
  await settle();
  return request;
};
const change = (look) => { page.look = { ...page.look, ...look }; s.sync(); };
const shown = () => ({ draft: s.draft, dirty: s.dirty, conflict: s.conflict, commits: page.commits.length,
                       waiting: page.waiting.map((r) => r.kind) });
s.sync();
await answer('A');
"""


@unittest.skipUnless(shutil.which("node"), "Node required for JS tests")
class SourceUiCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        for name in ("js", "vendor"):
            shutil.copytree(STATIC / name, cls.root / name)
        (cls.root / "package.json").write_text('{"type": "module"}')

    def run_js(self, script, data=None):
        """What ``script`` leaves in ``out``; it finds ``data`` as ``input``."""
        proc = subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                script + "\nprocess.stdout.write(JSON.stringify(out));",
            ],
            cwd=self.root,
            input=json.dumps(data),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode:
            raise AssertionError(proc.stderr)
        return json.loads(proc.stdout)

    def helpers(self, script, data=None):
        return self.run_js(
            "import { readFileSync } from 'node:fs';"
            "const { addBlock, controlsAt, locate, parse, snippets } = await import('./js/source.js');"
            "const input = JSON.parse(readFileSync(0, 'utf8'));" + script,
            data,
        )


class DraftTests(SourceUiCase):
    def page(self, script):
        return self.run_js(PAGE + script)

    def test_a_clean_editor_follows_the_look(self):
        out = self.page("change({ zoom: 2 }); await answer('B'); const out = shown();")
        self.assertEqual(
            out,
            {
                "draft": "B",
                "dirty": False,
                "conflict": False,
                "commits": 0,
                "waiting": [],
            },
        )

    def test_typing_sends_nothing(self):
        out = self.page(
            "s.edit('A1'); s.edit('A12'); await settle(); const out = shown();"
        )
        self.assertEqual(
            out,
            {
                "draft": "A12",
                "dirty": True,
                "conflict": False,
                "commits": 0,
                "waiting": [],
            },
        )

    def test_checking_does_not_apply(self):
        out = self.page(
            "s.edit('bad'); s.validate(); await answer(new ApiError('no', null, 400));"
            "const out = [shown(), s.verdict];"
            "s.edit('worse'); s.validate(); await answer(new Error('offline')); out.push(s.verdict);"
        )
        self.assertEqual(out[0]["commits"], 0)
        self.assertEqual(out[1], {"draft": "bad", "error": "no"})
        self.assertEqual(out[2], out[1])  # no answer is not a verdict

    def test_apply_commits_the_checked_state_once(self):
        out = self.page(
            "s.edit('draft'); s.apply(); s.apply(); await settle();"
            "const { source } = await answer({ state: { recipe: 'one', zoom: 5 }, source: 'clean' });"
            "s.sync(); const out = [source, page.commits, shown()];"
        )
        self.assertEqual(out[0], "draft")
        self.assertEqual(out[1], [{"recipe": "one", "zoom": 5}])
        self.assertEqual(
            out[2],
            {
                "draft": "clean",
                "dirty": False,
                "conflict": False,
                "commits": 1,
                "waiting": [],
            },
        )

    def test_a_refused_draft_stays(self):
        out = self.page(
            "s.edit('bad'); s.apply(); await settle(); await answer(new ApiError('Line 1', null, 400));"
            "const out = [shown(), s.verdict, s.applying];"
        )
        self.assertEqual(
            (out[0]["draft"], out[0]["dirty"], out[0]["commits"]), ("bad", True, 0)
        )
        self.assertEqual(out[1:], [{"draft": "bad", "error": "Line 1"}, False])

    def test_a_changed_look_never_replaces_a_draft(self):
        start = "s.edit('mine'); change({ recipe: 'two' }); await answer('B');"
        out = self.page(start + "const out = [shown(), await s.apply(), shown()];")
        self.assertEqual((out[0]["draft"], out[0]["conflict"]), ("mine", True))
        self.assertFalse(out[1])
        self.assertEqual((out[2]["commits"], out[2]["waiting"]), (0, []))
        with self.subTest("keep"):
            out = self.page(
                start + "s.keep(); s.apply(); await settle(); const out = [shown()];"
                "const { state } = await answer({ state: page.look, source: 'mine' }); out.push(state, shown());"
            )
            self.assertEqual(
                (out[0]["conflict"], out[0]["waiting"]), (False, ["check"])
            )
            # Keep the original exposure anchor, not the look opened during editing.
            self.assertEqual(out[1]["recipe"], "one")
            self.assertEqual((out[2]["commits"], out[2]["dirty"]), (1, False))
        with self.subTest("load, then undo"):
            out = self.page(
                start
                + "s.revert(); const out = [shown()]; s.undo(); out.push(shown());"
            )
            self.assertEqual((out[0]["draft"], out[0]["dirty"]), ("B", False))
            self.assertEqual((out[1]["draft"], out[1]["dirty"]), ("mine", True))

    def test_undoing_the_change_ends_the_conflict(self):
        out = self.page(
            "s.edit('mine'); change({ zoom: 2 }); await answer('B'); const out = [s.conflict];"
            "change({ zoom: 1 }); await settle(); out.push(s.conflict, shown().waiting, s.draft);"
        )
        self.assertEqual(out, [True, False, [], "mine"])

    def test_an_unseen_change_stops_apply(self):
        # The look moved without the editor hearing of it, as setAspect does while it loads.
        out = self.page(
            "s.edit('mine'); page.look.zoom = 2; s.apply(); await settle(); const out = [shown().waiting];"
            "await answer('B'); out.push(shown());"
        )
        self.assertEqual(out[0], ["read"])
        self.assertEqual(
            (out[1]["conflict"], out[1]["commits"], out[1]["waiting"]), (True, 0, [])
        )

    def test_a_change_during_apply_discards_the_answer(self):
        start = (
            "s.edit('mine'); s.apply(); await settle(); page.look = { ...page.look, zoom: 2 };"
            "await answer({ state: { recipe: 'one', zoom: 9 }, source: 'late' });"
        )
        out = self.page(
            start + "const out = [shown()]; await answer('B'); out.push(shown());"
        )
        self.assertEqual((out[0]["commits"], out[0]["waiting"]), (0, ["read"]))
        self.assertEqual(
            (out[1]["draft"], out[1]["conflict"], out[1]["commits"]), ("mine", True, 0)
        )
        with self.subTest("a new frame size with the same code is checked again"):
            out = self.page(
                start
                + "await answer('A'); const { kind, state } = await answer({ state: page.look, source: 'ok' });"
                "const out = [kind, state.zoom, shown()];"
            )
            self.assertEqual(out[:2], ["check", 2])
            self.assertEqual((out[2]["commits"], out[2]["draft"]), (1, "ok"))

    def test_typing_during_apply_stays_a_draft(self):
        out = self.page(
            "s.edit('one'); s.apply(); await settle(); s.edit('one more');"
            "await answer({ state: { recipe: 'one', zoom: 3 }, source: 'ONE' }); const out = [shown(), s.base.source];"
        )
        self.assertEqual(
            (out[0]["draft"], out[0]["dirty"], out[0]["commits"]), ("one more", True, 1)
        )
        self.assertFalse(out[0]["conflict"])
        self.assertEqual(out[1], "ONE")

    def test_an_outdated_read_is_dropped(self):
        out = self.page(
            "change({ zoom: 2 }); change({ zoom: 3 }); const out = [shown().waiting.length];"
            "await answer('B'); out.push(s.draft); const { state } = await answer('C'); out.push(state.zoom, s.draft);"
        )
        self.assertEqual(out, [1, "A", 3, "C"])

    def test_a_failed_read_keeps_the_draft_and_waits(self):
        out = self.page(
            "s.edit('mine'); change({ zoom: 2 }); await answer(new Error('offline')); s.sync();"
            "const out = [shown(), await s.apply()]; s.retry(); out.push(shown().waiting); await answer('A'); out.push(shown());"
        )
        self.assertEqual(
            (out[0]["draft"], out[0]["waiting"], out[1]), ("mine", [], False)
        )
        self.assertEqual(out[2], ["read"])
        self.assertEqual((out[3]["draft"], out[3]["conflict"]), ("mine", False))

    def test_undo_merges_one_gesture(self):
        out = self.page(
            "for (const t of ['A1', 'A12', 'A123']) s.edit(t, [t.length, t.length], 'type'); s.edit('A9');"
            "const out = []; for (const step of ['undo', 'undo', 'undo', 'redo', 'redo']) { s[step](); out.push(s.draft); }"
        )
        self.assertEqual(out, ["A123", "A", "A", "A123", "A9"])

    def test_the_page_hears_only_about_transitions(self):
        out = self.run_js("""
          const { S } = await import('./js/store.js');
          const { setTransport } = await import('./js/util.js');
          const { session } = await import('./js/source.js');
          const out = [S.ui.sourceDirty];
          let value = false;
          Object.defineProperty(S.ui, 'sourceDirty', { get: () => value, set: (v) => { value = v; out.push(v); } });
          S.catalog = { tone_ops: [], platform: 'mac' };
          S.state = { recipe: 'one', generator: 'escape_time', params: {} };
          setTransport(async () => Response.json({ source: 'A' }));
          session.sync();
          await session.loading;
          for (const text of ['A1', 'A12', 'A', 'B']) session.edit(text);
        """)
        self.assertEqual(out, [False, True, False, True])


class TomlTests(SourceUiCase):
    def state(self, name="dragon_lettering"):
        return gui.recipe_state(name, 64, 36)

    def test_coloring_keeps_every_character(self):
        texts = [state_source(self.state(name)) for name in RECIPES]
        texts += [
            "",
            "\n\n",
            'a = "open',
            "x = [\n  [1, 2],\n",
            "a = '''\n[no]\n''' # end",
            '"\\',
            "[[recipe",
            "é = 'λ' \t",
        ]
        out = self.helpers(
            "const out = input.map((t) => parse(t).map((l) => l.tokens.map((x) => x.text).join('')).join('\\n'));",
            texts,
        )
        self.assertEqual(out, texts)

    def test_controls_know_the_catalog(self):
        source = (
            '[recipe.x]\ngenerator = "escape_time"\npalette = "ember"\nview = { center = [0, 0.5], half_width = 2 }\n'
            '[recipe.x.params]\nmax_iter = 300\nc = [-0.8, 0.156]\ncyclic = true\nequation = "z^2 + a"\n'
            'coefficients = { a = 0.15 }\n[[recipe.x.post]]\nop = "bloom"\nradius = 60\n'
        )
        found = self.helpers(
            "const lines = parse(input.source); const out = {};"
            "lines.forEach((l, i) => { if (l.key) out[l.key] = controlsAt(lines, i, input.catalog, 2); });",
            {"source": source, "catalog": gui.catalog()},
        )
        controls = {key: row["controls"] for key, row in found.items()}
        bounds = lambda c: (c["min"], c["max"], c["step"])
        self.assertIn("ember", controls["palette"][0]["options"])
        self.assertEqual(
            [c["label"] for c in controls["view"]], ["x", "y", "half_width"]
        )
        self.assertEqual(bounds(controls["max_iter"][0]), (10, 5000, 10))
        self.assertTrue(controls["max_iter"][0]["int"])
        self.assertEqual([c["label"] for c in controls["c"]], ["real", "imaginary"])
        self.assertIs(controls["cyclic"][0]["value"], True)
        self.assertEqual(controls["equation"], [])
        self.assertEqual(
            (
                controls["coefficients"][0]["label"],
                controls["coefficients"][0]["value"],
            ),
            ("a", 0.15),
        )
        self.assertEqual(bounds(controls["radius"][0]), (2, 300, 1))
        self.assertEqual(found["radius"]["label"], "Radius")

    def test_every_snippet_is_accepted(self):
        for name in ("dragon_lettering", "julia_dragon"):
            state = self.state(name)
            out = self.helpers(
                "const lines = parse(input.source);"
                "const out = snippets(input.catalog, lines).map((s) => [s.table, addBlock(input.source, lines, s)]);",
                {"source": state_source(state), "catalog": gui.catalog()},
            )
            self.assertEqual({table for table, _ in out}, {"post", "layers", "tone"})
            for table, added in out:
                with self.subTest(name=name, text=added["text"]):
                    new = source_state(state, added["text"])
                    if table != "tone":
                        self.assertEqual(len(new[table]), len(state[table]) + 1)
                    self.assertNotIn("\n\n\n", added["text"])
                    self.assertIn(added["text"][added["caret"]], "\n")

    def test_errors_point_at_their_line(self):
        head = '[recipe.current]\ngenerator = "escape_time"\n'
        cases = {
            "palette = ": head + "palette = ",
            'palette = "embr"': head + 'palette = "embr"',
            "max_itr = 3": head + "[recipe.current.params]\nk = 1\nmax_itr = 3",
            'value = "x"': head
            + '[[recipe.current.post]]\nop = "vignette"\nvalue = 1\n'
            '[[recipe.current.post]]\nop = "vignette"\nvalue = "x"',
            "sizee = 3": head + '[[recipe.current.layers]]\ntype = "text"\nsizee = 3',
            "view = { rotation = true }": head + "view = { rotation = true }",
            "[recipe.current.portrait]": head
            + "[recipe.current.portrait]\npalette = 'ember'",
            "[[recipe.current.post]]": head + "[[recipe.current.post]]\nvalue = 1",
        }
        drafts = []
        for draft in cases.values():
            with self.assertRaises(ValueError) as caught:
                source_state(self.state("julia_dragon"), draft)
            drafts.append([str(caught.exception), draft])
        out = self.helpers(
            "const out = input.map(([error, text]) => text.split('\\n')[locate(error, parse(text)).row] ?? error);",
            drafts,
        )
        self.assertEqual(out, list(cases))


if __name__ == "__main__":
    unittest.main()
