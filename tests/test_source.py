"""The GUI's code view: states as TOML, edited TOML as states, and formula templates."""

import json
import subprocess
import sys
import threading
import tomllib
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib import error, request

import numpy as np

from fractalgen.equations import parse_equation
from fractalgen.generators import escape
from fractalgen.generators.base import GENERATORS
from fractalgen.gui import server as gui
from fractalgen.gui.source import MAX_LENGTH, source_api, source_state, state_source
from fractalgen.palette import PALETTES
from fractalgen.recipe import RECIPES, Recipe

ROOT = Path(__file__).resolve().parents[1]
LAND, PORT = (64, 36), (36, 64)
ESCAPE = '[recipe.current]\ngenerator = "escape_time"\n'


def through_json(value):
    """What the page sends back: ids aside, the same data with 2.0 and 2 alike."""
    return json.loads(
        json.dumps(value),
        parse_float=lambda s: int(float(s)) if float(s).is_integer() else float(s),
    )


class SourceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()

    def state(self, name="julia_dragon", size=LAND, **edits):
        return {**gui.recipe_state(name, *size), **edits}

    def table(self, state):
        return tomllib.loads(state_source(state))["recipe"]["current"]

    def refuse(self, source, *words, state=None):
        """The one-line message for a draft that must not be accepted."""
        with self.assertRaises(ValueError) as caught:
            source_state(state or self.state(), source)
        message = str(caught.exception)
        self.assertIs(type(caught.exception), ValueError)
        self.assertNotIn("\n", message)
        for word in words:
            self.assertIn(word, message)
        return message


class RoundTripTests(SourceCase):
    def test_every_builtin_in_both_orientations(self):
        for name in RECIPES:
            for size in (LAND, PORT):
                with self.subTest(name=name, size=size):
                    state = self.state(name, size)
                    source = state_source(state)
                    back = source_api({"state": state, "source": source})
                    self.assertEqual(back, {"state": state, "source": source})
                    self.assertEqual(state_source(through_json(state)), source)
                    before, after = map(gui.state_recipe, (state, back["state"]))
                    for frame in (LAND, PORT):
                        self.assertEqual(
                            gui.resolved_state(after, name, *frame),
                            gui.resolved_state(before, name, *frame),
                        )

    def test_page_only_data_stays_out(self):
        state = self.state(
            post=[{"op": "vignette", "value": 0.3, "id": "p1", "mix": None}],
            layers=[{"type": "text", "text": "HI", "id": "l1", "font": None}],
            seq=4,
            client="abc",
            computeMode="auto",
        )
        source = state_source(state)
        for word in (
            "id =",
            "p1",
            "l1",
            "seq",
            "client",
            "computeMode",
            "null",
            "font",
        ):
            self.assertNotIn(word, source)
        clean = source_state(state, source)
        self.assertEqual(set(clean), set(self.state()))
        self.assertEqual(clean["post"], [{"op": "vignette", "value": 0.3}])
        self.assertEqual(clean["layers"], [{"type": "text", "text": "HI"}])

    def test_it_is_an_ordinary_recipe(self):
        table = self.table(self.state("dragon_lettering", PORT))
        recipe = Recipe.from_table("pasted", table)
        self.assertEqual(recipe.layers[0]["text"], "FRAC\nTAL")
        self.assertEqual(recipe.background["fill"], "self")
        self.assertEqual(table["view"]["half_width"], 0.6)
        self.assertEqual(table["params"]["formula"], "julia")

    def test_custom_equation(self):
        state = self.state("mandelbrot_cosmic")
        state["params"].update(
            equation="z^2 + c + 0.1*a*zp",
            coefficients={"a": 0.15},
            julia_mode=True,
            bailout=3.5,
            degree=2.0,
            max_iter=60,
        )
        back = source_state(state, state_source(state))
        self.assertEqual(back, state)
        edited = state_source(state).replace("0.1*a*zp", "b*conj(z)")
        edited = edited.replace("{ a = 0.15 }", "{ b = 0.5 }")
        params = source_state(state, edited)["params"]
        self.assertEqual(params["equation"], "z^2 + c + b*conj(z)")
        self.assertEqual(params["coefficients"], {"b": 0.5})

    def test_layers_and_effects_keep_their_order(self):
        state = self.state(
            palette={"stops": ["000000", "ff8800", "ffffff"], "positions": [0, 0.2, 1]},
            tone={"black": 0.05, "per_frame": True},
            background={"fill": "palette:abyss_r", "dim": 0.4},
            layers=[
                {"type": "shape", "shape": "star", "fill": "recipe:mandelbrot_cosmic"},
                {"type": "text", "text": 'A "quoted"\n\\line\t\u2603', "name": "title"},
                {"type": "shape", "shape": "circle", "fill": "#fff", "enabled": False},
            ],
            post=[
                {"op": "vignette", "value": 0.4},
                {"op": "bloom", "amount": 0.2, "radius": 30.0, "mix": 0.5},
                {"op": "vignette", "value": 0.1, "enabled": False},
                {"op": "tint", "value": "ffd9a0"},
            ],
        )
        for size in (LAND, PORT):
            state.update(width=size[0], height=size[1])
            back = source_state(state, state_source(state))
            for key in ("palette", "tone", "background", "layers", "post"):
                self.assertEqual(back[key], state[key], key)

    def test_older_states_and_short_forms(self):
        old = self.state(
            layers=[], mask={"shape": "star", "background": "self"}, post={"bloom": 0.4}
        )
        table = self.table(old)
        self.assertEqual(table["layers"], [{"type": "shape", "shape": "star"}])
        self.assertEqual(table["background"], {"fill": "self"})
        self.assertEqual(table["post"], [{"op": "bloom", "amount": 0.4}])
        short = source_state(
            old, ESCAPE + "post = { palette = 'ember', palette_mix = 0.5, bloom = 1 }"
        )
        self.assertEqual(
            short["post"],
            [
                {"op": "palette", "value": "ember", "mix": 0.5},
                {"op": "bloom", "amount": 1.0},
            ],
        )

    def test_same_pixels(self):
        state = self.state("mandelbrot_cosmic", tone={"white": 0.9})
        state["params"].update(equation="z^2 + c + a*zp", coefficients={"a": 0.2})
        state["params"]["max_iter"] = 60
        state["layers"] = [{"type": "shape", "shape": "star", "glow": 0.5}]
        state["post"] = [{"op": "vignette", "value": 0.5}]
        back = source_state(state, state_source(state))
        images = [gui.state_recipe(s).render(*LAND) for s in (state, back)]
        np.testing.assert_array_equal(*images)


class EditTests(SourceCase):
    def test_edits_keep_the_recipe_and_its_other_orientation(self):
        for size, other in ((LAND, PORT), (PORT, LAND)):
            with self.subTest(size=size):
                state = self.state(size=size)
                current = state["params"]["max_iter"]
                source = state_source(state).replace(
                    f"max_iter = {current}", "max_iter = 77"
                )
                back = source_state(state, source)
                self.assertEqual(back["recipe"], "julia_dragon")
                self.assertEqual((back["width"], back["height"]), size)
                recipe = gui.state_recipe(back)
                base = RECIPES.get("julia_dragon")
                self.assertEqual(recipe.resolve(*other)[2], base.resolve(*other)[2])
                self.assertEqual(recipe.resolve(*other)[1]["max_iter"], 77)

    def test_new_generator_starts_from_its_defaults(self):
        for generator in ("newton_poly", "physarum", "domain_color"):
            for size in (LAND, PORT):
                with self.subTest(generator=generator, size=size):
                    back = source_state(
                        self.state(size=size),
                        f'[recipe.mine]\ngenerator = "{generator}"',
                    )
                    self.assertIsNone(back["recipe"])
                    blank = Recipe("blank", generator)
                    self.assertEqual(back, gui.resolved_state(blank, None, *size))
        self.refuse('[recipe.x]\ngenerator = "newton"\nparams = { formula = "julia" }')

    def test_missing_lines_are_defaults(self):
        back = source_state(self.state(), ESCAPE)
        self.assertEqual(back["recipe"], "julia_dragon")
        self.assertEqual(back["palette"], "cosmic")
        self.assertEqual(back["params"]["formula"], "mandelbrot")
        self.assertEqual(back["view"]["half_width"], 2.0)
        lettering = source_state(self.state("dragon_lettering"), ESCAPE)
        self.assertEqual((lettering["layers"], lettering["background"]), ([], {}))
        explicit = source_state(self.state(size=PORT), ESCAPE + "view = { zoom = 4 }")
        self.assertEqual(explicit["view"]["half_width"], 0.25)
        filled = source_state(self.state(size=PORT), ESCAPE + 'view = { fit = "fill" }')
        self.assertEqual(filled["view"]["fit"], "fill")

    def test_a_layer_the_phone_version_needs_cannot_go_missing(self):
        table = {
            "generator": "escape_time",
            "layers": [{"type": "text", "text": "HI", "name": "title"}],
            "portrait": {"layers": {"title": {"size": 0.5}}},
        }
        recipe = Recipe.from_table("_source_named", table)
        with patch.dict(RECIPES._items, {"_source_named": recipe}):
            state = self.state("_source_named")
            source = state_source(state)
            self.assertEqual(source_state(state, source), state)
            self.refuse(source.replace('"title"', '"other"'), "portrait", state=state)

    def test_nothing_is_registered_or_written(self):
        registries = (RECIPES, PALETTES, GENERATORS, escape.FORMULAS)
        before = [dict(r.items()) for r in registries]
        with patch.object(Path, "write_text") as write, patch.object(Path, "mkdir"):
            source_state(self.state(), "[recipe.brand_new]\ngenerator = 'newton'")
            write.assert_not_called()
        self.assertEqual([dict(r.items()) for r in registries], before)


class RefusalTests(SourceCase):
    def test_syntax_errors_say_where(self):
        for source, place in (
            (ESCAPE + "palette 3", "Line 3, column 9: "),
            (ESCAPE + "palette = ", "Line 3, column 10: "),
            (ESCAPE + "params = { k = 1, k = 2 }", "Line 3, column 24: "),
            (ESCAPE + "[recipe.current]", "Line 3, column 16: "),
        ):
            with self.subTest(source=source):
                self.assertTrue(self.refuse(source).startswith(place))

    def test_not_one_look(self):
        for source in ("", "recipe = 1", "[recipe]\na = 1", ESCAPE + "[recipe.b]"):
            self.refuse(source, "exactly one look")
        self.refuse("[formula.x]\nz = 'z'", "'formula' does not belong")
        self.refuse("[recipe.x]\npalette = 'ember'", "needs a generator")
        self.refuse(None, "must be text")
        self.refuse("#" * (MAX_LENGTH + 1), "limit")
        self.refuse(ESCAPE + "a = " + "[" * 9000, "nested too deeply")
        self.refuse(ESCAPE + "a = " + "9" * 9000, "too many digits")

    def test_what_a_state_cannot_hold(self):
        for line in (
            "portrait.view = { half_width = 1 }",
            "extends = 'julia_dragon'",
            "variants.a = { palette = 'ember' }",
            "mask = { shape = 'star' }",
            "tone_from = 'julia_dragon'",
            "tags = ['keep']",
            "description = 'x'",
        ):
            self.refuse(ESCAPE + line, line.split()[0].split(".")[0], "cannot be set")
        self.refuse(ESCAPE + "colour = 1", "'colour'")
        self.refuse(ESCAPE + "view = { ref_aspect = 2 }", "'ref_aspect'")
        self.refuse(ESCAPE + "layers = [{ type = 'text', id = 'a' }]", "'id'")
        self.refuse(ESCAPE + "params = { max_itr = 9 }", "'max_iter'")
        self.refuse("[recipe.x]\ngenerator = 'physarum'\nview = {}", "no view")

    def test_bad_values_name_the_setting(self):
        for line, where in (
            ("params = { gamma = nan }", "params.gamma"),
            ("params = { gamma = 'x' }", "params.gamma"),
            ("params = { c = [0, inf] }", "params.c"),
            ("params = { c = 'nan+1j' }", "params.c"),
            ("params = { c = 2020-01-01 }", "params.c"),
            ("params = { max_iter = 1.5 }", "params.max_iter"),
            ("params = { max_iter = 0 }", "params.max_iter"),
            ("params = { max_iter = 99999999999999999999 }", "params.max_iter"),
            ("params = { cyclic = 'yes' }", "params.cyclic"),
            ("params = { formula = 'nope' }", "params.formula"),
            ("params = { interior = [1, 2] }", "params.interior"),
            ("params = { palette = 'ember' }", "params.palette"),
            ("palette = 'embr'", "ember"),
            ("palette = 3", "palette"),
            ("view = { half_width = 0 }", "half_width"),
            ("view = { zoom = 1, half_width = 1 }", "view.zoom"),
            ("view = { rotation = '9**9**9' }", "view.rotation"),
            ("view = { fit = 'stretch' }", "view.fit"),
            ("tone = { black = 'a' }", "tone.black"),
            ("background = { fill = 'recipe:nope' }", "background.fill"),
            ("layers = [{ type = 'text', fill = 'blue' }]", "layers[0] (text).fill"),
            ("layers = [{ type = 'text', font = 'No Font' }]", "layers[0] (text).font"),
            ("layers = [{ type = 'image', image = 'no.png' }]", "no file 'no.png'"),
            ("post = [{ op = 'vignette', value = 'x' }]", "post[0] (vignette).value"),
            ("post = [{ op = 'bloom', radus = 1 }]", "'radius'"),
            ("post = [{ op = 'tint', value = 'red' }]", "post[0] (tint).value"),
            ("post = [{ value = 1 }]", "post[0]"),
        ):
            with self.subTest(line=line):
                self.refuse(ESCAPE + line, where)

    def test_formulas_are_checked_but_never_run(self):
        params = '"\n[recipe.current.params]\n'
        for equation, tail in (
            ("__import__('os').system('x')", ""),
            ("z.__class__", ""),
            ("z^2 +", ""),
            ("z^2 + a", "coefficients = { b = 1 }"),
            ("z^2 + a", "coefficients = { a = 1e9 }"),
            ("z^2 + c", "bailout = 1"),
            ("z^2 + c", "degree = 0"),
            ("z^2 + c", "max_iter = 5001"),
        ):
            with self.subTest(equation=equation, tail=tail):
                self.refuse(
                    f'{ESCAPE}[recipe.current.params]\nequation = "{equation}"\n{tail}',
                    "params.",
                )
        head = '[recipe.current]\ngenerator = "'
        for generator, line in (
            ("domain_color", "expr = '().__class__'"),
            ("domain_color", "expr = 'sin('"),
            ("domain_color", "expr = 'z + q'"),
            ("map_attractor", "coeffs = { zz = 1 }"),
            ("flame", "xforms = [{ foo = 1 }]"),
            ("lyapunov", "sequence = 'ABC'"),
        ):
            with self.subTest(generator=generator, line=line):
                self.refuse(head + generator + params + line, "params.")

    def test_bad_states(self):
        for edit in (
            {"generator": None},
            {"generator": "nope"},
            {"recipe": ["julia_dragon"]},
            {"params": []},
            {"width": 0},
            {"tone": {"black": float("nan")}},
            {"params": {"gamma": float("inf")}},
            {"view": {"half_width": -1}},
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                state_source(self.state(**edit))
        for body in (None, [], {}, {"state": 3}):
            with self.subTest(body=body), self.assertRaises((TypeError, ValueError)):
                source_api(body)


class TemplateTests(SourceCase):
    def add(self, name, **table):
        self.addCleanup(escape.FORMULAS.unregister, name)
        escape._formula_section(name, table, "test", False)
        return gui.catalog()["formula_templates"].get(name)

    def test_builtins(self):
        # The built-in kernel smooths every kind with log 2, so the cubic and quartic say 2 too.
        want = {
            "mandelbrot": ("z^2 + c", False, 2, 2),
            "julia": ("z^2 + c", True, 2, 2),
            "burning_ship": ("fold(z)^2 + c", False, 2, 2),
            "buffalo": ("fold(z)^2 - fold(z) + c", False, 2, 2),
            "tricorn": ("conj(z)^2 + c", False, 2, 2),
            "phoenix": ("z^2 + re(c) + k*zp", True, 2, 2),
            "celtic": ("abs(re(z^2)) + i*im(z^2) + c", False, 2, 2),
            "multibrot3": ("z^3 + c", False, 2, 2),
            "multibrot4": ("z^4 + c", False, 2, 2),
            "sine_julia": ("c*sin(z)", True, 50, 1),
        }
        got = gui.catalog()["formula_templates"]
        keys = ("source", "julia", "bailout", "degree")
        self.assertEqual({n: tuple(got[n][k] for k in keys) for n in want}, want)
        self.assertTrue(all(set(t) == set(keys) for t in got.values()))

    def test_toml_formulas_the_studio_can_read(self):
        for expr, source in (
            ("z**3 + c", "z^3 + c"),
            ("-z ** 2-1.5e-3 * conj( z )+ -c", "-z^2 - 1.5e-3*conj(z) + -c"),
            ("(z - 1.)*(z+pi) / 2 + c", "(z - 1.)*(z + pi)/2 + c"),
        ):
            with self.subTest(expr=expr):
                made = self.add("_source_ok", z=expr, degree=3, bailout=4)
                escape.FORMULAS.unregister("_source_ok")
                want = {"source": source, "julia": False, "bailout": 4, "degree": 3}
                self.assertEqual(made, want)
                self.assertEqual(parse_equation(source), parse_equation(expr))
        plain = self.add("_source_plain", z="c*exp(z)", degree=0, bailout=50)
        self.assertEqual(plain["degree"], 1)

    def test_no_template_without_an_equivalent(self):
        for i, table in enumerate(
            (
                {"z": "tan(z) + c"},
                {"z": "z**0.5 + c"},
                {"z": "z^2 + c"},  # xor in a TOML formula
                {"z": "z**2 + c", "degree": 100},
                {"z": "z + c", "degree": 1, "bailout": 0.5},
            )
        ):
            with self.subTest(table=table):
                self.assertIsNone(self.add(f"_source_no_{i}", **table))

    def test_plugins_are_not_guessed_at(self):
        for name in ("_source_opaque", "_source_told"):
            self.addCleanup(escape.FORMULAS.unregister, name)

        def step(z, c, zp, k):
            return z * z + c

        escape.register_formula("_source_opaque", step, description="z^2 + c")
        escape.register_formula("_source_told", step, equation="z^2 + c")
        templates = gui.catalog()["formula_templates"]
        self.assertNotIn("_source_opaque", templates)
        self.assertEqual(templates["_source_told"]["source"], "z^2 + c")
        for equation in ("z^2 +", "z^2 + a"):
            with self.assertRaises(ValueError):
                escape.register_formula("_source_bad", step, equation=equation)
        self.assertNotIn("_source_bad", escape.FORMULAS)


class TransportTests(SourceCase):
    def test_http(self):
        handler = gui.make_handler(gui.Renderer(), gui.Exports())
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        def post(body):
            url = f"http://127.0.0.1:{httpd.server_port}/api/source"
            data = json.dumps(body).encode()
            with request.urlopen(request.Request(url, data)) as reply:
                return json.loads(reply.read())

        state = self.state()
        source = post({"state": state})["source"]
        self.assertEqual(source, state_source(state))
        self.assertEqual(
            post({"state": state, "source": source}),
            {"state": state, "source": source},
        )
        with self.assertRaises(error.HTTPError) as caught:
            post({"state": state, "source": ESCAPE + "palette 3"})
        with caught.exception as reply:
            self.assertEqual(reply.code, 400)
            message = json.loads(reply.read())["error"]
        self.assertTrue(message.startswith("ValueError: Line 3, column 9: "), message)

    def test_browser_backend(self):
        # web/backend.py patches the kernels as it loads, so it gets its own process.
        script = """
import json, sys, traceback
from unittest.mock import MagicMock
for name in ("web_buffers", "pyodide", "pyodide.ffi"):
    sys.modules[name] = MagicMock()
sys.path[:0] = ["web", "."]
import backend
state, bad = json.load(sys.stdin)
call = lambda **body: json.loads(backend.dispatch("/api/source", json.dumps(body)))
source = call(state=state)["source"]
try:
    call(state=state, source=bad)
except ValueError:
    last = traceback.format_exc().strip().splitlines()[-1]
catalog = json.loads(backend.dispatch("/api/catalog", "{}"))
print(json.dumps([source, call(state=state, source=source), last, catalog["formula_templates"]]))
"""
        state = self.state()
        done = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps([state, ESCAPE + "palette 3"]),
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        source, back, last, templates = json.loads(done.stdout.splitlines()[-1])
        self.assertEqual(source, state_source(state))
        self.assertEqual(back, {"state": state, "source": source})
        # web/start.js shows only the last line of a traceback.
        self.assertTrue(last.startswith("ValueError: Line 3, column 9: "), last)
        self.assertEqual(templates["multibrot3"]["source"], "z^3 + c")


if __name__ == "__main__":
    unittest.main()
