"""Recipe pipelines in and out of recipes, GUI states, TOML, images and the code view.

The graph itself is checked and run by ``fractalgen.pipeline``; a small stand-in takes its
place here, so these tests only cover how the rest of the program calls it.
"""

import json
import sys
import tempfile
import tomllib
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np

from fractalgen import fieldcache, layers
from fractalgen.gui import server as gui
from fractalgen.gui.source import source_api, source_state, state_source
from fractalgen.recipe import RECIPES, Recipe, check_pipeline
from fractalgen.tomlout import image_meta, recipe_from_image, recipe_to_toml

LAND, PORT = (32, 18), (18, 32)
MODULE = "fractalgen.pipeline"
NAME = "_pipeline_look"
HEAD = '[recipe.current]\ngenerator = "escape_time"\n'
PIPELINE = {
    "nodes": [
        {
            "id": "rings",
            "type": "source",
            "generator": "newton",
            "params": {"power": 5, "max_iter": 12},
            "view": {"center": [0.1, -0.2], "half_width": 1.5},
            "tone": {"black": 0.05},
        },
        {
            "id": "plane",
            "type": "source",
            "generator": "escape_time",
            "palette": ["000000", "ff8800", "ffffff"],
            "params": {
                "equation": "z^2 + c + a*zp",
                "coefficients": {"a": 0.2},
                "max_iter": 20,
            },
        },
        {
            "id": "glow",
            "type": "effect",
            "input": "rings",
            "effect": {"op": "bloom", "amount": 0.4, "radius": 30.0, "mix": 0.5},
        },
        {
            "id": "mix",
            "type": "blend",
            "input": "base",
            "top": "glow",
            "mode": "screen",
            "mix": 0.5,
            "mask": "plane",
        },
    ],
    "output": "mix",
}


def copy(value):
    return json.loads(json.dumps(value))


@contextmanager
def imported_as(module):
    """``module`` in place of the real one; None makes importing it fail.

    Not ``patch.dict(sys.modules)``: that also forgets whatever numba imports meanwhile.
    """
    missing = object()
    before = sys.modules.get(MODULE, missing)
    sys.modules[MODULE] = module
    try:
        yield
    finally:
        if before is missing:
            del sys.modules[MODULE]
        else:
            sys.modules[MODULE] = before


def table(**extra):
    return {
        "generator": "escape_time",
        "palette": "ember",
        "params": {"max_iter": 20},
        **extra,
    }


def validate(pipeline):
    """The part of the contract these tests lean on: known references, no repeated ids."""
    ids = [node["id"] for node in pipeline["nodes"]]
    if len(set(ids)) != len(ids):
        raise ValueError("pipeline: repeated node id")
    wanted = [
        n[k] for n in pipeline["nodes"] for k in ("input", "top", "mask") if k in n
    ]
    for ref in (*wanted, pipeline["output"]):
        if ref != "base" and ref not in ids:
            raise ValueError(f"pipeline: unknown node {ref!r}")


class PipelineCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.bootstrap()

    def setUp(self):
        self.module = types.ModuleType(MODULE)
        self.module.validate_pipeline = mock.Mock(side_effect=validate)
        self.bases = []

        def run(pipeline, base, ctx, key):
            self.bases.append(base())
            return np.full_like(self.bases[-1], 0.25)

        self.module.run_pipeline = mock.Mock(side_effect=run)
        self.enterContext(imported_as(self.module))
        self.recipe = Recipe.from_table(NAME, table(pipeline=copy(PIPELINE)))
        self.enterContext(mock.patch.dict(RECIPES._items, {NAME: self.recipe}))
        fieldcache.clear()
        self.addCleanup(fieldcache.clear)

    def state(self, size=LAND, name=NAME, **edits):
        return {**copy(gui.recipe_state(name, *size)), **edits}


class RecipeTests(PipelineCase):
    def test_default_is_empty_and_never_needs_the_module(self):
        with imported_as(None):
            for empty in ({}, None, {"nodes": []}, {"nodes": [], "output": "base"}):
                recipe = Recipe.from_table("plain", table(pipeline=empty))
                self.assertEqual(recipe.pipeline, {})
            self.assertEqual(Recipe("plain", "escape_time").pipeline, {})
            self.assertEqual(recipe.render(*LAND).shape, (18, 32, 3))
            self.assertNotIn("pipeline", recipe_to_toml(recipe, "plain"))
            state = self.state(name="julia_dragon")
            self.assertEqual(state["pipeline"], {})
            source = state_source(state)
            self.assertNotIn("pipeline", source)
            self.assertEqual(source_state(state, source), state)

    def test_it_is_validated_and_copied(self):
        given = copy(PIPELINE)
        given["nodes"][2]["effect"].update(id="p1", radius=None, amount=1)
        given["nodes"][3]["mask"] = None
        before = copy(given)
        made = Recipe.from_table("x", table(pipeline=given)).pipeline
        self.assertEqual(given, before)
        self.assertEqual(
            made["nodes"][2]["effect"], {"op": "bloom", "amount": 1.0, "mix": 0.5}
        )
        self.assertNotIn("mask", made["nodes"][3])
        self.module.validate_pipeline.assert_called()

        given["output"] = "nope"
        with self.assertRaisesRegex(ValueError, "unknown node 'nope'"):
            Recipe.from_table("x", table(pipeline=given))
        for bad in ([1], "mix"):
            with self.assertRaises(TypeError):
                check_pipeline(bad)
        with self.assertRaisesRegex(ValueError, "null"):
            check_pipeline({"nodes": [None], "output": "base"})

    def test_overrides_keep_it(self):
        made = self.recipe.with_overrides(
            {"params": {"max_iter": 9}, "view": {"zoom": 2}}
        )
        self.assertEqual(made.pipeline, self.recipe.pipeline)


class RenderTests(PipelineCase):
    def test_runs_on_the_base_before_layers_and_post(self):
        plain = Recipe.from_table(NAME, table()).render(*LAND)
        fieldcache.clear()
        shape = {"type": "shape", "shape": "star", "fill": "ffffff"}
        drawn = Recipe.from_table(
            NAME,
            table(
                pipeline=copy(PIPELINE),
                layers=[shape],
                post=[{"op": "invert", "value": True}],
            ),
        )
        with mock.patch.object(
            layers, "apply_layers", wraps=layers.apply_layers
        ) as draw:
            out = drawn.render(*LAND)
        pipeline, _, ctx, key = self.module.run_pipeline.call_args.args
        base = self.bases[-1]
        self.assertEqual(pipeline, drawn.pipeline)
        np.testing.assert_array_equal(base, plain)
        self.assertEqual((ctx.width, ctx.height), LAND)
        self.assertEqual(ctx.view, drawn.resolve(*LAND)[2])
        self.assertIn(key, fieldcache._cache)
        np.testing.assert_array_equal(draw.call_args.args[0], np.full_like(base, 0.25))
        np.testing.assert_allclose(out[0, 0], 0.75)

    def test_no_writable_copy_of_the_base(self):
        for pipeline, stack, writable in (
            ({}, [], True),
            ({}, [{"type": "shape", "shape": "star"}], False),
            (PIPELINE, [], False),
        ):
            recipe = Recipe.from_table(
                NAME, table(pipeline=copy(pipeline), layers=stack)
            )
            with mock.patch.object(
                fieldcache, "cached", wraps=fieldcache.cached
            ) as cached:
                recipe.render(*LAND)
            asked = [
                c.kwargs["writable"]
                for c in cached.call_args_list
                if c.args[0][0] == "recipe_rgb"
            ]
            self.assertEqual(asked, [writable])
        self.assertFalse(self.bases[-1].flags.writeable)

    def test_cached_base_gives_the_pipeline_the_same_context(self):
        state = self.state()
        state["view"]["half_width"] *= (
            0.8  # a pan or zoom replays the recipe's own exposure
        )
        recipe = gui.state_recipe(state)
        recipe.render(*LAND)
        recipe.render(*LAND)
        first, second = (c.args for c in self.module.run_pipeline.call_args_list)
        np.testing.assert_array_equal(*self.bases)
        self.assertEqual(first[2:], second[2:])


class StateTests(PipelineCase):
    def test_unedited_in_both_orientations(self):
        for size in (LAND, PORT):
            state = self.state(size)
            self.assertEqual(state["pipeline"], PIPELINE)
            self.assertEqual(gui.state_recipe(state).pipeline, PIPELINE)

    def test_edits_survive_with_and_without_a_recipe(self):
        edited = copy(PIPELINE)
        edited["nodes"][3]["mix"] = 0.9
        for size, other in ((LAND, PORT), (PORT, LAND)):
            for recipe in (NAME, None):
                made = gui.state_recipe(
                    self.state(size, recipe=recipe, pipeline=copy(edited))
                )
                self.assertEqual(made.pipeline, edited)
                self.assertEqual(
                    gui.resolved_state(made, None, *other)["pipeline"], edited
                )
        self.assertEqual(self.recipe.pipeline, PIPELINE)

    def test_missing_keeps_and_empty_removes(self):
        state = self.state()
        self.assertEqual(gui.state_recipe({**state, "pipeline": {}}).pipeline, {})
        self.assertEqual(
            gui.state_recipe({**state, "pipeline": None}).pipeline, PIPELINE
        )
        del state["pipeline"]  # a page or link from before pipelines
        self.assertEqual(gui.state_recipe(state).pipeline, PIPELINE)

    def test_thumbnails_notice_it(self):
        marks = [gui.thumb_fingerprint(NAME, *LAND)]
        for pipeline in ({}, {**copy(PIPELINE), "output": "glow"}):
            made = Recipe.from_table(NAME, table(pipeline=pipeline))
            with mock.patch.dict(RECIPES._items, {NAME: made}):
                marks.append(gui.thumb_fingerprint(NAME, *LAND))
        self.assertEqual(len(set(marks)), 3)

    def test_a_command_refuses_what_it_cannot_say(self):
        state = self.state()
        self.assertIn(NAME, gui.cli_command(state, *LAND))
        for edit in ({"pipeline": {}}, {"recipe": None}):
            with self.assertRaisesRegex(ValueError, "pipeline"):
                gui.cli_command({**state, **edit}, *LAND)


class FileTests(PipelineCase):
    def test_toml(self):
        text = recipe_to_toml(self.recipe, "copy")
        self.assertIn("[recipe.copy.pipeline]", text)
        self.assertEqual(text.count("[[recipe.copy.pipeline.nodes]]"), 4)
        back = tomllib.loads(text)["recipe"]["copy"]
        self.assertEqual(back["pipeline"], PIPELINE)
        self.assertEqual(Recipe.from_table("copy", back).pipeline, PIPELINE)

    def test_save(self):
        edited = copy(PIPELINE)
        edited["output"] = "glow"
        name = "_pipeline_saved"
        self.addCleanup(RECIPES.unregister, name)
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(gui, "CUSTOM_DIR", Path(folder)):
                path = gui.save_state(name, self.state(pipeline=edited))
            saved = tomllib.loads(path.read_text())["recipe"][name]
        self.assertEqual(saved["pipeline"], edited)
        self.assertEqual(gui.recipe_state(name, *LAND)["pipeline"], edited)

    def test_image_metadata(self):
        rgb = np.zeros((*LAND[::-1], 3))
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("png", "jpg"):
                path = Path(folder) / f"look.{ext}"
                gui.save_image(path, rgb, ext, meta=image_meta(self.recipe, *LAND))
                name, back = recipe_from_image(path)
                self.assertEqual(Recipe.from_table(name, back).pipeline, PIPELINE)


class CodeTests(PipelineCase):
    def refuse(self, pipeline, *words):
        source = HEAD + pipeline
        with self.assertRaises(ValueError) as caught:
            source_state(self.state(), source)
        message = str(caught.exception)
        self.assertNotIn("\n", message)
        for word in words:
            self.assertIn(word, message)

    def node(self, text):
        return f"pipeline = {{ output = 'a', nodes = [{{ id = 'a', {text} }}] }}"

    def test_round_trip(self):
        for size in (LAND, PORT):
            state = self.state(size)
            source = state_source(state)
            self.assertIn("[recipe.current.pipeline]", source)
            self.assertEqual(source.count("[[recipe.current.pipeline.nodes]]"), 4)
            self.assertNotIn("null", source)
            self.assertEqual(
                source_api({"state": state, "source": source}),
                {"state": state, "source": source},
            )

    def test_edit_and_remove(self):
        state = self.state()
        source = state_source(state)
        edited = source_state(state, source.replace('mode = "screen"', 'mode = "add"'))
        self.assertEqual(edited["recipe"], NAME)
        self.assertEqual(edited["pipeline"]["nodes"][3]["mode"], "add")
        self.assertEqual(source_state(state, HEAD)["pipeline"], {})

    def test_sources_are_held_to_the_rules_of_a_look(self):
        kind = "type = 'source', generator = "
        for text, word in (
            (kind + "'nope'", "nope"),
            ("type = 'source'", "generator"),
            (kind + "'newton', params = { powr = 3 }", "'power'"),
            (kind + "'newton', params = { power = 'x' }", "params.power"),
            (kind + "'escape_time', params = { c = 'nan+1j' }", "params.c"),
            (kind + "'escape_time', params = { equation = 'z.__class__' }", "equation"),
            (kind + "'escape_time', params = { max_iter = 0 }", "params.max_iter"),
            (
                kind + "'domain_color', params = { expr = '().__class__' }",
                "params.expr",
            ),
            (kind + "'escape_time', params = { palette = 'ember' }", "params.palette"),
            (kind + "'escape_time', palette = 'embr'", "ember"),
            (kind + "'newton', view = { half_width = 0 }", "half_width"),
            (kind + "'newton', view = { fit = 'stretch' }", "view.fit"),
            (kind + "'physarum', view = {}", "no view"),
            (kind + "'newton', tone = { blck = 1 }", "'black'"),
            (kind + "'newton', tone = 3", "tone must be a table"),
            (kind + "'newton', pipeline = {}", "'pipeline'"),
            (kind + "'newton', layers = []", "'layers'"),
        ):
            with self.subTest(text=text):
                self.refuse(self.node(text), "pipeline.nodes[0] (a)", word)

    def test_other_nodes(self):
        effect = "type = 'effect', input = 'base'"
        blend = "type = 'blend', input = 'base', top = 'base'"
        for text, word in (
            ("type = 'magic'", "source, effect, blend"),
            ("type = ['source']", "needs a type"),
            (effect, "needs an effect"),
            (effect + ", effect = { value = 1 }", "name of an effect"),
            (effect + ", effect = { op = 'bloom', radus = 1 }", "'radius'"),
            (
                effect + ", effect = { op = 'vignette', value = 'x' }",
                "(vignette).value",
            ),
            (effect + ", effect = { op = 'vignette', mix = 2 }", "mix"),
            (effect + ", generator = 'newton'", "'generator'"),
            (blend + ", mode = 'scren'", "mode"),
            (blend + ", mode = ['screen']", "mode"),
            (blend + ", mix = 1.5", "mix"),
            (blend + ", mix = true", "mix"),
            (blend + ", mask = 3", "mask"),
        ):
            with self.subTest(text=text):
                self.refuse(self.node(text), "pipeline.nodes[0] (a)", word)

    def test_the_graph_itself(self):
        self.refuse("pipeline = 3", "pipeline must be a table")
        self.refuse("pipeline = { nodes = 3 }", "[[recipe.current.pipeline.nodes]]")
        self.refuse("pipeline = { nodez = [] }", "'nodes'")
        self.refuse("pipeline = { nodes = [{ type = 'blend' }] }", "needs an id")
        self.refuse("pipeline = { nodes = [], output = 3 }", "pipeline.output")
        self.refuse(
            self.node("type = 'blend', input = 'base', top = 'gone'"),
            "unknown node 'gone'",
        )
        with self.assertRaisesRegex(ValueError, "state.pipeline must be an object"):
            state_source(self.state(pipeline=[1]))


class RealModuleTests(unittest.TestCase):
    def test_same_pixels_after_a_round_trip(self):
        gui.bootstrap()
        recipe = Recipe.from_table(NAME, table(pipeline=copy(PIPELINE)))
        with mock.patch.dict(RECIPES._items, {NAME: recipe}):
            state = copy(gui.recipe_state(NAME, *LAND))
            back = source_state(state, state_source(state))
            self.assertEqual(back, state)
            images = [gui.state_recipe(s).render(*LAND) for s in (state, back)]
        np.testing.assert_array_equal(*images)
        plain = Recipe.from_table(NAME, table()).render(*LAND)
        self.assertFalse(np.array_equal(images[0], plain))


if __name__ == "__main__":
    unittest.main()
