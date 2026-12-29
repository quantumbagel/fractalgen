"""Render-graph invariants: dependency pruning, cache boundaries and pixel semantics."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from fractalgen import bootstrap, fieldcache, pipeline
from fractalgen.blend import blend
from fractalgen.context import RenderContext
from fractalgen.post import apply_post
from fractalgen.recipe import Recipe, check_pipeline


def blend_node(name, bottom, top, **params):
    return {"id": name, "type": "blend", "input": bottom, "top": top, **params}


def effect(name, parent, **params):
    return {
        "id": name,
        "type": "effect",
        "input": parent,
        "effect": {"op": "invert", "value": True, **params},
    }


def source(name="other"):
    return {
        "id": name,
        "type": "source",
        "generator": "escape_time",
        "palette": "ember",
        "params": {"max_iter": 25},
    }


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bootstrap()

    def setUp(self):
        fieldcache.clear()
        self.addCleanup(fieldcache.clear)
        self.ctx = RenderContext(64, 36, name="test")
        self.picture = np.random.default_rng(77).random((36, 64, 3))
        self.picture.flags.writeable = False
        self.base = Mock(return_value=self.picture)

    def render(self, *nodes, output="out", key="first"):
        graph = check_pipeline({"nodes": list(nodes), "output": output})
        return pipeline.run_pipeline(graph, self.base, self.ctx, key)

    def test_fanout_once_even_without_process_cache(self):
        with (
            patch.object(fieldcache, "MAX_BYTES", 1),
            patch.object(pipeline, "apply_post", wraps=apply_post) as run,
        ):
            got = self.render(
                blend_node("out", "base", "inv", mask="inv"), effect("inv", "base")
            )
        self.base.assert_called_once()
        run.assert_called_once()
        inv = 1 - self.picture
        mask = 0.2126 * inv[..., 0] + 0.7152 * inv[..., 1] + 0.0722 * inv[..., 2]
        np.testing.assert_array_equal(
            got, blend(self.picture, inv, mask * 0.5, "screen")
        )

    def test_inactive_or_bypassed_inputs_never_render(self):
        with patch.object(
            Recipe, "_render", side_effect=AssertionError("unused source")
        ):
            got = self.render(
                source(),
                effect("skip", "base", enabled=False),
                blend_node("out", "skip", "other", mix=0),
            )
            np.testing.assert_array_equal(got, self.picture)
            self.assertTrue(got.flags.writeable)
            got.fill(1)
            self.assertFalse(self.picture.flags.writeable)
        self.base.reset_mock()
        self.render(source(), blend_node("out", "base", "other", mode="normal", mix=1))
        self.base.assert_not_called()

    def test_cached_subtrees_are_independent_of_downstream_changes(self):
        branch = effect("inv", "other")
        mix = blend_node("out", "base", "inv", mix=0.25)
        with patch.object(pipeline, "apply_post", wraps=apply_post) as run:
            original = self.render(source(), branch, mix)
            original[:] = 1
            again = self.render(source(), branch, mix)
            self.assertFalse(np.all(again == 1))
            self.base.assert_called_once()
            mix["mix"] = 0.65
            changed = self.render(source(), branch, mix, key="second")
            self.assertFalse(np.array_equal(changed, again))
            run.assert_called_once()
            edited = {**source(), "palette": "aurora"}
            self.render(edited, branch, mix, key="second")
            self.assertEqual(run.call_count, 2)

    def test_rewiring_bypassed_edges_also_invalidates_the_cache(self):
        swap = blend_node("out", "a", "b", mode="normal", mix=0.2)

        def render(a, b):
            return self.render(
                effect("a", a, enabled=False),
                effect("b", b, enabled=False),
                source(),
                swap,
            )

        self.assertFalse(
            np.array_equal(render("base", "other"), render("other", "base"))
        )

    def test_pipeline_does_not_leak_to_other_renders(self):
        params = {"max_iter": 22, "formula": "julia"}
        main = Recipe("test", "escape_time", params=params)
        before = main.render(64, 36)
        result = Recipe(
            "test",
            "escape_time",
            params=params,
            pipeline={
                "nodes": [
                    source(),
                    blend_node("out", "base", "other", mode="difference", mix=0.75),
                ],
                "output": "out",
            },
        ).render(64, 36)
        other = Recipe(
            "test", "escape_time", params=source()["params"], palette="ember"
        ).render(64, 36)
        np.testing.assert_array_equal(result, blend(before, other, 0.75, "difference"))
        result[:] = 0
        np.testing.assert_array_equal(main.render(64, 36), before)

    def test_bad_graphs_rejected_before_render(self):
        for nodes in (
            [source("base")],
            [source(), source()],
            [effect("out", "missing")],
            [effect("a", "b"), effect("b", "a"), source("out")],
            [blend_node("out", "base", "base", mask="out", mix=0)],
            [blend_node("out", "base", "base", mix=float("nan"))],
            [blend_node("out", "base", "base", mode="invalid")],
            [{**source("out"), "pipeline": {}}],
            [{**source("out"), "generator": "nope"}],
            [source(str(i)) for i in range(5)],
            [effect(str(i), "base") for i in range(17)],
        ):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                self.render(*nodes)
        self.base.assert_not_called()
