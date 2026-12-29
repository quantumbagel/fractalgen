"""Check the path between GUI settings, saved recipes, and the escape-time renderer."""

import tomllib
import unittest
from unittest.mock import patch

import numpy as np

from fractalgen import equation_kernel, fieldcache
from fractalgen.gui import server
from fractalgen.recipe import Recipe
from fractalgen.tomlout import recipe_to_toml


class StudioRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.bootstrap()

    def setUp(self):
        self.state = server.recipe_state("mandelbrot_cosmic", 96, 64)
        self.params = self.state["params"]
        self.params.update(
            equation="z^2 + c + a*zp",
            coefficients={"a": 0.15},
            max_iter=60,
            julia_mode=True,
            bailout=3.5,
            degree=2.0,
        )
        fieldcache.clear()
        self.addCleanup(fieldcache.clear)

    def render(self):
        return server.state_recipe(self.state).render(96, 64)

    def test_saved_equation_needs_no_formula_registration(self):
        recipe = server.state_recipe(self.state, "study")
        data = tomllib.loads(recipe_to_toml(recipe, "study"))
        loaded = Recipe.from_table("study", data["recipe"]["study"])
        for size in ((96, 64), (64, 96)):
            with self.subTest(size=size):
                _, params, _ = loaded.resolve(*size)
                for key in (
                    "equation",
                    "coefficients",
                    "julia_mode",
                    "bailout",
                    "degree",
                ):
                    self.assertEqual(params[key], self.params[key])
                rgb = loaded.render(*size, n_strips=2)
                self.assertTrue(np.isfinite(rgb).all())
                self.assertGreater(np.ptp(rgb), 0.1)
                np.testing.assert_allclose(rgb, recipe.render(*size))

    def test_cache_follows_the_math_not_the_palette(self):
        with patch.object(
            equation_kernel, "equation_kernel", wraps=equation_kernel.equation_kernel
        ) as kernel:
            original = self.render()
            self.params["gamma"] = 0.45
            recolored = self.render()
            self.assertFalse(np.array_equal(original, recolored))
            self.assertEqual(kernel.call_count, 1)
            self.params["coefficients"]["a"] = -0.3
            changed = self.render()
            self.assertFalse(np.array_equal(changed, recolored))
            for name, value in (
                ("julia_mode", False),
                ("bailout", 8),
                ("degree", 1),
                ("equation", "z^3 + c + a*zp"),
            ):
                self.params[name] = value
                self.render()
            self.assertEqual(kernel.call_count, 6)
            self.params["equation"] = ""
            self.render()
            self.assertEqual(kernel.call_count, 6)

    def test_bad_settings_fail_before_kernel_dispatch(self):
        with patch.object(equation_kernel, "equation_kernel") as kernel:
            for key, bad in (
                ("max_iter", 5001),
                ("degree", 0),
                ("bailout", 1),
                ("equation", "z.__class__"),
                ("coefficients", {"a": float("inf")}),
                ("coefficients", {"b": 2}),
                ("coefficients", []),
            ):
                with (
                    self.subTest(key=key, bad=bad),
                    patch.dict(self.params, {key: bad}),
                    self.assertRaises(ValueError),
                ):
                    self.render()
            kernel.assert_not_called()
