"""Exactness checks for the reaction fast paths, independent of CPU speed."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

import fractalgen as fg
from fractalgen import kernels, progress, simcache, tone
from fractalgen.color import histogram_index
from fractalgen.generators import reaction
from fractalgen.generators._reaction_kernels import topple_centered
from fractalgen.palette import get_palette


class ReactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fg.bootstrap([])

    def setUp(self):
        simcache.clear()
        self.addCleanup(simcache.clear)

    def assertBitsEqual(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_centered_sweeps_match_row_major_even_when_capped(self):
        for n in (1, 2, 3, 8, 19, 32):
            for grains in (-1, 3, 4, 2 * n * n, np.iinfo(np.int32).max):
                for cap in (0, 1, 2, 17, 1000):
                    with self.subTest(n=n, grains=grains, cap=cap):
                        grid = np.zeros((n, n), dtype=np.int32)
                        grid[n // 2, n // 2] = grains
                        expected = kernels.sandpile_topple(grid.copy(), cap)
                        actual = topple_centered(grid, cap)
                        self.assertEqual(actual.dtype, expected.dtype)
                        np.testing.assert_array_equal(actual, expected)

    def test_shading_matches_palette_and_numpy(self):
        rng = np.random.default_rng(42)
        t = rng.uniform(-0.2, 1.2, (19, 31))
        t[0, :5] = [0, 0.25, 0.5, 0.75, 1]
        gain = rng.uniform(0, 1.5, t.shape)
        positioned = {"stops": ["001122", "ff00ff", "ffffff"], "positions": [0, 0.2, 1]}
        for spec in ("aurora", "ember_r", ["112233", "ff0088"], positioned):
            pal = get_palette(spec)
            for bg in (None, pal.sample(np.array([0.13]))[0]):
                rgb = pal.sample(t) * gain[..., None]
                if bg is not None:
                    rgb = bg * (1.0 - gain[..., None]) + rgb
                self.assertBitsEqual(reaction._shade(pal, t, gain, bg), np.clip(rgb, 0, 1))

    def test_gray_scott_full_grid_reference_progress_and_cache(self):
        ctx = fg.RenderContext(80, 45)
        rec = fg.RECIPES.get("gray_scott_coral")
        pal = get_palette(rec.palette)
        for scale, steps in ((0.001, 3), (0.055, 8)):
            sw, sh = ctx.sim_grid(scale)
            rng = np.random.default_rng(rec.params["seed"])
            u = np.ones((sh, sw))
            v = np.zeros_like(u)
            yy, xx = np.ogrid[:sh, :sw]
            for _ in range(5):
                cy = rng.integers(sh // 8, 7 * sh // 8)
                cx = rng.integers(sw // 8, 7 * sw // 8)
                ry = rng.integers(4, max(5, sh // 18))
                rx = rng.integers(4, max(5, sw // 18))
                blob = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
                u[blob], v[blob] = 0.5, 0.25
            v += 0.02 * rng.random(v.shape)
            _, v = kernels.gray_scott_kernel(
                u,
                v,
                rec.params["F"],
                rec.params["k"],
                steps,
                0.16,
                0.08,
                1.0,
                progress.units(steps),
            )
            field = gaussian_filter(v / (v.max() + 1e-12), sigma=0.6)
            field = zoom(field, (ctx.height / sh, ctx.width / sw), order=3)
            t = histogram_index(field, field > 0.02)
            mix = np.clip(field * 1.4, 0, 1)[..., None]
            bg = pal.sample(np.array([0.02]))[0]
            expected = np.clip(bg * (1 - mix) + pal.sample(np.power(t, 0.9)) * mix, 0, 1)

            params = dict(rec.params, steps=steps, sim_scale=scale, n_seeds=5)
            with (
                progress.tracking() as tracker,
                patch.object(progress, "units", wraps=progress.units) as units,
            ):
                actual = reaction.gray_scott(ctx, palette=pal, **params)
                units.assert_called_once_with(steps)
                self.assertEqual(tracker.fraction, 1.0)
                reaction.gray_scott(ctx, palette="cosmic", blur_sigma=0.1, **params)
                self.assertBitsEqual(reaction.gray_scott(ctx, palette=pal, **params), expected)
                self.assertEqual(units.call_count, 1)
            self.assertBitsEqual(actual, expected)

    def test_concurrent_sandpiles_match_reference_with_tone(self):
        ctx = fg.RenderContext(61, 39)
        cases = [(23, 1), (24, 300), (23, 1), (24, 7)]

        def render(case):
            n, cap = case
            with tone.adjusting({"black": 0.1, "curve": 1.2}):
                return reaction.sandpile(ctx, grid_n=n, max_iter=cap, palette="abyss")

        with ThreadPoolExecutor(max_workers=4) as pool:
            frames = list(pool.map(render, cases))
        for (n, cap), frame in zip(cases, frames):
            g = np.zeros((n, n), dtype=np.int32)
            g[n // 2, n // 2] = 2 * n * n
            g = kernels.sandpile_topple(g, cap)
            field = zoom(g.astype(float), (ctx.height / n, ctx.width / n), order=0)
            with tone.adjusting({"black": 0.1, "curve": 1.2}):
                t = tone.levels(field / max(field.max(), 1.0))
            rgb = get_palette("abyss").sample(t)
            rgb *= (0.12 + 0.88 * np.power(t, 0.7))[..., None]
            self.assertBitsEqual(frame, np.clip(rgb, 0, 1))
