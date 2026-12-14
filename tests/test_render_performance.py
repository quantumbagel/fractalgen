"""Performance invariants that do not depend on CI clock speed or CPU type."""

import unittest
from unittest.mock import patch

import numpy as np

import fractalgen as fg
from fractalgen import _pixels, fieldcache, kernels, tone
from fractalgen.color import histogram_bins, to_uint8
from fractalgen.generators import escape, lyapunov


class PixelTests(unittest.TestCase):
    def test_quantization_rounding_and_noncontiguous_views(self):
        values = np.concatenate((np.arange(-3, 260) + 0.5, [-np.inf, np.inf])) / 255.0
        values = np.tile(values, (400, 4, 1)).transpose(0, 2, 1).copy()
        for data in (values, values.astype(np.float32), values[::-1, :, :3]):
            expected = np.clip(np.round(data * 255.0), 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(to_uint8(data), expected)

    def test_fused_hsv_and_palette_match_small_array_paths(self):
        rng = np.random.default_rng(123)
        h, s, v = rng.uniform(-1.5, 2.5, (3, 257, 259))
        h[0, :7] = np.arange(7) / 6
        pal = fg.Palette.from_spec("inline", ["111", "fd6", "723", "540"])
        for fn in (
            lambda a: fg.hsv_to_rgb(h[a], s[a], v[a]),
            lambda a: pal.sample(h[a]),
            lambda a: pal.sample(h[a], cyclic=True),
        ):
            expected = np.concatenate(
                [fn(slice(i, i + 64)) for i in range(0, len(h), 64)]
            )
            np.testing.assert_array_equal(fn(slice(None)), expected)

    def test_equalization_and_large_field_labels(self):
        rng = np.random.default_rng(17)
        values = rng.normal(size=(73, 119))
        mask = rng.random(values.shape) > 0.2
        selected = values[mask]
        lo, hi = np.percentile(selected, [0.5, 99.5])
        ids = (np.clip((selected - lo) / (hi - lo), 0, 1) * 4095).astype(np.int32)
        expected = np.cumsum(np.bincount(ids, minlength=4096)) / ids.size
        labels, counts = _pixels.escape_labels(values, mask, lo, hi)
        np.testing.assert_array_equal(labels[mask], ids + 1)
        self.assertFalse(labels[~mask].any())
        np.testing.assert_array_equal(np.cumsum(counts) / ids.size, expected)
        small, cdf = histogram_bins(selected.copy())
        np.testing.assert_array_equal(small, ids)
        np.testing.assert_array_equal(cdf, expected)
        np.testing.assert_array_equal(
            fg.histogram_index(values, mask)[mask], expected[ids]
        )
        np.testing.assert_array_equal(
            fg.histogram_index(np.ones_like(values), mask), mask
        )
        self.assertFalse(fg.histogram_index(values, np.zeros_like(mask)).any())


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fg.bootstrap()

    def setUp(self):
        fieldcache.clear()
        self.addCleanup(fieldcache.clear)

    def test_plane_strips_use_global_axes_and_bound_mesh_allocation(self):
        for w, h in ((1, 1), (9, 1), (1, 17), (65, 31)):
            for rotation in (0, 43.25):
                view = fg.View(center=0.3 - 0.77j, rotation=rotation)
                ctx = fg.RenderContext(w, h, view=view, n_strips=5)

                def run(x, y, max_rows=(h + 4) // 5):
                    self.assertLessEqual(len(y), max_rows)
                    return x, y

                actual = ctx.plane_strips(run)
                for plain, stripped, sparse in zip(
                    ctx.plane(), actual, view.plane(w, h, sparse=True)
                ):
                    np.testing.assert_array_equal(plain, stripped)
                    np.testing.assert_array_equal(
                        plain, np.broadcast_to(sparse, plain.shape)
                    )

    def test_mandelbrot_fast_interior_matches_unspecialized_orbit(self):
        x, y = np.meshgrid(np.linspace(-1.4, 0.4, 117), np.linspace(-0.7, 0.7, 71))
        x[0, :6] = [-1.25, -0.75, 0.25, 0.2500001, -1.2500001, -1.2499999]
        y[0, :6] = 0.0

        def run(kind):
            done = np.zeros(len(x), np.uint8)
            result = kernels.escape_kernel(x, y, 1200, kind, 0.0, 0.0, 0.0, done)
            self.assertTrue(done.all())
            return result

        # The default branch uses the same quadratic map without the kind-0 shortcut.
        for fast, reference in zip(run(0), run(-1)):
            np.testing.assert_array_equal(fast, reference)

    def test_recolor_does_not_invoke_orbit_and_geometry_changes_do(self):
        for name, kernel, param, change in (
            ("mandelbrot_cosmic", "escape_kernel", "max_iter", 23),
            ("lyapunov_ab", "lyapunov_kernel", "samples", 47),
            ("newton_quartic", "newton_kernel", "power", 3),
            ("popcorn", "popcorn_kernel", "steps", 17),
        ):
            r = fg.RECIPES.get(name)
            with (
                self.subTest(name=name),
                patch.object(kernels, kernel, wraps=getattr(kernels, kernel)) as fn,
            ):
                frame = r.render(145, 83)
                original = frame.copy()
                frame[:] = -1
                np.testing.assert_array_equal(r.render(145, 83), original)
                changes = (
                    {"palette": "ember_r"}
                    if "palette" in r.spec.params
                    else {"tone": {"curve": 1.4}}
                )
                edited = r.render(145, 83, overrides=changes)
                self.assertTrue(np.any(edited != original))
                self.assertEqual(fn.call_count, 1)
                r.render(145, 83, overrides={"params": {param: change}})
                self.assertEqual(fn.call_count, 2)
                fieldcache.clear()
                np.testing.assert_array_equal(
                    r.render(145, 83, overrides=changes), edited
                )

    def test_indexed_render_matches_record_and_replay(self):
        ctx = fg.RenderContext(113, 87, view=fg.View(rotation=12.5), n_strips=3)
        pal = {"stops": ["000", "f00", "fff"], "positions": [0, 0.1, 1]}
        for fn, params, view in (
            (
                escape.escape_time,
                {"cyclic": True, "interior": (0.2, 0.3, 0.7)},
                ctx.view,
            ),
            (
                lyapunov.lyapunov,
                {"samples": 30},
                fg.View(center=3.5 + 3.5j, half_width=0.7),
            ),
        ):
            ctx.view = view
            with tone.adjusting({"black": 0.04, "curve": 0.82}):
                indexed = fn(ctx, palette=pal, **params)
                stats = tone.record(
                    lambda fn=fn, params=params: fn(ctx, palette=pal, **params)
                )
                self.assertTrue(stats)
                with tone.replaying(stats) as session:
                    replay = fn(ctx, palette=pal, **params)
                self.assertTrue(session.used)
                np.testing.assert_array_equal(indexed, replay)

    def test_cache_protects_plugin_buffers_and_skips_oversize_snapshot(self):
        shared = np.ones((7, 13, 3))
        for budget in (0, 1_000_000):
            fieldcache.clear()
            with patch.object(fieldcache, "MAX_BYTES", budget):
                result = fieldcache.cached("rgb", lambda: shared, writable=True)
                result[:] = 0
                self.assertTrue(shared.all())
                self.assertTrue(shared.flags.writeable)
                again = fieldcache.cached("rgb", lambda: shared, writable=True)
                self.assertTrue(again.all())
                self.assertTrue(again.flags.writeable)
                if not budget:
                    private = shared.copy()
                    self.assertIs(
                        fieldcache.cached(
                            "private",
                            lambda private=private: private,
                            writable=True,
                            owned=True,
                        ),
                        private,
                    )
                    self.assertFalse(fieldcache._cache)


if __name__ == "__main__":
    unittest.main()
