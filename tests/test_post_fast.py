"""Threaded post effects must match the whole-frame formulas bit for bit."""

import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.ndimage import zoom

import fractalgen as fg
from fractalgen import parallel, post
from fractalgen.mask import blur
from fractalgen.post import POST_OPS, apply_post

W, H = 641, 421  # odd, and enough pixels for several strips
CTX = SimpleNamespace(res_scale=0.5)


def picture(h=H, w=W, seed=3):
    rng = np.random.default_rng(seed)
    rgb = rng.random((h, w, 3)) * 1.5 - 0.25  # effects also get values outside 0..1
    rgb[rng.random((h, w)) < 0.05] = -0.0
    return rgb


# The effects that changed, as first written.


def bloom(rgb, p, ctx):
    thr = p["threshold"]
    w = np.clip((post._luma(rgb) - thr) / max(1e-6, 1.0 - thr), 0.0, 1.0)
    return rgb + p["amount"] * blur(rgb * w[..., None], p["radius"] * ctx.res_scale)


def soften(rgb, p, ctx):
    return blur(rgb, p["radius"] * ctx.res_scale).astype(np.float64)


def sharpen(rgb, p, ctx):
    return rgb + p["amount"] * (rgb - blur(rgb, p["radius"] * ctx.res_scale))


def vignette(rgb, amount, ctx):
    y = np.linspace(-1.0, 1.0, rgb.shape[0])[:, None]
    x = np.linspace(-1.0, 1.0, rgb.shape[1])[None, :]
    return rgb * (1.0 - amount * ((x * x + y * y) / 2.0))[..., None]


def grain(rgb, p, ctx):
    h, w = rgb.shape[:2]
    px = max(1.0, p["size"] * ctx.res_scale)
    gh, gw = max(2, int(np.ceil(h / px))), max(2, int(np.ceil(w / px)))
    shape = (gh, gw, 3 if p["color"] else 1)
    noise = np.random.default_rng(p["seed"]).standard_normal(shape).astype(np.float32)
    if (gh, gw) != (h, w):
        noise = zoom(
            noise, (h / gh, w / gw, 1), order=1, mode="nearest", grid_mode=True
        )
    weight = 1.0 - 0.6 * np.abs(2.0 * np.clip(post._luma(rgb), 0.0, 1.0) - 1.0)
    return rgb + p["amount"] * noise * weight[..., None]


REWRITTEN = {
    "bloom": bloom,
    "blur": soften,
    "sharpen": sharpen,
    "vignette": vignette,
    "grain": grain,
}


def reference(rgb, items, ctx=CTX):
    """apply_post as first written: every effect on the whole frame."""
    out = np.asarray(rgb, dtype=np.float64)
    if out.shape[-1] == 4:
        color = reference(out[..., :3], items, ctx)
        return np.concatenate([color, out[..., 3:]], axis=-1)
    for item in post.check_post(items):
        if item.get("enabled") is False:
            continue
        op = POST_OPS.get(item["op"])
        if op.params:
            value = {n: item.get(n, k.neutral) for n, k in op.params.items()}
        else:
            value = item.get("value", op.neutral)
        res = np.asarray(REWRITTEN.get(item["op"], op.fn)(out, value, ctx), np.float64)
        mix = item.get("mix", 1.0)
        out = res if mix >= 1.0 else out * (1.0 - mix) + res * mix
    return np.clip(out, 0.0, 1.0)


class PostFastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fg.bootstrap()

    def setUp(self):
        # Use real threads on any machine, whatever its core count.
        pool = ThreadPoolExecutor(4)
        self.addCleanup(pool.shutdown)
        for target, name, value in (
            (parallel, "WORKERS", 4),
            (parallel, "_pool", pool),
            (post, "get_num_threads", lambda: 4),
        ):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def assertSameBits(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.strides, expected.strides)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_every_effect_matches_the_whole_frame(self):
        rgb = picture()
        self.assertGreater(len(post._strips(rgb)), 1)
        for name in POST_OPS:
            op = POST_OPS.get(name)
            if op.hidden:
                continue
            for extra in ({}, {"mix": 0.35}, {"enabled": False}):
                items = [{"op": name, **op.start_item(), **extra}]
                expected = reference(rgb, items)
                for workers in (4, 1):
                    with (
                        self.subTest(op=name, extra=extra, workers=workers),
                        patch.object(parallel, "WORKERS", workers),
                    ):
                        self.assertSameBits(apply_post(rgb, items, CTX), expected)

    def test_chains_keep_their_order(self):
        items = [
            {"op": "exposure", "value": 0.7},
            {"op": "saturation", "value": 1.6, "mix": 0.4},
            {"op": "bloom", "amount": 0.8, "threshold": 0.45, "radius": 90},
            {"op": "contrast", "value": 1.3},
            {"op": "invert", "value": True, "enabled": False},
            {"op": "gamma", "value": 1.4},
            {"op": "flip_x", "value": True},
            {"op": "hue_shift", "value": 40.0},
            {"op": "grain", "size": 5.0, "color": True},
        ]
        for chain in (items, items[::-1], items[:2], items[3:6]):
            self.assertSameBits(
                apply_post(picture(), chain, CTX), reference(picture(), chain)
            )

    def test_blur_matches_mask_blur(self):
        shapes = ((H, W), (40, 50), (9, 20_011), (3, 5), (1, 1), (2, 131_072))
        for h, w in shapes:
            rgb = picture(h, w)
            for radius in (0.3, 0.5, 2.0, 7.0, 12.0, 47.5, 300.0):
                for workers in (4, 1):
                    with (
                        self.subTest(shape=(h, w), radius=radius, workers=workers),
                        patch.object(parallel, "WORKERS", workers),
                    ):
                        self.assertSameBits(
                            post._blur_rgb(rgb, radius), blur(rgb, radius)
                        )

    def test_non_finite_pixels_spread_the_same_way(self):
        for bad in (np.nan, np.inf, -np.inf):
            for channel in range(3):
                rgb = picture()
                rgb[200, 300, channel] = bad
                for name in ("bloom", "blur", "sharpen", "saturation"):
                    items = [{"op": name, **POST_OPS.get(name).start_item()}]
                    with (
                        self.subTest(bad=bad, channel=channel, op=name),
                        warnings.catch_warnings(),
                    ):
                        warnings.simplefilter("ignore", RuntimeWarning)
                        # NaN payloads are not part of the result.
                        np.testing.assert_array_equal(
                            apply_post(rgb, items, CTX), reference(rgb, items)
                        )

    def test_input_is_never_touched_or_returned(self):
        items = [
            {"op": "exposure", "value": 0.0},
            {"op": "invert", "value": False},
            {"op": "bloom"},
            {"op": "saturation", "value": 1.2},
        ]
        rgba = np.dstack([picture(), np.linspace(0.0, 1.0, H * W).reshape(H, W)])
        for source in (
            picture(),
            np.asfortranarray(picture()),
            picture()[::-1, ::-1],
            picture().astype(np.float32),
            rgba,
        ):
            before = source.tobytes()
            source.flags.writeable = False
            for chain in (items, items[:2], [{"op": "blur", "enabled": False}]):
                out = apply_post(source, chain, CTX)
                self.assertSameBits(out, reference(source, chain))
                self.assertFalse(np.shares_memory(out, source))
                self.assertTrue(out.flags.writeable)
            self.assertEqual(source.tobytes(), before)
        self.assertIs(apply_post(rgba, []), rgba)

    def test_plugins_get_whole_frames_on_the_calling_thread(self):
        calls = []
        kept = picture(seed=8) * 2.0

        def centered(rgb, amount, ctx):
            calls.append((rgb.shape, ctx, threading.current_thread()))
            return rgb - rgb.mean() * amount

        def cached(rgb, amount, ctx):
            return kept

        before = kept.copy()
        items = [
            {"op": "contrast", "value": 1.2},
            {"op": "exposure", "value": 0.5},
            {"op": "saturation", "value": 1.2},
        ]
        real = POST_OPS.get
        for fn in (centered, cached):
            # Replacing a built-in must not inherit its strips.
            entry = post.PostOp(fn, "", 0.0)
            with patch.object(
                POST_OPS, "get", lambda n, e=entry: e if n == "exposure" else real(n)
            ):
                self.assertSameBits(
                    apply_post(picture(), items, CTX), reference(picture(), items)
                )
                apply_post(picture(), items[:2], CTX)
        self.assertEqual(calls, [((H, W, 3), CTX, threading.current_thread())] * 3)
        self.assertSameBits(kept, before)

    def test_errors_and_errstate_reach_the_caller(self):
        with self.assertRaisesRegex(ValueError, "gamma must be > 0"):
            apply_post(picture(), {"gamma": 0})
        seen = []
        post._share(lambda _: seen.append(np.geterr()["over"]), range(40))
        self.assertNotIn("raise", seen)
        seen.clear()
        with np.errstate(over="raise"):
            post._share(lambda _: seen.append(np.geterr()["over"]), range(40))
            with self.assertRaises(FloatingPointError):
                apply_post(np.full((H, W, 3), 1e308), {"exposure": 3.0})
        self.assertEqual(seen, ["raise"] * 40)

    def test_busy_pool_cannot_deadlock(self):
        items = [{"op": "bloom"}, {"op": "saturation", "value": 1.3}]
        expected = reference(picture(), items)
        release = threading.Event()
        blockers = [parallel._executor().submit(release.wait, 30) for _ in range(4)]
        try:
            out = apply_post(picture(), items, CTX)
            self.assertFalse(any(b.done() for b in blockers))
        finally:
            release.set()
        self.assertSameBits(out, expected)


if __name__ == "__main__":
    unittest.main()
