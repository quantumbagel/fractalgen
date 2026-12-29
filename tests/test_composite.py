"""The compositing kernels against the plain numpy blend, bit for bit."""

import shutil
import sys
import tracemalloc
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import fractalgen
from fractalgen import _pixels, composite, generators, parallel
from fractalgen.blend import BLEND_MODES, blend
from tools.web_test_bridge import Exports
from tools.web_test_bridge import node_call as run_node
from web import fields

node_call = partial(run_node, "fields")


def reference(base, top, mode, mix, mask=None):
    base, top = np.asarray(base, np.float64), np.asarray(top, np.float64)
    alpha = mix
    if mask is not None:
        mask = np.asarray(mask, np.float64)
        luma = 0.2126 * mask[..., 0] + 0.7152 * mask[..., 1] + 0.0722 * mask[..., 2]
        alpha = np.clip(luma, 0, 1) * mix
    return np.clip(blend(base, top, alpha, mode), 0, 1)


def pictures(height, width, seed=5):
    """Base, top and mask: out-of-range values, plus every pair of the thresholds."""
    base, top, mask = np.random.default_rng(seed).uniform(
        -0.3, 1.3, (3, height, width, 3)
    )
    edges = np.array([0.0, 0.5, np.nextafter(0.5, 0), 1.0, -0.2, 1.2])
    pairs = np.array(np.meshgrid(edges, edges)).reshape(2, -1)
    n = min(pairs.shape[1], base.size)
    base.reshape(-1)[:n], top.reshape(-1)[:n] = pairs[:, :n]
    mask[-1, :1], mask[-1, 1:2] = 0.0, 1.0
    return base, top, mask


class CompositeCase(unittest.TestCase):
    def check(self, base, top, mode, mix, mask=None):
        inputs = [a for a in (base, top, mask) if a is not None]
        before = [(a.copy(), a.flags.writeable) for a in inputs]
        out = composite.composite(base, top, mode, mix, mask)
        np.testing.assert_array_equal(out, reference(base, top, mode, mix, mask))
        self.assertEqual((out.dtype, out.shape), (np.dtype(np.float64), base.shape))
        self.assertTrue(out.flags.c_contiguous and out.flags.writeable)
        for a, (values, writeable) in zip(inputs, before, strict=True):
            self.assertFalse(np.shares_memory(out, a))
            self.assertEqual(a.flags.writeable, writeable)
            np.testing.assert_array_equal(a, values)
        return out

    def check_layouts(self):
        base, top, mask = pictures(9, 14)
        fortran = np.asfortranarray(top)
        fortran.flags.writeable = False
        raw = np.zeros(base.nbytes + 1, np.uint8)
        unaligned = np.frombuffer(raw.data, np.float64, base.size, offset=1).reshape(
            base.shape
        )
        unaligned[:] = base
        self.assertFalse(unaligned.flags.aligned)
        for name, args in {
            "strided": (base[::-1, ::2], top[:, 1::2], mask[:, ::-2]),
            "read-only": (np.broadcast_to(base[:1, :1], base.shape), fortran, mask),
            "float32": (base.astype(np.float32), top, mask.astype(np.float32)),
            "integers": (
                (base > 0.5).astype(np.uint8),
                (top > 0.5).astype(np.int64),
                mask > 0.5,
            ),
            "byte order": (base.astype(">f8"), top.astype(">f4"), mask),
            "unaligned": (unaligned, top, unaligned),
            "same array": (base, base, base),
        }.items():
            for mode in ("normal", "add", "overlay"):
                with self.subTest(name, mode=mode):
                    self.check(*args[:2], mode, 0.6, args[2])


class NativeTests(CompositeCase):
    def test_every_mode_matches_blend(self):
        self.assertEqual(set(composite._MODES), set(BLEND_MODES))
        # More values than one block, then a single pixel.
        for shape in ((23, 131), (1, 1)):
            base, top, mask = pictures(*shape)
            for mode in BLEND_MODES:
                self.assertIsNotNone(composite._mode_number(mode))
                for mix in (0, 0.37, np.float32(0.7), 1.0):
                    with self.subTest(mode=mode, mix=mix, shape=shape):
                        self.check(base, top, mode, float(mix))
                        self.check(base, top, mode, float(mix), mask)

    def test_layouts_and_dtypes(self):
        self.check_layouts()

    def test_strips_and_threads_cover_every_row(self):
        base, top, mask = pictures(67, 41)
        parallel._executor()  # keep the shared pool from starting with a patched size
        for strip in (1, 41 * 5, 41 * 67 - 1):
            for workers in (1, 4):
                with (
                    self.subTest(strip=strip, workers=workers),
                    patch.object(composite, "_STRIP_PIXELS", strip),
                    patch.object(parallel, "WORKERS", workers),
                ):
                    self.check(base, top, "soft_light", 0.8, mask)

    def test_empty_pictures(self):
        for shape in ((0, 5, 3), (5, 0, 3)):
            empty = np.zeros(shape)
            self.assertEqual(
                composite.composite(empty, empty, "add", 0.5, empty).shape, shape
            )

    def test_no_frame_sized_temporaries(self):
        # Reversed float32 rows need converting, which must happen strip by strip.
        base, top, mask = (a.astype(np.float32)[::-1] for a in pictures(1024, 1024))
        composite.composite(base[:4], top[:4], "screen", 0.5, mask[:4])  # compile
        with patch.object(parallel, "WORKERS", 1):
            tracemalloc.start()
            try:
                out = composite.composite(base, top, "screen", 0.5, mask)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        self.assertLess(peak, 1.6 * out.nbytes)

    def test_one_compiled_variant_with_and_one_without_a_mask(self):
        base, top, mask = pictures(4, 6)
        for writeable in (True, False):
            top.flags.writeable = writeable
            composite.composite(base, top, "add", 0.5)
            composite.composite(base[:, ::2], top[:, ::2], "add", 1, mask[:, ::2])
        self.assertEqual(len(composite._composite_kernel.signatures), 2)

    def test_plugin_modes(self):
        base, top, mask = pictures(6, 7)

        def in_place(a, b):
            b *= a
            a[:] = -1
            return b

        whole_frame = lambda a, b: b - b.mean()
        with patch.dict(
            BLEND_MODES,
            whole=whole_frame,
            multiply=whole_frame,
            lighten=np.minimum,
            normal=in_place,
        ):
            for mode in ("whole", "multiply", "lighten"):
                self.assertIsNone(composite._mode_number(mode))
                self.check(base, top, mode, 0.4, mask)
                self.check(base[::-1, ::2], np.asfortranarray(top)[:, ::2], mode, 0.4)
            before = base.copy(), top.copy()
            composite.composite(base, top, "normal", 0.4)
            np.testing.assert_array_equal((base, top), before)
        with patch.dict(BLEND_MODES, multiply=BLEND_MODES["screen"]):
            self.check(base, top, "multiply", 0.4, mask)
        self.assertIsNotNone(composite._mode_number("multiply"))

    def test_errors(self):
        base, top, mask = pictures(4, 5)
        with self.assertRaisesRegex(ValueError, "unknown blend mode 'nope'"):
            composite.composite(base, top, "nope", 0.5)
        # The kernels index without bounds checks, so mismatches must stop here.
        for args, message in (
            ((base, top[:3], "add", 1), "top must have"),
            ((base, top, "add", 1, mask[:, :4]), "mask must have"),
            ((base[..., :2], top[..., :2], "add", 1), "base must have"),
            ((base[0], top[0], "add", 1), "base must have"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                composite.composite(*args)


@unittest.skipUnless(shutil.which("node"), "Node required for JS parity tests")
class WebTests(CompositeCase):
    def setUp(self):
        # Install into stand-ins, so later tests still get the native kernels.
        pixels = SimpleNamespace()
        with (
            patch.dict(sys.modules, web_buffers=SimpleNamespace(call=node_call)),
            patch.object(fractalgen, "_pixels", pixels),
            patch.object(
                generators, "_reaction_kernels", SimpleNamespace(), create=True
            ),
        ):
            fields.install(SimpleNamespace(), Exports())
        self.assertFalse(hasattr(_pixels, "composite"))
        for target, name, value in (
            (composite, "_pixels", pixels),
            (composite, "_composite_kernel", None),
            (parallel, "WORKERS", 1),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_every_mode_matches_blend(self):
        base, top, mask = pictures(11, 103)
        for mode in BLEND_MODES:
            with self.subTest(mode=mode):
                self.check(base, top, mode, 0.37)
                self.check(base, top, mode, 0.9, mask)

    def test_layouts_and_dtypes(self):
        self.check_layouts()

    def test_strips(self):
        base, top, mask = pictures(7, 5)
        with patch.object(composite, "_STRIP_PIXELS", 15):
            self.check(base, top, "difference", 0.8, mask)


if __name__ == "__main__":
    unittest.main()
