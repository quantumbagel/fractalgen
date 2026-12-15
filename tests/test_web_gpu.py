"""Worker routing, precision and replay tests, independent of a physical GPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from fractalgen import View, fieldcache, simcache, tone
from web.acceleration import Accelerator, GPUError, precise_enough


class AccelerationTests(unittest.TestCase):
    def setUp(self):
        self.cpu = Mock()
        self.api = SimpleNamespace(
            escape_kernel=self.cpu,
            newton_kernel=self.cpu,
            gray_scott_kernel=self.cpu,
            physarum_steps=self.cpu,
        )
        self.compute = Mock()
        self.gpu = Accelerator(self.api, self.compute)
        self.gpu.begin("auto")
        self.x, self.y = View(rotation=28).plane(301, 221)
        self.done = np.zeros(len(self.x), np.uint8)

    def escape(self):
        return self.api.escape_kernel(self.x, self.y, 420, 0, 0.0, 0.0, -0.5, self.done)

    def test_only_ambiguous_points_replayed_in_double_precision(self):
        field = np.ones((*self.x.shape, 2), np.float32)
        field[..., 0] = 4.25
        field[2, 0, 0] = field[-1, -1, 0] = -1
        self.compute.return_value = field
        self.cpu.return_value = np.array([[0.0, 89.25]]), np.array([[0, 1]], np.uint8)
        values, mask = self.escape()
        self.assertEqual(self.gpu.refined, 2)
        self.assertTrue(self.gpu.used)
        self.cpu.assert_called_once()
        self.assertEqual(self.cpu.call_args.args[0].dtype, np.float64)
        for buf, src in zip(self.cpu.call_args.args[:2], (self.x, self.y), strict=True):
            np.testing.assert_array_equal(buf, [[src[2, 0], src[-1, -1]]])
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual((values[0, 0], values[2, 0], values[-1, -1]), (4.25, 0, 89.25))
        self.assertEqual(int(mask.sum()), mask.size - 1)
        self.assertTrue(self.done.all())

    def test_deep_zoom_tiny_frames_and_sensitive_newton_use_cpu(self):
        self.assertTrue(precise_enough(self.x, self.y))
        self.assertFalse(precise_enough(*View().plane(1, 99)))
        self.api.newton_kernel(self.x, self.y, 6, 42, 1e-12, self.done)
        self.x, self.y = View(center=-0.74 + 0.13j, half_width=1e-8, rotation=55).plane(
            301, 221
        )
        self.escape()
        self.x, self.y = View().plane(32, 16)
        self.escape()
        self.compute.assert_not_called()
        self.assertEqual(self.cpu.call_count, 3)

    def test_mode_switch_flushes_only_on_change(self):
        with (
            patch.object(fieldcache, "clear") as fields,
            patch.object(simcache, "clear") as sims,
            patch.object(tone, "clear") as anchors,
        ):
            self.gpu.begin("auto")
            self.gpu.begin("cpu")
            self.gpu.begin("cpu")
            self.escape()
            self.compute.assert_not_called()
            for clear in (fields, sims, anchors):
                clear.assert_called_once()

    def test_unsupported_limits_fall_back_and_corrupt_results_trigger_retry(self):
        self.compute.return_value = None
        self.escape()
        self.cpu.assert_called_once()
        for bad in (
            np.empty(1, np.float32),
            np.full((*self.x.shape, 2), np.nan, np.float32),
        ):
            self.compute.return_value = bad
            with self.assertRaises(GPUError):
                self.escape()
        self.compute.side_effect = RuntimeError("device lost")
        with self.assertRaisesRegex(GPUError, "device lost"):
            self.escape()
        self.assertFalse(self.gpu.used)

    def test_reaction_readback_uses_both_channels(self):
        self.compute.return_value = np.stack((self.x, self.y), axis=-1).astype(
            np.float32
        )
        u, v = self.api.gray_scott_kernel(
            self.x, self.y, 0.05, 0.06, 101, 0.16, 0.08, 1.0, self.done
        )
        self.assertEqual(self.compute.call_args.args[:3], ("reaction", 301, 221))
        for channel, expected in ((u, self.x), (v, self.y)):
            self.assertEqual(channel.dtype, np.float64)
            np.testing.assert_array_equal(channel, expected.astype(np.float32))

    def test_physarum_requires_explicit_opt_in(self):
        agents = [np.zeros(50000) for _ in range(3)]
        trail = np.zeros((90, 160))
        args = (*agents, trail, 0.25, 0.55, 7.0, 1.0, 0.85, 10, 7, self.done)
        self.api.physarum_steps(*args)
        self.compute.assert_not_called()
        self.cpu.assert_called_once()
        self.gpu.begin("fast")
        data = np.arange(150000 + trail.size, dtype=np.float32)
        self.compute.return_value = data
        self.api.physarum_steps(*args)
        np.testing.assert_array_equal(np.concatenate([*agents, trail.ravel()]), data)
        self.assertTrue(self.done.all())
