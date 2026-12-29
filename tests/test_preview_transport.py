"""The browser worker's preview PNGs: stored instead of deflated, with the same pixels."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# backend.py patches the kernels when imported, so it gets its own process. web/ comes
# first on the path, as in the worker, and only the Pyodide modules are stand-ins.
_SETUP = """
import io, struct, sys, types, zlib
from unittest.mock import MagicMock, patch
root = sys.argv[1]
sys.path[:0] = [root + "/web", root]
sys.modules["web_buffers"] = MagicMock()
sys.modules["pyodide"] = types.ModuleType("pyodide")
sys.modules["pyodide.ffi"] = MagicMock()
import numpy as np
from PIL import Image
import backend
from fractalgen import _pixels
from fractalgen.color import to_uint8
from fractalgen.gui import server as gui

def decode(png):
    im = Image.open(io.BytesIO(png))
    im.load()
    return im

def chunks(png):
    assert png[:8] == b"\\x89PNG\\r\\n\\x1a\\n"
    found, at = [], 8
    while at < len(png):
        size, kind = struct.unpack(">I4s", png[at:at + 8])
        data = png[at + 8:at + 8 + size]
        assert struct.unpack(">I", png[at + 8 + size:at + 12 + size])[0] == zlib.crc32(kind + data)
        found.append((kind, data))
        at += size + 12
    return found

# The worker quantizes in JS, which the stand-in bridge never runs.
_pixels.quantize = lambda v: np.clip(np.rint(v * 255), 0, 255).astype(np.uint8)
rng = np.random.default_rng(4)
"""


def _run(code: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _SETUP + code, str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if proc.returncode:
        raise AssertionError(proc.stderr)


class PreviewTransportTests(unittest.TestCase):
    def test_same_pixels_and_chunks_as_the_desktop_preview(self):
        _run("""
# One pixel, odd sizes, a single wide row and frames spanning several strips.
for h, w in ((1, 1), (13, 17), (1, 4096), (4096, 1), (700, 901)):
    for channels in (3, 4):
        for dtype in (np.float32, np.float64):
            rgb = rng.random((h, w, channels)).astype(dtype)
            if channels == 4:
                rgb[: h // 2 + 1, :, 3] = 0.0  # color under full transparency must survive
            png, desktop = backend.renderer.encode_png(rgb), gui.Renderer().encode_png(rgb)
            image, expected = decode(png), decode(desktop)
            assert (image.mode, image.size, image.info) == (expected.mode, expected.size, expected.info)
            np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
            np.testing.assert_array_equal(np.asarray(image), to_uint8(rgb))
            parts, old = chunks(png), chunks(desktop)
            assert parts[0] == old[0] and parts[-1] == old[-1]
            assert {k for k, _ in parts} == {k for k, _ in old} == {b"IHDR", b"IDAT", b"IEND"}
""")

    def test_large_frames_stay_compressed(self):
        _run("""
rgb = np.zeros((40, 50, 4))
limit = 40 * 50 * 4
with patch.object(backend, "MAX_STORED_BYTES", limit):
    assert len(backend.renderer.encode_png(rgb)) > limit
with patch.object(backend, "MAX_STORED_BYTES", limit - 1):
    assert backend.renderer.encode_png(rgb) == gui.Renderer().encode_png(rgb)
assert 2000 * 2000 * 4 <= backend.MAX_STORED_BYTES < 4096 * 4096 * 3
""")

    def test_only_the_browser_preview_is_stored(self):
        _run("""
rgb = np.zeros((36, 64, 3))
state = dict(gui.recipe_state("julia_dragon", 64, 36), client="page", seq=1)
with patch.object(gui.Recipe, "render", return_value=rgb):
    web, _, extent, boxes = backend.renderer.render_png(state)
    desktop, _, *rest = gui.Renderer().render_png(state)
    assert [extent, boxes] == rest
    assert len(web) > rgb.size > len(desktop)
    backend.request("/api/thumb", {"recipe": "julia_dragon", "orient": "land"})
    thumb = sys.modules["web_buffers"].binary.call_args.args[0]
    assert len(thumb) < rgb.size
""")


if __name__ == "__main__":
    unittest.main()
