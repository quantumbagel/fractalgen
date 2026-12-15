"""Synchronous GUI operations inside the dedicated browser worker, without HTTP."""

import io
import json
import time
import tomllib
from pathlib import Path
from urllib.parse import quote

import fields
import orbits
import particles
import web_buffers

from fractalgen import fieldcache, kernels, parallel, progress, simcache
from fractalgen.color import to_image
from fractalgen.generators.escape import FORMULAS
from fractalgen.gui import server as gui
from fractalgen.recipe import Recipe, register_recipe

parallel.WORKERS = 1  # WebAssembly runs on the worker, without a Python thread pool.
fieldcache.MAX_BYTES = 96 * 1024**2
simcache.MAX_BYTES = 192 * 1024**2
MAX_PIXELS = 33_554_432
fields.install(kernels, web_buffers.fields)
particles.install(kernels, web_buffers.particles)
gui.bootstrap()
orbits.install(kernels, web_buffers.orbits, FORMULAS.get("sine_julia").step)
renderer = gui.Renderer()


class ExportProgress(progress.Tracker):
    last = 0.0

    def _set(self, value):
        super()._set(value)
        now = time.monotonic()
        if now - self.last > 0.1 or value == 1:
            web_buffers.report(float(self.fraction), self.stage or "rendering")
            self.last = now


def restore(name, text):
    # Saved looks are data, never Python plugins or executable files.
    table = tomllib.loads(text)["recipe"][name]
    src = str(gui.CUSTOM_DIR / f"{name}.toml")
    register_recipe(Recipe.from_table(name, table, src), replace=True)


def export(body):
    state, w, h, fmt = gui._validate_export_body(body)
    if w * h * body.get("supersample", 1) ** 2 > MAX_PIXELS:
        raise ValueError(
            "Above the browser pixel limit including supersampling. Reduce the size or use the desktop renderer."
        )
    name = body.get("name") or state.get("recipe") or "gui"
    stem = "".join(c if c.isalnum() or c in "-_@" else "_" for c in name)[:120]
    path = Path(f"/tmp/output.{fmt}")
    try:
        with progress.tracking(ExportProgress()):
            gui.render_export(path, state, w, h, fmt, body)
        web_buffers.binary(path.read_bytes())
        return {
            "path": f"{stem}_{w}x{h}.{fmt}",
            "mime": "image/jpeg" if fmt == "jpg" else "image/png",
        }
    finally:
        path.unlink(missing_ok=True)


def request(path, body):
    if path == "/api/catalog":
        return {**gui.catalog(), "platform": "web", "max_render_pixels": MAX_PIXELS}
    if path == "/api/state":
        return gui.recipe_state(body["recipe"], int(body["w"]), int(body["h"]))
    if path == "/api/thumb":
        w, h = gui._thumb_dims(body["orient"])
        rgb = gui.RECIPES.get(body["recipe"]).render(w, h)
        buf = io.BytesIO()
        to_image(rgb).save(buf, format="PNG", compress_level=3)
        web_buffers.binary(buf.getvalue())
        return {}
    if path == "/api/render":
        png, ms, extent, boxes = renderer.render_png(body)
        if png is None:
            return {"stale": True}
        web_buffers.binary(png)
        hints = renderer.hints.get(body.get("client", ""), [])
        return {
            "X-Render-Ms": str(round(ms)),
            "X-View-Extent": extent,
            "X-Layer-Boxes": boxes,
            "X-Hints": quote(json.dumps(hints)),
        }
    if path == "/api/upload":
        return {"path": gui.save_upload(body["name"], Path("/tmp/upload").read_bytes())}
    if path == "/api/save":
        name = body["name"]
        dest = gui.save_state(name, body["state"], body.get("overwrite") is True)
        return {"name": name, "path": "this browser", "toml": dest.read_text()}
    if path == "/api/cli":
        return {
            "command": gui.cli_command(body["state"], body["width"], body["height"])
        }
    if path == "/api/export":
        return export(body)
    raise ValueError(f"Unknown browser operation: {path}")


def dispatch(path, payload):
    try:
        return json.dumps(request(path, json.loads(payload)), allow_nan=False)
    except MemoryError as exc:
        fieldcache.clear()
        simcache.clear()
        raise ValueError(
            "Browser memory exhausted. Reduce resolution or supersampling."
        ) from exc
