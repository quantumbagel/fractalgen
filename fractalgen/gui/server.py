"""Live-tweaking GUI: a local web app served with only the standard library.

    python -m fractalgen gui            # opens http://127.0.0.1:8765

The page (static/index.html) builds its controls from ``/api/catalog``, which
is generated from the generator / palette / post-op registries, so plugins and
TOML formulas show up automatically.

API (JSON unless noted)
-----------------------
GET  /api/catalog                     generators (+ param schema), recipes, palettes, effects, layer types,
                                      tone / background keys, blend modes, fonts, presets, map/flow `coeffs`,
                                      formula_templates {name: {source, julia, bailout, degree}} for the studio
GET  /api/state?recipe=NAME&w=&h=     a recipe resolved to an editable *state*
POST /api/render   {state}            -> image/png (204 if the same client asked for a newer seq meanwhile)
                                      headers: X-Render-Ms, X-View-Extent "half_w,half_h" (view generators;
                                      for the frame size `extent_size` [w, h] if given), X-Layer-Boxes (JSON)
POST /api/source   {state}            -> {source}: the look as editable TOML (see source.py)
                   {state, source}    -> {state, source}: the edited TOML checked and read back; saves nothing
POST /api/save     {name, state, overwrite}  -> writes custom/NAME.toml and registers it
POST /api/export   {state, width, height, format, name, supersample, jpeg_quality, destination}
                                      -> {job}; full-size render in the background. destination "folder"
                                      keeps it in backgrounds/gui/, "download" in a temporary folder
                                      (removed when the server stops) for the page to download
GET  /api/export/JOB                  -> {status, path, error, seconds, progress, stage}
GET  /api/export/JOB/file             -> the exported image
GET  /api/progress?client=ID          -> {progress, stage} of that client's running preview render
POST /api/upload   (raw bytes; X-Filename header) -> {path}: saved under custom/uploads/ for image layers
POST /api/reveal   {path}             -> shows an exported file in Finder / Explorer / the file manager
POST /api/cli      {state, width, height} -> {command}

A *state* is::

    {"recipe": "julia_dragon" | null, "generator": "escape_time",
     "palette": "ember" | ["000000", ...] | null,
     "params": {...}, "view": {"center": [re, im], "half_width": h, "rotation": deg, "fit": "fill"} | null,
     "tone": {...}, "post": [{"op": "vignette", "value": 0.3}, ...],
     "layers": [{"type": "text", "text": "HI", ...}, ...], "background": {...},
     "pipeline": {} | {"nodes": [{"id": "a", "type": "source", ...}, ...], "output": "a"},
     "width": 640, "height": 360, "seq": 12, "client": "a1b2"}

List items may carry an ``id`` (the page's own key); it is ignored. Pipeline nodes are the
exception: other nodes refer to their ``id``. A state without ``pipeline`` (or with null)
keeps its recipe's; ``{}`` removes it.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import string
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

from .. import progress
from ..color import save_image, to_image
from ..engine import OUT_ROOT
from ..generators.base import GENERATORS, Param
from ..loader import CUSTOM_DIR, bootstrap
from ..palette import PALETTES
from .. import layers as layering
from ..blend import BLEND_MODES
from ..labels import label_for
from ..mask import MASK_KEYS
from ..post import POST_OPS, check_post, post_to_legacy
from ..tone import TONE_KEYS
from ..recipe import RECIPES, Recipe, _merge_edits, check_pipeline

STATIC = Path(__file__).resolve().parent / "static"
_COLOR_WORDS = ("color", "colour", "tint", "bg", "background", "interior", "glow", "metal", "teal", "plum", "violet")
_MAX_BODY_BYTES = 10 * 1024 * 1024
_PREVIEW_MAX_DIM = 4096
_EXPORT_MAX_DIM = 16384
_SAVE_NAME_CHARS = frozenset(string.ascii_letters + string.digits + "_-")
_UPLOAD_MAX_BYTES = 40 * 1024 * 1024
_UPLOAD_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")

# Parameters shown up front in the GUI; the rest sit under "More settings".
_BASIC_PARAMS = frozenset({
    "palette", "c", "formula", "power", "max_iter", "map", "flow", "field", "expr", "trap", "symmetry", "n",
    "seed", "colors", "coloring", "interior", "style", "mode", "kind", "density", "speed", "freq", "zoom",
    "exposure", "saturation", "gamma", "blur", "glow_strength", "sequence", "F", "k", "n_magnets", "xforms",
    "n_xforms", "p", "q", "waves", "drops", "tile_colors", "color_by", "glow_color", "background_color", "hues",
})


# ---------------------------------------------------------------- schema ----

def jsonable(v: Any) -> Any:
    if isinstance(v, complex):
        return [v.real, v.imag]
    if isinstance(v, (tuple, list)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "hex_stops"):
        return v.hex_stops()
    return v


def param_kind(p: Param) -> str:
    d = p.default
    name = p.name.lower()
    if name == "palette" or name.endswith("_palette"):
        return "palette"
    if p.choices is not None:
        return "choice"
    if isinstance(d, bool):
        return "bool"
    if isinstance(d, int):
        return "int"
    if isinstance(d, float):
        return "float"
    if isinstance(d, complex):
        return "complex"
    if isinstance(d, str):
        return "string"
    if isinstance(d, dict) and d and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in d.values()):
        return "numdict"
    if isinstance(d, (tuple, list)) and d and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in d):
        if len(d) == 3 and all(0.0 <= float(x) <= 1.0 for x in d) and any(w in name for w in _COLOR_WORDS):
            return "color"
        if len(d) <= 6:
            return "vector"
    return "json"


def default_range(kind: str, d: Any) -> list | None:
    """Heuristic slider bounds when a generator gives no hint."""
    if kind == "int":
        hi = max(10, abs(int(d)) * 4)
        return [0 if d >= 0 else -hi, hi, 1]
    if kind == "float":
        d = float(d)
        if d == 0.0:
            return [-1.0, 1.0]
        if 0.0 < d <= 1.0:
            return [0.0, 1.0 if d <= 0.5 else 2.0]
        mag = abs(d) * 3.0
        return [0.0, mag] if d > 0 else [-mag, mag]
    return None


def param_schema(p: Param) -> dict[str, Any]:
    kind = param_kind(p)
    default = None if p.required else jsonable(p.default)
    rng = list(p.range) if p.range else default_range(kind, p.default)
    return {
        "name": p.name,
        "label": label_for(p.name),
        "kind": kind,
        "default": default,
        "doc": p.doc,
        "range": rng,
        "choices": p.choice_list(),
        "advanced": p.name not in _BASIC_PARAMS,
    }


def _font_names() -> list[str]:
    from ..mask import _font_files

    seen: dict[str, str] = {}
    for path in _font_files().values():
        stem = path.stem.replace("-", " ").replace("_", " ")
        seen.setdefault(stem.lower(), stem)
    return sorted(seen.values(), key=str.lower)


def catalog() -> dict[str, Any]:
    from ..engine import PRESETS

    # Many recipes share a TOML file. Resolve each source once per catalog,
    # not across requests (saves, plugins and symlinks can change the result).
    custom_dir = CUSTOM_DIR.resolve()
    sources: dict[str, bool] = {}

    def is_custom(source: str) -> bool:
        if not source:
            return False
        if source not in sources:
            sources[source] = Path(source).resolve().is_relative_to(custom_dir)
        return sources[source]

    gens = {}
    for name in GENERATORS:
        g = GENERATORS.get(name)
        params = [param_schema(p) for p in g.params.values()]
        if not any(not p["advanced"] for p in params if p["name"] != "palette"):
            for p in [p for p in params if p["name"] != "palette"][:4]:
                p["advanced"] = False
        gens[name] = {
            "category": g.category,
            "description": g.description,
            "uses_view": g.uses_view,
            "default_view": jsonable(g.default_view),
            "params": params,
        }
    from ..generators.escape import FORMULAS
    from ..generators.fields import VECTOR_FIELDS
    from ..generators.flows import FLOWS
    from ..generators.maps import MAPS

    # Generators whose `coeffs` dict is keyed by a formula chosen in another param.
    coeff_sets = {
        "map_attractor": {"via": "map", "defaults": {n: dict(MAPS.get(n).defaults) for n in MAPS}},
        "flow_attractor": {"via": "flow", "defaults": {n: dict(FLOWS.get(n).defaults) for n in FLOWS}},
        "flow_field": {"via": "field", "defaults": {n: dict(VECTOR_FIELDS.get(n).defaults) for n in VECTOR_FIELDS}},
    }
    return {
        "generators": gens,
        "coefficients": coeff_sets,
        "formula_templates": {n: t for n, f in FORMULAS.items() if (t := f.template)},
        "recipes": [
            {"name": n, "generator": r.generator, "description": r.description, "tags": list(r.tags),
             "category": GENERATORS.get(r.generator).category if r.generator in GENERATORS else "misc",
             "custom": is_custom(r.source)}
            for n, r in RECIPES.items()
        ],
        "palettes": [
            {"name": n, "stops": PALETTES.get(n).hex_stops(), "description": PALETTES.get(n).description}
            for n in PALETTES
        ],
        "effects": [op.schema(n) for n, op in POST_OPS.items() if not op.hidden],
        "tone_ops": [
            {"name": n, "label": label_for(n), "doc": k.doc, "kind": k.kind, "neutral": k.neutral,
             "range": list(k.range) if k.range else None}
            for n, k in TONE_KEYS.items()
        ],
        "layer_types": [lt.schema(n) for n, lt in layering.LAYER_TYPES.items()],
        "background_keys": [k.schema(n) for n, k in layering.BACKGROUND_KEYS.items()],
        "blend_modes": list(BLEND_MODES),
        "fonts": _font_names(),
        "presets": [
            {"name": n, "width": p.width, "height": p.height, "format": p.format}
            for n, p in PRESETS.items() if n == p.name
        ],
        "platform": _platform(),
    }


def _platform() -> str:
    import sys

    return "mac" if sys.platform == "darwin" else "windows" if sys.platform.startswith("win") else "linux"


def recipe_state(name: str, w: int, h: int) -> dict[str, Any]:
    return resolved_state(RECIPES.get(name), name, w, h)


def resolved_state(r: Recipe, name: str | None, w: int, h: int) -> dict[str, Any]:
    """``r`` as an editable state for one frame size; ``name`` is the registered recipe it edits."""
    spec, params, view = r.resolve(w, h)
    palette = params.pop("palette", None)
    return {
        "recipe": name,
        "generator": spec.name,
        "palette": jsonable(palette),
        "params": jsonable(params),
        "view": {"center": jsonable(view.center), "half_width": view.half_width,
                 "rotation": view.rotation, "fit": view.fit} if spec.uses_view else None,
        "post": jsonable(r.resolve_post(w, h)),
        "tone": jsonable(r.resolve_tone(w, h)),
        **dict(zip(("layers", "background"), jsonable(list(r.resolve_layers(w, h))))),
        "pipeline": jsonable(r.pipeline),
        "width": w,
        "height": h,
    }


def _table_diff(cur: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """Keys that differ; ``None`` resets a key ``cur`` dropped."""
    return {k: cur.get(k) for k in set(cur) | set(ref) if cur.get(k) != ref.get(k)}


def state_layers(state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A state's (layers, background); an older state's ``mask`` table is read as one layer."""
    if state.get("mask") and not state.get("layers"):
        return layering.from_mask({k: v for k, v in state["mask"].items() if v is not None})
    return (layering.check_layers(state.get("layers")),
            layering.check_background({k: v for k, v in (state.get("background") or {}).items() if v is not None}))


def state_post(state: dict[str, Any]) -> list[dict[str, Any]]:
    return check_post(state.get("post"))


def state_edits(state: dict[str, Any], base: Recipe) -> dict[str, Any]:
    """What the GUI changed relative to ``base`` resolved at the state's own frame size.

    Layer edits are a patch by index while the stack keeps its shape (same kinds in the
    same order), so the other orientation keeps its own overrides; otherwise the list.
    """
    ref = recipe_state(base.name, int(state.get("width", 640)), int(state.get("height", 360)))
    edits: dict[str, Any] = {"params": {}, "view": {}, "tone": {}, "background": {}}
    for k, v in (state.get("params") or {}).items():
        if v != ref["params"].get(k):
            edits["params"][k] = v
    for k, v in (state.get("view") or {}).items():
        if ref["view"] is not None and v != ref["view"].get(k):
            edits["view"][k] = v
    edits["tone"] = _table_diff(state.get("tone") or {}, ref["tone"])
    layers, background = state_layers(state)
    ref_layers, ref_bg = layering.check_layers(ref["layers"]), layering.check_background(ref["background"])
    edits["background"] = _table_diff(background, ref_bg)
    if layers != ref_layers:
        if [l["type"] for l in layers] == [l["type"] for l in ref_layers]:
            edits["layers"] = {str(i): _table_diff(cur, old) for i, (cur, old) in enumerate(zip(layers, ref_layers))
                               if cur != old}
        else:
            edits["layers"] = layers
    post = state_post(state)
    if post != check_post(ref["post"]):
        edits["post"] = post
    if state.get("palette") != ref["palette"]:
        edits["palette"] = state.get("palette")
    if state.get("pipeline") is not None and state["pipeline"] != ref["pipeline"]:
        edits["pipeline"] = state["pipeline"]
    return edits


def state_recipe(state: dict[str, Any], name: str = "gui") -> Recipe:
    """Turn a GUI state into a Recipe.

    A state is a recipe resolved for one frame size. When it came from a recipe
    with the same generator, only the GUI's edits are layered over that recipe
    (in its portrait overrides too), so the result still frames correctly in the
    other orientation and portrait overrides never undo an edit.
    """
    gen = GENERATORS.get(state["generator"])
    base = RECIPES.get(state["recipe"]) if state.get("recipe") in RECIPES else None
    if base is not None and base.generator == gen.name:
        w, h = int(state.get("width", 640)), int(state.get("height", 360))
        e = state_edits(state, base)
        e["params"] = {k: v for k, v in e["params"].items() if k in gen.params and k != "palette"}
        portrait = {k: dict(v) if isinstance(v, dict) else v for k, v in base.portrait.items()}
        for key in ("params", "tone", "background"):
            if e[key]:
                portrait[key] = {**(portrait.get(key) or {}), **e[key]}
        layers = base.layers
        if "layers" in e:
            edit = e["layers"]
            try:
                layers = layering.patch_layers(base.layers, edit)
            except (IndexError, KeyError):  # When orientation stacks differ, the edited stack takes precedence.
                edit = layers = state_layers(state)[0]
            if isinstance(edit, list):
                portrait.pop("layers", None)
            elif portrait.get("layers") is not None:
                try:
                    portrait["layers"] = _merge_edits(portrait["layers"], edit, layering.patch_layers)
                except (IndexError, KeyError):
                    portrait.pop("layers")
        post = base.post
        if "post" in e:
            post = e["post"]
            portrait.pop("post", None)
        # View edits are absolute in the orientation they were made in; the other
        # orientation gets the same pan / zoom / turn relative to its own framing.
        view_edits, other_edits = e["view"], {}
        if view_edits and gen.uses_view:
            other_edits = _carry_view_edits(view_edits, recipe_state(base.name, w, h)["view"],
                                            recipe_state(base.name, h, w)["view"])
        land_edits, port_edits = (other_edits, view_edits) if h > w else (view_edits, other_edits)
        if port_edits:
            portrait["view"] = {**(portrait.get("view") or {}), **port_edits}
        palette = base.palette
        if "palette" in e:
            palette = portrait["palette"] = e["palette"]
        drop = lambda d: {k: v for k, v in d.items() if v is not None}  # noqa: E731
        return Recipe(
            name=name,
            generator=gen.name,
            params={**base.params, **e["params"]},
            view={**base.view, **land_edits} if gen.uses_view else {},
            portrait=portrait,
            palette=palette if "palette" in gen.params else None,
            post=post,
            tone=drop({**base.tone, **e["tone"]}),
            layers=layers,
            background=drop({**base.background, **e["background"]}),
            description=base.description,
            # Pans and zooms keep the recipe's own exposure (see tone.py): tone is
            # measured on that recipe's anchor view, in whichever orientation renders.
            tone_from=(base.tone_from or base.name) if gen.uses_view else "",
            pipeline=e.get("pipeline", base.pipeline),
        )
    view = dict(state.get("view") or {}) if gen.uses_view else {}
    layers, background = state_layers(state)
    return Recipe(
        name=name,
        generator=gen.name,
        params={k: v for k, v in (state.get("params") or {}).items() if k in gen.params and k != "palette"},
        view=view,
        portrait={"view": dict(view)} if view else {},  # keep the chosen fit on phones too
        palette=state.get("palette") if "palette" in gen.params else None,
        post=state_post(state),
        tone={k: v for k, v in (state.get("tone") or {}).items() if v is not None},
        layers=layers,
        background=background,
        tone_view={} if gen.uses_view else None,  # expose as at the generator's default view
        pipeline=state.get("pipeline") or {},
    )


def _carry_view_edits(edits: dict[str, Any], ref: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """``edits`` made against view ``ref``, applied to ``other`` as a pan, zoom and turn."""
    out: dict[str, Any] = {}
    if "center" in edits:
        (nx, ny), (rx, ry), (ox, oy) = edits["center"], ref["center"], other["center"]
        out["center"] = [ox + nx - rx, oy + ny - ry]
    if "half_width" in edits:
        out["half_width"] = other["half_width"] * float(edits["half_width"]) / float(ref["half_width"])
    if "rotation" in edits:
        out["rotation"] = float(other["rotation"]) + float(edits["rotation"]) - float(ref["rotation"])
    if "fit" in edits:
        out["fit"] = edits["fit"]
    return out


# ---------------------------------------------------------------- CLI string ---

def _shell_quote(s: str) -> str:
    return shlex.quote(s)


def _fmt_literal(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, complex):
        im = v.imag
        if im == 0:
            return str(v.real)
        sign = "+" if im >= 0 else ""
        return f"{v.real}{sign}{im}j"
    if isinstance(v, (list, tuple)):
        if len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return _fmt_literal(complex(v[0], v[1]))
        return json.dumps(jsonable(v), separators=(",", ":"))
    if isinstance(v, dict):
        return json.dumps(jsonable(v), separators=(",", ":"))
    return str(v)


def _fmt_palette_cli(p: Any) -> str:
    if isinstance(p, str):
        return p
    if isinstance(p, list):
        return ",".join(str(x).replace("#", "") for x in p)
    if isinstance(p, dict) and "stops" in p:
        return ",".join(str(x).replace("#", "") for x in p["stops"])
    return _fmt_literal(p)


def _inline(table: dict[str, Any]) -> str:
    from ..tomlout import toml_value

    return toml_value(table)[2:-2]  # "{ a = 1 }" -> "a = 1"


def _diff_maps(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in set(a) | set(b):
        if a.get(k) != b.get(k):
            out[k] = a.get(k)
    return out


def _finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _parse_dims(w: Any, h: Any, *, max_dim: int, label: str = "size") -> tuple[int, int]:
    try:
        wi, hi = int(w), int(h)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} width and height must be integers") from exc
    if wi < 1 or hi < 1:
        raise ValueError(f"{label} width and height must be >= 1, got {wi}x{hi}")
    if wi > max_dim or hi > max_dim:
        raise ValueError(f"{label} too large (max {max_dim}), got {wi}x{hi}")
    return wi, hi


def _validate_gui_view(view: dict[str, Any] | None) -> None:
    if view is None:
        return
    if not isinstance(view, dict):
        raise ValueError("view must be an object")
    if "center" in view:
        c = view["center"]
        if not isinstance(c, (list, tuple)) or len(c) < 2:
            raise ValueError("view.center must be [re, im]")
        for i, x in enumerate(c[:2]):
            if not _finite_number(x):
                raise ValueError(f"view.center[{i}] must be a finite number")
    if "half_width" in view:
        hw = view["half_width"]
        if not _finite_number(hw) or float(hw) <= 0:
            raise ValueError("view.half_width must be a finite positive number")
    if "rotation" in view:
        rot = view["rotation"]
        if not _finite_number(rot):
            raise ValueError("view.rotation must be a finite number")


def _validate_render_state(state: dict[str, Any]) -> None:
    _validate_gui_view(state.get("view"))
    _parse_dims(state.get("width", 640), state.get("height", 360), max_dim=_PREVIEW_MAX_DIM, label="preview")


def _validate_export_body(body: dict[str, Any]) -> tuple[dict[str, Any], int, int, str]:
    if "state" not in body or not isinstance(body["state"], dict):
        raise ValueError("export requires a state object")
    state = body["state"]
    _validate_gui_view(state.get("view"))
    w, h = _parse_dims(body.get("width"), body.get("height"), max_dim=_EXPORT_MAX_DIM, label="export")
    fmt_raw = str(body.get("format", "png")).lower()
    if fmt_raw not in ("png", "jpg", "jpeg"):
        raise ValueError("export format must be png, jpg, or jpeg")
    fmt = "jpg" if fmt_raw in ("jpg", "jpeg") else "png"
    ss = body.get("supersample", 1)
    if not isinstance(ss, int) or isinstance(ss, bool) or not 1 <= ss <= 4:
        raise ValueError("supersample must be 1, 2, 3 or 4")
    if max(w, h) * ss > _EXPORT_MAX_DIM:
        raise ValueError(f"{w}x{h} at {ss}x supersampling renders {w * ss}x{h * ss}, over the "
                         f"{_EXPORT_MAX_DIM}px limit; pick a lower quality or a smaller size")
    q = body.get("jpeg_quality", 95)
    if not isinstance(q, int) or isinstance(q, bool) or not 50 <= q <= 100:
        raise ValueError("jpeg_quality must be 50..100")
    if body.get("destination", "folder") not in ("folder", "download"):
        raise ValueError('destination must be "folder" or "download"')
    return state, w, h, fmt


def cli_command(state: dict[str, Any], width: int, height: int) -> str:
    """POSIX-shell command for the current GUI state (only overrides vs the recipe)."""
    w, h = int(width), int(height)
    size = f"{w}x{h}"
    parts = ["python", "-m", "fractalgen"]
    recipe_name = state.get("recipe")
    gen = state.get("generator")
    if recipe_name and recipe_name in RECIPES:
        ref = recipe_state(recipe_name, w, h)
        parts.extend(["render", _shell_quote(str(recipe_name)), "--size", _shell_quote(size)])
    else:
        if not gen:
            raise ValueError("missing generator")
        parts.extend(["try", _shell_quote(str(gen)), "--size", _shell_quote(size)])
        ref = {
            "recipe": None,
            "generator": gen,
            "palette": None,
            "params": {},
            "view": None,
            "post": [],
            "tone": {},
            "layers": [],
            "background": {},
            "pipeline": {},
        }
        g = GENERATORS.get(gen)
        if g:
            for p in g.params.values():
                if p.name == "palette":
                    ref["palette"] = jsonable(p.default)
                elif not p.required:
                    ref["params"][p.name] = jsonable(p.default)
            if g.uses_view:
                ref["view"] = {
                    "center": jsonable(g.default_view.get("center", [0, 0]) if g.default_view else [0, 0]),
                    "half_width": (g.default_view or {}).get("half_width", 2),
                    "rotation": (g.default_view or {}).get("rotation", 0),
                    "fit": (g.default_view or {}).get("fit", "fill"),
                }

    if state.get("pipeline") is not None and check_pipeline(state["pipeline"]) != ref["pipeline"]:
        raise ValueError("A command cannot carry pipeline changes; save the look first, then copy its command")
    if state.get("palette") != ref.get("palette") and state.get("palette") is not None:
        parts.extend(["--palette", _shell_quote(_fmt_palette_cli(state["palette"]))])
    pdiff = _diff_maps(state.get("params") or {}, ref.get("params") or {})
    for k in sorted(pdiff):
        parts.extend(["--set", _shell_quote(f"{k}={_fmt_literal(pdiff[k])}")])
    v, rv = state.get("view"), ref.get("view")
    if v and rv:
        if v.get("center") != rv.get("center") and v.get("center") is not None:
            parts.extend(["--center", _shell_quote(_fmt_literal(v["center"]))])
        if v.get("half_width") != rv.get("half_width") and v.get("half_width") is not None:
            parts.extend(["--half-width", _shell_quote(str(v["half_width"]))])
        if v.get("rotation") != rv.get("rotation") and v.get("rotation") is not None:
            parts.extend(["--rotate", _shell_quote(str(v["rotation"]))])
        if v.get("fit") != rv.get("fit") and v.get("fit") is not None:
            parts.extend(["--fit", _shell_quote(str(v["fit"]))])
    elif v and not rv:
        if v.get("center") is not None:
            parts.extend(["--center", _shell_quote(_fmt_literal(v["center"]))])
        if v.get("half_width") is not None:
            parts.extend(["--half-width", _shell_quote(str(v["half_width"]))])
        if v.get("rotation") is not None:
            parts.extend(["--rotate", _shell_quote(str(v["rotation"]))])
        if v.get("fit") is not None:
            parts.extend(["--fit", _shell_quote(str(v["fit"]))])
    for k, val in sorted(_diff_maps(state.get("tone") or {}, ref.get("tone") or {}).items()):
        if val is not None:
            parts.extend(["--tone", _shell_quote(f"{k}={_fmt_literal(val)}")])
    post, ref_post = state_post(state), check_post(ref.get("post"))
    if post != ref_post:
        new, old = post_to_legacy(post), post_to_legacy(ref_post)
        if new is not None and old is not None and set(old) <= set(new):
            for k in sorted(_diff_maps(new, old)):
                parts.extend(["--post", _shell_quote(f"{k}={_fmt_literal(new[k])}")])
        else:
            if ref_post:
                parts.append("--no-post")
            for item in post:
                parts.extend(["--effect", _shell_quote(_inline(item))])
    layers, background = state_layers(state)
    ref_layers = layering.check_layers(ref.get("layers"))
    ref_bg = layering.check_background(ref.get("background"))
    new_mask, old_mask = layering.to_mask(layers, background), layering.to_mask(ref_layers, ref_bg)
    if new_mask is not None and old_mask is not None:  # Output a single cutout layer in compact --mask syntax.
        for k, val in sorted(_diff_maps(new_mask, old_mask).items()):
            if val is None:  # back to the default
                val = MASK_KEYS[k].neutral
            parts.extend(["--mask", _shell_quote(f"{k}={val if isinstance(val, str) else _fmt_literal(val)}")])
        return " ".join(parts)
    if layers != ref_layers:
        if ref_layers:
            parts.append("--no-layers")
        for layer in layers:
            parts.extend(["--layer", _shell_quote(_inline(layer))])
    for k, val in sorted(_diff_maps(background, ref_bg).items()):
        if val is None:
            val = layering.BACKGROUND_KEYS[k].neutral
        parts.extend(["--background", _shell_quote(f"{k}={val if isinstance(val, str) else _fmt_literal(val)}")])
    return " ".join(parts)


# ---------------------------------------------------------------- thumbs ----

def _cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "fractalgen" / "thumbs"


def _thumb_dims(orient: str) -> tuple[int, int]:
    return (192, 108) if orient == "land" else (108, 192)


def thumb_fingerprint(recipe_name: str, w: int, h: int) -> str:
    st = recipe_state(recipe_name, w, h)
    payload = {
        "generator": st["generator"],
        "params": st["params"],
        "palette": st["palette"],
        "view": st["view"],
        "post": st["post"],
        "tone": st["tone"],
        "layers": st["layers"],
        "background": st["background"],
        "w": w,
        "h": h,
    }
    if st["pipeline"]:  # left out when empty, so existing thumbnails stay valid
        payload["pipeline"] = st["pipeline"]
    blob = json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _thumb_path(recipe_name: str, orient: str) -> Path:
    w, h = _thumb_dims(orient)
    key = thumb_fingerprint(recipe_name, w, h)
    return _cache_root() / f"{key}_{w}x{h}.png"


# Fixed-size thumbnails: allow both orientations of the built-in gallery
# plus room for custom recipes. Only prune files with our exact cache names.
_THUMB_LIMIT = 512
_THUMB_FILE = re.compile(r"[0-9a-f]{64}_(?:192x108|108x192)[.]png")


def _store_thumb(path: Path, data: bytes) -> None:
    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    # HTTP readers must never cache a partial PNG.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            temp = Path(tmp.name)
            tmp.write(data)
        temp.replace(path)
    except OSError:
        if temp is not None:
            temp.unlink(missing_ok=True)
        raise

    # DirEntry avoids a stat per PNG below the limit. Evict in batches so
    # sorting by age isn't necessary on every miss once the cache fills.
    with os.scandir(root) as entries:
        files = [e for e in entries if e.name != path.name and _THUMB_FILE.fullmatch(e.name)
                 and e.is_file(follow_symlinks=False)]
    if len(files) >= _THUMB_LIMIT:
        files.sort(key=lambda e: e.stat(follow_symlinks=False).st_mtime_ns)
        remove = len(files) - _THUMB_LIMIT + max(1, _THUMB_LIMIT // 8)
        for old in files[:remove]:
            Path(old.path).unlink(missing_ok=True)


class ThumbQueue:
    """Single background thread; yields to preview/export renders."""

    def __init__(self, renderer: Renderer, exports: Exports) -> None:
        from ..kernels import _PARALLEL

        self._renderer = renderer
        self._exports = exports
        self._parallel = _PARALLEL
        self._lock = threading.Lock()
        self._pending: dict[tuple[str, str], int] = {}  # (recipe, orient) -> priority
        self._cv = threading.Condition(self._lock)
        self._thread = threading.Thread(target=self._run, name="fractalgen-thumbs", daemon=True)
        self._thread.start()

    def enqueue(self, recipe: str, orient: str, priority: int = 0) -> None:
        with self._cv:
            key = (recipe, orient)
            if key not in self._pending or priority < self._pending[key]:
                self._pending[key] = priority
            self._cv.notify()

    def _render_busy(self) -> bool:
        if self._renderer.lock.locked():
            return True
        if self._exports.any_running():
            return True
        return self._parallel.locked()

    def _pop(self) -> tuple[str, str]:
        with self._cv:
            while not self._pending:
                self._cv.wait()
            key = min(self._pending, key=lambda k: self._pending[k])
            del self._pending[key]
            return key

    def _run(self) -> None:
        while True:
            recipe, orient = self._pop()
            try:
                while self._render_busy():
                    time.sleep(0.15)
                path = _thumb_path(recipe, orient)
                if path.is_file():
                    continue
                w, h = _thumb_dims(orient)
                st = recipe_state(recipe, w, h)
                rgb = state_recipe(st, recipe).render(w, h)
                buf = io.BytesIO()
                to_image(rgb).save(buf, format="PNG", compress_level=3)
                _store_thumb(path, buf.getvalue())
            except Exception:
                traceback.print_exc()

    def warmup(self, names: list[str], delay_s: float = 3.0) -> None:
        def _go() -> None:
            time.sleep(delay_s)
            for i, name in enumerate(names[:20]):
                g = RECIPES.get(name)
                cat = GENERATORS.get(g.generator).category if g else ""
                pri = 10 if cat == "simulation" else 0
                self.enqueue(name, "land", pri + i)
                self.enqueue(name, "port", pri + i)

        threading.Thread(target=_go, daemon=True).start()


# ---------------------------------------------------------------- server ----

class Renderer:
    """Serializes renders; drops requests superseded by a newer ``seq`` from the same client (page)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest: dict[str, int] = {}
        self.seq_lock = threading.Lock()
        self.active: dict[str, progress.Tracker] = {}  # client -> its render in flight
        self._waiting: dict[str, int] = {}  # client -> queued preview count
        self.hints: dict[str, list[dict[str, Any]]] = {}  # client -> suggestions from its last render

    def progress(self, client: str) -> dict[str, Any]:
        tracker = self.active.get(client)
        if tracker is None:
            out: dict[str, Any] = {"progress": None, "stage": ""}
            if self._waiting.get(client, 0) > 0:
                out["waiting"] = True
            return out
        return {"progress": tracker.fraction, "stage": tracker.stage}

    def _inc_waiting(self, client: str) -> None:
        with self.seq_lock:
            self._waiting[client] = self._waiting.get(client, 0) + 1

    def _dec_waiting(self, client: str) -> None:
        with self.seq_lock:
            n = self._waiting.get(client, 0) - 1
            if n > 0:
                self._waiting[client] = n
            else:
                self._waiting.pop(client, None)

    def encode_png(self, rgb: np.ndarray) -> bytes:
        """The preview's PNG bytes. The browser worker overrides this (see web/backend.py)."""
        buf = io.BytesIO()
        to_image(rgb).save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    def render_png(self, state: dict[str, Any]) -> tuple[bytes | None, float, str, str]:
        _validate_render_state(state)
        seq = int(state.get("seq", 0))
        client = str(state.get("client", ""))
        with self.seq_lock:
            self.latest[client] = max(self.latest.get(client, -1), seq)
        self._inc_waiting(client)
        with self.lock:
            self._dec_waiting(client)
            if seq < self.latest[client]:
                return None, 0.0, "", ""
            w, h = _parse_dims(state.get("width", 640), state.get("height", 360),
                               max_dim=_PREVIEW_MAX_DIM, label="preview")
            t0 = time.perf_counter()
            recipe = state_recipe(state)
            tracker = self.active[client] = progress.Tracker()
            from .. import hints

            try:
                with progress.tracking(tracker), hints.collecting() as found:
                    rgb = recipe.render(w, h)
            finally:
                self.active.pop(client, None)
            # A newer edit may have arrived during the expensive render itself.
            if seq < self.latest[client]:
                return None, 0.0, "", ""
            png = self.encode_png(rgb)
            extent = ""
            if recipe.spec.uses_view:
                _, _, view = recipe.resolve(w, h)
                hw, hh = view.extents(*(state.get("extent_size") or (w, h)))
                extent = f"{hw!r},{hh!r}"
            layers, _ = recipe.resolve_layers(w, h)
            boxes = json.dumps(layering.layer_boxes(layers, w, h)) if layers else ""
            self.hints[client] = found
            return png, (time.perf_counter() - t0) * 1000.0, extent, boxes


def render_export(path: Path, state: dict[str, Any], w: int, h: int, fmt: str, body: dict[str, Any]) -> None:
    """Render a validated export in the current desktop thread or browser worker."""
    from ..engine import RENDER_SHARE, default_n_strips

    ss = int(body.get("supersample", 1))
    with progress.span(0.0, RENDER_SHARE):
        recipe = state_recipe(state, state.get("recipe") or "gui")
        # Render above target resolution before averaging for smoother edges.
        rgb = recipe.render(w * ss, h * ss, n_strips=default_n_strips(w * ss, h * ss))
    with progress.span(RENDER_SHARE, 1.0, "saving"):
        from ..color import downsample
        from ..tomlout import image_meta

        rgb = downsample(rgb, ss)
        save_image(path, rgb, fmt, jpeg_quality=int(body.get("jpeg_quality", 95)),
                   meta=image_meta(recipe, w, h))


class Exports:
    _KEEP_DOWNLOADS = 4  # finished "download" exports kept for Download again

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self._tmp: tempfile.TemporaryDirectory | None = None

    def _download_dir(self) -> Path:
        if self._tmp is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="fractalgen-downloads-")
        return Path(self._tmp.name)

    def _prune_downloads(self, keep: str) -> None:
        """Delete all but the newest few download-only exports."""
        root = self._download_dir()
        dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name != keep), key=lambda d: d.stat().st_mtime)
        for d in dirs[: max(0, len(dirs) - (self._KEEP_DOWNLOADS - 1))]:
            shutil.rmtree(d, ignore_errors=True)
            info = self.jobs.get(d.name)
            if info:
                info["path"] = None

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()

    def any_running(self) -> bool:
        return any(j.get("status") == "running" for j in self.jobs.values())

    def start(self, body: dict[str, Any]) -> str:
        state, w, h, fmt = _validate_export_body(body)
        job = uuid.uuid4().hex[:10]
        self.jobs[job] = {
            "status": "running", "path": None, "error": None, "seconds": 0.0,
            "download": body.get("destination") == "download",
            "_t0": time.perf_counter(), "_tracker": progress.Tracker(),
        }
        threading.Thread(target=self._run, args=(job, state, w, h, fmt, body), daemon=True).start()
        return job

    def status(self, job: str) -> dict[str, Any] | None:
        """A job's public fields; ``seconds`` and ``progress`` (0..1) count up while it is still running."""
        info = self.jobs.get(job)
        if info is None:
            return None
        out = {k: v for k, v in info.items() if not k.startswith("_")}
        tracker = info["_tracker"]
        if out["status"] == "done":
            out["progress"] = 1.0
        else:
            out["progress"] = tracker.fraction
        out["stage"] = tracker.stage
        if out["status"] == "running":
            out["seconds"] = time.perf_counter() - info["_t0"]
        return out

    def _run(
        self,
        job: str,
        state: dict[str, Any],
        w: int,
        h: int,
        fmt: str,
        body: dict[str, Any],
    ) -> None:
        t0 = self.jobs[job]["_t0"]
        try:
            stem = "".join(c if c.isalnum() or c in "-_@" else "_" for c in (body.get("name") or state.get("recipe") or "gui"))
            if body.get("destination") == "download":  # only kept until the page downloads it / the server stops
                path = self._download_dir() / job / f"{stem}_{w}x{h}.{fmt}"
                path.parent.mkdir(parents=True)
                self._prune_downloads(keep=job)
            else:
                path = OUT_ROOT / "gui" / f"{stem}_{w}x{h}.{fmt}"
            with progress.tracking(self.jobs[job]["_tracker"]):
                render_export(path, state, w, h, fmt, body)
            # Record elapsed seconds before updating status to ensure final timings are visible when done.
            self.jobs[job].update(seconds=time.perf_counter() - t0, path=str(path))
            self.jobs[job]["status"] = "done"
        except Exception:
            self.jobs[job].update(seconds=time.perf_counter() - t0, error=traceback.format_exc())
            self.jobs[job]["status"] = "error"


def save_state(name: str, state: dict[str, Any], overwrite: bool = False) -> Path:
    from ..recipe import register_recipe
    from ..tomlout import recipe_to_toml

    if not name or not all(c in _SAVE_NAME_CHARS for c in name):
        raise ValueError("name may only use ASCII letters, digits, '_' and '-'")
    path = CUSTOM_DIR / f"{name}.toml"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists")
    if name in RECIPES and not overwrite:
        raise FileExistsError(f"recipe {name!r} already exists")
    recipe = state_recipe(state, name)
    text = recipe_to_toml(recipe, name)  # landscape base; portrait overrides are kept separately
    if state.get("recipe"):
        text = text.replace(f"# Forked from `{name}`", f"# Made in the GUI from `{state['recipe']}`", 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    recipe.source = str(path)
    register_recipe(recipe, replace=True)
    return path


def save_upload(filename: str, data: bytes) -> str:
    """Store an image the page uploaded for an image layer; returns its path relative to custom/."""
    stem = Path(filename or "image").stem
    ext = Path(filename or "").suffix.lower()
    if ext not in _UPLOAD_EXT:
        raise ValueError(f"upload an image ({', '.join(_UPLOAD_EXT)}), got {filename!r}")
    if len(data) > _UPLOAD_MAX_BYTES:
        raise ValueError(f"image too large ({len(data)} bytes; max {_UPLOAD_MAX_BYTES})")
    from PIL import Image

    Image.open(io.BytesIO(data)).verify()  # raises on non-images
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:60] or "image"
    digest = hashlib.sha256(data).hexdigest()[:8]
    rel = Path("uploads") / f"{safe}-{digest}{ext}"
    dest = CUSTOM_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(data)
    return rel.as_posix()


def _exported(path: str, exports: "Exports") -> Path:
    """Only files this server exported may be revealed."""
    p = Path(path).resolve()
    known = {Path(j["path"]).resolve() for j in exports.jobs.values() if j.get("path")}
    if p not in known or not p.is_file():
        raise ValueError("not an exported file")
    return p


def reveal(path: Path) -> None:
    import subprocess
    import sys

    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)], check=True)
    elif sys.platform.startswith("win"):
        subprocess.run(["explorer", "/select,", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path.parent)], check=True)


_CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
           ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json"}


def _accepts_gzip(header: str) -> bool:
    wildcard = False
    for item in header.lower().split(","):
        coding, _, params = item.partition(";")
        coding = coding.strip()
        if coding not in ("gzip", "*"):
            continue
        try:
            allowed = not params or 0 < float(params.strip().removeprefix("q=")) <= 1
        except ValueError:
            allowed = False
        if coding == "gzip":  # an explicit q=0 overrides the wildcard
            return allowed
        wildcard = allowed
    return wildcard


def make_handler(renderer: Renderer, exports: Exports, thumbs: ThumbQueue | None = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "fractalgen-gui"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _headers(self, code: int, size: int, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            if code != 304:
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
            for k, v in {"Cache-Control": "no-store", **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers()

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self._headers(code, len(body), ctype, extra)
            self.wfile.write(body)

        def _resource(self, body: bytes, ctype: str) -> None:
            # URLs survive edits and saves. Validate the actual bytes, not just the
            # filename or mtime. A weak validator covers both transfer encodings.
            tag = '"' + hashlib.sha256(body).hexdigest() + '"'
            headers = {"Cache-Control": "private, no-cache", "ETag": "W/" + tag}
            compress = ctype.startswith("text/") or ctype in ("application/json", "image/svg+xml")
            if compress:
                headers["Vary"] = "Accept-Encoding"
            validators = self.headers.get("If-None-Match", "").split(",")
            if any(v.strip().removeprefix("W/") in (tag, "*") for v in validators):
                self._headers(304, 0, ctype, headers)
                return
            if compress and len(body) >= 512 and _accepts_gzip(self.headers.get("Accept-Encoding", "")):
                compressed = gzip.compress(body, compresslevel=3, mtime=0)
                if len(compressed) < len(body):
                    body = compressed
                    headers["Content-Encoding"] = "gzip"
            self._send(200, body, ctype, headers)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _error(self, exc: BaseException, code: int = 400) -> None:
            self._json({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}, code)

        def _body(self) -> dict[str, Any]:
            raw = self.headers.get("Content-Length")
            if raw is None:
                n = 0
            else:
                raw = raw.strip()
                if not raw.isdigit():
                    raise ValueError(f"invalid Content-Length: {raw!r}")
                n = int(raw)
            if n < 0:
                raise ValueError(f"invalid Content-Length: {n}")
            if n > _MAX_BODY_BYTES:
                raise ValueError(f"request body too large ({n} bytes; max {_MAX_BODY_BYTES})")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self._resource((STATIC / "index.html").read_bytes(), _CTYPES[".html"])
                elif url.path.startswith("/static/"):
                    fp = (STATIC / url.path[len("/static/"):]).resolve()
                    if fp.is_file() and fp.is_relative_to(STATIC.resolve()) and fp.suffix in _CTYPES:
                        self._resource(fp.read_bytes(), _CTYPES[fp.suffix])
                    else:
                        self._send(404, b"not found", "text/plain")
                elif url.path == "/api/catalog":
                    self._resource(json.dumps(catalog()).encode(), "application/json")
                elif url.path == "/api/state":
                    self._json(recipe_state(q["recipe"], int(q.get("w", 640)), int(q.get("h", 360))))
                elif url.path == "/api/progress":
                    self._json(renderer.progress(q.get("client", "")))
                elif url.path == "/api/thumb":
                    recipe = q.get("recipe", "")
                    orient = q.get("orient", "land")
                    if orient not in ("land", "port") or recipe not in RECIPES:
                        self._send(404, b"not found", "text/plain")
                    else:
                        path = _thumb_path(recipe, orient)
                        try:
                            data = path.read_bytes()
                        except FileNotFoundError:
                            data = None
                        if data is not None:
                            self._resource(data, "image/png")
                        elif thumbs is not None:
                            g = RECIPES.get(recipe)
                            cat = GENERATORS.get(g.generator).category if g else ""
                            pri = 10 if cat == "simulation" else 0
                            thumbs.enqueue(recipe, orient, pri)
                            self._send(202, b"", "text/plain")
                        else:
                            self._send(404, b"not found", "text/plain")
                elif url.path.startswith("/api/export/"):
                    rest = url.path[len("/api/export/"):]
                    if rest.endswith("/file"):
                        job_id = rest[:-5].rstrip("/")
                        info = exports.status(job_id)
                        if not info or info.get("status") != "done" or not info.get("path"):
                            self._send(404, b"not found", "text/plain")
                        else:
                            fp = Path(info["path"])
                            if not fp.is_file():
                                self._send(404, b"not found", "text/plain")
                            else:
                                with fp.open("rb") as src:
                                    self._headers(200, os.fstat(src.fileno()).st_size, "application/octet-stream",
                                                  {"Content-Disposition": f'attachment; filename="{fp.name}"'})
                                    try:
                                        shutil.copyfileobj(src, self.wfile, length=64 * 1024)
                                    except ConnectionError:  # download cancelled after headers were sent
                                        return
                    else:
                        job = exports.status(rest)
                        self._json(job or {"status": "unknown"}, 200 if job else 404)
                else:
                    self._send(404, b"not found", "text/plain")
            except Exception as exc:
                self._error(exc)

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            try:
                if url.path == "/api/upload":
                    n = int(self.headers.get("Content-Length") or 0)
                    if n <= 0 or n > _UPLOAD_MAX_BYTES:
                        raise ValueError(f"upload size must be 1..{_UPLOAD_MAX_BYTES} bytes")
                    from urllib.parse import unquote

                    name = unquote(self.headers.get("X-Filename") or "image.png")
                    self._json({"path": save_upload(name, self.rfile.read(n))})
                    return
                body = self._body()
                if url.path == "/api/render":
                    png, ms, extent, boxes = renderer.render_png(body)
                    if png is None:  # superseded: no content, and no console error in the browser
                        self._send(204, b"", "text/plain", {"X-Stale": "1"})
                    else:
                        hdr = {"X-Render-Ms": f"{ms:.0f}"}
                        if extent:  # frame half-extents in plane units (before rotation)
                            hdr["X-View-Extent"] = extent
                        if boxes:
                            hdr["X-Layer-Boxes"] = boxes
                        found = renderer.hints.get(str(body.get("client", "")))
                        if found:
                            hdr["X-Hints"] = quote(json.dumps(found))
                        self._send(200, png, "image/png", hdr)
                elif url.path == "/api/save":
                    path = save_state(body["name"], body["state"], body.get("overwrite") is True)
                    self._json({"path": str(path), "name": body["name"]})
                elif url.path == "/api/export":
                    self._json({"job": exports.start(body)})
                elif url.path == "/api/reveal":
                    reveal(_exported(str(body.get("path", "")), exports))
                    self._json({"ok": True})
                elif url.path == "/api/cli":
                    st = body.get("state") or body
                    w = int(body.get("width", st.get("width", 640)))
                    h = int(body.get("height", st.get("height", 360)))
                    self._json({"command": cli_command(st, w, h)})
                elif url.path == "/api/source":
                    from .source import source_api  # it builds on this module

                    self._json(source_api(body))
                else:
                    self._send(404, b"not found", "text/plain")
            except Exception as exc:
                self._error(exc)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True, loads: list[str] | None = None) -> None:
    bootstrap(loads or [])
    renderer = Renderer()
    exports = Exports()
    thumbs = ThumbQueue(renderer, exports)
    thumbs.warmup([name for name, _ in RECIPES.items()])
    httpd: ThreadingHTTPServer | None = None
    bound = port
    for attempt in range(11):
        try:
            httpd = ThreadingHTTPServer((host, bound), make_handler(renderer, exports, thumbs))
            break
        except OSError:
            if attempt == 10:
                raise
            bound = port + attempt + 1
    url = f"http://{host}:{bound}/"
    if bound != port:
        print(f"Port {port} busy; using {bound} instead.", flush=True)
    print(f"fractalgen GUI on {url}", flush=True)
    print("Default look: julia_dragon. Drag to pan, scroll to zoom, Shift+scroll or Alt+drag to rotate.", flush=True)
    print("First preview compiles kernels (a few seconds). Ctrl-C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        exports.close()
