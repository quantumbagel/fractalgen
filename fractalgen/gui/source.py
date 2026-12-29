"""The GUI's code view: the look on screen as TOML, and edited TOML back as a state.

``POST /api/source`` with ``{state}`` returns ``{source}``. With ``{state, source}`` it checks
the edited text and returns ``{state, source}``: a clean state to adopt and the same look
written the standard way. Neither registers, renders or saves anything.

The text is an ordinary recipe holding what the current frame resolves to, with nothing
hidden::

    [recipe.current]
    generator = "escape_time"
    palette = "ember"

    [recipe.current.params]
    formula = "julia"
    ...

Leaving a line out gives the generator's default. The table name means nothing, so a recipe
pasted under another name works, but it always comes back as ``current``. The state keeps its
``recipe`` while the generator stays the same, so the other orientation still inherits that
recipe's own framing (see :func:`fractalgen.gui.server.state_recipe`). Whatever a state cannot
hold, such as ``portrait``, is refused rather than dropped.

A draft is only ever data. Equations and expressions are parsed but never run, and every
problem is a ``ValueError`` with a one-line message, because the browser build passes on only
the last line of an error. Syntax errors start with ``Line L, column C:``.
"""

from __future__ import annotations

import difflib
import math
import re
import tomllib
import typing
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from ..blend import BLEND_MODES
from ..generators.base import GENERATORS, GeneratorSpec, Param
from ..layers import BACKGROUND_KEYS, LAYER_TYPES
from ..palette import get_palette, hex_to_rgb
from ..params import to_complex
from ..post import POST_OPS, check_post
from ..recipe import RECIPES, Recipe
from ..schema import Key
from ..tomlout import toml_value
from ..tone import TONE_KEYS
from ..view import View
from . import server as gui

TABLE = "current"
MAX_LENGTH = 32 * 1024  # tomllib takes quadratic time over a very long dotted key
MAX_DEPTH = 16
MAX_INT = 2**53  # the page keeps numbers as doubles, which skip integers beyond this
WIDTH = 88

_TABLES = ("view", "params", "tone", "background", "pipeline")
_KEYS = (
    "generator",
    "palette",
    "view",
    "params",
    "tone",
    "post",
    "background",
    "layers",
    "pipeline",
)
_NODE_KEYS = {
    "source": ("generator", "palette", "view", "params", "tone"),
    "effect": ("input", "effect"),
    "blend": ("input", "top", "mode", "mix", "mask"),
}
_ELSEWHERE = {
    "extends": "the code already lists every setting, so there is nothing to inherit",
    "portrait": "the code describes the current frame; switch to a phone size to edit that framing",
    "variants": "the code describes one look; save each variant as its own recipe",
    "mask": f"use [[recipe.{TABLE}.layers]] and [recipe.{TABLE}.background] instead",
    "tone_from": "the exposure follows the look being edited",
    "tags": "it belongs in a saved recipe file",
    "description": "it belongs in a saved recipe file",
}


def source_api(body: Any) -> dict[str, Any]:
    """Answer ``POST /api/source`` (see the module docstring)."""
    if not isinstance(body, dict):
        raise TypeError("Send an object with a state, and a source to check")
    if "source" not in body:
        return {"source": state_source(body.get("state"))}
    state = source_state(body.get("state"), body["source"])
    return {"state": state, "source": _write(state)}


def state_source(state: Any) -> str:
    """The look a state renders at its own frame size, as TOML."""
    with _one_line_errors():
        w, h = _check_state(state)
        _check_data("state", {k: state.get(k) for k in (*_KEYS, "mask")})
        gui._validate_gui_view(state.get("view"))
        resolved = gui.resolved_state(
            gui.state_recipe(state), state.get("recipe"), w, h
        )
        _check_data("state", resolved)
        return _write(resolved)


def source_state(state: Any, source: Any) -> dict[str, Any]:
    """The state an edited ``source`` describes, for the frame and recipe of ``state``."""
    with _one_line_errors():
        w, h = _check_state(state)
        table = _read(source)
        spec = _check_table(table)
        name = state.get("recipe") if spec.name == state["generator"] else None
        view = table.get("view")
        # Portrait frames default to another fit, so an explicit view has to be set there too.
        draft = Recipe.from_table(
            "gui", {**table, "portrait": {"view": view} if view else {}}
        )
        new = gui.resolved_state(draft, name, w, h)
        _check_data("", new)
        gui._validate_gui_view(new["view"])
        _check_formulas(spec.name, draft.resolve(w, h)[1])
        _check_inheritance(new)
        return new


@contextmanager
def _one_line_errors() -> Iterator[None]:
    try:
        yield
    except RecursionError:
        raise ValueError("The look is nested too deeply") from None
    except (
        LookupError,
        TypeError,
        ValueError,
        ArithmeticError,
        AttributeError,
        OSError,
    ) as exc:
        # str() of a KeyError would put its message in quotes.
        text = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise ValueError(" ".join(str(text).split())) from exc


# ---------------------------------------------------------------- reading ----


def _check_state(state: Any) -> tuple[int, int]:
    """The frame size of a state that has the right outline."""
    if not isinstance(state, dict):
        raise TypeError("state must be an object")
    if not isinstance(state.get("generator"), str):
        raise TypeError("state.generator must name a generator")
    if not isinstance(state.get("recipe"), (str, type(None))):
        raise TypeError("state.recipe must be a recipe name or null")
    for key in _TABLES:
        if not isinstance(state.get(key), (dict, type(None))):
            raise TypeError(f"state.{key} must be an object")
    return gui._parse_dims(
        state.get("width", 640),
        state.get("height", 360),
        max_dim=gui._PREVIEW_MAX_DIM,
        label="preview",
    )


def _read(source: Any) -> dict[str, Any]:
    """The one recipe table in ``source``."""
    if not isinstance(source, str):
        raise TypeError("source must be text")
    if len(source) > MAX_LENGTH:
        raise ValueError(
            f"The code is {len(source)} characters long; the limit is {MAX_LENGTH}"
        )
    try:
        doc = tomllib.loads(source)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(_located(str(exc), source)) from None
    except ValueError:  # Python's own limit on digits
        raise ValueError("A number in the code has too many digits") from None
    for section in doc:
        if section != "recipe":
            raise ValueError(
                f"{section!r} does not belong here; the code is one look, under [recipe.{TABLE}]"
            )
    recipes = doc.get("recipe")
    tables = list(recipes.values()) if isinstance(recipes, dict) else []
    if len(tables) != 1 or not isinstance(tables[0], dict):
        raise ValueError(f"The code must be exactly one look, under [recipe.{TABLE}]")
    _check_data("", tables[0], MAX_INT)
    return tables[0]


def _located(message: str, source: str) -> str:
    """tomllib's message with its location first, also when that is just "at end of document"."""
    found = re.fullmatch(
        r"(.*) \(at (?:line (\d+), column (\d+)|end of document)\)", message, re.DOTALL
    )
    if found is None:
        return message
    text, line, column = found.groups()
    if line is None:
        last = source.rstrip().split("\n")
        line, column = len(last), len(last[-1]) + 1
    return f"Line {line}, column {column}: {text}"


def _check_data(
    where: str, value: Any, max_int: int | None = None, depth: int = 0
) -> None:
    """Only finite numbers, text, true / false, lists and tables."""
    if depth > MAX_DEPTH:
        raise ValueError(f"{where} is nested too deeply")
    if isinstance(value, dict):
        for k, v in value.items():
            _check_data(f"{where}.{k}" if where else k, v, max_int, depth + 1)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_data(f"{where}[{i}]", v, max_int, depth + 1)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} must be a finite number, got {value}")
    elif isinstance(value, int):
        if max_int is not None and abs(value) > max_int:
            raise ValueError(f"{where} is too large; whole numbers go up to {max_int}")
    elif value is not None and not isinstance(value, str):
        raise ValueError(
            f"{where} cannot be a {type(value).__name__}; use a number, text, a list or a table"
        )


# ---------------------------------------------------------------- checking ----


def _check_table(table: dict[str, Any], home: str = f"recipe.{TABLE}") -> GeneratorSpec:
    """Refuse unknown names and wrong kinds of values, which building a Recipe would let through or convert."""
    for key in table:
        if key in _ELSEWHERE:
            raise ValueError(f"{key} cannot be set here: {_ELSEWHERE[key]}")
    _check_names("The look", table, _KEYS)
    for key in _TABLES:
        if not isinstance(table.get(key, {}), dict):
            raise TypeError(f"{key} must be a table: [{home}.{key}]")
    if not isinstance(table.get("generator"), str):
        raise TypeError(
            'The look needs a generator, for example generator = "escape_time"'
        )
    spec = GENERATORS.get(table["generator"])

    if "palette" in table:
        if "palette" not in spec.params:
            raise ValueError(
                f"Generator {spec.name!r} has no palette; remove that line"
            )
        _check_value("palette", table["palette"], "palette")

    view = table.get("view", {})
    if "view" in table and not spec.uses_view:
        raise ValueError(f"Generator {spec.name!r} has no view; remove [{home}.view]")
    _check_names("view", view, ("center", "half_width", "rotation", "fit", "zoom"))
    if "zoom" in view and "half_width" in view:
        raise ValueError("view.zoom is 1 / half_width; set only one of them")
    for key, value in view.items():
        _check_value(
            f"view.{key}",
            value,
            {"center": "complex", "fit": "string"}.get(key, "float"),
        )

    params = table.get("params", {})
    if "palette" in params:
        raise ValueError(f"params.palette: set palette directly under [{home}] instead")
    _check_names(
        f"Generator {spec.name!r}", params, [n for n in spec.params if n != "palette"]
    )
    for key, value in params.items():
        _check_param(spec, spec.params[key], value)

    _check_names("tone", table.get("tone", {}), TONE_KEYS)
    for key, value in table.get("tone", {}).items():
        _check_value(f"tone.{key}", value, TONE_KEYS[key].kind)

    _check_keys("background", table.get("background", {}), BACKGROUND_KEYS)
    if "fill" in table.get("background", {}):
        _check_fill(
            "background.fill",
            table["background"]["fill"],
            ("self", "fractal", "transparent", "none", "alpha"),
        )

    post = table.get("post", [])
    if isinstance(post, dict):  # the short form, post = { vignette = 0.3 }
        post = check_post(post)
    for i, item in enumerate(_tables("post", post)):
        _check_effect(f"post[{i}]", item)
    for i, layer in enumerate(_tables("layers", table.get("layers", []))):
        _check_layer(f"layers[{i}]", layer)
    _check_pipeline(table.get("pipeline", {}))
    return spec


def _check_pipeline(pipeline: dict[str, Any]) -> None:
    """Hold every node to the rules of the look itself; building the Recipe checks how they connect."""
    _check_names("pipeline", pipeline, ("nodes", "output"))
    if "output" in pipeline:
        _check_value("pipeline.output", pipeline["output"], "string")
    for i, node in enumerate(_tables("pipeline.nodes", pipeline.get("nodes", []))):
        _check_node(f"pipeline.nodes[{i}]", node)


def _check_node(where: str, node: dict[str, Any]) -> None:
    if not isinstance(node.get("id"), str):
        raise TypeError(f'{where} needs an id, for example id = "glow"')
    where = f"{where} ({node['id']})"
    kind = node.get("type")
    if not isinstance(kind, str) or kind not in _NODE_KEYS:
        raise ValueError(f"{where} needs a type: {', '.join(_NODE_KEYS)}")
    _check_names(where, node, ("id", "type", *_NODE_KEYS[kind]))
    if kind == "source":
        # Only a source's own keys get here, so a pipeline cannot hold another one.
        table = {k: node[k] for k in _NODE_KEYS[kind] if k in node}
        try:
            spec = _check_table(table, f"recipe.{TABLE}.pipeline.nodes")
            # Text such as "nan+1j" only shows what it holds once it is converted.
            params = spec.bind(table.get("params", {}))
            _check_data("params", gui.jsonable(params))
            view = View.from_dict(table.get("view"))
            gui._validate_gui_view(
                {
                    "center": gui.jsonable(view.center),
                    "half_width": view.half_width,
                    "rotation": view.rotation,
                }
            )
            _check_formulas(spec.name, params)
        except (LookupError, TypeError, ValueError, ArithmeticError) as exc:
            text = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            raise ValueError(f"{where}: {text}") from None
        return
    for key in ("input", "top", "mask"):
        if key in node:
            _check_value(f"{where}.{key}", node[key], "string")
    if kind == "effect":
        if not isinstance(node.get("effect"), dict):
            raise TypeError(
                f'{where} needs an effect, for example effect = {{ op = "vignette" }}'
            )
        _check_effect(f"{where}.effect", node["effect"])
    if "mode" in node:
        _check_value(f"{where}.mode", node["mode"], "choice", list(BLEND_MODES))
    if "mix" in node:
        _check_value(f"{where}.mix", node["mix"], "float")
        if not 0 <= node["mix"] <= 1:
            raise ValueError(f"{where}.mix must be from 0 to 1, got {node['mix']}")


def _tables(key: str, items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError(
            f"{key} must be a list of tables, each starting with [[recipe.{TABLE}.{key}]]"
        )
    return items


def _check_names(where: str, table: dict[str, Any], known: Iterable[str]) -> None:
    known = list(known)
    unknown = [k for k in table if k not in known]
    if unknown:
        close = difflib.get_close_matches(unknown[0], known, n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise ValueError(
            f"{where} has no setting {', '.join(map(repr, unknown))}.{hint} Known: {', '.join(known)}"
        )


def _check_keys(where: str, table: dict[str, Any], keys: dict[str, Key]) -> None:
    _check_names(where, table, keys)
    for name, value in table.items():
        _check_value(
            f"{where}.{name}", value, keys[name].kind, keys[name].choice_list()
        )


def _check_effect(where: str, item: dict[str, Any]) -> None:
    if not isinstance(item.get("op"), str):
        raise TypeError(
            f'{where} needs the name of an effect, for example op = "vignette"'
        )
    name = item["op"]
    op = POST_OPS.get(name)
    where = f"{where} ({name})"
    _check_names(where, item, ("op", "enabled", "mix", *(op.params or ("value",))))
    for key, value in item.items():
        if key == "enabled":
            _check_value(f"{where}.enabled", value, "bool")
        elif key == "mix":
            _check_value(f"{where}.mix", value, "float")
            if not 0 <= value <= 1:
                raise ValueError(f"{where}.mix must be from 0 to 1, got {value}")
        elif key == "value":
            _check_value(f"{where}.value", value, op.kind)
        elif key != "op":
            _check_value(
                f"{where}.{key}",
                value,
                op.params[key].kind,
                op.params[key].choice_list(),
            )
    if name == "gamma" and item.get("value", 1) <= 0:
        raise ValueError(f"{where}.value must be greater than 0")


def _check_layer(where: str, layer: dict[str, Any]) -> None:
    if not isinstance(layer.get("type"), str):
        raise TypeError(f"{where} needs a type: {', '.join(LAYER_TYPES)}")
    kind = LAYER_TYPES.get(layer["type"])
    where = f"{where} ({layer['type']})"
    keys = kind.all_keys()
    _check_keys(where, {k: v for k, v in layer.items() if k != "type"}, keys)
    if "fill" in layer:
        words = ("fractal", "self", "image") if kind.pixels else ("fractal", "self")
        _check_fill(f"{where}.fill", layer["fill"], words)
    if layer.get("enabled") is False:
        return
    for name, value in layer.items():  # files a render would fail to find
        if name in keys and value and keys[name].kind == "path":
            from ..mask import resolve_path

            if not resolve_path(value).is_file():
                raise ValueError(f"{where}.{name}: there is no file {value!r}")
        elif name in keys and value and keys[name].kind == "font":
            from ..mask import find_font

            if find_font(value) is None:
                raise ValueError(f"{where}.{name}: there is no font {value!r}")


def _check_fill(where: str, value: str, words: tuple[str, ...]) -> None:
    if value.strip().lower() in words:
        return
    source, _, name = value.partition(":")
    source, name = source.strip().lower(), name.strip()
    if source == "palette":
        _check_value(where, name, "palette")
    elif source == "recipe":
        if name not in RECIPES:
            raise ValueError(f"{where}: there is no recipe {name!r}")
    else:
        try:
            hex_to_rgb(value)
        except ValueError:
            raise ValueError(
                f"{where} must be a hex color, palette:NAME, recipe:NAME or one of "
                f"{', '.join(words)}; got {value!r}"
            ) from None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_WANTED = {
    "float": (_is_number, "a number"),
    "int": (lambda v: _is_number(v) and float(v).is_integer(), "a whole number"),
    "bool": (lambda v: isinstance(v, bool), "true or false"),
    **dict.fromkeys(
        ("string", "font", "path", "fill"),
        (lambda v: isinstance(v, str), "text in quotes"),
    ),
    "table": (lambda v: isinstance(v, dict), "a table such as { a = 1 }"),
    "numdict": (
        lambda v: isinstance(v, dict) and all(map(_is_number, v.values())),
        "a table of numbers",
    ),
    "list": (lambda v: isinstance(v, list), "a list such as [1, 2]"),
    "rgb": (
        lambda v: isinstance(v, list) and len(v) == 3 and all(map(_is_number, v)),
        "[red, green, blue] from 0 to 1",
    ),
}


def _check_value(
    where: str, value: Any, kind: str, choices: list | None = None
) -> None:
    """Refuse a value that is not of ``kind``; kinds without a rule (plugins) accept anything."""
    ok, wanted = True, ""
    if kind == "choice":
        ok, wanted = (
            choices is None or value in choices,
            f"one of {', '.join(str(c) for c in choices or () if c)}",
        )
    elif kind == "palette":
        known = {"stops", "positions", "description", "tags"}
        if isinstance(value, dict) and (set(value) - known or "stops" not in value):
            raise ValueError(
                f"{where} as a table takes stops and, if you like, positions"
            )
        try:
            get_palette(value)
        except TypeError:
            raise ValueError(
                f"{where} must be a palette name or a list of hex colors; got {_shown(value)}"
            ) from None
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{where}: {exc.args[0]}") from None
    elif kind == "color":
        wanted = 'a hex color such as "ff8800"'
        if isinstance(value, str):
            try:
                hex_to_rgb(value)
            except ValueError:
                ok = False
        else:
            ok = _WANTED["rgb"][0](value)
    elif kind == "complex":
        wanted = "[real, imaginary]"
        ok = (
            _is_number(value)
            or isinstance(value, str)
            or (
                isinstance(value, list)
                and len(value) == 2
                and all(map(_is_number, value))
            )
        )
        try:
            ok = ok and to_complex(value) is not None
        except ValueError:
            ok = False
    elif kind in _WANTED:
        test, wanted = _WANTED[kind]
        ok = test(value)
    if not ok:
        raise ValueError(f"{where} must be {wanted}; got {_shown(value)}")


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


_HINT_KINDS = {
    int: "int",
    float: "float",
    bool: "bool",
    str: "string",
    complex: "complex",
    dict: "table",
    list: "list",
    tuple: "list",
}


def _check_param(spec: GeneratorSpec, p: Param, value: Any) -> None:
    where = f"params.{p.name}"
    kind = gui.param_kind(p)
    try:
        hint = typing.get_type_hints(spec.fn).get(p.name)
    except Exception:  # noqa: BLE001 - a plugin's annotations may not resolve
        hint = None
    if kind in ("vector", "json") and isinstance(p.default, (tuple, list)):
        _check_value(where, value, "list")
        if hint is not Any:
            _check_items(where, value, p.default)
    elif kind == "json":
        # There is no default to compare with, so go by the annotation: `float | None`.
        kinds = {
            _HINT_KINDS.get(typing.get_origin(t) or t, "")
            for t in typing.get_args(hint) or (hint,)
            if t is not type(None)
        }
        _check_value(where, value, kinds.pop() if len(kinds) == 1 else "")
    else:
        _check_value(where, value, {"color": "rgb"}.get(kind, kind), p.choice_list())


def _check_items(where: str, items: list[Any], like: Any) -> None:
    """Each item must be the kind of thing the default holds: numbers, text or lists of those."""
    for i, item in enumerate(items):
        if not like:
            return
        example = like[min(i, len(like) - 1)]
        if isinstance(example, (tuple, list)):
            _check_value(f"{where}[{i}]", item, "list")
            _check_items(f"{where}[{i}]", item, example)
        else:
            _check_value(
                f"{where}[{i}]",
                item,
                "string"
                if isinstance(example, str)
                else "float"
                if _is_number(example)
                else "",
            )


def _check_formulas(generator: str, params: dict[str, Any]) -> None:
    """Free-form values the generator itself would only refuse once it renders."""
    if generator == "escape_time":
        _check_equation(params)
    elif generator == "domain_color":
        _check_domain(params)
    elif generator == "flame":
        from ..generators.flame import VARIATIONS, _pack

        try:
            _pack(params.get("xforms") or ())
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"params.xforms: {exc}") from None
        _check_names("params.pool", dict.fromkeys(params.get("pool") or ()), VARIATIONS)
    elif generator == "lyapunov" and not re.fullmatch(
        "[ABab]+", params.get("sequence", "A")
    ):
        raise ValueError(
            f"params.sequence may only use the letters A and B; got {params['sequence']!r}"
        )
    elif generator in ("map_attractor", "flow_attractor", "flow_field"):
        from ..generators.fields import VECTOR_FIELDS
        from ..generators.flows import FLOWS
        from ..generators.maps import MAPS

        via, registry = {
            "map_attractor": ("map", MAPS),
            "flow_attractor": ("flow", FLOWS),
            "flow_field": ("field", VECTOR_FIELDS),
        }[generator]
        if params.get("coeffs"):
            _check_value("params.coeffs", params["coeffs"], "numdict")
            _check_names(
                f"params.coeffs for {params[via]!r}",
                params["coeffs"],
                registry.get(params[via]).defaults,
            )


def _check_equation(params: dict[str, Any]) -> None:
    from ..equations import parse_equation

    if params["max_iter"] < 1:
        raise ValueError(
            f"params.max_iter must be at least 1, got {params['max_iter']}"
        )
    if not params.get("equation"):
        return
    if params["max_iter"] > 5000:
        raise ValueError(
            f"params.max_iter can be at most 5000 with a custom equation, got {params['max_iter']}"
        )
    if not 1 < params["bailout"] <= 1e6:
        raise ValueError(
            f"params.bailout must be more than 1 and at most 1000000, got {params['bailout']}"
        )
    if not 1 <= params["degree"] <= 64:
        raise ValueError(f"params.degree must be from 1 to 64, got {params['degree']}")
    try:
        equation = parse_equation(params["equation"])
    except ValueError as exc:
        raise ValueError(f"params.equation: {exc}") from None
    try:
        equation.values(params.get("coefficients") or {})
    except ValueError as exc:
        raise ValueError(f"params.coefficients: {exc}") from None


def _check_domain(params: dict[str, Any]) -> None:
    from ..expr import compile_expr
    from ..generators.domain import DOMAIN

    values = params.get("expr_params") or {}
    _check_value("params.expr_params", values, "numdict")
    if not params.get("expr"):
        _check_names(
            f"params.expr_params for {params['kind']!r}",
            values,
            DOMAIN.get(params["kind"]).defaults,
        )
        return
    try:
        compile_expr(params["expr"], ["z"], sorted(values))
    except SyntaxError as exc:
        raise ValueError(f"params.expr: {exc.msg} at character {exc.offset}") from None
    except (ValueError, RecursionError, MemoryError) as exc:
        raise ValueError(f"params.expr: {exc}") from None


def _check_inheritance(state: dict[str, Any]) -> None:
    """The renderer layers a state over its recipe: this frame must still come out as written,
    and the other orientation must still work with the overrides it inherits."""
    w, h = state["width"], state["height"]
    recipe = gui.state_recipe(state)
    shown = gui.resolved_state(recipe, state["recipe"], w, h)
    lost = [key for key in state if shown[key] != state[key]]
    if lost:
        raise ValueError(f"This look cannot take the change to {', '.join(lost)}")
    try:
        gui.resolved_state(recipe, state["recipe"], h, w)
    except (LookupError, TypeError, ValueError) as exc:
        other = "landscape" if h > w else "portrait"
        raise ValueError(
            f"This would break the look's {other} version: {exc.args[0] if exc.args else exc}"
        ) from None


# ---------------------------------------------------------------- writing ----


def _write(state: dict[str, Any]) -> str:
    blocks = [
        _block("", {"generator": state["generator"], "palette": state["palette"]})
    ]
    blocks += [_block(key, state[key]) for key in ("view", "params", "tone")]
    pipeline = dict(state["pipeline"])
    nodes = pipeline.pop("nodes", [])
    blocks.append(_block("pipeline", pipeline))
    blocks += [_block("pipeline.nodes", node, each=True) for node in nodes]
    blocks += [_block("post", item, each=True) for item in state["post"]]
    blocks.append(_block("background", state["background"]))
    blocks += [_block("layers", layer, each=True) for layer in state["layers"]]
    return "\n\n".join(filter(None, blocks)) + "\n"


def _block(key: str, table: dict[str, Any] | None, *, each: bool = False) -> str:
    lines = [_line(k, v) for k, v in (table or {}).items() if v is not None]
    if not lines:
        return ""
    header = f"[recipe.{TABLE}{'.' + key if key else ''}]"
    return "\n".join([f"[{header}]" if each else header, *lines])


def _line(key: str, value: Any) -> str:
    line = f"{_key(key)} = {_value(value)}"
    if len(line) <= WIDTH or not isinstance(value, (list, tuple)):
        return line
    rows = [" "]
    for item in map(_value, value):
        if len(rows[-1]) + len(item) + 2 > WIDTH and rows[-1] != " ":
            rows.append(" ")
        rows[-1] += f" {item},"
    return "\n".join([f"{_key(key)} = [", *rows, "]"])


def _key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else toml_value(key)


def _value(value: Any) -> str:
    if isinstance(value, dict):
        items = ", ".join(
            f"{_key(k)} = {_value(v)}" for k, v in value.items() if v is not None
        )
        return f"{{ {items} }}" if items else "{}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_value, value)) + "]"
    if value is None:
        raise ValueError("A list with an empty (null) item cannot be written as code")
    if isinstance(value, float) and value.is_integer() and abs(value) < MAX_INT:
        # The page cannot tell 2.0 from 2, so writing 2.0 would make the text change by itself.
        return str(int(value))
    return toml_value(value)
