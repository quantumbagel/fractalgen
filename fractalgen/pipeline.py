"""Demand-driven RGB graph between the main generator and the layer stack.

``base`` and source blocks borrow the normal generator cache. Only the selected
output is requested. Each effect/blend cache entry describes exactly the upstream
subgraph it reads, so a hit skips that entire branch, not just its last operation.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from . import composite, fieldcache, progress, simcache
from .blend import BLEND_MODES
from .post import apply_post, check_post
from .recipe import Recipe

BASE = "base"
MAX_NODES = 16
MAX_SOURCES = 4
_FIELDS = {
    "source": {"generator", "params", "palette", "view", "tone"},
    "effect": {"input", "effect"},
    "blend": {"input", "top", "mask", "mode", "mix"},
}


def _source(node: dict, name: str) -> Recipe:
    table = {k: node[k] for k in _FIELDS["source"] if k in node}
    # A captured view already has the fit of the selected orientation.
    if table.get("view"):
        table["portrait"] = {"view": table["view"]}
    return Recipe.from_table(name, table)


def _inputs(node: dict) -> tuple[str, ...]:
    if node["type"] == "source":
        return ()
    if node["type"] == "effect":
        return (node["input"],)
    return (node["input"], node["top"]) + ((node["mask"],) if "mask" in node else ())


def _check_node(node: dict) -> None:
    kind = node.get("type")
    if not isinstance(kind, str) or kind not in _FIELDS:
        raise ValueError("type must be source, effect or blend")
    unknown = node.keys() - _FIELDS[kind] - {"id", "type"}
    if unknown:
        raise ValueError(f"unexpected {kind} setting {next(iter(unknown))!r}")
    if kind == "source":
        for k in ("params", "view", "tone"):
            if k in node and not isinstance(node[k], dict):
                raise ValueError(f"{k} must be a table")
        if "palette" in node.get("params", {}):
            raise ValueError("put palette on the source, not in params")
        _source(node, node["id"]).resolve(1, 1)
    else:
        if kind == "effect":
            check_post([node.get("effect")])
        else:
            if node.get("mode", "screen") not in BLEND_MODES:
                raise ValueError("unknown blend mode")
            mix = node.get("mix", 0.5)
            if type(mix) not in (float, int) or not 0 <= mix <= 1:
                raise ValueError("mix must be a number from 0 to 1")
        for ref in _inputs(node):
            if not isinstance(ref, str):
                raise TypeError("input references must be node ids")


def validate_pipeline(pipeline: dict[str, Any]) -> None:
    """Check even disconnected blocks. A later output change must not activate a cycle."""
    if not isinstance(pipeline, dict) or pipeline.keys() != {"nodes", "output"}:
        raise ValueError("pipeline must have nodes and an output")
    nodes = pipeline["nodes"]
    if not isinstance(nodes, list) or len(nodes) > MAX_NODES:
        raise ValueError(f"pipeline.nodes must be a list of at most {MAX_NODES} blocks")
    sources = 0
    index = {}
    for i, node in enumerate(nodes):
        name = node.get("id") if isinstance(node, dict) else None
        if (
            not isinstance(name, str)
            or not name.strip()
            or name == BASE
            or name in index
        ):
            raise ValueError(
                f"pipeline.nodes[{i}]: invalid, reserved or repeated id {name!r}"
            )
        try:
            _check_node(node)
        except (TypeError, ValueError, KeyError, ArithmeticError) as exc:
            raise ValueError(f"pipeline.nodes[{i}] ({name}): {exc}") from exc
        index[name] = node
        sources += node["type"] == "source"
    if sources > MAX_SOURCES:
        raise ValueError(f"pipeline allows at most {MAX_SOURCES} added generators")
    if not isinstance(pipeline["output"], str):
        raise TypeError("pipeline.output must name a node")
    done = {BASE}
    visiting = set()

    def visit(name):
        if name in done:
            return
        if name in visiting:
            raise ValueError(f"pipeline: cycle at {name!r}")
        if name not in index:
            raise ValueError(f"pipeline: unknown node {name!r}")
        visiting.add(name)
        for ref in _inputs(index[name]):
            visit(ref)
        visiting.remove(name)
        done.add(name)

    visit(pipeline["output"])
    for name in index:
        visit(name)


def _plan(pipeline):
    """Fold bypasses and calculate live inputs, consumers and flat dependency sets."""
    nodes = {node["id"]: node for node in pipeline["nodes"]}
    refs = {}
    dependencies = {BASE: {BASE}}
    aliases = {BASE: BASE}

    def resolve(name):
        if name in aliases:
            return aliases[name]
        node = nodes[name]
        kind = node["type"]
        bypass = kind == "effect" and (
            not node["effect"].get("enabled", True) or node["effect"].get("mix") == 0
        )
        if bypass or (kind == "blend" and node.get("mix") == 0):
            result = resolve(node["input"])
        elif (
            kind == "blend"
            and node.get("mode") == "normal"
            and composite._mode_number("normal") == 0
            and node.get("mix") == 1
            and "mask" not in node
        ):
            result = resolve(node["top"])
        else:
            parents = tuple(resolve(ref) for ref in _inputs(node))
            refs[name] = parents
            dependencies[name] = {name}.union(*(dependencies[ref] for ref in parents))
            result = name
        aliases[name] = result
        return result

    output = resolve(pipeline["output"])
    uses = Counter(ref for parents in refs.values() for ref in parents)
    return nodes, output, refs, dependencies, uses


def run_pipeline(pipeline, base, ctx, base_key):
    """Render a checked graph. ``base`` is lazy; all intermediate buffers are borrowed."""
    nodes, output, refs, dependencies, uses = _plan(pipeline)
    shared = {}
    signatures = {name: (simcache.freeze(nodes[name]), refs[name]) for name in refs}
    signatures[BASE] = base_key

    # Keep keys linear even for repeated diamonds where each port reads the same parent.
    def key(name):
        inputs = tuple((n, signatures[n]) for n in sorted(dependencies[name]))
        return (
            "pipeline",
            ctx.name,
            ctx.width,
            ctx.height,
            ctx.n_strips,
            ctx.view,
            name,
            inputs,
        )

    def compute(name):
        node = nodes[name]
        if node["type"] == "effect":
            # A plugin may mutate its input. It must never see another branch's buffer.
            src = read(refs[name][0])
            return apply_post(src.copy(), [node["effect"]], ctx)
        bottom, top, *mask = (read(parent) for parent in refs[name])
        return composite.composite(
            bottom, top, node.get("mode", "screen"), node.get("mix", 0.5), *mask
        )

    def read(name):
        # Retain only fan-outs. Large exports may be too big for the process LRU entirely.
        uses[name] -= 1
        if name in shared:
            return shared[name] if uses[name] else shared.pop(name)
        if name == BASE:
            value = base()
        elif nodes[name]["type"] == "source":
            src = _source(nodes[name], ctx.name)
            value = src._render(
                ctx.width, ctx.height, n_strips=ctx.n_strips, borrow=True
            )
        else:
            value = fieldcache.cached(
                key(name), lambda: compute(name), owned=True, writable=name == output
            )
        if uses[name] > 0:
            shared[name] = value
        return value

    try:
        with progress.span(0, 1, "compositing"):
            image = read(output)
        return image if image.flags.writeable else np.array(image, copy=True)
    finally:
        # Cache hits can skip a consumer. Release those fan-outs before cyclic GC.
        shared.clear()
