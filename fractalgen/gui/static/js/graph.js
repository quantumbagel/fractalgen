// The graph view: the look drawn as the pipeline that renders it.
//
// Blocks come from S.state and the catalog, and every edit goes through the store. Only the
// canvas (where blocks sit, pan and zoom) belongs to this file, and it is never saved.
// The wiring is the renderer's own order (recipe.py): the generator's picture is colored, branches
// (pipeline.js) are mixed into it, layers are drawn on that bottom to top, then effects run over
// the result.

import {
  html,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "../vendor/preact-htm.js";
import {
  ColorInput,
  PaletteSwatch,
  Select,
  Slider,
  TextInput,
  Toggle,
} from "./controls.js";
import { analyzeEquation } from "./equation.js";
import { rangeOf, widen } from "./studio.js";
import { Icon } from "./icons.js";
import {
  BASE,
  REFS,
  addEffectNode,
  addLook,
  lookLimit,
  pipelineOf,
  removeNode,
  setNodeEffect,
  setOutput,
  updateNode,
  upstream,
} from "./pipeline.js";
import {
  S,
  addEffect,
  addLayer,
  commit,
  currentAspect,
  duplicateEffect,
  duplicateLayer,
  effectSpec,
  genSpec,
  isCutout,
  layerLabel,
  layerTypeSpec,
  layerValue,
  loadGenerator,
  moveEffect,
  moveLayer,
  pickLook,
  removeEffect,
  removeLayer,
  reorderEffect,
  reorderLayer,
  resetView,
  setEffect,
  setLayer,
  setPalette,
  setPath,
  showError,
  toast,
  useStore,
} from "./store.js";
import { apiUpload, clamp, deepEq, fmtNum } from "./util.js";

const WIDTH = {
  frame: 208,
  parameters: 208,
  generator: 236,
  color: 160,
  pipeline: 208,
  layer: 160,
  effect: 160,
  output: 160,
};
const PORT_Y = [24, 68]; // from the top of a block: its main input or output, then a second input
const BLEND_Y = [73, 105, 137]; // a blend's inputs, each beside the row that names it (.graph-read)
const GAP_X = 56,
  GAP_Y = 48;
const PAD = { x: 22, top: 24, bottom: 68 }; // the sides fit a wire's bend, the bottom the zoom buttons
const MIN_ZOOM = 0.25,
  MAX_ZOOM = 2;
const READABLE = 0.6; // below this the first view shows part of the graph instead of all of it
const GRID = 20;

const pretty = (name) => {
  const s = String(name ?? "").replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

// ---------------------------------------------------------------- pipeline ----

/** What a blend calls the pictures it reads, as in the code. */
const READS = { input: "Input", top: "Top", mask: "Mask" };

// A block id for a pipeline reference, and back.
const blockOf = (ref) => (ref === BASE ? "color" : `pipe:${ref}`);
const refOf = (id) => (id === "color" ? BASE : id.slice(5));

const isBranch = (n) => n?.type === "pipeline";
const isPicture = (n) => n.id === "color" || isBranch(n);

const branchTitle = ({ id, type, effect }) =>
  type === "effect"
    ? effectSpec(effect.op)?.label || pretty(effect.op)
    : pretty(id);

/**
 * `{nodes, flow, wires}` for a look. `flow` is the part that can be rearranged, from the picture
 * the layers are drawn on (color, or the branch block that is the pipeline's output) to output.
 */
export function buildGraph(state = S.state) {
  const block = (type, title) => ({ id: type, type, title });
  const pipeline = pipelineOf(state);
  const used = upstream(pipeline.nodes, pipeline.output);
  const color = { ...block("color", "Color"), idle: !used.has(BASE) };
  const branches = pipeline.nodes.map((item) => ({
    id: blockOf(item.id),
    type: "pipeline",
    title: branchTitle(item),
    item,
    off: item.type === "effect" && item.effect.enabled === false,
    idle: !used.has(item.id),
  }));
  const flow = [
    branches.find((n) => n.item.id === pipeline.output) || color,
    ...state.layers.map((item) => ({
      id: `layer:${item.id}`,
      type: "layer",
      list: "layers",
      title: layerLabel(item),
      item,
      off: item.enabled === false,
    })),
    ...state.post.map((item) => ({
      id: `fx:${item.id}`,
      type: "effect",
      list: "post",
      title: effectSpec(item.op)?.label || pretty(item.op),
      item,
      off: item.enabled === false,
    })),
    block("output", "Output"),
  ];
  const inputs = [
    ...(state.view && genSpec(state)?.uses_view
      ? [block("frame", "Frame")]
      : []),
    block("parameters", "Parameters"),
  ];
  const wires = [
    ...inputs.map((n, port) => ({ from: n.id, to: "generator", port })),
    { from: "generator", to: "color", port: 0 },
    ...branches.flatMap(({ id, item }) =>
      REFS[item.type].flatMap((key, port) =>
        item[key]
          ? {
              from: blockOf(item[key]),
              to: id,
              port,
              open: true,
              input: key,
              label: item.type === "blend" ? READS[key] : null,
            }
          : [],
      ),
    ),
    ...flow
      .slice(1)
      .map((n, i) => ({ from: flow[i].id, to: n.id, port: 0, open: true })),
    // A cut-out is filled with the picture layers start from, whatever was drawn before it.
    ...flow
      .filter((n) => n.type === "layer" && !n.off && isCutout(n.item))
      .map((n) => ({ from: flow[0].id, to: n.id, port: 1, fill: true })),
  ];
  return {
    nodes: [
      ...inputs,
      block("generator", "Generator"),
      color,
      ...branches,
      ...flow.slice(1),
    ],
    flow,
    wires,
  };
}

const LAYERS_FIRST =
  "Layers are drawn before any effect runs, so a layer can’t follow an effect.";
const EFFECTS_LAST =
  "Effects run on the finished picture, so they come after every layer.";

/** `{index}` in `list` ("layers" or "post") for a block right after `after`, or `{error}` if it can't run there. */
export function slotAfter({ flow }, list, after, moving = null) {
  const rest = flow.filter((n) => n.id !== moving);
  const at = rest.findIndex((n) => n.id === after);
  if (at < 0 || after === "output")
    return { error: "Blocks go between Color and Output." };
  const source = rest[at];
  if (source.list === list)
    return { index: rest.filter((n) => n.list === list).indexOf(source) + 1 };
  if (list === "layers")
    return at === 0 ? { index: 0 } : { error: LAYERS_FIRST };
  return rest[at + 1].list === "layers"
    ? { error: EFFECTS_LAST }
    : { index: 0 };
}

/** `connect` for a block of a branch, which reads any picture that isn't made from it. */
function connectBranch({ nodes }, a, b, port) {
  if (a.id === "generator")
    return { error: "The generator’s picture has to be colored first." };
  if (a.id === "frame" || a.id === "parameters")
    return { error: `${a.title} only feeds the generator.` };
  if (!isPicture(a))
    return { error: "Branches are mixed before any layer or effect." };
  const key = REFS[b.item.type][port];
  if (!key)
    return { error: `${b.title} makes its own picture, so it has no input.` };
  const ref = refOf(a.id);
  if (b.item[key] === ref) return { same: true };
  const items = nodes.filter(isBranch).map((n) => n.item);
  if (upstream(items, ref).has(b.item.id))
    return {
      error: `${a.title} is made from ${b.title}, so that would be a loop.`,
    };
  return { input: { id: b.item.id, key, ref } };
}

/**
 * What wiring `from` into `to` means: `{node, index}` to move, `{input: {id, key, ref}}` for what a
 * branch block reads, `{output: ref}` for the picture layers start from, `{same}` if it is so
 * already, or `{error}`. `port` picks an input of a blend.
 */
export function connect(graph, from, to, port = 0) {
  const a = graph.nodes.find((n) => n.id === from),
    b = graph.nodes.find((n) => n.id === to);
  if (!a || !b || a === b) return { error: "A block can’t feed itself." };
  if (isBranch(b)) return connectBranch(graph, a, b, port);
  if (graph.wires.some((w) => !w.fill && w.from === from && w.to === to))
    return { same: true };
  if (a.id === "output") return { error: "Output is the end of the graph." };
  if (b.id === "frame" || b.id === "parameters")
    return { error: `${b.title} has no input.` };
  if (b.id === "generator")
    return { error: "Only the frame and the parameters feed the generator." };
  if (b.id === "color") return { error: "Color only reads the generator." };
  if (a.id === "generator")
    return { error: "The generator’s picture has to be colored first." };
  if (isPicture(a) && a !== graph.flow[0])
    return b === graph.flow[1]
      ? { output: refOf(a.id) }
      : {
          error: `Connect it to ${graph.flow[1].title}, the first block after the branches.`,
        };
  if (!graph.flow.includes(a))
    return { error: `${a.title} only feeds the generator.` };
  if (b.list) {
    const slot = slotAfter(graph, b.list, from, to);
    return slot.error ? slot : { node: b, index: slot.index };
  }
  const between = graph.flow.length - 2;
  if (!a.list)
    return {
      error: `That would skip ${between} block${between > 1 ? "s" : ""}. Bypass or remove them instead.`,
    };
  if (a.list === "layers" && graph.flow.some((n) => n.list === "post"))
    return { error: EFFECTS_LAST };
  return {
    node: a,
    index: graph.flow.filter((n) => n.list === a.list).length - 1,
  };
}

const reorder = ({ list, item }, index) =>
  (list === "post" ? reorderEffect : reorderLayer)(item.id, index);

/** Add a block from the catalog after `after`, or at the end of its kind when it can't go there. Returns its id. */
export function insertBlock({ list, name }, after = null, init = {}) {
  const { index } = slotAfter(buildGraph(), list, after);
  const fx = list === "post";
  const item = fx ? addEffect(name, init) : addLayer(name, init);
  const all = S.state[list];
  if (index < all.length - 1) {
    all.splice(index, 0, all.pop());
    commit(`${fx ? "fx" : "layer"}-add-${item.id}`); // the key it was added with, so both undo as one step
  }
  return `${fx ? "fx" : "layer"}:${item.id}`;
}

// ---------------------------------------------------------------- geometry ----

const inputsOf = (n) =>
  isBranch(n) && n.item.type === "blend" ? BLEND_Y : PORT_Y;

const portOf = (box, end, y = PORT_Y[0]) => ({
  x: end === "out" ? box.x + box.w : box.x,
  y: box.y + y,
});

/** The input of a block nearest to `y`. Only a blend has more than one to connect. */
function portAt(n, y) {
  if (inputsOf(n) !== BLEND_Y) return 0;
  const away = BLEND_Y.map((at) => Math.abs(at - y));
  return away.indexOf(Math.min(...away));
}

/** A wire as cubic curves. One that has to go back runs through the gap next to the block it feeds. */
export function route(a, b, from, to, shift = 0) {
  const curve = (p, h, q, k) => [
    p,
    { x: p.x + h, y: p.y },
    { x: q.x + k, y: q.y },
    q,
  ];
  if (b.x - a.x >= 24) {
    const h = Math.max(36, (b.x - a.x) / 2);
    return [curve(a, h, b, -h)];
  }
  const [endA, endB] = [from.y + from.h, to.y + to.h];
  let y = Math.max(endA, endB) + GAP_Y / 2;
  if (to.y >= endA) y = Math.max((endA + to.y) / 2, to.y - GAP_Y / 2);
  else if (from.y >= endB) y = Math.min((endB + from.y) / 2, endB + GAP_Y / 2);
  const p = { x: a.x, y: y + shift },
    q = { x: b.x, y: y + shift };
  return [curve(a, 28, p, 28), [p, p, q, q], curve(q, -28, b, -28)];
}

const pathOf = (curves) =>
  `M${curves[0][0].x} ${curves[0][0].y}${curves
    .map(([, ...rest]) => `C${rest.map((p) => `${p.x} ${p.y}`).join(" ")}`)
    .join("")}`;

function pointOn([p0, p1, p2, p3], t) {
  const u = 1 - t;
  const at = (k) =>
    u * u * u * p0[k] +
    3 * u * u * t * p1[k] +
    3 * u * t * t * p2[k] +
    t * t * t * p3[k];
  return { x: at("x"), y: at("y") };
}

const middle = (curves) => pointOn(curves[curves.length >> 1], 0.5);

function distance(curves, p) {
  let best = Infinity;
  for (const c of curves) {
    for (let i = 0; i <= 16; i++) {
      const q = pointOn(c, i / 16);
      best = Math.min(best, Math.hypot(q.x - p.x, q.y - p.y));
    }
  }
  return best;
}

function bounds(boxes) {
  const x = Math.min(...boxes.map((b) => b.x)),
    y = Math.min(...boxes.map((b) => b.y));
  return {
    x,
    y,
    w: Math.max(...boxes.map((b) => b.x + b.w)) - x,
    h: Math.max(...boxes.map((b) => b.y + b.h)) - y,
  };
}

/**
 * Color and the branches in columns, each block after what it reads and a generator right before its
 * reader. `side` has the ids of the blocks that the main picture doesn't run through.
 */
function branchColumns(color, branches) {
  const depth = new Map([[BASE, 0]]),
    onBase = new Set([BASE]);
  const refs = (item) => REFS[item.type].map((k) => item[k]).filter(Boolean);
  for (const { item } of branches) {
    depth.set(
      item.id,
      Math.max(-1, ...refs(item).map((r) => depth.get(r))) + 1,
    );
    if (onBase.has(item.input)) onBase.add(item.id);
  }
  for (const { item } of branches) {
    if (item.type !== "source") continue;
    const readers = branches.filter((n) => refs(n.item).includes(item.id));
    if (readers.length)
      depth.set(
        item.id,
        Math.min(...readers.map((n) => depth.get(n.item.id))) - 1,
      );
  }
  const columns = Array.from(
    { length: Math.max(...depth.values()) + 1 },
    () => [],
  );
  columns[0].push(color);
  for (const main of [true, false])
    for (const n of branches)
      if (onBase.has(n.item.id) === main) columns[depth.get(n.item.id)].push(n);
  const side = branches.filter((n) => !onBase.has(n.item.id));
  return { columns, side: new Set(side.map((n) => n.id)) };
}

/** Positions in columns, left to right: inputs, generator, any branches, then the flow stacked as deep as shows it largest. */
export function arrange(nodes, heightOf, room) {
  const start = nodes.findIndex((n) => n.id === "color");
  const branches = nodes.filter(isBranch);
  const { columns: mixing, side } = branches.length
    ? branchColumns(nodes[start], branches)
    : { columns: [] };
  const flow = nodes.slice(
    branches.length ? start + 1 + branches.length : start,
  );
  const stack = (c) => c.reduce((sum, n) => sum + heightOf(n) + GAP_Y, -GAP_Y);
  // The main picture runs in a lane of its own above the other branches, so none of them covers its wires.
  const lane = Math.max(
    0,
    ...mixing.map((c) => stack(c.filter((n) => !side.has(n.id)))),
  );
  const sides = Math.max(
    -GAP_Y,
    ...mixing.map((c) => stack(c.filter((n) => side.has(n.id)))),
  );
  const level = lane + GAP_Y + sides;
  let best = null;
  for (const rows of [...flow.map((_, i) => i + 2).slice(0, -1), 1]) {
    const columns = [nodes.slice(0, start - 1), [nodes[start - 1]], ...mixing];
    for (let i = 0; i < flow.length; i += rows)
      columns.push(flow.slice(i, i + rows));
    const heights = columns.map((c) => (mixing.includes(c) ? level : stack(c)));
    const h = Math.max(...heights);
    const at = {};
    let x = 0;
    columns.forEach((column, i) => {
      const top = Math.round((h - heights[i]) / 2);
      let y = top;
      for (const n of column) {
        if (side?.has(n.id)) y = Math.max(y, top + lane + GAP_Y);
        at[n.id] = { x, y };
        y += heightOf(n) + GAP_Y;
      }
      x += Math.max(...column.map((n) => WIDTH[n.type])) + GAP_X;
    });
    const zoom = Math.min(1, room.w / (x - GAP_X), room.h / h);
    if (!best || zoom > best.zoom + 0.01) best = { at, zoom };
  }
  return best.at;
}

// ---------------------------------------------------------------- canvas ----

// Outside the component, so the arrangement survives switching to the code and back.
const canvas = {
  generator: null,
  pinned: null, // {id: {x, y}} once a block has been moved by hand; null follows arrange()
  known: [], // the blocks of the last render
  renamed: {}, // block ids that were replaced: {old: new}
  heights: {}, // measured
  width: 0,
  height: 0,
  x: 0,
  y: 0,
  zoom: 1,
  mode: "auto", // "auto": the first view, "fit": everything, "free": wherever the user left it
  anchor: null, // the block an "auto" view centers on when everything would be too small
  selected: null,
  glide: false,
};

const heightOf = (n) =>
  canvas.heights[n.id] ||
  (n.type === "generator"
    ? 240
    : isBranch(n) && n.item.type !== "effect"
      ? 340 // a new block keeps the spot it is given, so rather too tall than overlapping
      : 160);

// Applying code and saving give layers and effects new ids. The same kind of block in the same
// place is the same block to the user, so it keeps its position and selection.
function carryOver(nodes) {
  const before = canvas.known;
  const now = nodes.map((n) => ({
    id: n.id,
    kind: n.item?.op || n.item?.type || n.id,
  }));
  now.forEach((n, i) => {
    const old = before[i];
    if (
      !old ||
      old.kind !== n.kind ||
      before.some((o) => o.id === n.id) ||
      now.some((o) => o.id === old.id)
    )
      return;
    canvas.renamed[old.id] = n.id;
    if (canvas.pinned?.[old.id]) canvas.pinned[n.id] ??= canvas.pinned[old.id];
  });
  canvas.known = now;
}

function freeSpot(n, near, taken) {
  const w = WIDTH[n.type],
    h = heightOf(n);
  const right = isBranch(n) && n.item.input; // next to what it reads
  for (let k = 1; k < 9; k++) {
    for (const [dx, dy] of [
      right ? [1, 0] : [0, 1],
      right ? [0, 1] : [1, 0],
      [1, 1],
      [0, -1],
      [-1, 0],
    ]) {
      const x = near.x + dx * k * (w + GAP_X);
      const y =
        near.y +
        (dy > 0
          ? near.h + GAP_Y + (k - 1) * (h + GAP_Y)
          : dy * k * (h + GAP_Y));
      if (
        !taken.some(
          (b) =>
            x < b.x + b.w + 16 &&
            b.x < x + w + 16 &&
            y < b.y + b.h + 16 &&
            b.y < y + h + 16,
        )
      )
        return { x, y };
    }
  }
  return { x: near.x + GRID, y: near.y + GRID };
}

/** Every block's box, and the view with it unless the user has taken it over. */
function layOut(nodes, selected) {
  if (canvas.generator !== S.state.generator) {
    Object.assign(canvas, {
      generator: S.state.generator,
      pinned: null,
      mode: "auto",
      anchor: null,
    });
  }
  carryOver(nodes);
  const room = {
    w: Math.max(1, canvas.width - 2 * PAD.x),
    h: Math.max(1, canvas.height - PAD.top - PAD.bottom),
  };
  const at = canvas.pinned || arrange(nodes, heightOf, room);
  const boxes = {};
  const boxed = (n) => {
    boxes[n.id] = { ...at[n.id], w: WIDTH[n.type], h: heightOf(n) };
  };
  nodes.filter((n) => at[n.id]).forEach(boxed);
  nodes.forEach((n, i) => {
    if (at[n.id]) return;
    at[n.id] = freeSpot(
      n,
      (isBranch(n) && n.item.input && boxes[blockOf(n.item.input)]) ||
        boxes[nodes[i - 1]?.id] ||
        Object.values(boxes)[0],
      Object.values(boxes),
    );
    boxed(n);
  });
  if (canvas.mode !== "free" && canvas.width) {
    const all = bounds(Object.values(boxes));
    let zoom = clamp(Math.min(room.w / all.w, room.h / all.h), MIN_ZOOM, 1),
      target = all;
    if (canvas.mode === "auto" && zoom < READABLE) {
      canvas.anchor ??= boxes[selected] ? selected : "generator";
      target = boxes[canvas.anchor] || all;
      zoom = 0.75;
    }
    canvas.zoom = zoom;
    canvas.x = canvas.width / 2 - (target.x + target.w / 2) * zoom;
    canvas.y = PAD.top + room.h / 2 - (target.y + target.h / 2) * zoom;
  }
  return boxes;
}

function zoomBy(factor, x = canvas.width / 2, y = canvas.height / 2) {
  const zoom = clamp(canvas.zoom * factor, MIN_ZOOM, MAX_ZOOM),
    k = zoom / canvas.zoom;
  Object.assign(canvas, {
    zoom,
    x: x - (x - canvas.x) * k,
    y: y - (y - canvas.y) * k,
    mode: "free",
  });
}

/** Pan just enough to bring a block into view. Whether anything moved. */
function reveal(box) {
  if (!box || !canvas.width) return false;
  const shift = (start, size, lo, hi) =>
    start < lo || size > hi - lo ? lo - start : Math.min(0, hi - start - size);
  const { zoom } = canvas;
  const dx = shift(
    canvas.x + box.x * zoom,
    box.w * zoom,
    12,
    canvas.width - 12,
  );
  const dy = shift(
    canvas.y + box.y * zoom,
    box.h * zoom,
    12,
    canvas.height - 12,
  );
  if (Math.abs(dx) < 1 && Math.abs(dy) < 1) return false;
  Object.assign(canvas, {
    x: canvas.x + dx,
    y: canvas.y + dy,
    mode: "free",
    glide: true,
  });
  return true;
}

// ---------------------------------------------------------------- block contents ----

const COLOR_PARAM =
  /^(coloring|density|gamma|exposure|saturation|interior|cyclic)$|palette|color|hue/;
const STUDIO_PARAM =
  /^(formula|equation|coefficients|julia_mode|bailout|degree)$/;
const isNumber = (spec) => spec.kind === "int" || spec.kind === "float";

/** The block that shows a generator setting. */
export function homeOf(p) {
  if (COLOR_PARAM.test(p.name)) return "color";
  return p.name === "max_iter" || p.kind === "choice" || p.kind === "string"
    ? "generator"
    : "parameters";
}

/** `{source, julia, bailout}` of the escape-time formula in use; empty when the catalog has no equation for it. */
export function equationOf({ generator, params } = S.state) {
  if (generator !== "escape_time") return {};
  if (params.equation)
    return {
      source: params.equation,
      julia: params.julia_mode,
      bailout: params.bailout,
    };
  return S.catalog.formula_templates?.[params.formula] || {};
}

const namesIn = (source) => source.match(/[A-Za-z_]\w*/g) || [];

function inUse(p, look) {
  const { generator, params } = look;
  if (generator !== "escape_time") return true;
  if (STUDIO_PARAM.test(p.name)) return false;
  if (p.name === "density") return params.coloring === "smooth";
  const { source, julia } = equationOf(look);
  if (!source || (p.name !== "c" && p.name !== "k")) return true;
  return namesIn(source).includes(p.name) && (p.name !== "c" || !!julia); // otherwise c is the pixel
}

export const paramsFor = (home, look = S.state) =>
  (genSpec(look)?.params || []).filter(
    (p) => p.name !== "palette" && homeOf(p) === home && inUse(p, look),
  );

/** The sliders of the Parameters block, and how many settings it leaves to the inspector. */
export function parameterRows() {
  const { generator, params } = S.state;
  const rows = [];
  const add = (param, label, spec, value, set) =>
    rows.push({ param, spec: { kind: "float", ...spec, label }, value, set });
  if (generator === "escape_time" && params.equation) {
    for (const name of analyzeEquation(params.equation)) {
      const value = params.coefficients?.[name] ?? 0;
      const range = rangeOf(name);
      add(
        "coefficients",
        name,
        { range: widen(range || [-2, 2], value, !!range) },
        value,
        (v) =>
          setPath(
            "params.coefficients",
            { ...S.state.params.coefficients, [name]: clamp(v, -1e6, 1e6) },
            `coefficients.${name}`,
          ),
      );
    }
  }
  const info = S.catalog.coefficients?.[generator];
  const defaults = info?.defaults[params[info.via]] || {};
  for (const k of Object.keys(defaults).sort()) {
    const mag = Math.max(1, 3 * Math.abs(defaults[k]));
    add(
      "coeffs",
      k,
      { range: [-mag, mag] },
      params.coeffs?.[k] ?? defaults[k],
      (v) =>
        setPath(
          "params.coeffs",
          { ...(S.state.params.coeffs || {}), [k]: v },
          `coeffs.${k}`,
        ),
    );
  }
  const limit = Math.max(4, rows.length);
  const own = paramsFor("parameters");
  for (const p of own.filter((q) => !q.advanced)) {
    const path = `params.${p.name}`,
      value = params[p.name];
    if (isNumber(p)) add(p.name, p.label, p, value, (v) => setPath(path, v));
    else if (p.kind === "complex" && Array.isArray(value)) {
      add(p.name, `${p.name} real`, {}, value[0], (v) =>
        setPath(path, [v, S.state.params[p.name][1]]),
      );
      add(p.name, `${p.name} imag`, {}, value[1], (v) =>
        setPath(path, [S.state.params[p.name][0], v]),
      );
    }
  }
  const shown = rows.slice(0, limit);
  return {
    rows: shown,
    more: own.filter((p) => !shown.some((r) => r.param === p.name)).length,
  };
}

function describe(v) {
  if (v == null || v === "") return "None";
  if (typeof v === "number") return fmtNum(v);
  if (typeof v !== "object") return String(v);
  if (Array.isArray(v) && v.length < 4 && v.every((x) => typeof x === "number"))
    return v.map((x) => fmtNum(x, 3)).join(", ");
  return `${Object.keys(v).length} values`;
}

function Fact({ label, children, title = null }) {
  return html`<div class="graph-fact">
    <span>${label}</span
    ><span class="graph-value" title=${title}>${children}</span>
  </div>`;
}

/** A catalog setting, small enough for a block. Kinds that need more room are summed up instead. */
function Inline({ spec, value, onChange, log = false }) {
  const { label, kind } = spec;
  const v = value ?? spec.neutral ?? spec.default;
  // Without a range, widen only when a typed value needs it; following the value moves the thumb mid-drag.
  const reach = useRef(2);
  if (isNumber(spec)) {
    if (Math.abs(v) > reach.current) reach.current = 2 * Math.abs(v);
    const [min, max, step] = spec.range || [-reach.current, reach.current];
    return html`<div
      class=${`graph-field${label.length < 3 ? " short" : ""}`}
      role="group"
      aria-label=${label}
    >
      <span class="graph-label">${label}</span>
      <${Slider}
        value=${v ?? 0}
        min=${min}
        max=${max}
        step=${step}
        int=${kind === "int"}
        log=${log}
        onInput=${onChange}
      />
    </div>`;
  }
  let control = null;
  if (kind === "choice")
    control = html`<${Select}
      title=${label}
      value=${v}
      options=${(spec.choices || []).filter(Boolean)}
      onChange=${onChange}
    />`;
  else if (kind === "bool")
    control = html`<${Toggle} value=${v} onChange=${onChange} />`;
  else if (kind === "string")
    control = html`<${TextInput}
      value=${v}
      live=${spec.live}
      onCommit=${onChange}
    />`;
  else if (kind === "color" && v != null)
    control = html`<${ColorInput} value=${v} onChange=${onChange} />`;
  else if (kind === "palette" && v != null)
    control = html`<${PalettePick}
      label=${label}
      value=${v}
      onChange=${onChange}
    />`;
  if (!control) return html`<${Fact} label=${label}>${describe(v)}</${Fact}>`;
  return html`<div class="graph-field wrap" role="group" aria-label=${label}>
    <span class="graph-label">${label}</span>${control}
  </div>`;
}

function PalettePick({ label, value, onChange }) {
  const names = S.catalog.palettes.map((p) => p.name);
  const reversed =
    typeof value === "string" &&
    !names.includes(value) &&
    value.endsWith("_r") &&
    names.includes(value.slice(0, -2));
  const name = reversed
    ? value.slice(0, -2)
    : names.includes(value)
      ? value
      : "";
  const options = names.map((n) => ({
    value: n,
    label: `${pretty(n)}${reversed && n === name ? ", reversed" : ""}`,
  }));
  return html`<div class="graph-palette">
    <${PaletteSwatch} value=${value} />
    <${Select}
      title=${label}
      value=${name}
      options=${name ? options : [{ value: "", label: value == null ? "None" : "Custom colors" }, ...options]}
      onChange=${(v) => {
        if (v) onChange(reversed ? `${v}_r` : v);
      }}
    />
  </div>`;
}

const generatorParam = (p) =>
  html`<${Inline}
    key=${p.name}
    spec=${p}
    value=${S.state.params[p.name]}
    onChange=${(v) => {
      if (S.catalog.coefficients?.[S.state.generator]?.via === p.name)
        S.state.params.coeffs = null; // each map has its own
      setPath(`params.${p.name}`, v);
    }}
  />`;

function FrameBody() {
  const v = S.state.view;
  return html`
    <${Fact} label="Center">${v.center.map((x) => fmtNum(x)).join(", ")}</${Fact}>
    <${Inline} spec=${{ label: "Half width", kind: "float", range: [1e-13, 10] }} log=${true} value=${v.half_width}
      onChange=${(x) => setPath("view.half_width", Math.max(1e-14, x))} />
    <${Inline} spec=${{ label: "Rotation", kind: "float", range: [-180, 180, 0.5] }} value=${v.rotation || 0}
      onChange=${(x) => setPath("view.rotation", x)} />`;
}

function ParametersBody() {
  const { rows, more } = parameterRows();
  if (!rows.length && !more) {
    const hint = equationOf().source
      ? "Add a letter to the equation to create a slider."
      : "No independent parameters.";
    return html`<div class="graph-more">${hint}</div>`;
  }
  return html`${rows.map((r) => html`<${Inline} key=${r.spec.label} spec=${r.spec} value=${r.value} onChange=${r.set} />`)}
  ${more ? html`<div class="graph-more">${rows.length ? `${more} more` : more} setting${more > 1 ? "s" : ""} in the inspector</div>` : null}`;
}

function Equation({ source }) {
  const sliders = S.state.params.equation
    ? S.state.params.coefficients || {}
    : {};
  return html`<div class="graph-label">Next z</div>
    <code class="graph-equation"
      >${source.split(/([A-Za-z_]\w*)/).map((t) => (Object.hasOwn(sliders, t) ? html`<b>${t}</b>` : t))}</code
    >`;
}

function GeneratorBody({ onChange }) {
  const { generator, params } = S.state;
  const { source, julia, bailout } = equationOf();
  const formula =
    generator === "escape_time" &&
    !params.equation &&
    genSpec()?.params.find((p) => p.name === "formula");
  return html` <button
      type="button"
      class="btn graph-pick"
      aria-haspopup="dialog"
      title="Change the generator"
      onClick=${onChange}
    >
      <span>${pretty(generator)}</span
      ><${Icon} name="chevron-down" size=${14} />
    </button>
    ${formula ? generatorParam(formula) : null}
    ${
      source
        ? html`<${Equation} source=${source} />
      <div class="graph-rule"></div>
      <${Fact} label="Start">${julia ? "Julia set" : "Parameter plane"}</${Fact}>
      <${Fact} label="Escape radius">${fmtNum(bailout)}</${Fact}>`
        : null
    }
    ${paramsFor("generator")
      .filter((p) => !p.advanced)
      .slice(0, 4)
      .map(generatorParam)}`;
}

function ColorBody() {
  const st = S.state;
  const tones = S.catalog.tone_ops.filter(
    (op) => !deepEq(st.tone?.[op.name] ?? op.neutral, op.neutral),
  );
  const own = genSpec()?.params.some((p) => p.name === "palette");
  return html` ${
    own
      ? html`<${PalettePick}
          label="Colors"
          value=${st.palette}
          onChange=${setPalette}
        />`
      : html`<div class="graph-more">This generator picks its own colors</div>`
  }
  ${paramsFor("color")
    .filter((p) => !p.advanced && p.kind !== "json")
    .slice(0, 3)
    .map(generatorParam)}
  ${tones.map((op) => html`<${Fact} key=${op.name} label=${op.label}>${op.kind === "bool" ? "On" : fmtNum(st.tone[op.name])}</${Fact}>`)}`;
}

function EffectBody({ node }) {
  const { id } = node.item;
  const [item, set] = isBranch(node)
    ? [node.item.effect, setNodeEffect]
    : [node.item, setEffect];
  const params = effectSpec(item.op)?.params;
  if (!params)
    return html`<div class="graph-more">This effect isn’t installed</div>`;
  return html`${params
    .slice(0, 3)
    .map(
      (p) =>
        html`<${Inline}
          key=${p.name}
          value=${item[p.name]}
          spec=${p.kind === "bool" && params.length === 1 ? { ...p, label: "On" } : p}
          onChange=${(v) => set(id, p.name, v)}
        />`,
    )}
  ${item.mix < 1 ? html`<${Fact} label="Strength">${Math.round(item.mix * 100)}%</${Fact}>` : null}`;
}

function SourceBody({ node: { item } }) {
  const spec = S.catalog.generators[item.generator];
  if (!spec)
    return html`<div class="graph-more">This generator isn’t installed</div>`;
  const palette = spec.params.find((p) => p.name === "palette");
  const defaults = Object.fromEntries(
    spec.params.map((p) => [p.name, p.default]),
  );
  const look = {
    generator: item.generator,
    params: { ...defaults, ...item.params },
  };
  const set = (name, v) => {
    const params = { ...item.params, [name]: v };
    if (S.catalog.coefficients?.[item.generator]?.via === name)
      delete params.coeffs; // each map has its own
    updateNode(item.id, { params }, `params.${name}`);
  };
  return html`<${Fact} label="Generator">${pretty(item.generator)}</${Fact}>
    ${
      palette
        ? html`<${PalettePick}
            label="Colors"
            value=${item.palette ?? palette.default}
            onChange=${(v) => updateNode(item.id, { palette: v })}
          />`
        : null
    }
    ${["generator", "parameters", "color"]
      .flatMap((home) => paramsFor(home, look))
      .filter((p) => !p.advanced && (isNumber(p) || p.kind === "choice"))
      .slice(0, 3)
      .map(
        (p) =>
          html`<${Inline}
            key=${p.name}
            spec=${p}
            value=${look.params[p.name]}
            onChange=${(v) => set(p.name, v)}
          />`,
      )}`;
}

function BlendBody({ node: { item } }) {
  const { nodes } = pipelineOf();
  const title = (ref) =>
    ref === BASE ? "Color" : branchTitle(nodes.find((n) => n.id === ref));
  return html`${REFS.blend.map(
      (key) =>
        html`<div class="graph-read" key=${key}>
          <span class="graph-label">${READS[key]}</span>
          <span class=${item[key] ? "" : "muted"}
            >${item[key] ? title(item[key]) : "None"}</span
          >
        </div>`,
    )}
    <${Inline}
      spec=${{ label: "Mode", kind: "choice", choices: S.catalog.blend_modes.map((m) => ({ value: m, label: pretty(m) })) }}
      value=${item.mode ?? "screen"}
      onChange=${(mode) => updateNode(item.id, { mode })}
    />
    <${Inline}
      spec=${{ label: "Mix", kind: "float", range: [0, 1, 0.01] }}
      value=${item.mix ?? 0.5}
      onChange=${(v) => updateNode(item.id, { mix: clamp(v, 0, 1) })}
    />`;
}

const BRANCH_BODY = {
  source: SourceBody,
  effect: EffectBody,
  blend: BlendBody,
};

const BranchBody = ({ node }) =>
  html`<${BRANCH_BODY[node.item.type]} node=${node} />`;

const FILLS = {
  self: "Dimmed look",
  fractal: "Dimmed look",
  transparent: "Transparent",
  none: "Transparent",
  alpha: "Transparent",
  image: "Picture",
};
const fillName = (v) => {
  const [kind, name] = String(v).split(":");
  return name
    ? pretty(name)
    : FILLS[kind.toLowerCase()] || `#${kind.replace("#", "")}`;
};

function LayerBody({ node: { item } }) {
  const type = layerTypeSpec(item.type);
  if (!type)
    return html`<div class="graph-more">This layer type isn’t installed</div>`;
  const content = type.keys.find((k) => !type.common.includes(k.name));
  const shown = S.state.layers.filter((l) => l.enabled !== false);
  // Cut-outs replace the picture underneath with the background, starting at the bottom layer.
  const behind = shown[0] === item && shown.some(isCutout);
  const control = (k) =>
    html`<${Inline}
      key=${k.name}
      spec=${{ ...k, live: k.name === "text" }}
      value=${layerValue(item, k.name)}
      onChange=${(v) => setLayer(item.id, k.name, v)}
    />`;
  return html`
    ${
      content?.kind === "path"
        ? html`<${Fact} label=${content.label} title=${item[content.name]}>${describe(item[content.name]).split("/").pop()}</${Fact}>`
        : content && control(content)
    }
    <${Fact} label="Fill">${isCutout(item) ? "Cut-out" : fillName(layerValue(item, "fill"))}</${Fact}>
    ${behind ? html`<${Fact} label="Behind">${fillName(S.state.background.fill ?? "000000")}</${Fact}>` : null}
    ${type.keys.filter((k) => k.name === "size" || k.name === "opacity").map(control)}`;
}

function OutputBody() {
  const v = S.view,
    { width, height } = S.state;
  const size = currentAspect()?.size || [width, height];
  const slow = v.busy && performance.now() - v.started > 400;
  return html` <div
      class=${`graph-shot${v.transparent ? " transparent" : ""}${height > width ? " tall" : ""}`}
      style=${{ aspectRatio: `${width} / ${height}` }}
    >
      ${v.img ? html`<img src=${v.img} alt="The finished picture" draggable="false" />` : html`<span class="spinner"></span>`}
    </div>
    <div
      class=${`graph-more${v.error ? " bad" : ""}`}
      title=${v.error?.message}
    >
      ${v.error ? "This didn’t render" : slow ? `Rendering${v.pct != null ? ` ${Math.round(v.pct * 100)}%` : "…"}` : size.join(" × ")}
    </div>`;
}

const BODY = {
  frame: FrameBody,
  parameters: ParametersBody,
  generator: GeneratorBody,
  color: ColorBody,
  pipeline: BranchBody,
  layer: LayerBody,
  effect: EffectBody,
  output: OutputBody,
};

// ---------------------------------------------------------------- popups ----

/** A floating panel beside `at` ({left, top, bottom, opener}). Closes on Escape or a press elsewhere. */
function Popup({
  at,
  width,
  height,
  className = "",
  onClose,
  onKeyDown,
  children,
  ...rest
}) {
  const ref = useRef(null);
  useEffect(() => {
    const away = (e) => {
      if (!ref.current?.contains(e.target) && !at.opener?.contains(e.target))
        onClose();
    };
    window.addEventListener("pointerdown", away, true);
    return () => window.removeEventListener("pointerdown", away, true);
  }, [at]);
  const below = window.innerHeight - at.bottom - 12,
    above = at.top - 12;
  const up = below < Math.min(height, 260) && above > below;
  return html`<div
    ref=${ref}
    class=${`menu-pop graph-pop ${className}`}
    tabindex="-1"
    ...${rest}
    style=${{
      width,
      left: clamp(at.left, 8, Math.max(8, window.innerWidth - width - 8)),
      right: "auto",
      top: up ? "auto" : at.bottom + 4,
      bottom: up ? window.innerHeight - at.top + 4 : "auto",
      maxHeight: Math.min(height, up ? above : below),
    }}
    onfocusout=${(e) => {
      const to = e.relatedTarget;
      if (to && !ref.current?.contains(to) && !at.opener?.contains(to))
        onClose();
    }}
    onKeyDown=${(e) => {
      if (e.metaKey || e.ctrlKey) return;
      e.stopPropagation(); // the page's shortcuts are not for a menu that is open
      if (e.key === "Escape") onClose(true);
      else onKeyDown?.(e);
    }}
  >
    ${children}
  </div>`;
}

function ActionMenu({ at, label, actions, onClose }) {
  const ref = useRef(null);
  const items = () => [
    ...ref.current.querySelectorAll("button:not(:disabled)"),
  ];
  useLayoutEffect(() => items()[0]?.focus({ preventScroll: true }), []);
  return html`<${Popup} at=${at} width=${208} height=${320} onClose=${onClose} role="menu" aria-label=${label} onKeyDown=${(
    e,
  ) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (e.key === "Tab") onClose(true);
    if (!step) return;
    e.preventDefault();
    const list = items();
    list[
      (list.indexOf(document.activeElement) + step + list.length) % list.length
    ].focus();
  }}><div ref=${ref}>
    ${actions.map(
      (a) =>
        html`<button
          type="button"
          role="menuitem"
          key=${a.label}
          class="dd-item"
          disabled=${a.disabled}
          onClick=${a.run}
        >
          ${a.label}
        </button>`,
    )}
  </div></${Popup}>`;
}

const CATEGORY = {
  color: "Color effects",
  light: "Light effects",
  texture: "Texture effects",
  transform: "Transform effects",
};

/** Every layer and effect in the registry. `file` names the key that needs an uploaded picture first. */
export function blockOptions() {
  const effects = {};
  for (const e of S.catalog.effects) (effects[e.category] ||= []).push(e);
  return [
    ...S.catalog.layer_types.map((t) => ({
      list: "layers",
      name: t.name,
      label: t.label,
      doc: t.doc,
      group: "Layers",
      file: t.keys.find((k) => k.kind === "path")?.name,
    })),
    ...Object.entries(effects).flatMap(([category, list]) =>
      list.map((e) => ({
        list: "post",
        name: e.name,
        label: e.label,
        doc: e.doc,
        group: CATEGORY[category] || pretty(category),
      })),
    ),
  ];
}

/** Offered with the blocks: a second generator and the blend that mixes it in (see addLook). */
const LOOK = {
  list: "look",
  name: "look",
  label: "Blend another look",
  doc: "Mixes in a second look from the gallery, with settings of its own.",
  group: "Looks",
};

function generatorOptions() {
  return Object.entries(S.catalog.generators)
    .map(([name, g]) => ({
      name,
      label: pretty(name),
      doc: g.description,
      group: pretty(g.category),
    }))
    .sort(
      (a, b) =>
        a.group.localeCompare(b.group) || a.label.localeCompare(b.label),
    );
}

/** Options that contain every word of `query`, with matches in the name first. */
export function search(options, query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const named = (o) =>
    words.every((w) => `${o.label} ${o.name}`.toLowerCase().includes(w));
  const found = options.filter((o) =>
    words.every((w) =>
      `${o.label} ${o.name} ${o.group} ${o.doc}`.toLowerCase().includes(w),
    ),
  );
  return words.length
    ? [...found.filter(named), ...found.filter((o) => !named(o))]
    : found;
}

function Chooser({
  at,
  title,
  warning,
  options,
  note,
  current,
  onPick,
  onClose,
  children,
}) {
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const input = useRef(null),
    list = useRef(null);
  const found = search(options, query);
  const on = Math.min(cursor, found.length - 1);
  useLayoutEffect(() => {
    // On a phone, focusing the field would cover the list with the keyboard.
    if (!window.matchMedia("(pointer: coarse)").matches)
      input.current.focus({ preventScroll: true });
  }, []);
  useLayoutEffect(
    () =>
      list.current
        .querySelector("[aria-selected=true]")
        ?.scrollIntoView({ block: "nearest" }),
    [on, query],
  );
  return html`<${Popup} at=${at} width=${Math.min(320, window.innerWidth - 16)} height=${440} className="graph-chooser" onClose=${onClose}
    role="dialog" aria-label=${title} onKeyDown=${(e) => {
      const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (step && found.length)
        setCursor((on + step + found.length) % found.length);
      else if (e.key === "Enter" && e.target === input.current && found[on])
        onPick(found[on]);
      else return;
      e.preventDefault();
    }}>
    <div class="graph-chooser-head">
      <div class="graph-chooser-title">${title}</div>
      ${warning ? html`<p class="note warn">${warning}</p>` : null}
      <input ref=${input} type="search" placeholder="Search" aria-label=${title} role="combobox" aria-expanded="true" autocomplete="off"
        aria-controls="graph-options" aria-activedescendant=${found.length ? `graph-option-${on}` : null} value=${query}
        onInput=${(e) => {
          setQuery(e.currentTarget.value);
          setCursor(0);
        }} />
    </div>
    <div ref=${list} id="graph-options" class="graph-options" role="listbox" aria-label=${title}>
      ${found.map(
        (o, i) =>
          html` ${!query.trim() && o.group !== found[i - 1]?.group ? html`<div class="dd-group" role="presentation">${o.group}</div>` : null}
            <button
              type="button"
              role="option"
              tabindex="-1"
              id=${`graph-option-${i}`}
              aria-selected=${i === on ? "true" : "false"}
              class=${`dd-item${i === on ? " on" : ""}`}
              onPointerMove=${() => {
                if (i !== on) setCursor(i);
              }}
              onClick=${() => onPick(o)}
            >
              <span
                >${o.label}${o.name === current ? html` <span class="chip">in use</span>` : null}</span
              >
              <span class="muted small">${o.doc}</span>
            </button>`,
      )}
      ${found.length ? null : html`<div class="graph-more empty">Nothing matches “${query}”</div>`}
    </div>
    ${note || children ? html`<div class="graph-chooser-foot">${note ? html`<span class="muted small">${note}</span>` : null}${children}</div>` : null}
  </${Popup}>`;
}

// ---------------------------------------------------------------- editor ----

const CONTROLS = "input, select, textarea, label, button:not(.graph-title)";
const NO_MASK = "Drag this onto a block to use its picture as a mask";
const ARROWS = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

/** `selected` and `onSelect` use block ids: frame, parameters, generator, color, output, pipe:<id>, fx:<id> or layer:<id>. */
export function GraphEditor(props) {
  useStore();
  return S.catalog && S.state ? html`<${Editor} ...${props} />` : null;
}

function Editor({ active, selected, onSelect }) {
  const [, bump] = useState(0);
  const [pop, setPop] = useState(null); // {type: "menu" | "add" | "generator", at, id, after, only, branch}
  const [said, say] = useState("");
  const view = useRef(null),
    file = useRef(null),
    upload = useRef(null);
  const els = useRef(new Map()),
    fingers = useRef(new Map());
  const gesture = useRef(null); // {type: "pan" | "pinch" | "node" | "link", moved, …}
  const dragged = useRef(false),
    pending = useRef(null);
  const redraw = () => bump((n) => n + 1);

  const graph = buildGraph();
  const nodeOf = (id) => graph.nodes.find((n) => n.id === id);
  const boxes = layOut(graph.nodes, selected);
  const g = gesture.current;
  if (g?.type === "node" && boxes[g.id])
    Object.assign(boxes[g.id], { x: g.x, y: g.y });
  const lines = graph.wires.map((w) => ({
    ...w,
    key: `${w.from}>${w.to}>${w.port}`,
    off: nodeOf(w.from).off || nodeOf(w.to).off || nodeOf(w.to).idle,
    curves: route(
      portOf(boxes[w.from], "out"),
      portOf(boxes[w.to], "in", inputsOf(nodeOf(w.to))[w.port]),
      boxes[w.from],
      boxes[w.to],
      w.fill ? 10 : 0,
    ),
  }));

  useLayoutEffect(() => {
    const { clientWidth: width, clientHeight: height } = view.current;
    let changed = false;
    // A hidden pane measures 0. Keeping the last size keeps the view as it was.
    if (
      width &&
      height &&
      (width !== canvas.width || height !== canvas.height)
    ) {
      Object.assign(canvas, { width, height });
      changed = true;
    }
    for (const [id, el] of els.current) {
      if (!el.offsetHeight || el.offsetHeight === canvas.heights[id]) continue;
      canvas.heights[id] = el.offsetHeight;
      changed = true;
    }
    if (changed) {
      redraw();
      return;
    }
    const next = pending.current;
    if (!next || !active) return;
    pending.current = null;
    if (next.focus)
      els.current
        .get(next.id)
        ?.querySelector(next.focus)
        ?.focus({ preventScroll: true });
    if (reveal(boxes[next.id])) redraw();
  });
  useEffect(() => {
    const observer = new ResizeObserver(redraw);
    observer.observe(view.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!active) {
      cancel();
      setPop(null);
    }
  }, [active]);
  useEffect(() => {
    if (!active || selected === canvas.selected) return;
    canvas.selected = selected;
    pending.current ??= { id: selected };
    redraw();
  }, [active, selected]);
  // Undo or an edit elsewhere can take away the selected block, and some looks have no frame.
  useEffect(() => {
    if (active && selected && !nodeOf(selected)) {
      const renamed = canvas.renamed[selected];
      onSelect(nodeOf(renamed) ? renamed : "generator");
    }
  });
  useEffect(() => {
    if (!g) return undefined;
    const key = (e) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      e.preventDefault();
      cancel();
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [!g]);

  // ---- edits

  const goTo = (id, focus = ".graph-title") => {
    pending.current = { id, focus };
    redraw();
  };
  const choose = (id) => {
    if (id !== selected) onSelect(id);
  };
  const close = (refocus = false) => {
    if (refocus && pop?.at.opener?.isConnected)
      pop.at.opener.focus({ preventScroll: true });
    setPop(null);
  };
  /** The place on a wire. Between branch blocks, only that one connection changes. */
  const spotOn = (w) => ({
    after: w.from,
    only: w.input && { id: refOf(w.to), key: w.input },
  });
  const open = (type, at, more = {}) =>
    setPop(
      at.opener && pop?.at.opener === at.opener && pop.type === type
        ? null
        : { type, at, ...more },
    );
  const beside = (el) => {
    const { left, top, bottom } = el.getBoundingClientRect();
    return { left, top, bottom, opener: el };
  };
  const added = (id, label) => {
    onSelect(id);
    goTo(id);
    say(`${label} added`);
  };
  const place = (option, after, init) =>
    added(insertBlock(option, after, init), option.label);
  /** Branch edits are checked before they are made, and refuse with an Error. */
  const attempt = (change) => {
    try {
      change();
    } catch (e) {
      showError(e);
    }
  };
  /** `at` is where the blend goes ({input, only}); without it, it takes over from the output. */
  const blendLook = (at) => {
    const full = lookLimit();
    if (full) {
      toast(full);
      return;
    }
    pickLook("Blend with which look?", async (name) => {
      try {
        const id = await addLook(name, at);
        if (id) added(blockOf(id), "Blend");
      } catch (e) {
        showError(e, `Could not blend ${name}: `);
      }
    });
  };
  const pick = (option) => {
    const at = inBranch && { input: refOf(pop.after), only: pop.only };
    const after =
      pop.after ??
      (graph.flow.some((n) => n.id === selected) ? selected : null);
    close();
    if (option.list === "look") blendLook(at || null);
    else if (at)
      attempt(() =>
        added(
          blockOf(addEffectNode(at.input, option.name, at.only)),
          option.label,
        ),
      );
    else if (option.file) {
      // it can't render without its picture, so ask for that first
      upload.current = { option, after };
      file.current.click();
    } else place(option, after);
  };
  const uploaded = async (e) => {
    const [picture] = e.currentTarget.files;
    const { option, after } = upload.current;
    e.currentTarget.value = ""; // choosing the same file again is still a change
    if (!picture) return;
    try {
      const { path } = await apiUpload(picture);
      place(option, after, { [option.file]: path });
    } catch (err) {
      showError(err, "Upload failed: ");
    }
  };
  const pickGenerator = ({ name, label }) => {
    close();
    loadGenerator(name);
    onSelect("generator");
    goTo("generator");
    toast(`Started fresh with ${label}. Undo brings the last look back.`);
  };
  const move = (node, index) => {
    reorder(node, index);
    say(`${node.title} moved`);
  };
  const useOutput = (ref) => {
    setOutput(ref);
    say(`${nodeOf(blockOf(ref)).title} is the output now`);
  };
  /** Do what `connect` found a new wire to mean. */
  const rewire = ({ node, index, input, output }) => {
    if (node) move(node, index);
    else if (output) attempt(() => useOutput(output));
    else if (input)
      attempt(() => {
        updateNode(input.id, { [input.key]: input.ref });
        say(`${nodeOf(blockOf(input.ref)).title} connected`);
      });
  };
  const remove = (node) => {
    let before;
    if (isBranch(node)) before = blockOf(removeNode(node.item.id));
    else {
      before = graph.flow[graph.flow.indexOf(node) - 1].id;
      (node.list === "post" ? removeEffect : removeLayer)(node.item.id);
    }
    if (selected === node.id) onSelect(before);
    goTo(before);
    say(`${node.title} removed`);
  };
  const actionsFor = (node) => {
    const { id, item, list, off } = node;
    const act = (label, run, disabled = false) => ({
      label,
      disabled,
      run: () => {
        close();
        goTo(id, ".graph-menu");
        run();
      },
    });
    const addAfter = act("Add a block after…", () => {
      pending.current = null;
      setPop({ type: "add", at: pop.at, after: id });
    });
    if (id === "frame") return [act("Reset framing", resetView)];
    if (isPicture(node)) {
      const kind = item?.type;
      return [
        kind === "effect" &&
          act(off ? "Turn on" : "Bypass", () => {
            setNodeEffect(item.id, "enabled", off);
            say(`${node.title} ${off ? "on" : "bypassed"}`);
          }),
        node === graph.flow[0]
          ? addAfter
          : act("Use as output", () => attempt(() => useOutput(refOf(id)))),
        graph.nodes.some(isBranch) &&
          act("Add to this branch…", () => {
            pending.current = null;
            setPop({ type: "add", at: pop.at, after: id, branch: true });
          }),
        kind === "blend" &&
          item.mask &&
          act("Remove the mask", () => updateNode(item.id, { mask: null })),
        kind && act("Remove", () => remove(node)),
      ].filter(Boolean);
    }
    if (!list) return [];
    const fx = list === "post",
      all = S.state[list],
      i = all.indexOf(item);
    return [
      act(off ? "Turn on" : "Bypass", () => {
        if (fx) setEffect(item.id, "enabled", off);
        else setLayer(item.id, "enabled", off ? null : false);
        say(`${node.title} ${off ? "on" : "bypassed"}`);
      }),
      act(
        "Move earlier",
        () => {
          (fx ? moveEffect : moveLayer)(item.id, -1);
          say(`${node.title} moved earlier`);
        },
        i === 0,
      ),
      act(
        "Move later",
        () => {
          (fx ? moveEffect : moveLayer)(item.id, 1);
          say(`${node.title} moved later`);
        },
        i === all.length - 1,
      ),
      addAfter,
      act("Duplicate", () => {
        (fx ? duplicateEffect : duplicateLayer)(item.id);
        const copy = `${fx ? "fx" : "layer"}:${S.state[list][i + 1].id}`;
        onSelect(copy);
        goTo(copy);
      }),
      act("Remove", () => remove(node)),
    ];
  };
  const pin = (id, x, y) => {
    canvas.pinned = Object.fromEntries(
      graph.nodes.map((n) => [n.id, { x: boxes[n.id].x, y: boxes[n.id].y }]),
    );
    canvas.pinned[id] = { x, y };
    canvas.mode = "free"; // fitting again would move everything under the pointer
  };
  const onTitleKey = (e, node) => {
    const arrow = ARROWS[e.key];
    if (e.altKey && arrow) {
      const box = boxes[node.id];
      pin(node.id, box.x + arrow[0] * GRID, box.y + arrow[1] * GRID);
      pending.current = { id: node.id };
      redraw();
    } else if (
      (e.key === "Delete" || e.key === "Backspace") &&
      (node.list || isBranch(node))
    )
      remove(node);
    else return;
    e.preventDefault();
    e.stopPropagation(); // the page would delete the selected layer as well
  };

  // ---- gestures

  const local = (e) => {
    const r = view.current.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const world = (p) => ({
    x: (p.x - canvas.x) / canvas.zoom,
    y: (p.y - canvas.y) / canvas.zoom,
  });
  const contact = () => {
    const [a, b] = fingers.current.values();
    return {
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
      span: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
    };
  };
  const panFrom = (p) => ({
    type: "pan",
    start: p,
    x: p.x - canvas.x,
    y: p.y - canvas.y,
  });
  function cancel() {
    fingers.current.clear();
    if (!gesture.current) return;
    gesture.current = null;
    redraw();
  }

  const onPointerDown = (e) => {
    dragged.current = false;
    if (e.button > 1 || e.target.closest(CONTROLS)) return;
    const p = local(e);
    fingers.current.set(e.pointerId, p);
    canvas.glide = false;
    if (fingers.current.size > 1) {
      gesture.current = { type: "pinch" };
      view.current.setPointerCapture(e.pointerId);
      redraw();
      return;
    }
    const id = e.target.closest("[data-node]")?.dataset.node;
    const port = e.target.closest("[data-port]");
    // A finger moves a block by its title only, so a graph that fills a phone can still be panned.
    const grabs =
      boxes[id] &&
      e.button === 0 &&
      (e.pointerType !== "touch" || e.target.closest(".graph-head"));
    const at = world(p);
    if (port && e.button === 0)
      gesture.current = {
        type: "link",
        start: p,
        id,
        end: port.dataset.port,
        port:
          port.dataset.port === "in"
            ? portAt(nodeOf(id), at.y - boxes[id].y)
            : 0,
        ...at,
      };
    else if (grabs)
      gesture.current = {
        type: "node",
        start: p,
        id,
        x: boxes[id].x,
        y: boxes[id].y,
        dx: at.x - boxes[id].x,
        dy: at.y - boxes[id].y,
      };
    else gesture.current = panFrom(p);
    redraw();
  };

  /** Where a block dropped off a held wire goes. Nothing feeds a mask that isn't set. */
  const readBy = (d) => {
    if (d.end === "out") return { after: d.id };
    const w = graph.wires.find(
      (x) => x.open && x.to === d.id && x.port === d.port,
    );
    return w && spotOn(w);
  };

  const onPointerMove = (e) => {
    const d = gesture.current;
    if (!d || !fingers.current.has(e.pointerId)) return;
    if (e.pointerType === "mouse" && !e.buttons) {
      cancel();
      return;
    } // released outside before it became a drag
    const p = local(e);
    if (d.type === "pinch") {
      const was = contact();
      fingers.current.set(e.pointerId, p);
      const now = contact();
      zoomBy(now.span / was.span, was.x, was.y);
      canvas.x += now.x - was.x;
      canvas.y += now.y - was.y;
      redraw();
      return;
    }
    fingers.current.set(e.pointerId, p);
    if (!d.moved) {
      if (Math.hypot(p.x - d.start.x, p.y - d.start.y) < 4) return;
      d.moved = dragged.current = true;
      view.current.setPointerCapture(e.pointerId); // not before: a captured press never clicks its button
    }
    const at = world(p);
    if (d.type === "pan")
      Object.assign(canvas, { x: p.x - d.x, y: p.y - d.y, mode: "free" });
    else if (d.type === "node") {
      const node = nodeOf(d.id);
      Object.assign(d, {
        x: Math.round(at.x - d.dx),
        y: Math.round(at.y - d.dy),
        px: at.x,
        py: at.y,
        drop: null,
        hint: null,
      });
      const wire =
        node?.list &&
        lines.find(
          (w) =>
            w.open &&
            !w.input && // layers and effects of the look stay out of the branches
            w.from !== d.id &&
            w.to !== d.id &&
            distance(w.curves, at) < 24 / canvas.zoom,
        );
      if (wire) {
        const slot = slotAfter(graph, node.list, wire.from, d.id);
        if (slot.error) d.hint = slot.error;
        else
          Object.assign(d, {
            drop: { key: wire.key, index: slot.index },
            hint: `Move after ${nodeOf(wire.from).title}`,
          });
      }
    } else {
      const over = graph.nodes.find((n) => {
        const b = boxes[n.id];
        return (
          n.id !== d.id &&
          at.x > b.x - 16 &&
          at.x < b.x + b.w + 16 &&
          at.y > b.y &&
          at.y < b.y + b.h
        );
      });
      const [a, b] =
        d.end === "out" ? [nodeOf(d.id), over] : [over, nodeOf(d.id)];
      const slot =
        over && d.end === "out"
          ? portAt(over, at.y - boxes[over.id].y)
          : d.port;
      const verdict = over && connect(graph, a.id, b.id, slot);
      const input = isBranch(b) && b.item.type === "blend" && REFS.blend[slot];
      Object.assign(d, {
        ...at,
        px: at.x,
        py: at.y,
        over: over?.id,
        slot,
        verdict,
        hint: !over
          ? readBy(d)
            ? "Let go to add a block here"
            : NO_MASK
          : verdict.error ||
            (verdict.same
              ? "Already connected"
              : `${a.title} into ${b.title}${input ? `, as ${READS[input].toLowerCase()}` : ""}`),
      });
    }
    redraw();
  };

  const onPointerUp = (e) => {
    const d = gesture.current;
    if (!fingers.current.delete(e.pointerId) || !d) return;
    gesture.current = null;
    if (d.type === "pinch") {
      const [left] = fingers.current.values();
      if (left) gesture.current = { ...panFrom(left), moved: true };
    } else if (d.type === "node" && d.moved && nodeOf(d.id)) {
      if (d.drop) {
        if (canvas.pinned) canvas.pinned[d.id] = { x: d.x, y: d.y };
        move(nodeOf(d.id), d.drop.index);
      } else pin(d.id, d.x, d.y);
    } else if (d.type === "link" && nodeOf(d.id)) {
      if (d.moved && d.over) {
        if (d.verdict.error) toast(d.verdict.error);
        else rewire(d.verdict);
      } else {
        const at = readBy(d);
        if (at)
          open(
            "add",
            { left: e.clientX, top: e.clientY, bottom: e.clientY },
            at,
          );
        else toast(NO_MASK);
      }
    }
    redraw();
  };

  const onWheel = (e) => {
    e.preventDefault();
    const p = local(e);
    canvas.glide = false;
    // A trackpad pinch arrives as small steps with ctrlKey set.
    zoomBy(
      Math.exp(
        -e.deltaY * (e.deltaMode ? 16 : 1) * (e.ctrlKey ? 0.01 : 0.0015),
      ),
      p.x,
      p.y,
    );
    redraw();
  };
  const glide = (change) => () => {
    canvas.glide = true;
    change();
    redraw();
  };

  // ---- drawing

  const linking = g?.type === "link" && g.moved && boxes[g.id] ? g : null;
  let loose = null;
  if (linking) {
    const ok = linking.over && !linking.verdict.error;
    const out = g.end === "out";
    const a = portOf(
        boxes[g.id],
        g.end,
        out ? undefined : inputsOf(nodeOf(g.id))[g.port],
      ),
      b = ok
        ? portOf(
            boxes[g.over],
            out ? "in" : "out",
            out ? inputsOf(nodeOf(g.over))[g.slot] : undefined,
          )
        : g;
    const h =
      Math.max(36, Math.abs(b.x - a.x) / 2) * (g.end === "out" ? 1 : -1);
    loose = {
      bad: linking.verdict?.error,
      d: pathOf([[a, { x: a.x + h, y: a.y }, { x: b.x - h, y: b.y }, b]]),
    };
  }
  const refused = (n) =>
    linking &&
    n.id !== g.id &&
    (g.end === "out"
      ? connect(graph, g.id, n.id)
      : connect(graph, n.id, g.id, g.port)
    ).error;
  const step = GRID * canvas.zoom * (canvas.zoom < 0.5 ? 2 : 1);
  const heard = (n) => {
    const names = (end, other) =>
      graph.wires
        .filter((w) => !w.fill && w[end] === n.id)
        .map(
          (w) =>
            `${nodeOf(w[other]).title}${w.label ? ` as ${w.label.toLowerCase()}` : ""}`,
        )
        .join(" and ");
    const from = names("to", "from"),
      to = names("from", "to");
    return `${n.title}${n.off ? ", bypassed" : ""}${n.idle ? ", unused" : ""}${from ? `, reads ${from}` : ""}${to ? `, feeds ${to}` : ""}`;
  };
  const block = (n) => {
    const inputs = isBranch(n)
      ? REFS[n.item.type].map((key, port) => ({
          port,
          open: true,
          unset: !n.item[key],
          label: n.item.type === "blend" && READS[key],
        }))
      : graph.wires.filter((w) => w.to === n.id);
    const ports = [
      ...inputs.map((p) => ({ end: "in", ...p })),
      ...(n.id === "output"
        ? []
        : [
            {
              end: "out",
              port: 0,
              open: graph.flow.includes(n) || isPicture(n),
            },
          ]),
    ];
    const Body = BODY[n.type];
    const menu = n.list || n.id === "frame" || isPicture(n);
    const classes = [
      "graph-node",
      n.id === selected && "on",
      n.off && "off",
      n.idle && "idle",
      refused(n) && "refused",
      g?.type === "node" && g.moved && g.id === n.id && "moving",
      linking?.over === n.id && !linking.verdict.error && "target",
    ];
    return html`<article
      key=${n.id}
      data-node=${n.id}
      class=${classes.filter(Boolean).join(" ")}
      aria-label=${n.title}
      ref=${(el) => {
        if (el) els.current.set(n.id, el);
        else els.current.delete(n.id);
      }}
      style=${{ left: boxes[n.id].x, top: boxes[n.id].y, width: boxes[n.id].w }}
      onClick=${(e) => {
        if (
          (e.detail && dragged.current) ||
          e.target.closest("[data-port], .graph-menu")
        )
          return;
        choose(n.id);
      }}
      onfocusin=${(e) => {
        if (
          !gesture.current &&
          e.target.matches(":focus-visible") &&
          reveal(boxes[n.id])
        )
          redraw();
      }}
    >
      <header class="graph-head">
        <button
          type="button"
          class="graph-title"
          aria-pressed=${n.id === selected ? "true" : "false"}
          aria-label=${heard(n)}
          title=${n.title}
          onKeyDown=${(e) => onTitleKey(e, n)}
        >
          ${n.title}
        </button>
        ${n.off ? html`<span class="graph-off">Off</span>` : n.idle ? html`<span class="graph-off" title="Nothing connects this to the output">Unused</span>` : null}
        ${
          menu
            ? html`<button
                type="button"
                class="icon-btn graph-menu"
                aria-haspopup="menu"
                aria-label=${`${n.title} actions`}
                aria-expanded=${pop?.type === "menu" && pop.id === n.id ? "true" : "false"}
                onClick=${(e) => open("menu", beside(e.currentTarget), { id: n.id })}
              >
                <${Icon} name="more" />
              </button>`
            : null
        }
      </header>
      <div class="graph-body">
        <${Body}
          node=${n}
          onChange=${(e) => open("generator", beside(e.currentTarget))}
        />
      </div>
      ${ports.map(
        (p) =>
          html`<span
            key=${`${p.end}${p.port}`}
            class=${`graph-port ${p.end}${p.open ? "" : " fixed"}${p.unset ? " unset" : ""}`}
            style=${{ top: (p.end === "in" ? inputsOf(n) : PORT_Y)[p.port] - 1 }}
            data-port=${p.open ? p.end : null}
            aria-hidden="true"
            title=${p.fill ? "Filled with the picture" : p.unset ? NO_MASK : p.open ? `${p.label ? `${p.label}: drag` : "Drag"} to connect, click to add a block` : "Always connected"}
          ></span>`,
      )}
    </article>`;
  };
  const adder = (w) => {
    const at = middle(w.curves);
    return html`<button
      type="button"
      key=${`+${w.key}`}
      class="icon-btn graph-plus"
      style=${{ left: at.x, top: at.y }}
      aria-haspopup="dialog"
      aria-label=${`Add a block between ${nodeOf(w.from).title} and ${nodeOf(w.to).title}`}
      title="Add a block here"
      onClick=${(e) => open("add", beside(e.currentTarget), spotOn(w))}
    >
      <${Icon} name="plus" size=${12} />
    </button>`;
  };

  const menuNode = pop?.type === "menu" && nodeOf(pop.id);
  const after = pop?.type === "add" && pop.after && nodeOf(pop.after);
  // Adding to a branch, rather than to the layers and effects that follow all of them.
  const inBranch =
    after && !!(pop.only || pop.branch || !graph.flow.includes(after));
  const fits = (o) => {
    if (inBranch) return o.list !== "layers";
    if (o.list === "look") return !after || after === graph.flow[0];
    return !after || !slotAfter(graph, o.list, after.id).error;
  };
  const options = pop?.type === "add" ? [LOOK, ...blockOptions()] : [];
  const left = options.find((o) => o !== LOOK && !fits(o));

  return html`<section class="graph" aria-label="Graph">
    <div class="graph-bar">
      <h2>Connections</h2>
      <span class="grow"></span>
      <button
        type="button"
        class="btn"
        aria-haspopup="dialog"
        aria-expanded=${pop?.type === "add" ? "true" : "false"}
        onClick=${(e) => open("add", beside(e.currentTarget))}
      >
        <${Icon} name="plus" size=${14} />Add block
      </button>
    </div>
    <div
      ref=${view}
      class=${`graph-view${g?.moved || g?.type === "pinch" ? ` busy drag-${g.type}` : ""}${canvas.glide ? " glide" : ""}`}
      style=${{ backgroundSize: `${step}px ${step}px`, backgroundPosition: `${canvas.x}px ${canvas.y}px` }}
      onPointerDown=${onPointerDown}
      onPointerMove=${onPointerMove}
      onPointerUp=${onPointerUp}
      onPointerCancel=${cancel}
      onlostpointercapture=${(e) => {
        // A finger is captured by whatever it lands on first; handing it to the canvas is not a loss.
        if (e.target === e.currentTarget && fingers.current.has(e.pointerId))
          cancel();
      }}
      onWheel=${onWheel}
      onScroll=${(e) => e.currentTarget.scrollTo(0, 0)}
    >
      <div
        class="graph-world"
        style=${{ transform: `translate(${canvas.x}px, ${canvas.y}px) scale(${canvas.zoom})`, "--unzoom": 1 / canvas.zoom }}
      >
        <svg class="graph-wires" width="1" height="1" aria-hidden="true">
          ${lines.map(
            (w) =>
              html`<path
                key=${w.key}
                d=${pathOf(w.curves)}
                class=${[
                  w.fill && "fill",
                  w.off && "off",
                  g?.drop?.key === w.key && "drop",
                  linking &&
                    w.open &&
                    (g.end === "out"
                      ? w.from === g.id && !w.input
                      : w.to === g.id && w.port === g.port) &&
                    "loose",
                ]
                  .filter(Boolean)
                  .join(" ")}
              />`,
          )}
        </svg>
        ${active ? graph.nodes.flatMap((n) => [block(n), ...lines.filter((w) => w.open && w.from === n.id).map(adder)]) : null}
        ${
          loose
            ? html`<svg
                class="graph-wires held"
                key="held"
                width="1"
                height="1"
                aria-hidden="true"
              >
                <path class=${loose.bad ? "bad" : "drop"} d=${loose.d} />
              </svg>`
            : null
        }
      </div>
      ${
        g?.moved && g.hint
          ? html`<div
              class=${`graph-hint${g.verdict?.error || (g.type === "node" && !g.drop) ? " bad" : ""}`}
              style=${{ left: clamp(canvas.x + g.px * canvas.zoom + 14, 8, Math.max(8, canvas.width - 236)), top: canvas.y + g.py * canvas.zoom + 18 }}
            >
              ${g.hint}
            </div>`
          : null
      }
    </div>
    <div class="graph-tools">
      <div class="graph-zoom" role="group" aria-label="Zoom">
        <button
          type="button"
          class="icon-btn"
          aria-label="Zoom out"
          onClick=${glide(() => zoomBy(1 / 1.25))}
        >
          <${Icon} name="minus" size=${14} />
        </button>
        <button
          type="button"
          class="icon-btn graph-percent"
          title="Zoom to 100%"
          onClick=${glide(() => zoomBy(1 / canvas.zoom))}
        >
          ${Math.round(canvas.zoom * 100)}%
        </button>
        <button
          type="button"
          class="icon-btn"
          aria-label="Zoom in"
          onClick=${glide(() => zoomBy(1.25))}
        >
          <${Icon} name="plus" size=${14} />
        </button>
      </div>
      <button
        type="button"
        class="btn ghost"
        onClick=${glide(() => {
          canvas.mode = "fit";
        })}
      >
        Fit graph
      </button>
      ${
        canvas.pinned
          ? html`<button
              type="button"
              class="btn ghost"
              title="Line the blocks up again"
              onClick=${glide(() => {
                canvas.pinned = null;
                canvas.mode = "fit";
              })}
            >
              Tidy up
            </button>`
          : null
      }
    </div>
    <input
      ref=${file}
      type="file"
      accept="image/*"
      hidden
      onChange=${uploaded}
    />
    <div class="graph-heard" role="status">${said}</div>
    ${menuNode ? html`<${ActionMenu} key=${pop.id} at=${pop.at} label=${`${menuNode.title} actions`} actions=${actionsFor(menuNode)} onClose=${close} />` : null}
    ${
      pop?.type === "add"
        ? html`<${Chooser} key="add" at=${pop.at} title=${after ? `Add after ${after.title}` : "Add a block"} options=${options.filter(fits)}
      note=${left && (inBranch ? "Layers go on the finished mix, after the branches." : left.list === "layers" ? "Layers go before the first effect." : "Effects go after the last layer.")}
      onPick=${pick} onClose=${close}>
      ${after ? null : html`<button type="button" class="link small" onClick=${() => setPop({ type: "generator", at: pop.at })}>Change the generator…</button>`}
    </${Chooser}>`
        : null
    }
    ${
      pop?.type === "generator"
        ? html`<${Chooser}
            key="generator"
            at=${pop.at}
            title="Choose a generator"
            options=${generatorOptions()}
            warning="This starts a new look. Your settings, colors, layers and effects are replaced."
            current=${S.state.generator}
            onPick=${pickGenerator}
            onClose=${close}
          />`
        : null
    }
  </section>`;
}
