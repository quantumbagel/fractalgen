// Formula Studio's explorers: a 3x3 grid of rough sketches with two values changed, and a map
// of c with the Julia set that each point gives.
//
// The sketches are drawn here, not by /api/render. Nine renders there would push the main
// preview's fields out of the renderer's small cache and, on the web, hold up its only worker.

import {
  html,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "../vendor/preact-htm.js";
import { Select, paletteStops } from "./controls.js";
import { orbit } from "./equation.js";
import { S, commit, currentAspect } from "./store.js";
import { clamp, deepClone, finiteNum, fmtNum, hexOf } from "./util.js";

const PIXELS = 4800; // per sketch
const WORK = 1200; // opcodes per pixel, so long equations get fewer iterations
const SLICE = 8; // ms of drawing between pauses, to keep the page responsive
const REF_ASPECT = 16 / 9; // view.py
const MAX_VALUE = 1e6; // the largest slider value the renderer accepts

const C_PART = { "c.re": 0, "c.im": 1 };
const LABELS = { "c.re": "c real", "c.im": "c imag" };
const STEPS = { "c.re": 0.1, "c.im": 0.1, k: 0.2 };
const SLIDER_STEP = 0.25;
const RANGES = [
  { value: "0.2", label: "Small" },
  { value: "1", label: "Medium" },
  { value: "4", label: "Large" },
];

const MAP_SIDE = 120,
  JULIA_SIDE = 72; // pixels
const MAP_REACH = 2.2; // how far the map of c goes from 0, doubled as needed
const MAX_REACH = MAP_REACH * 8;
const ARROWS = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowDown: [0, -1],
  ArrowUp: [0, 1],
};

const labelOf = (id) => LABELS[id] || id;
// Params can come from a shared link, so any of them may be missing or the wrong type.
const constant = ({ c }) =>
  [0, 1].map((i) => (Array.isArray(c) ? finiteNum(c[i]) : null) ?? 0);
const readsC = (params) =>
  orbit(params.equation).program.some(([op]) => op === "c");

// ---------------------------------------------------------------- values ----

/** What the equation in `params` can sweep: its sliders, then the `c` and `k` it reads. */
export function axesFor(params) {
  const { names, program } = orbit(params.equation);
  const reads = (name) => program.some(([op]) => op === name);
  return [
    ...names,
    ...(params.julia_mode && reads("c") ? Object.keys(C_PART) : []),
    ...(reads("k") ? ["k"] : []),
  ];
}

/** Two different axes, keeping what was picked while the equation still has it. */
export function pickAxes(axes, [x, y] = []) {
  const first = axes.includes(x) ? x : axes.find((id) => id !== y);
  return [
    first,
    axes.includes(y) && y !== first ? y : axes.find((id) => id !== first),
  ];
}

export function valueOf(params, id) {
  if (id in C_PART) return finiteNum(constant(params)[C_PART[id]]) ?? 0;
  return finiteNum(id === "k" ? params.k : params.coefficients?.[id]) ?? 0;
}

/** A copy of `params` with each axis set to its value. */
export function place(params, ids, values) {
  const next = {
    ...params,
    coefficients: { ...params.coefficients },
    c: [...constant(params)],
  };
  ids.forEach((id, i) => {
    if (id in C_PART) next.c[C_PART[id]] = values[i];
    else if (id === "k") next.k = values[i];
    else next.coefficients[id] = values[i];
  });
  return next;
}

/** `value` with one step either side. The middle one stays exact, so it is the current look. */
export function around(value, id, range = 1) {
  const step =
    (STEPS[id] ?? SLIDER_STEP) * range * Math.max(1, Math.abs(value));
  const tidy = (v) => clamp(Number(v.toPrecision(6)), -MAX_VALUE, MAX_VALUE);
  return [tidy(value - step), value, tidy(value + step)];
}

/** Use a sketch's values, as one undo step. */
export function adopt(ids, values) {
  S.state.params = place(S.state.params, ids, values);
  commit();
}

/** The first constant to offer. A zoomed-in map of c is already looking at one. */
export function startAt(params, view) {
  const zoomed = !params.julia_mode && view.half_width < 0.5;
  return (zoomed ? view.center : constant(params)).map((v) =>
    clamp(v, -MAX_REACH, MAX_REACH),
  );
}

/** `view` if it already frames a Julia set, or else one that does: a deep zoom would show nothing. */
export function juliaView(params, view, aspect) {
  const half = (params.bailout > 4 ? 2.5 : 1.25) * Math.max(1, aspect);
  const framed =
    params.julia_mode &&
    view.half_width > half / 4 &&
    view.half_width < half * 4 &&
    Math.hypot(...view.center) < half;
  return framed
    ? view
    : { ...view, center: [0, 0], half_width: half, rotation: 0, fit: "fill" };
}

/** Show the Julia set of `c`, as one undo step. */
export function adoptJulia(c, view) {
  S.state.params = { ...S.state.params, c, julia_mode: true };
  S.state.view = deepClone(view);
  commit();
}

// ---------------------------------------------------------------- drawing ----

/** Half-extents of the middle of the frame, cropped to a sketch's shape (see View.extents). */
export function sketchExtents({ half_width: half, fit }, aspect, ratio) {
  let w = half,
    h = half / aspect;
  if (fit === "cover" || (fit === "contain" && aspect >= REF_ASPECT)) {
    h = half / REF_ASPECT;
    w = h * aspect;
  }
  return ratio > aspect ? [w, w / ratio] : [h * ratio, h];
}

/** The smooth escape count of equation_kernel.py, or -1 for a point that stays. */
function escapeCount(next, at, values, limit, bailout, logDegree) {
  const finite = () => Number.isFinite(at[0]) && Number.isFinite(at[1]);
  for (let n = 0; n < limit; n++) {
    const size = at[0] * at[0] + at[1] * at[1];
    if (!(size <= bailout * bailout)) {
      if (!finite()) return Math.max(n, 1);
      const smooth = logDegree
        ? Math.log(
            Math.log(Math.max(Math.sqrt(size), 1.0000001)) / Math.log(bailout),
          ) / logDegree
        : 0;
      return clamp(n + 1 - smooth, 0, limit);
    }
    at[7] = n;
    if (!next(at, values)) return n + 1;
  }
  return finite() ? -1 : limit;
}

/** Escape counts for one sketch. Yields after each row, so a caller can pause or give up. */
export function* trace(params, view, [halfW, halfH], width, height) {
  const { names, program, next } = orbit(params.equation);
  const values = names.map((name) => valueOf(params, name));
  const limit = Math.min(
    Math.max(1, finiteNum(params.max_iter) ?? Infinity),
    clamp(Math.round(WORK / program.length), 40, 120),
  );
  const bailout = finiteNum(params.bailout) ?? 2,
    degree = finiteNum(params.degree) ?? 2;
  const logDegree = degree > 1 && bailout > 1 ? Math.log(degree) : 0;
  const turn = ((view.rotation || 0) * Math.PI) / 180,
    cos = Math.cos(turn),
    sin = Math.sin(turn);
  const [cx, cy] = constant(params),
    k = valueOf(params, "k");
  const counts = new Float64Array(width * height);
  const at = new Float64Array(8);
  for (let row = 0; row < height; row++) {
    const v = halfH * (1 - (2 * row) / (height - 1));
    for (let col = 0; col < width; col++) {
      const u = halfW * ((2 * col) / (width - 1) - 1);
      const x = view.center[0] + u * cos - v * sin,
        y = view.center[1] + u * sin + v * cos;
      at.set(
        params.julia_mode
          ? [x, y, cx, cy, 0, 0, k, 0]
          : [0, 0, x, y, 0, 0, k, 0],
      );
      counts[row * width + col] = escapeCount(
        next,
        at,
        values,
        limit,
        bailout,
        logDegree,
      );
    }
    yield;
  }
  return counts;
}

/** RGBA pixels, colored about as escape.py does but without tone settings. */
export function paint(counts, params, stops, positions = null) {
  const { coloring } = params;
  const density = finiteNum(params.density) ?? 0.05,
    gamma = finiteNum(params.gamma) ?? 0.85;
  const interior =
    params.interior?.length === 3 ? [...params.interior] : [0, 0, 0];
  const colors = (
    Array.isArray(stops) && stops.length ? stops : ["#000000", "#ffffff"]
  ).map((stop) => {
    const n = parseInt(hexOf(stop).slice(1), 16);
    return [n >> 16, (n >> 8) & 255, n & 255];
  });
  if (colors.length === 1) colors.push(colors[0]);
  const last = colors.length - 1;
  const places =
    positions?.length === colors.length
      ? positions
      : colors.map((_, i) => i / last);
  const sorted = counts.filter((n) => n >= 0).sort();
  const rank = (n) => {
    let lo = 0,
      hi = sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] <= n) lo = mid + 1;
      else hi = mid;
    }
    return lo / sorted.length;
  };
  const pixels = new Uint8ClampedArray(counts.length * 4);
  counts.forEach((n, i) => {
    let color = interior.map((v) => v * 255);
    if (n >= 0) {
      const t =
        coloring === "smooth" ? (n * density) ** gamma % 1 : rank(n) ** gamma;
      let s = 0;
      while (s < last - 1 && t > places[s + 1]) s++;
      const mix = clamp(
        (t - places[s]) / (places[s + 1] - places[s] || 1),
        0,
        1,
      );
      color = colors[s].map((v, j) => v + (colors[s + 1][j] - v) * mix);
    }
    pixels.set([...color, 255], i * 4);
  });
  return pixels;
}

/** Fill in each cell's pixels, one at a time, for as long as `alive()`. */
export async function sketch(
  { ids, cells, width, height },
  look,
  alive,
  onCell,
) {
  const { params, view, extents, stops, positions } = look;
  let until = 0;
  for (const cell of cells) {
    const rows = trace(
      place(params, ids, cell.values),
      view,
      extents,
      width,
      height,
    );
    let row;
    do {
      if (performance.now() >= until) {
        await new Promise((resolve) => setTimeout(resolve));
        if (!alive()) return;
        until = performance.now() + SLICE;
      }
      row = rows.next();
    } while (!row.done);
    cell.blank = row.value.every((n) => n < 0);
    cell.pixels = paint(row.value, params, stops, positions);
    onCell();
  }
}

/**
 * Calls `draw(look, alive)` for one look at a time. Of those that arrive meanwhile only the
 * newest is drawn, so a drag keeps showing progress. A look with another `base`, or null, also
 * cancels the one being drawn.
 */
export function latestOnly(draw) {
  let want = null,
    busy = false;
  return async (look) => {
    want = look;
    if (busy) return;
    busy = true;
    let last = null;
    while (want && want !== last) {
      const now = (last = want);
      await draw(now, () => want?.base === now.base);
    }
    busy = false;
  };
}

const colorsOf = (palette) => ({
  stops: paletteStops(palette),
  positions: palette?.positions ?? null,
});

// ---------------------------------------------------------------- component ----

export function Explore() {
  const { params, view, palette } = S.state;
  const [picked, setPicked] = useState([]);
  const [range, setRange] = useState("1");
  const [grid, setGrid] = useState(null);
  const job = useRef(0);

  let axes = [],
    problem = "";
  try {
    axes = axesFor(params);
    if (axes.length < 2)
      problem =
        "This needs two values to change. Add a letter such as a to the equation, use k, or turn on Julia set.";
  } catch (e) {
    problem = `This equation can’t be sketched. ${e.message}`;
  }
  const ids = pickAxes(axes, picked);
  const { w, h } = currentAspect();
  // Everything a sketch depends on except the two swept values, so picking one keeps the grid.
  const key =
    problem ||
    JSON.stringify([
      ids,
      range,
      place(params, ids, [0, 0]),
      view,
      palette,
      w / h,
    ]);
  useEffect(
    () => () => {
      job.current++;
      setGrid(null);
    },
    [key],
  );
  const shown = grid?.key === key ? grid : null;

  const choose = (i) => (id) => {
    const next = [...ids];
    if (next[1 - i] === id) next[1 - i] = next[i];
    next[i] = id;
    setPicked(next);
  };

  const draw = async () => {
    const mine = ++job.current;
    const alive = () => job.current === mine;
    const ratio = clamp(w / h, 0.75, REF_ASPECT); // tall frames would make a very long grid
    const width = Math.round(Math.sqrt(PIXELS * ratio));
    const [xs, ys] = ids.map((id) =>
      around(valueOf(params, id), id, Number(range)),
    );
    ys.reverse(); // larger values at the top
    const next = {
      key,
      ids,
      xs,
      ys,
      width,
      height: Math.round(width / ratio),
      busy: true,
      error: "",
      cells: ys.flatMap((y) =>
        xs.map((x) => ({ values: [x, y], pixels: null, blank: false })),
      ),
    };
    setGrid(next);
    try {
      const look = {
        ...deepClone({ params, view }),
        extents: sketchExtents(view, w / h, ratio),
        ...colorsOf(palette),
      };
      await sketch(next, look, alive, () => setGrid({ ...next }));
    } catch (e) {
      next.error = e.message || String(e);
    }
    if (alive()) setGrid({ ...next, busy: false });
  };

  const now = ids.map((id) => valueOf(params, id));
  const isCurrent = ({ values }) => values.every((v, i) => v === now[i]);
  const describe = ({ values }) =>
    ids.map((id, i) => `${labelOf(id)} ${fmtNum(values[i])}`).join(", ");
  const current = shown?.cells.find(isCurrent);

  let status = "";
  if (shown?.error) status = `The sketches could not be drawn. ${shown.error}`;
  else if (shown?.busy) status = "Drawing…";
  else if (shown?.cells.every((cell) => cell.blank))
    status = "Nothing shows at this low detail. Zoom out, then try again.";
  else if (current && current !== shown.cells[4])
    status = `Now using ${describe(current)}. Undo takes you back.`;
  else if (shown)
    status = current
      ? "Pick one to use its values. The middle one is what you have now."
      : "Pick one to use its values.";

  const options = axes.map((id) => ({ value: id, label: labelOf(id) }));
  return html` <div class="studio-group">
      <div class="field-label">Explore</div>
      <div class="explore-note">
        ${problem || "Nine rough sketches with two values changed. They are approximate, with less detail and no tone, layers or effects."}
      </div>
      ${
        problem
          ? null
          : html` <div class="explore-axes">
                <label
                  >Across
                  <${Select}
                    value=${ids[0]}
                    options=${options}
                    onChange=${choose(0)}
                /></label>
                <label
                  >Up
                  <${Select}
                    value=${ids[1]}
                    options=${options}
                    onChange=${choose(1)}
                /></label>
                <label
                  >Range
                  <${Select}
                    value=${range}
                    options=${RANGES}
                    onChange=${setRange}
                /></label>
              </div>
              <div class="row-actions">
                <button type="button" class="btn" onClick=${draw}>
                  ${shown ? "Redraw around current values" : "Sketch nearby looks"}
                </button>
              </div>`
      }
      <div
        class=${`explore-note${shown?.error ? " error" : ""}`}
        aria-live="polite"
      >
        ${status}
      </div>
      ${
        shown
          ? html`<div
              class="explore-grid"
              role="group"
              aria-label="Approximate sketches"
              aria-busy=${shown.busy ? "true" : "false"}
            >
              <span></span>
              ${shown.xs.map((x) => html`<span class="explore-value" aria-hidden="true">${fmtNum(x)}</span>`)}
              ${shown.cells.map(
                (cell, i) =>
                  html` ${i % 3 ? null : html`<span class="explore-value" aria-hidden="true">${fmtNum(shown.ys[i / 3])}</span>`}
                    <${Tile}
                      cell=${cell}
                      width=${shown.width}
                      height=${shown.height}
                      label=${describe(cell)}
                      current=${cell === current}
                      onPick=${() => {
                        if (cell !== current) adopt(ids, cell.values);
                      }}
                    />`,
              )}
            </div>`
          : null
      }
    </div>
    <${JuliaSection} />`;
}

function Tile({ cell, width, height, label, current, onPick }) {
  return html`<button
    type="button"
    class="explore-tile"
    title=${label}
    aria-label=${`Use ${label}`}
    aria-current=${current ? "true" : "false"}
    disabled=${!cell.pixels}
    onClick=${onPick}
  >
    <${Canvas} pixels=${cell.pixels} width=${width} height=${height} />
  </button>`;
}

export function Canvas({ pixels, width, height }) {
  const canvas = useRef(null);
  useLayoutEffect(() => {
    if (pixels)
      canvas.current
        .getContext("2d")
        ?.putImageData(new ImageData(pixels, width, height), 0, 0);
  }, [pixels]);
  return html`<canvas ref=${canvas} width=${width} height=${height}></canvas>`;
}

// ---------------------------------------------------------------- Julia constant ----

function JuliaSection() {
  const [open, setOpen] = useState(false);
  try {
    if (!readsC(S.state.params)) return null;
  } catch (_) {
    return null; // the grid above says what is wrong
  }
  return html`<div class="studio-group">
    <details class="how-made" onToggle=${(e) => setOpen(e.currentTarget.open)}>
      <summary>Pick a Julia constant</summary>
      ${open ? html`<${JuliaPicker} />` : null}
    </details>
  </div>`;
}

/** The latest finished sketch of `look`, as `{pixels, blank, error}`. */
function useSketch(look, side) {
  const [cell, setCell] = useState({});
  const show = useRef(null);
  show.current ||= latestOnly(async (now, alive) => {
    const next = { values: [] };
    try {
      await sketch(
        { ids: [], cells: [next], width: side, height: side },
        now,
        alive,
        () => {},
      );
    } catch (e) {
      next.error = e.message || String(e);
    }
    if (alive()) setCell(next);
  });
  const base = JSON.stringify({ ...look, params: { ...look.params, c: null } });
  useEffect(() => {
    show.current({ ...deepClone(look), base });
  }, [base, String(look.params.c)]);
  useEffect(
    () => () => {
      show.current(null);
    },
    [],
  );
  return cell;
}

function JuliaPicker() {
  const { params, view, palette, recipe } = S.state;
  const [picked, setPicked] = useState(null);
  // A pick lasts until the equation or its constant changes some other way, such as undo.
  const from = JSON.stringify([
    recipe,
    params.equation,
    params.julia_mode,
    params.c,
  ]);
  const start = startAt(params, view);
  const c = picked?.from === from ? picked.c : start;
  let reach = MAP_REACH;
  while (reach < Math.max(...start.map(Math.abs))) reach *= 2;

  const { w, h } = currentAspect();
  const framing = juliaView(params, view, w / h);
  const colors = colorsOf(palette);
  const map = useSketch(
    {
      params: { ...params, c: [0, 0], julia_mode: false },
      view: { center: [0, 0] },
      extents: [reach, reach],
      ...colors,
    },
    MAP_SIDE,
  );
  const julia = useSketch(
    {
      params: { ...params, c, julia_mode: true },
      view: framing,
      extents: sketchExtents(framing, w / h, 1),
      ...colors,
    },
    JULIA_SIDE,
  );

  const pick = (...point) =>
    setPicked({
      from,
      c: point.map((v) => clamp(Number(v.toFixed(4)), -reach, reach)),
    });
  const point = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    pick(
      reach * ((2 * (e.clientX - box.left)) / box.width - 1),
      reach * (1 - (2 * (e.clientY - box.top)) / box.height),
    );
  };
  const onKeyDown = (e) => {
    const arrow = ARROWS[e.key];
    if (!arrow || e.metaKey || e.ctrlKey || e.altKey) return;
    e.preventDefault();
    e.stopPropagation(); // arrow keys also move a selected layer
    const step = e.shiftKey ? 0.1 : 0.01;
    pick(c[0] + arrow[0] * step, c[1] + arrow[1] * step);
  };

  const text = `${fmtNum(c[0])} ${c[1] < 0 ? "−" : "+"} ${fmtNum(Math.abs(c[1]))}i`;
  const used =
    params.julia_mode === true &&
    framing === view &&
    String(params.c) === String(c);
  const error = map.error || julia.error;
  let status =
    "Drag on the map, or use the arrow keys, with Shift for bigger steps.";
  if (error) status = `The sketches could not be drawn. ${error}`;
  else if (map.blank)
    status =
      "The map is blank because nothing starting at 0 escapes. Every point still has a Julia set.";
  else if (used) status = "The picture uses this constant.";

  return html` <div class="explore-note">
      Each point on the map is a constant c, with its own Julia set. Both
      sketches are approximate.
    </div>
    <div class="julia">
      <div
        class="julia-map"
        role="slider"
        tabindex="0"
        aria-label="Julia constant c"
        aria-roledescription="two-way slider"
        aria-valuemin=${-reach}
        aria-valuemax=${reach}
        aria-valuenow=${c[0]}
        aria-valuetext=${text}
        onKeyDown=${onKeyDown}
        onPointerDown=${(e) => {
          if (e.button === 0) {
            e.currentTarget.setPointerCapture(e.pointerId);
            point(e);
          }
        }}
        onPointerMove=${(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) point(e);
        }}
      >
        <${Canvas} pixels=${map.pixels} width=${MAP_SIDE} height=${MAP_SIDE} />
        <span
          class="julia-mark"
          style=${{ left: `${50 + (50 * c[0]) / reach}%`, top: `${50 - (50 * c[1]) / reach}%` }}
        ></span>
      </div>
      <div role="img" aria-label=${`Approximate Julia set for c = ${text}`}>
        <${Canvas}
          pixels=${julia.pixels}
          width=${JULIA_SIDE}
          height=${JULIA_SIDE}
        />
      </div>
      <span class="explore-value" aria-hidden="true">Map of c</span>
      <span class="explore-value" aria-hidden="true">${text}</span>
    </div>
    <div class=${`explore-note${error ? " error" : ""}`} aria-live="polite">
      ${status}
    </div>
    <div class="row-actions">
      <button
        type="button"
        class="btn"
        aria-disabled=${used ? "true" : "false"}
        onClick=${() => {
          if (!used) adoptJulia(c, framing);
        }}
      >
        Use this constant
      </button>
    </div>`;
}
