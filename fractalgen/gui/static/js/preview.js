// Preview canvas management, handling screen aspect fitting, panning, zooming, rotation,
// and moves / resizes layers directly on the picture.

import { html, useEffect, useRef, useState } from "../vendor/preact-htm.js";
import { Icon } from "./icons.js";
import {
  S, commit, currentAspect, emit, layerLabel, layerValue, resetView, scheduleRender, selectLayer, setPath, setPreviewSize,
  startCompare, stepRecipe, stopCompare, useStore,
} from "./store.js";
import { clamp } from "./util.js";

// ---------------------------------------------------------------- view math ----
// Frame axes in plane coordinates: x runs along (cos θ, sin θ), "up" along (-sin θ, cos θ),
// θ = view rotation (counter-clockwise). Screen y points down. `S.view.extent` holds the plane
// half-extents of the image on screen, rendered for `S.view.shownView`.

function frameExtents() {
  const hw = S.state.view?.half_width ?? 1;
  const ext = S.view.extent, shown = S.view.shownView;
  if (ext && shown?.half_width) {
    const k = hw / shown.half_width;
    return { halfW: ext.halfW * k, halfH: ext.halfH * k };
  }
  return { halfW: hw, halfH: hw * (S.state.height / S.state.width) };
}

const axes = (view) => {
  const th = (view.rotation || 0) * Math.PI / 180;
  return { cos: Math.cos(th), sin: Math.sin(th) };
};

function planeOffset(rect, clientX, clientY) {
  const u = (clientX - rect.left) / rect.width;
  const v = (clientY - rect.top) / rect.height;
  const { halfW, halfH } = frameExtents();
  const x = (2 * u - 1) * halfW, y = (1 - 2 * v) * halfH;
  const { cos, sin } = axes(S.state.view);
  return { re: x * cos - y * sin, im: x * sin + y * cos };
}

function planeAt(rect, clientX, clientY) {
  const { re, im } = planeOffset(rect, clientX, clientY);
  const [cx, cy] = S.state.view.center;
  return { re: cx + re, im: cy + im };
}

// A single pointer is a pinch with a fixed span. Use the oldest pair if more fingers land.
function contact(pointers) {
  const [a, b = a] = pointers.values();
  return {
    x: (a.clientX + b.clientX) / 2,
    y: (a.clientY + b.clientY) / 2,
    span: Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)),
  };
}

function anchorView(d, rect) {
  const { x, y, span } = contact(d.pointers);
  d.anchor = planeAt(rect, x, y);
  d.span = span;
  d.halfWidth = S.state.view.half_width;
}

/** Plane point under a client (x, y), for tests and the console. */
export function planeFromClient(x, y) {
  const p = planeAt(document.querySelector(".frame").getBoundingClientRect(), x, y);
  return [p.re, p.im];
}

const layersShown = () => (S.state.layers || []).some((l) => l.enabled !== false);

/** CSS transform that moves the last image to match the current view until a new render lands. */
function imageTransform(rectW) {
  const s = S.view.shownView, c = S.state.view;
  if (!s || !c || !S.view.extent || !s.half_width || !c.half_width || layersShown() || S.ui.compare) return "";
  const k = s.half_width / c.half_width;
  const upp = (2 * frameExtents().halfW) / (rectW || S.state.width);
  const { cos, sin } = axes(c);
  const dx = s.center[0] - c.center[0], dy = s.center[1] - c.center[1];
  const tx = (dx * cos + dy * sin) / upp;
  const ty = (-dx * sin + dy * cos) / upp;
  const rot = (c.rotation || 0) - (s.rotation || 0);
  return `translate(${tx}px, ${-ty}px) rotate(${rot}deg) scale(${k})`;
}

// ---------------------------------------------------------------- stage ----

const PHONE = "(max-width: 800px)";
const layerMode = () => S.ui.tab === "layers" || !S.state.view;

export function Stage() {
  useStore();
  const stageRef = useRef(null), frameRef = useRef(null);
  const [box, setBox] = useState({ w: 0, h: 0 });
  const drag = useRef(null);

  useEffect(() => {
    const phone = window.matchMedia(PHONE);
    const fit = () => {
      const el = stageRef.current;
      if (!el) return;
      const asp = currentAspect();
      const marks = phone.matches ? 0 : 64;
      const sw = el.clientWidth - marks, sh = el.clientHeight - marks;
      if (sw < 10 || sh < 10 || !asp) return;
      const ar = asp.w / asp.h;
      setBox(sw / sh > ar ? { w: sh * ar, h: sh } : { w: sw, h: sw / ar });
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(stageRef.current);
    phone.addEventListener("change", fit);
    return () => {
      ro.disconnect();
      phone.removeEventListener("change", fit);
    };
  }, [S.aspect]);

  // A recipe change or view reset invalidates any anchors still held on screen.
  useEffect(() => () => { drag.current = null; }, [S.state, S.state?.view]);

  if (!S.state) return html`<div class="stage" ref=${stageRef}><div class="loading">Loading…</div></div>`;

  const rect = () => frameRef.current.getBoundingClientRect();
  const layers = S.state.layers || [];
  const boxes = S.view.boxes || [];

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    const touch = e.pointerType === "touch";
    const d = drag.current;
    if (d) {
      if (!touch || !d.touch) return;
      if (d.mode === "swipe") drag.current = null;
      if (d.mode !== "view") return;
      e.currentTarget.setPointerCapture(e.pointerId);
      d.pointers.set(e.pointerId, e);
      if (d.pointers.size === 2) anchorView(d, rect());
      return;
    }

    const start = (mode, fields) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = { mode, touch, pointers: new Map([[e.pointerId, e]]), x: e.clientX, y: e.clientY, ...fields };
    };
    const r = rect();
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    if (layerMode() && layers.length) {
      // A hit on the topmost layer owns the gesture until that pointer lifts.
      let hit = null;
      for (let i = layers.length - 1; i >= 0; i--) {
        const b = boxes[i];
        if (layers[i].enabled !== false && b && fx >= b[0] && fx <= b[2] && fy >= b[1] && fy <= b[3]) { hit = layers[i]; break; }
      }
      if (hit) {
        if (S.ui.selected !== hit.id) selectLayer(hit.id);
        start("layer", { id: hit.id, lx: Number(layerValue(hit, "x")), ly: Number(layerValue(hit, "y")) });
        return;
      }
      if (S.ui.selected) selectLayer(null);
    }
    if (!S.state.view) {
      if (touch && e.isPrimary && window.matchMedia(PHONE).matches)
        start("swipe", { time: e.timeStamp });
    } else if (e.altKey) {
      start("rotate", { rotation: S.state.view.rotation || 0 });
    } else {
      start("view");
      anchorView(drag.current, r);
    }
  };

  const onPointerMove = (e) => {
    const d = drag.current;
    if (!d?.pointers.has(e.pointerId) || d.mode === "swipe") return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (d.mode === "layer") {
      const r = rect();
      const layer = layers.find((l) => l.id === d.id);
      if (!layer) return;
      layer.x = clamp(d.lx + dx / r.width, -0.25, 1.25);
      layer.y = clamp(d.ly + dy / r.height, -0.25, 1.25);
    } else if (d.mode === "rotate") {
      S.state.view.rotation = d.rotation + dx * 0.4;
    } else {
      d.pointers.set(e.pointerId, e);
      const { x, y, span } = contact(d.pointers);
      if (d.pointers.size > 1) {
        S.state.view.half_width = d.halfWidth * (d.span / span);
        d.pinched = true;
      }
      // Solve from the original plane anchor at the new scale, never from the previous move.
      const offset = planeOffset(rect(), x, y);
      S.state.view.center = [d.anchor.re - offset.re, d.anchor.im - offset.im];
    }
    d.moved = true;
    scheduleRender(120);
    emit();
  };

  const endDrag = (e) => {
    const d = drag.current;
    if (!d?.pointers.delete(e.pointerId)) return;
    if (d.pointers.size) {
      // Rebase on the remaining finger(s) without a jump or an intermediate undo step.
      anchorView(d, rect());
      return;
    }
    drag.current = null;
    if (d.mode === "swipe") {
      const dx = e.clientX - d.x, dy = e.clientY - d.y;
      if (e.type === "pointerup" && e.timeStamp - d.time <= 600 &&
          Math.abs(dx) >= 60 && Math.abs(dx) > 2 * Math.abs(dy)) {
        stepRecipe(dx < 0 ? 1 : -1);
      }
    } else if (d.moved) {
      if (d.mode === "layer") commit(`layer.${d.id}.move`);
      else if (d.mode === "rotate") commit("view.rotation");
      else commit(d.pinched ? "view.half_width" : "view.center");
    }
  };

  const onWheel = (e) => {
    e.preventDefault();
    const sel = layers.find((l) => l.id === S.ui.selected);
    if (layerMode() && sel) {
      if (e.shiftKey) sel.rotate = (Number(layerValue(sel, "rotate")) || 0) + e.deltaY * 0.1;
      else sel.size = clamp(Number(layerValue(sel, "size")) * Math.pow(1.1, -e.deltaY / 100), 0.02, 1.5);
      commit(`layer.${sel.id}.${e.shiftKey ? "rotate" : "size"}`);
      return;
    }
    if (!S.state.view) return;
    if (e.shiftKey) {
      S.state.view.rotation = (S.state.view.rotation || 0) + e.deltaY * 0.1;
      commit("view.rotation");
      return;
    }
    const p = planeAt(rect(), e.clientX, e.clientY);
    const factor = Math.pow(1.15, e.deltaY / 100);
    const [cx, cy] = S.state.view.center;
    S.state.view.half_width *= factor;
    S.state.view.center = [p.re + (cx - p.re) * factor, p.im + (cy - p.im) * factor];
    commit("view.half_width");
  };

  const pos = S.view.boxPos || [];
  const showBoxes = layerMode() && layers.length > 0 && !S.ui.compare;
  const img = S.ui.compare ? S.compareImg || S.view.img : S.view.img;
  const cursor = layerMode() && layers.length ? "default" : S.state.view ? "grab" : "default";

  return html`
    <div class="stage" ref=${stageRef}>
      <div class="frame-wrap" style=${{ width: `${box.w}px`, height: `${box.h}px` }}>
      <div class=${`frame${S.view.transparent ? " transparent" : ""}`} ref=${frameRef}
        style=${{ width: `${box.w}px`, height: `${box.h}px` }}>
        ${img ? html`<img src=${img} alt=${`Preview of ${S.state.recipe || S.state.generator}`}
          style=${{ transform: imageTransform(box.w) }} draggable="false" />` : null}
        <div class="overlay" style=${{ cursor }}
          onPointerDown=${onPointerDown} onPointerMove=${onPointerMove} onPointerUp=${endDrag} onPointerCancel=${endDrag}
          onlostpointercapture=${endDrag} onWheel=${onWheel}
          onDblClick=${() => { if (!layerMode()) resetView(); }}>
          ${showBoxes ? layers.map((l, i) => {
            const b = boxes[i];
            if (!b || l.enabled === false) return null;
            const sel = l.id === S.ui.selected;
            const p0 = pos[i];
            const off = p0 && pos.length === layers.length
              ? [Number(layerValue(l, "x")) - p0[0], Number(layerValue(l, "y")) - p0[1]] : [0, 0];
            return html`<div class=${`layer-box${sel ? " sel" : ""}`} key=${l.id}
              style=${{ left: `${(b[0] + off[0]) * 100}%`, top: `${(b[1] + off[1]) * 100}%`,
                        width: `${(b[2] - b[0]) * 100}%`, height: `${(b[3] - b[1]) * 100}%` }}>
              ${sel ? html`<span class="box-label">${layerLabel(l)}</span>` : null}
            </div>`;
          }) : null}
        </div>
        ${S.ui.compare ? html`<div class="compare-badge">Original look</div>` : null}
      </div>
      </div>
      ${S.view.hints?.length && !S.view.busy ? html`<${Hints} hints=${S.view.hints} />` : null}
      <${StageTools} />
      <${StatusPill} />
      ${S.view.error ? html`<${RenderError} err=${S.view.error} />` : null}
    </div>`;
}

const PREVIEW_QUALITY = [
  { px: 480, label: "Fast" },
  { px: 960, label: "Good" },
  { px: 1600, label: "Sharp" },
];

function PreviewQuality() {
  const frame = document.querySelector(".frame");
  // "Full": one render pixel per screen pixel of the preview frame.
  const full = frame ? Math.min(2000, Math.round(Math.max(frame.clientWidth, frame.clientHeight) * (window.devicePixelRatio || 1))) : 2000;
  const opts = [...PREVIEW_QUALITY, { px: full, label: "Full" }];
  const cur = opts.find((o) => o.px === S.previewSize) ? S.previewSize : "custom";
  return html`<select class="tool-select" title="Preview quality: render size of the live preview (the saved wallpaper is always full size)"
    value=${String(cur)} onChange=${(e) => setPreviewSize(Number(e.currentTarget.value))}>
    ${opts.map((o) => html`<option value=${String(o.px)}>${o.label} preview (${o.px}px)</option>`)}
    ${cur === "custom" ? html`<option value="custom" disabled>${S.previewSize}px preview</option>` : null}
  </select>`;
}

function StageTools() {
  const v = S.state.view;
  const zoom = (f) => { v.half_width *= f; commit("view.half_width"); };
  return html`
    <div class="stage-tools">
      <${PreviewQuality} />
      ${v ? html`
        <button type="button" class="tool" title="Zoom in" onClick=${() => zoom(0.5)}><${Icon} name="plus" /></button>
        <button type="button" class="tool" title="Zoom out" onClick=${() => zoom(2)}><${Icon} name="minus" /></button>
        <button type="button" class="tool" title="Reset framing (R)" onClick=${resetView}><${Icon} name="reset-view" /></button>` : null}
      <button type="button" class="tool wide" title="Hold to see the look as it was before your changes (\\)"
        onPointerDown=${startCompare} onPointerUp=${stopCompare} onPointerLeave=${() => S.ui.compare && stopCompare()}>
        Compare
      </button>
    </div>`;
}

/** Suggestions the last render made about its own settings (e.g. more detail on a deep zoom). */
function Hints({ hints }) {
  return html`<div class="hints">${hints.map((h) => html`
    <div class="hint-card" key=${h.key}>
      <span>${h.text}</span>
      ${h.param ? html`<button type="button" class="btn small accent"
        onClick=${() => setPath(`params.${h.param}`, h.value)}>${h.label || "Apply"}</button>` : null}
    </div>`)}</div>`;
}

function StatusPill() {
  const v = S.view;
  const secs = (performance.now() - v.started) / 1000;
  if (v.busy && secs > 0.25) {
    const lbl = v.waiting ? "Waiting for another render" : v.label;
    const pct = v.pct != null && !v.waiting ? ` ${Math.round(v.pct * 100)}%` : "";
    return html`<div class="status busy" style=${{ "--p": v.pct || 0 }}>${lbl}${pct}</div>`;
  }
  const hint = !S.state.view ? "" : layerMode() && S.state.layers.length
    ? "Drag a layer to move it. Scroll over it to resize, or hold Shift to turn it."
    : "Drag to move around and scroll to zoom. Hold Shift while scrolling to turn.";
  return html`<div class="status">${hint ? html`<span class="hint">${hint}</span>` : null}</div>`;
}

function RenderError({ err }) {
  const [open, setOpen] = useState(false);
  return html`
    <div class="render-error">
      <strong>This didn't render.</strong> ${err.message}
      ${err.trace ? html`<button type="button" class="link" onClick=${() => setOpen(!open)}>${open ? "Hide" : "Details"}</button>` : null}
      ${open ? html`<pre>${err.trace}</pre>` : null}
    </div>`;
}
