// Both workspaces edit the same document. Only graph selection and layout live outside its history.
import { html, useEffect, useState } from "../vendor/preact-htm.js";
import {
  Canvas,
  adopt,
  around,
  axesFor,
  sketch,
  sketchExtents,
  valueOf,
} from "./explore.js";
import { paletteStops } from "./controls.js";
import { deepClone, fmtNum } from "./util.js";
import { GraphEditor, buildGraph, equationOf } from "./graph.js";
import { SourceEditor } from "./source.js";
import { BranchPanel } from "./branch.js";
import { Stage, StageTools } from "./preview.js";
import {
  ColorPanel,
  EffectsPanel,
  FramePanel,
  LayersPanel,
  LookPanel,
} from "./panels.js";
import { Icon } from "./icons.js";
import {
  S,
  emit,
  makeVariations,
  shareLink,
  startCompare,
  stopCompare,
} from "./store.js";

const mobile = () => matchMedia("(max-width: 800px)").matches;

export function switchWorkspace(mode) {
  S.ui.focusPreview = false;
  S.ui.workspace = mode;
  emit();
}

export function selectBlock(id, inspect = false) {
  const ui = S.ui;
  ui.block = id;
  ui.selected = id.startsWith("layer:") ? id.slice(6) : null;
  ui.tab = ui.selected
    ? "layers"
    : id.startsWith("fx:")
      ? "effects"
      : ["frame", "layers", "color", "effects"].includes(id)
        ? id
        : "look";
  ui.filter = "";
  if (inspect) switchWorkspace(mobile() ? "inspect" : "graph");
  else emit();
}

export function Modes({ compact }) {
  const current =
    S.ui.workspace === "inspect" && !compact ? "graph" : S.ui.workspace;
  const modes = compact ? ["graph", "code", "inspect"] : ["graph", "code"];
  return html`<nav class="work-modes" aria-label="Workspace">
    ${modes.map(
      (id) =>
        html`<button
          type="button"
          key=${id}
          aria-pressed=${id === current}
          data-mode=${id}
          onClick=${() => switchWorkspace(id)}
        >
          <${Icon}
            name=${id}
          />${id === "graph" ? "Graph" : id === "code" ? "Code" : "Inspect"}
          ${id === "code" && S.ui.sourceDirty ? html`<span class="draft-dot" title="Unapplied code" aria-label="Unapplied code"></span>` : null}
        </button>`,
    )}
  </nav>`;
}

function OutputPanel({ ScreenPicker }) {
  return html`<div class="panel output-panel">
    <${ScreenPicker} />
    <div class="btn-row">
      <button
        class="btn primary"
        onClick=${() => {
          S.ui.overlay = "export";
          emit();
        }}
      >
        Export wallpaper
      </button>
      <button
        class="btn"
        onClick=${() => {
          S.ui.overlay = "save";
          emit();
        }}
      >
        Save as recipe
      </button>
      ${S.catalog.platform === "web" && html`<button class="btn" onClick=${shareLink}>Share link</button>`}
    </div>
    <p class="muted">Preview quality doesn’t limit your export resolution.</p>
  </div>`;
}

function Inspector({ selected, ScreenPicker }) {
  const graph = buildGraph();
  const node = graph.nodes.find((n) => n.id === selected);
  const type =
    node?.type ||
    (selected === "layers"
      ? "layer"
      : selected === "effects"
        ? "effect"
        : "generator");
  const choices = [
    ...graph.nodes,
    { id: "layers", title: "All layers" },
    { id: "effects", title: "All effects" },
  ];
  const View =
    {
      frame: FramePanel,
      layer: LayersPanel,
      effect: EffectsPanel,
      color: ColorPanel,
      output: OutputPanel,
      pipeline: BranchPanel,
    }[type] || LookPanel;
  return html`<aside class="inspector" aria-label="Block inspector">
    <div class="inspect-bar">
      <select
        aria-label="Inspect block"
        value=${selected}
        onChange=${(e) => selectBlock(e.currentTarget.value)}
      >
        ${choices.map((n) => html`<option key=${n.id} value=${n.id}>${n.title}</option>`)}
      </select>
      <span class="grow"></span>
      ${type === "generator" ? html`<span class="block-caption">${S.state.generator.replace(/_/g, " ")}</span>` : null}
      <button class="btn ghost small" onClick=${() => switchWorkspace("code")}>
        <${Icon} name="code" /> Edit code
      </button>
    </div>
    <div class="panel-scroll" key=${selected}>
      <${View}
        block=${type}
        node=${node?.item}
        selected=${node?.item?.id}
        ScreenPicker=${ScreenPicker}
        onSelect=${selectBlock}
      />
    </div>
  </aside>`;
}

function Splitter({ value, onChange }) {
  const set = (n) => onChange(Math.max(35, Math.min(68, n)));
  return html`<div
    class="work-splitter"
    role="separator"
    aria-orientation="vertical"
    aria-label="Workspace width"
    tabindex="0"
    aria-valuemin="35"
    aria-valuemax="68"
    aria-valuenow=${Math.round(value)}
    onPointerDown=${(e) => e.currentTarget.setPointerCapture(e.pointerId)}
    onPointerMove=${(e) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      const bounds = e.currentTarget.parentElement.getBoundingClientRect();
      set((100 * (e.clientX - bounds.left)) / bounds.width);
    }}
    onDblClick=${() => set(56)}
    onKeyDown=${(e) => {
      if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      e.preventDefault();
      e.stopPropagation();
      set(value + (e.key === "ArrowRight" ? 2 : -2));
    }}
  ></div>`;
}

// Sketch only the applied equation, never a half-written draft or a second full render.
function CompareStrip() {
  const { params, view, palette, width, height } = S.state;
  const { source, julia, bailout } = equationOf();
  const [pick, setPick] = useState("");
  const [result, setResult] = useState(null);
  const effective =
    source && view
      ? {
          ...params,
          equation: source,
          julia_mode: julia,
          bailout,
          degree: params.equation
            ? params.degree
            : S.catalog.formula_templates[params.formula]?.degree,
        }
      : null;
  const axes = effective ? axesFor(effective) : [];
  const axis = axes.includes(pick) ? pick : axes[0];
  const aspect = width / height;
  const key = axis && JSON.stringify([axis, effective, view, palette, aspect]);
  useEffect(() => {
    if (!axis) return;
    let active = true;
    const timer = setTimeout(async () => {
      const center = valueOf(effective, axis);
      const [low, , high] = around(center, axis, 0.5);
      const [min, , max] = around(center, axis);
      const cells = [min, low, center, high, max].map((v) => ({ values: [v] }));
      try {
        const look = {
          params: deepClone(effective),
          view: deepClone(view),
          extents: sketchExtents(view, aspect, 16 / 9),
          stops: paletteStops(palette),
          positions: palette?.positions,
        };
        await sketch(
          { ids: [axis], cells, width: 96, height: 54 },
          look,
          () => active,
          () => {},
        );
        if (active) setResult({ key, cells });
      } catch {
        if (active) setResult({ key, error: true });
      }
    }, 200);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [key]);
  if (!axis) return null;
  const current = result?.key === key ? result : null;
  return html`<section class="sweep" aria-label="Compare values">
    <div class="hbox">
      <strong>Compare values</strong><span class="grow"></span>
      <span class="muted small">Approximate</span>
      <select
        aria-label="Vary parameter"
        value=${axis}
        onChange=${(e) => setPick(e.currentTarget.value)}
      >
        ${axes.map((name) => html`<option value=${name}>${name}</option>`)}
      </select>
    </div>
    <div class="sweep-row">
      ${
        current?.cells
          ? current.cells.map(
              ({ values, pixels }, i) =>
                html` <button
                  type="button"
                  disabled=${S.ui.sourceDirty || i === 2}
                  aria-current=${i === 2 ? "true" : null}
                  onClick=${() => adopt([axis], values)}
                  title=${S.ui.sourceDirty ? "Apply or revert the draft first" : `Use ${axis} = ${values[0]}`}
                >
                  <${Canvas} pixels=${pixels} width=${96} height=${54} />
                  <span>${fmtNum(values[0])}</span>
                </button>`,
            )
          : html`<span class="muted"
              >${current?.error ? "Sketches unavailable" : "Sketching…"}</span
            >`
      }
    </div>
  </section>`;
}

export function Workspace({ compact, ScreenPicker }) {
  const ui = S.ui;
  const code = ui.workspace === "code";
  const graph = !code && (!compact || ui.workspace !== "inspect");
  const focus = ui.focusPreview;
  const [width, setWidth] = useState(56);
  const selected = ui.selected
    ? `layer:${ui.selected}`
    : ui.tab === "layers"
      ? "layers"
      : ui.block;
  const group = ["layers", "effects"].includes(selected);
  const inspect = !focus && !code && (!compact || !graph);
  return html`<main
    class=${`workspace${focus ? " focus-preview" : ""}${code ? " coding" : ""}`}
    style=${{ "--left": `${width}%` }}
  >
    <div class="work-editors" hidden=${focus || (compact && inspect)}>
      <div class="work-pane" hidden=${!graph}>
        <${GraphEditor}
          active=${graph && !focus}
          selected=${group ? null : selected}
          onSelect=${selectBlock}
        />
      </div>
      <div class="work-pane" hidden=${!code}>
        <${SourceEditor} active=${code && !focus} />
      </div>
    </div>
    ${!compact && !focus && html`<${Splitter} value=${width} onChange=${setWidth} />`}
    <section class="monitor" aria-label="Output">
      <div class="monitor-bar">
        <strong>Output</strong><span class="grow"></span>
        ${
          compact
            ? html`<button
                type="button"
                class="btn ghost"
                onPointerDown=${startCompare}
                onPointerUp=${stopCompare}
                onPointerLeave=${stopCompare}
                onPointerCancel=${stopCompare}
              >
                Compare
              </button>`
            : html`<${StageTools} />`
        }
        <button
          type="button"
          class="icon-btn"
          title=${focus ? "Back to editor" : "Expand preview"}
          aria-pressed=${focus}
          onClick=${() => {
            ui.focusPreview = !focus;
            emit();
          }}
        >
          <${Icon} name=${focus ? "x" : "expand"} size=${18} />
        </button>
      </div>
      <${Stage} />
      ${!compact && code && !focus && html`<${CompareStrip} />`}
      ${
        !compact &&
        code &&
        !focus &&
        html`<div class="code-actions">
          <button class="btn ghost" onClick=${() => makeVariations()}>
            <${Icon} name="dice" /> Variations
          </button>
          <span class="grow"></span
          ><span class="muted"
            >${ui.sourceDirty ? "Preview shows applied code" : "Synced with graph"}</span
          >
        </div>`
      }
    </section>
    ${inspect && html`<${Inspector} selected=${selected} ScreenPicker=${ScreenPicker} />`}
    ${compact && !focus ? html`<${Modes} compact=${true} />` : null}
  </main>`;
}
