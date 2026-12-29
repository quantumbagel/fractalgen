// The inspector for one block of a branch: a blend, an effect or an added generator.
//
// `node` is an entry of S.state.pipeline.nodes. `onSelect` gets the graph's id of the block to
// inspect next: "pipe:<id>", or "color" for the main picture. Every edit goes through pipeline.js,
// which refuses one that would break the branches.

import { html, useRef } from "../vendor/preact-htm.js";
import {
  Control,
  Field,
  PaletteField,
  Section,
  Segmented,
  Select,
  Slider,
  TextInput,
  Toggle,
} from "./controls.js";
import { equationOf, paramsFor } from "./graph.js";
import { Icon } from "./icons.js";
import {
  BASE,
  addEffectNode,
  pipelineOf,
  removeNode,
  setNodeEffect,
  setOutput,
  updateNode,
  upstream,
} from "./pipeline.js";
import { S, effectSpec, showError, toast } from "./store.js";
import { STUDIO_KEYS, appliedParams, checkDraft, widen } from "./studio.js";
import { clamp, deepEq } from "./util.js";

const pretty = (name) => {
  const s = String(name).replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};
const blockOf = (ref) => (ref === BASE ? "color" : `pipe:${ref}`);
const titleOf = ({ id, type, effect }) =>
  type === "effect"
    ? effectSpec(effect.op)?.label || pretty(effect.op)
    : pretty(id);

function attempt(edit) {
  try {
    edit();
  } catch (e) {
    showError(e);
  }
}

const update = (id, patch) => attempt(() => updateNode(id, patch));

/** Merge `values` into a generator's params, view or tone; null goes back to the default. */
function setIn(id, table, values, key = Object.keys(values).join()) {
  attempt(() => {
    // Read again, because an edit can arrive before the one before it is drawn.
    const node = pipelineOf().nodes.find((n) => n.id === id);
    const next = Object.entries({ ...node?.[table], ...values }).filter(
      ([, v]) => v != null,
    );
    updateNode(
      id,
      { [table]: next.length ? Object.fromEntries(next) : null },
      `${table}.${key}`,
    );
  });
}

// ---------------------------------------------------------------- blend and effect ----

/** Every picture as a choice. Two with the same title also show their ids. */
function pictures(nodes) {
  const named = nodes.map((n) => ({ value: n.id, label: titleOf(n) }));
  const shared = ({ label }) =>
    named.filter((o) => o.label === label).length > 1;
  return [
    { value: BASE, label: "Color (main picture)" },
    ...named.map((o) =>
      shared(o) ? { ...o, label: `${o.label} (${o.value})` } : o,
    ),
  ];
}

/** Which picture a block reads. The ones made from the block itself would be a loop. */
function Reads({ node, input, doc, extra }) {
  const { nodes } = pipelineOf();
  const options = pictures(nodes).filter(
    (o) => !upstream(nodes, o.value).has(node.id),
  );
  if (input === "mask") options.unshift({ value: "", label: "None" });
  return html`<${Field} label=${pretty(input)} doc=${doc} extra=${extra}>
    <${Select} title=${pretty(input)} value=${node[input] ?? ""} options=${options}
      onChange=${(ref) => update(node.id, { [input]: ref || null })} />
  </${Field}>`;
}

function BlendFields({ node }) {
  const { id, input, top } = node;
  const swap = html`<span class="grow"></span>
    <button
      type="button"
      class="btn ghost small"
      title="Swap Input and Top"
      disabled=${input === top}
      onClick=${() => update(id, { input: top, top: input })}
    >
      <${Icon} name="swap" size=${14} />Swap
    </button>`;
  return html`<${Reads} node=${node} input="input" />
    <${Reads} node=${node} input="top" extra=${swap} />
    <${Field} label="Mode">
      <${Select} title="Mode" value=${node.mode ?? "screen"}
        options=${S.catalog.blend_modes.map((m) => ({ value: m, label: pretty(m) }))}
        onChange=${(mode) => update(id, { mode })} />
    </${Field}>
    <${Field} label="Mix" doc="How much of Top is blended over Input.">
      <${Slider} value=${node.mix ?? 0.5} min=${0} max=${1} step=${0.01}
        onInput=${(v) => update(id, { mix: clamp(v, 0, 1) })} />
    </${Field}>
    <${Reads} node=${node} input="mask"
      doc="Optional. Top shows where this picture is bright, and Input where it is dark." />`;
}

function EffectFields({ node }) {
  const { effect } = node;
  const spec = effectSpec(effect.op);
  const on = effect.enabled !== false;
  const set = (key, v) => attempt(() => setNodeEffect(node.id, key, v));
  return html`<p class="lead">${spec ? spec.doc : "This effect isn’t installed."}</p>
    <${Reads} node=${node} input="input" />
    <${Field} label="Enabled" inline=${true}>
      <${Toggle} value=${on} onChange=${(v) => set("enabled", v)} />
    </${Field}>
    ${
      spec && on
        ? html`${spec.params.map(
              (p) =>
                html`<${Control}
                  key=${p.name}
                  spec=${p}
                  label=${spec.params.length === 1 ? spec.label : p.label}
                  value=${effect[p.name] ?? p.neutral}
                  onChange=${(v) => set(p.name, v)}
                />`,
            )}
            <${Field} label="Mix" doc="Lower it to blend the effect with its input.">
              <${Slider} value=${effect.mix ?? 1} min=${0} max=${1} step=${0.01}
                onInput=${(v) => set("mix", clamp(v, 0, 1))} />
            </${Field}>`
        : null
    }`;
}

// ---------------------------------------------------------------- generator ----

const FIT = [
  { value: "fill", label: "Fill width" },
  { value: "cover", label: "Cover" },
  { value: "contain", label: "Fit all" },
];

/** What the renderer accepts for a custom equation. */
const EQUATION_LIMITS = {
  bailout: [1.01, 1e6],
  degree: [1, 64],
  max_iter: [1, 5000],
};

function Coefficient({ name, value, reach, onInput }) {
  // Widen only when a typed value needs it; following the value would move the thumb mid-drag.
  const ends = useRef([-reach, reach]);
  ends.current = widen(ends.current, value);
  const [min, max] = ends.current;
  return html`<${Field} label=${name}>
    <${Slider} value=${value} min=${min} max=${max} onInput=${onInput} />
  </${Field}>`;
}

/** The formula of an escape-time generator: a named one, or an equation with sliders of its own. */
function Formula({ node, spec, params, set }) {
  const { source = "" } = equationOf({ generator: node.generator, params });
  const custom = !!params.equation;
  const own = (name) => spec.params.find((p) => p.name === name);
  const values = params.coefficients || {};
  const sliders = custom
    ? checkDraft(params.equation).names || Object.keys(values).sort()
    : [];
  const apply = (text) => {
    const draft = checkDraft(text);
    if (draft.error) showError(draft.error);
    else if (draft.source !== source)
      set(appliedParams(params, draft.source, draft.names), "equation");
  };
  return html`<${Field} label="Formula">
      <${Select} title="Formula" value=${custom ? "" : params.formula}
        options=${[...(custom ? [{ value: "", label: "Custom equation" }] : []), ...own("formula").choices]}
        onChange=${(formula) => {
          if (formula)
            set({
              ...Object.fromEntries(STUDIO_KEYS.map((k) => [k, null])),
              formula,
            });
        }} />
    </${Field}>
    <${Field} label="Next z =" doc="Press Enter to apply. A new letter, such as a, becomes a slider.">
      <div
        class="studio studio-inline"
        onKeyDown=${(e) => {
          if (e.key !== "Enter" || e.isComposing) return;
          e.preventDefault();
          e.target.blur(); // which applies it
        }}
      >
        <${TextInput} value=${source} multiline=${true} placeholder="z^2 + c" onCommit=${apply} />
      </div>
    </${Field}>
    ${sliders.map(
      (n) =>
        html`<${Coefficient}
          key=${n}
          name=${n}
          value=${values[n] ?? 0}
          reach=${2}
          onInput=${(v) => set({ coefficients: { ...values, [n]: clamp(v, -1e6, 1e6) } }, `coefficients.${n}`)}
        />`,
    )}
    ${custom ? html`<${Control} spec=${own("julia_mode")} value=${params.julia_mode} onChange=${(v) => set({ julia_mode: v })} />` : null}`;
}

function Frame({ node, spec }) {
  const view = {
    center: [0, 0],
    half_width: 2,
    fit: "fill",
    ...spec.default_view,
    ...node.view,
  };
  const { center, fit, zoom } = view;
  const half = zoom ? 1 / zoom : view.half_width; // code can give either
  const set = (values) => setIn(node.id, "view", values);
  const axis = (i) =>
    html`<div class="sub" key=${i}>
      <span class="sub-label">${["real", "imag"][i]}</span>
      <input
        type="number"
        step=${10 ** Math.floor(Math.log10(half / 5))}
        aria-label=${`Center, ${["real", "imaginary"][i]} part`}
        value=${center[i]}
        onChange=${(e) => {
          const v = parseFloat(e.currentTarget.value) || 0;
          set({ center: i ? [center[0], v] : [v, center[1]] });
        }}
      />
    </div>`;
  return html`<${Section} title="Frame" open=${false}>
    <${Field} label="Zoom" doc="Smaller numbers zoom in further.">
      <${Slider} value=${half} min=${1e-13} max=${10} log=${true}
        onInput=${(v) => set({ half_width: Math.max(1e-14, v), zoom: null })} />
    </${Field}>
    <${Field} label="Center">
      ${
        Array.isArray(center)
          ? html`<div class="vbox">${[0, 1].map(axis)}</div>`
          : html`<${TextInput} value=${String(center)} onCommit=${(v) => set({ center: v })} />`
      }
    </${Field}>
    <${Field} label="Rotation">
      <${Slider} value=${parseFloat(view.rotation) || 0} min=${-180} max=${180} step=${0.5} unit="°"
        onInput=${(v) => set({ rotation: v })} />
    </${Field}>
    <${Field} label="On other screen shapes">
      <${Segmented} value=${fit} options=${FIT} onChange=${(v) => set({ fit: v })} />
    </${Field}>
  </${Section}>`;
}

function SourceFields({ node }) {
  const { id, generator, tone } = node;
  const spec = S.catalog.generators[generator];
  if (!spec) return html`<p class="lead">This generator isn’t installed.</p>`;
  const params = {
    ...Object.fromEntries(spec.params.map((p) => [p.name, p.default])),
    ...node.params,
  };
  const look = { generator, params };
  const escape = generator === "escape_time";
  const custom = escape && !!params.equation;
  const info = S.catalog.coefficients[generator];
  const defaults = info?.defaults[params[info.via]] || {};
  const palette = spec.params.find((p) => p.name === "palette");
  const set = (values, key) => setIn(id, "params", values, key);

  const row = (p) => {
    let value = params[p.name] ?? null,
      kind = p.kind;
    // Code can also give a complex number as text or as a real number.
    if (kind === "complex" && typeof value === "string") kind = "string";
    if (kind === "complex" && typeof value === "number") value = [value, 0];
    const limits = custom && EQUATION_LIMITS[p.name];
    return html`<${Control}
      key=${p.name}
      spec=${{ ...p, kind }}
      value=${value}
      onChange=${(v) =>
        set({
          [p.name]: limits ? clamp(v, ...limits) : v,
          ...(p.name === info?.via && { coeffs: null }), // each map has its own
        })}
    />`;
  };
  const own = [
    ...paramsFor("generator", look),
    ...paramsFor("parameters", look),
  ].filter((p) => !(info && p.name === "coeffs"));
  const colors = paramsFor("color", look);
  const basic = (p) => !p.advanced;
  const more = [
    ...[...own, ...colors].filter((p) => p.advanced),
    ...(custom
      ? spec.params.filter((p) => p.name === "bailout" || p.name === "degree")
      : []),
  ];

  return html`<p class="lead">${spec.description || pretty(generator)}</p>
    ${escape ? html`<${Formula} node=${node} spec=${spec} params=${params} set=${set} />` : null}
    ${own.filter(basic).map(row)}
    ${Object.keys(defaults)
      .sort()
      .map(
        (k) =>
          html`<${Coefficient}
            key=${`${params[info.via]}.${k}`}
            name=${k}
            value=${params.coeffs?.[k] ?? defaults[k]}
            reach=${Math.max(1, 3 * Math.abs(defaults[k]))}
            onInput=${(v) => set({ coeffs: { ...params.coeffs, [k]: v } }, `coeffs.${k}`)}
          />`,
      )}
    ${
      palette || colors.some(basic)
        ? html`<${Section} title="Color">
            ${
              palette
                ? html`<${Field} label=${palette.label}>
                    <${PaletteField} value=${node.palette ?? palette.default}
                      onChange=${(v) => update(id, { palette: v })} />
                  </${Field}>`
                : null
            }
            ${colors.filter(basic).map(row)}
          </${Section}>`
        : null
    }
    ${spec.uses_view ? html`<${Frame} node=${node} spec=${spec} />` : null}
    <${Section} title="Exposure" open=${!!tone}>
      ${S.catalog.tone_ops.map(
        (op) =>
          html`<${Control}
            key=${op.name}
            spec=${op}
            value=${tone?.[op.name] ?? op.neutral}
            onChange=${(v) => setIn(id, "tone", { [op.name]: deepEq(v, op.neutral) ? null : v })}
          />`,
      )}
    </${Section}>
    ${more.length ? html`<${Section} title="More settings" count=${more.length} open=${false}>${more.map(row)}</${Section}>` : null}`;
}

// ---------------------------------------------------------------- panel ----

function Actions({ node, onSelect }) {
  const { id } = node;
  const { nodes, output } = pipelineOf();
  const effects = {};
  for (const e of S.catalog.effects) (effects[e.category] ||= []).push(e);

  const remove = () =>
    attempt(() => {
      const next = removeNode(id);
      const left = new Set(pipelineOf().nodes.map((n) => n.id));
      const others = nodes.filter((n) => n.id !== id && !left.has(n.id));
      if (others.length)
        toast(
          `Removed ${titleOf(node)}, and what needed it: ${others.map(titleOf).join(", ")}.`,
        );
      onSelect(blockOf(next));
    });

  return html`${upstream(nodes, output).has(id) ? null : html`<p class="muted small">Unused: nothing connects this to the output.</p>`}
    <div class="btn-row">
      <button
        type="button"
        class="btn"
        disabled=${id === output}
        title="The output is the picture that layers and final effects are added to"
        onClick=${() => attempt(() => setOutput(id))}
      >
        ${id === output ? "This is the output" : "Use as output"}
      </button>
      <select
        title="Add an effect after this block"
        value=""
        onChange=${(e) => {
          const op = e.currentTarget.value;
          e.currentTarget.value = "";
          if (op) attempt(() => onSelect(blockOf(addEffectNode(id, op))));
        }}
      >
        <option value="">Add effect…</option>
        ${Object.entries(effects).map(
          ([category, list]) =>
            html`<optgroup key=${category} label=${pretty(category)}>
              ${list.map((e) => html`<option key=${e.name} value=${e.name}>${e.label}</option>`)}
            </optgroup>`,
        )}
      </select>
      <button
        type="button"
        class="btn"
        title=${node.type === "source" ? "Effects and blends that can’t work without it go too" : "What reads this block will read its input instead"}
        onClick=${remove}
      >
        Remove
      </button>
    </div>`;
}

const FIELDS = {
  source: SourceFields,
  effect: EffectFields,
  blend: BlendFields,
};

export function BranchPanel({ node, onSelect }) {
  const Fields = FIELDS[node?.type];
  if (!Fields) return null;
  return html`<div class="panel" key=${node.id}>
    <${Fields} node=${node} />
    <${Actions} node=${node} onSelect=${onSelect} />
  </div>`;
}
