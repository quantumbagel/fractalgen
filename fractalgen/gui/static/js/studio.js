// Formula Studio: edit the escape-time equation inline, tune its sliders and evolve it.
//
// A draft lives here until it is applied, so a half-typed equation never reaches the
// renderer and the preview keeps showing the last valid one. `params.formula` is never
// changed by editing: clearing `params.equation` brings the named formula back.
//
// The equations behind the named formulas come from the catalog (`formula_templates`). A plugin
// formula that has none there is opaque: it can be replaced by an equation, but not edited as one.

import {
  html,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "../vendor/preact-htm.js";
import { Field, Select, Slider, Toggle } from "./controls.js";
import { analyzeEquation, mutations } from "./equation.js";
import { Explore } from "./explore.js";
import { Icon } from "./icons.js";
import { S, commit, emit, isModified, resetPath, setPath } from "./store.js";
import { clamp, deepClone, finiteNum, fmtNum } from "./util.js";

export const STUDIO_KEYS = [
  "equation",
  "coefficients",
  "julia_mode",
  "bailout",
  "degree",
];
export const MAX_LENGTH = 256;
const MAX_VALUE = 1e6; // the largest slider value the renderer accepts
const NEW_SLIDER = 1; // 0 would blank out products such as a*z^2
const MUTATIONS = 6;

/** `{source, julia, bailout, degree}` of a named formula, or null when the catalog has no equation for it. */
const templateFor = (formula) => {
  const templates = S.catalog?.formula_templates;
  return templates && Object.hasOwn(templates, formula)
    ? templates[formula]
    : null;
};
const pretty = (name) => String(name || "preset").replace(/_/g, " ");

// ---------------------------------------------------------------- pure helpers ----

const usesName = (source, name) =>
  (source.match(/[A-Za-z_]\w*/g) || []).includes(name);

/** Whether the current formula reads `c` or `k` as a setting. Unknown plugin formulas might. */
export function usesParam(name, params) {
  const preset = templateFor(params.formula);
  const source = params.equation || preset?.source;
  if (!source) return true;
  const julia = params.equation ? params.julia_mode : preset.julia;
  return usesName(source, name) && (name !== "c" || !!julia); // otherwise c is the pixel
}

/** `{source, names, error}` for a draft; `names` is null when it is invalid. */
export function checkDraft(draft) {
  const source = draft.trim().replace(/\s+/g, " ");
  const fail = (error) => ({ source, names: null, error });
  if (!source) return fail("Write an equation first, for example z^2 + c.");
  if (source.length > MAX_LENGTH) {
    return fail(
      `This is ${source.length} characters long. Shorten it to ${MAX_LENGTH} or fewer.`,
    );
  }
  try {
    return { source, names: analyzeEquation(source), error: null };
  } catch (e) {
    return fail(e.message || "This equation could not be read.");
  }
}

/** The studio params that show `source`: settings carry over, and only its own sliders remain. */
export function appliedParams(params, source, names) {
  const start = params.equation
    ? {
        julia: params.julia_mode,
        bailout: params.bailout,
        degree: params.degree,
      }
    : templateFor(params.formula) || {};
  const old = params.coefficients || {};
  return {
    equation: source,
    coefficients: Object.fromEntries(
      names.map((n) => [n, finiteNum(old[n]) ?? NEW_SLIDER]),
    ),
    julia_mode: !!start.julia,
    bailout: start.bailout ?? 2,
    degree: start.degree ?? 2,
  };
}

/** Insert `token` at a selection. A function such as `sin()` wraps it, with the caret inside. */
export function insertToken(text, start, end, token) {
  const call = token.endsWith("()");
  const picked = text.slice(start, end);
  const added = call ? `${token.slice(0, -1)}${picked})` : token;
  return {
    text: text.slice(0, start) + added + text.slice(end),
    caret: start + added.length - (call && !picked ? 1 : 0),
  };
}

/** The name that the caret touches, or that holds the whole selection. */
export function nameAt(text, start, end = start) {
  for (const { 0: name, index } of text.matchAll(/[A-Za-z_]\w*/g)) {
    if (start >= index && end <= index + name.length) return name;
  }
  return null;
}

/** The sliders of the custom equation in `params`. */
const sliderNames = ({ equation, coefficients }) =>
  checkDraft(equation || "").names || Object.keys(coefficients || {}).sort();

/** `ends` stretched to hold `value`: only just for a chosen range, with room to spare for the usual one. */
export function widen([lo, hi], value, chosen) {
  if (value >= lo && value <= hi) return [lo, hi];
  if (chosen) return [Math.min(lo, value), Math.max(hi, value)];
  const reach = Math.min(MAX_VALUE, Math.abs(value) * 2);
  return [-reach, reach];
}

// ---------------------------------------------------------------- slider ranges ----

// Where a slider starts and stops is a preference of this browser, never part of the recipe:
// `{"look/a": [min, max]}`.
const RANGES_KEY = "fractalgen.ranges";
let ranges = null;

const isRange = (range) =>
  Array.isArray(range) &&
  range.length === 2 &&
  range.every((v) => finiteNum(v) !== null && Math.abs(v) <= MAX_VALUE) &&
  range[0] < range[1];
const rangeKey = (name) => `${S.state.recipe || S.state.generator}/${name}`;

function storedRanges() {
  try {
    const stored = JSON.parse(localStorage.getItem(RANGES_KEY));
    return stored && typeof stored === "object" ? stored : {};
  } catch (_) {
    return {}; // private mode, or not ours
  }
}

/** The `[min, max]` chosen for a slider of this look, or null. */
export function rangeOf(name) {
  ranges ??= storedRanges();
  const range = ranges[rangeKey(name)];
  return isRange(range) ? range : null;
}

/** Remember a slider's `[min, max]` in this browser; null goes back to the usual one. */
export function keepRange(name, range) {
  ranges = { ...ranges, ...storedRanges() }; // another tab may have saved some
  if (range) ranges[rangeKey(name)] = range;
  else delete ranges[rangeKey(name)];
  try {
    localStorage.setItem(RANGES_KEY, JSON.stringify(ranges));
  } catch (_) {
    /* private mode: they last until the page closes */
  }
  emit();
}

// ---------------------------------------------------------------- session ----

let session = { key: null, equation: "", draft: "", open: false, trail: [] };

/** The draft for what is on screen; undo, a new look or another formula replaces it. */
function currentSession() {
  const st = S.state;
  const key = `${st.recipe}|${st.generator}|${st.params.formula}`;
  const equation = st.params.equation || "";
  if (session.key !== key || session.equation !== equation) {
    session = {
      key,
      equation,
      trail: [],
      draft: equation || templateFor(st.params.formula)?.source || "z^2 + c",
      open: session.key === key && session.open,
    };
  }
  return session;
}

function setDraft(text) {
  session.draft = text;
  emit();
}

function putParams(values) {
  const { params } = S.state;
  for (const [k, v] of Object.entries(values)) {
    if (v === undefined) delete params[k];
    else params[k] = deepClone(v);
  }
}

const pickParams = (from, keys = STUDIO_KEYS) =>
  Object.fromEntries(keys.map((k) => [k, deepClone(from?.[k])]));

function show(values) {
  putParams(values);
  session.equation = values.equation || "";
  if (session.equation) session.draft = session.equation;
  commit();
}

function usePreset(formula = S.state.params.formula) {
  const base = S.baseline?.params;
  // A look saved with an equation has no preset values of its own to go back to.
  const values = base?.equation
    ? {
        equation: "",
        coefficients: {},
        julia_mode: false,
        bailout: 2,
        degree: 2,
      }
    : pickParams(base);
  putParams({ ...values, formula });
  session.open = false;
  commit();
}

function resetFormula() {
  putParams(pickParams(S.baseline?.params, ["formula", ...STUDIO_KEYS]));
  commit();
}

function tryMutation(step) {
  putParams(step.before);
  const { source, names } = step.options[step.index];
  show(appliedParams(S.state.params, source, names));
}

function evolve(source) {
  let options = [];
  try {
    options = mutations(source, MUTATIONS)
      .map(checkDraft)
      .filter((m) => m.names && m.source !== source);
  } catch (_) {
    /* reported below */
  }
  session.stuck = !options.length;
  if (session.stuck) {
    emit();
    return;
  }
  const step = { before: pickParams(S.state.params), options, index: 0 };
  session.trail.push(step);
  tryMutation(step);
}

function nextMutation() {
  const step = session.trail.at(-1);
  step.index = (step.index + 1) % step.options.length;
  tryMutation(step);
}

function undoMutation() {
  const { before } = session.trail.pop();
  session.open = true;
  if (!before.equation)
    session.draft = templateFor(S.state.params.formula)?.source || "z^2 + c";
  show(before);
}

// The name under the caret, or whose slider has the focus. It lives here because the equation
// and its sliders can be in different parts of the page.
let hot = null;

function setHot(name) {
  if (hot === name) return;
  hot = name;
  emit();
}

const startOf = (name) =>
  finiteNum(S.baseline?.params?.coefficients?.[name]) ?? NEW_SLIDER;

const setCoefficient = (name, v) =>
  setPath(
    "params.coefficients",
    {
      ...S.state.params.coefficients,
      [name]: clamp(v, -MAX_VALUE, MAX_VALUE),
    },
    `coefficients.${name}`,
  );

// ---------------------------------------------------------------- components ----

/**
 * The formula picker, plus the studio once it is opened or an equation is in use.
 * `inline` is the compact version for a graph block's inspector. It shows the equation of any
 * formula that has one straight away, and folds away what is not in use.
 */
export function FormulaStudio({ spec, inline = false }) {
  const { params } = S.state;
  const s = currentSession();
  const active = !!params.equation;
  const editing = active || s.open || (inline && !!templateFor(params.formula));
  const root = useRef(null);
  const focus = useRef(null);
  useLayoutEffect(() => {
    if (!focus.current) return;
    const find = (selector) => root.current?.querySelector(selector);
    (find(focus.current) || find("select"))?.focus();
    focus.current = null;
  });
  const close = (action) => {
    focus.current = ".studio-open";
    action();
  };

  return html`<div ref=${root}>
    <${Field} label=${spec.label} doc=${inline ? "" : spec.doc} modified=${isModified("params.formula") || isModified("params.equation")}
      onReset=${resetFormula}>
      <div class="studio-pick">
        <${Select} title="Formula" value=${active ? "" : params.formula}
          options=${[...(active ? [{ value: "", label: "Custom equation" }] : []), ...(spec.choices || [])]}
          onChange=${(v) => {
            if (v) usePreset(v);
          }} />
        ${
          inline && active
            ? html`<button
                type="button"
                class="btn"
                onClick=${() => close(() => usePreset())}
              >
                Back to ${pretty(params.formula)}
              </button>`
            : null
        }
        ${
          editing
            ? null
            : html`<button
                type="button"
                class="btn studio-open"
                onClick=${() => {
                  focus.current = "textarea";
                  s.open = true;
                  emit();
                }}
              >
                ${inline ? "Write an equation" : "Edit equation"}
              </button>`
        }
      </div>
      ${
        inline && !editing
          ? html`<div class="studio-message">
              There is no equation to edit, because ${pretty(params.formula)} is
              drawn by its own code.
            </div>`
          : null
      }
    </${Field}>
    ${
      editing && !inline
        ? html`<section class="studio" aria-label="Formula Studio">
            <${Editor} s=${s} active=${active} onClose=${close} />
            ${active ? html`<${Tuning} /><${Explore} />` : null}
            <${Evolve} s=${s} />
          </section>`
        : null
    }
    ${
      editing && inline
        ? html`<section
            class="studio studio-inline"
            aria-label="Formula Studio"
          >
            <${InlineEditor} s=${s} active=${active} onClose=${close} />
            ${active ? html`<${FormulaParameters} /><${EscapeSettings} />` : null}
            <details class="how-made studio-more">
              <summary>${active ? "Explore and evolve" : "Evolve"}</summary>
              ${active ? html`<${Explore} />` : null}
              <${Evolve} s=${s} />
            </details>
          </section>`
        : null
    }
  </div>`;
}

const TOKENS = [
  "z",
  "c",
  "zp",
  "k",
  "n",
  "i",
  "^",
  "sin()",
  "cos()",
  "exp()",
  "abs()",
  "re()",
  "im()",
  "conj()",
  "fold()",
];

function Tokens({ onInsert }) {
  return html`<div
    class="studio-tokens"
    role="group"
    aria-label="Insert into the equation"
  >
    ${TOKENS.map(
      (t) =>
        html`<button
          type="button"
          key=${t}
          aria-label=${`Insert ${t}`}
          onPointerDown=${(e) => e.preventDefault()}
          onClick=${() => onInsert(t)}
        >
          ${t.replace("()", "")}
        </button>`,
    )}
  </div>`;
}

const Help = () =>
  html`<details class="how-made">
    <summary>What you can write</summary>
    <dl class="studio-help">
      <dt>z, zp</dt>
      <dd>The point now, and one step earlier</dd>
      <dt>c</dt>
      <dd>The pixel’s position, or one constant for a Julia set</dd>
      <dt>k, n</dt>
      <dd>The extra ingredient, and the step number</dd>
      <dt>a, b, t…</dt>
      <dd>Any other single letter becomes a slider, up to 8</dd>
      <dt>i, pi, e</dt>
      <dd>Constants</dd>
      <dt>^</dt>
      <dd>Whole powers from 1 to 8</dd>
      <dt>fold(z)</dt>
      <dd>Makes both parts of z positive, like the Burning Ship</dd>
      <dt>conj, re, im</dt>
      <dd>Mirror image, real part, imaginary part</dd>
      <dt>2*z</dt>
      <dd>Multiplication always needs a *</dd>
    </dl>
  </details>`;

const Count = ({ source }) =>
  source.length > 200
    ? html`<span class="studio-count">${source.length}/${MAX_LENGTH}</span>`
    : null;

/**
 * What both editors share: the draft's checks, its actions and the props of its text box.
 * `asIs` lets a draft be applied without any edits.
 */
function useDraft(s, active, asIs) {
  const { formula } = S.state.params;
  const input = useRef(null);
  const caret = useRef(null);
  const [settled, setSettled] = useState(s.draft);
  const { source, names, error } = checkDraft(s.draft);
  const applied = s.equation || templateFor(formula)?.source || "z^2 + c";
  const dirty = source !== applied;
  const canApply = dirty || asIs;

  // Typing passes through invalid states, so wait for a pause before calling one an error.
  useEffect(() => {
    const t = setTimeout(() => setSettled(s.draft), 500);
    return () => clearTimeout(t);
  }, [s.draft]);
  useLayoutEffect(() => {
    if (caret.current === null) return;
    input.current.focus();
    input.current.setSelectionRange(caret.current, caret.current);
    caret.current = null;
  });

  const apply = () => {
    if (error) {
      setSettled(s.draft);
      input.current.focus();
    } else if (canApply) {
      s.trail = [];
      show(appliedParams(S.state.params, source, names));
    }
  };
  const insert = (token) => {
    const el = input.current;
    const next = insertToken(
      s.draft,
      el.selectionStart,
      el.selectionEnd,
      token,
    );
    caret.current = next.caret;
    setDraft(next.text);
  };

  const showError = error && settled === s.draft;
  let note = "";
  if (error) note = "";
  else if (dirty)
    note = names.length
      ? `Ready to apply. Sliders: ${names.join(", ")}.`
      : "Ready to apply.";
  else if (!active && !templateFor(formula))
    note = `The equation behind ${pretty(formula)} isn’t available here, so this starts from z^2 + c.`;

  const cancel = () => {
    s.open = false;
    s.draft = applied;
    emit();
  };
  const box = {
    ref: input,
    value: s.draft,
    spellcheck: false,
    autocomplete: "off",
    autocapitalize: "off",
    autocorrect: "off",
    enterkeyhint: "go",
    "aria-invalid": showError ? "true" : "false",
    onInput: (e) => setDraft(e.currentTarget.value),
    onKeyDown: (e) => {
      if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        apply();
      }
    },
  };
  return {
    source,
    names,
    applied,
    dirty,
    canApply,
    showError,
    message: showError
      ? [
          `${error} `,
          html`<span class="muted"
            >${"The picture still shows the last equation that worked."}</span
          >`,
        ]
      : note,
    box,
    apply,
    insert,
    cancel,
  };
}

function Editor({ s, active, onClose }) {
  const { formula } = S.state.params;
  const draft = useDraft(s, active, !active);
  const { showError, dirty } = draft;

  return html` <div class="studio-editor">
    <div class="studio-label">
      <label for="studio-equation">Next z =</label>
      <${Count} source=${draft.source} />
    </div>
    <textarea
      id="studio-equation"
      rows="2"
      class=${showError ? "bad" : ""}
      aria-describedby="studio-message"
      ...${draft.box}
    />
    <${Tokens} onInsert=${draft.insert} />
    <div
      id="studio-message"
      class=${`studio-message${showError ? " error" : ""}`}
      aria-live="polite"
    >
      ${draft.message}
    </div>
    <div class="row-actions">
      <button
        type="button"
        class="btn primary"
        aria-disabled=${draft.canApply ? "false" : "true"}
        onClick=${draft.apply}
      >
        Apply
      </button>
      ${dirty ? html`<button type="button" class="btn" onClick=${() => setDraft(draft.applied)}>Discard edits</button>` : null}
      ${
        active
          ? html`<button
              type="button"
              class="btn"
              onClick=${() => onClose(() => usePreset())}
            >
              Back to ${pretty(formula)}
            </button>`
          : html`<button
              type="button"
              class="btn"
              onClick=${() => onClose(draft.cancel)}
            >
              Cancel
            </button>`
      }
    </div>
    <${Help} />
  </div>`;
}

/**
 * The equation with its sliders' letters marked. The marks are a copy of the text behind the
 * text box, so what is typed stays plain text in an ordinary control.
 */
function InlineEditor({ s, active, onClose }) {
  const { params } = S.state;
  const opaque = !active && !templateFor(params.formula);
  const draft = useDraft(s, active, opaque);
  const { showError, dirty } = draft;
  const [symbols, setSymbols] = useState(false);
  const sliders = draft.names || sliderNames(params);
  useEffect(() => () => setHot(null), []);

  const place = ({ target }) =>
    setHot(nameAt(target.value, target.selectionStart, target.selectionEnd));
  // A button that goes away would take the keyboard focus with it.
  const then = (action) => (e) => {
    action();
    if (!e.detail) draft.box.ref.current?.focus();
  };
  const hint =
    active || dirty || opaque
      ? ""
      : "Edit it and press Enter. A new letter, such as a, becomes a slider.";

  return html`<div class="studio-editor">
    <div class="studio-label">
      <label for="studio-inline-equation">Next z =</label>
      <${Count} source=${draft.source} />
    </div>
    <div class=${`studio-code${showError ? " bad" : ""}`} onInput=${place}>
      <div class="studio-marks" aria-hidden="true">
        ${s.draft
          .split(/([A-Za-z_]\w*)/)
          .map((t, i) =>
            i % 2 && sliders.includes(t)
              ? html`<mark class=${t === hot ? "on" : ""}>${t}</mark>`
              : t,
          )}${"\u200b"}
      </div>
      <textarea
        id="studio-inline-equation"
        rows="1"
        aria-describedby="studio-inline-message"
        ...${draft.box}
        onKeyUp=${place}
        onClick=${place}
        onSelect=${place}
        onFocus=${place}
        onBlur=${() => setHot(null)}
      />
    </div>
    <div class="studio-bar">
      <button
        type="button"
        class="btn ghost small"
        aria-expanded=${symbols ? "true" : "false"}
        onClick=${() => setSymbols(!symbols)}
      >
        Symbols
        <${Icon} name=${symbols ? "chevron-up" : "chevron-down"} size=${14} />
      </button>
      <span class="grow"></span>
      ${opaque ? html`<button type="button" class="btn small" onClick=${() => onClose(draft.cancel)}>Cancel</button>` : null}
      ${dirty ? html`<button type="button" class="btn small" onClick=${then(() => setDraft(draft.applied))}>Discard</button>` : null}
      ${draft.canApply ? html`<button type="button" class="btn primary small" onClick=${then(draft.apply)}>Apply</button>` : null}
    </div>
    ${symbols ? html`<${Tokens} onInsert=${draft.insert} /><${Help} />` : null}
    <div
      id="studio-inline-message"
      class=${`studio-message${showError ? " error" : ""}`}
      aria-live="polite"
    >
      ${draft.message || hint}
    </div>
  </div>`;
}

/**
 * The sliders of the custom equation in use, and nothing else. It draws nothing when there are
 * none, and shares its highlight and ranges with `FormulaStudio` wherever that is on the page.
 */
export function FormulaParameters() {
  const { generator, params } = S.state;
  const [editing, setEditing] = useState(false);
  useEffect(() => () => setHot(null), []);
  const names =
    generator === "escape_time" && params.equation ? sliderNames(params) : [];
  if (!names.length) return null;
  return html`<div
    class="studio-params"
    role="group"
    aria-label="Equation sliders"
  >
    ${names.map(
      (n) =>
        html`<${CompactCoefficient}
          key=${rangeKey(n)}
          name=${n}
          value=${finiteNum(params.coefficients?.[n]) ?? 0}
          editing=${editing}
        />`,
    )}
    <div class="studio-bar">
      <button
        type="button"
        class="btn ghost small"
        aria-expanded=${editing ? "true" : "false"}
        onClick=${() => setEditing(!editing)}
      >
        ${editing ? "Done" : "Edit ranges"}
      </button>
      ${editing ? html`<span class="muted small">Kept in this browser, not in the look</span>` : null}
    </div>
  </div>`;
}

function CompactCoefficient({ name, value, editing }) {
  const chosen = rangeOf(name);
  // The ends never follow the value back in: that would move the thumb mid-drag.
  const held = useRef({});
  if (held.current.from !== String(chosen))
    held.current = { from: String(chosen), ends: chosen || [-2, 2] };
  const ends = widen(held.current.ends, value, !!chosen);
  held.current.ends = ends;
  const step = Number(`1e${Math.floor(Math.log10((ends[1] - ends[0]) / 200))}`);
  const start = startOf(name);
  // Safari does not focus a slider that is dragged, so the drag itself has to light it up.
  const release = (e) => {
    if (!e.currentTarget.contains(document.activeElement)) setHot(null);
  };
  return html`<div
    class=${`studio-param${hot === name ? " on" : ""}`}
    role="group"
    aria-label=${`Slider ${name}`}
    onfocusin=${() => setHot(name)}
    onfocusout=${() => setHot(null)}
    onPointerDown=${() => setHot(name)}
    onPointerUp=${release}
    onPointerCancel=${release}
    onChange=${release}
  >
    <span class="studio-param-name">${name}</span>
    <${Slider}
      value=${value}
      min=${ends[0]}
      max=${ends[1]}
      step=${step}
      onInput=${(v) => setCoefficient(name, v)}
    />
    ${
      value === start
        ? null
        : html`<button
            type="button"
            class="icon-btn"
            title=${`Reset ${name} to ${fmtNum(start)}`}
            aria-label=${`Reset ${name} to ${fmtNum(start)}`}
            onClick=${(e) => {
              // This button is about to go, so its slider takes the focus.
              e.currentTarget.parentNode.querySelector("input").focus();
              setCoefficient(name, start);
            }}
          >
            <${Icon} name="reset-view" size=${14} />
          </button>`
    }
    ${editing ? html`<${RangeFields} name=${name} range=${chosen || ends} chosen=${!!chosen} />` : null}
  </div>`;
}

function RangeFields({ name, range, chosen }) {
  const [typed, setTyped] = useState(null); // until it is a range that works
  const shown = typed || range;
  const put = (i) => (e) => {
    const next = [...shown];
    next[i] = clamp(parseFloat(e.currentTarget.value), -MAX_VALUE, MAX_VALUE);
    const works = isRange(next);
    setTyped(works ? null : next);
    if (works) keepRange(name, next);
  };
  return html`<div class="studio-range">
    ${["Min", "Max"].map(
      (label, i) =>
        html`<label
          >${label}
          <input
            type="number"
            step="any"
            aria-label=${`${label} for ${name}`}
            aria-invalid=${typed ? "true" : "false"}
            value=${Number.isFinite(shown[i]) ? fmtNum(shown[i], 6) : ""}
            onChange=${put(i)}
        /></label>`,
    )}
    ${
      chosen || typed
        ? html`<button
            type="button"
            class="link"
            aria-label=${`Use the default range for ${name}`}
            onClick=${() => {
              setTyped(null);
              keepRange(name, null);
            }}
          >
            Default
          </button>`
        : null
    }
    ${typed ? html`<span class="studio-message error" role="alert">Enter two numbers, with min below max.</span>` : null}
  </div>`;
}

/** Everything that shapes an applied equation without changing its text. */
function Tuning() {
  const { params } = S.state;
  const values = params.coefficients || {};
  const names = sliderNames(params);
  return html` ${
      names.length
        ? html`<div
            class="studio-group"
            role="group"
            aria-label="Equation sliders"
          >
            ${names.map((n) => html`<${Coefficient} key=${n} name=${n} value=${finiteNum(values[n]) ?? 0} />`)}
          </div>`
        : null
    }
    <${EscapeSettings} />`;
}

function EscapeSettings() {
  const { params } = S.state;
  // Smooth coloring takes log(bailout), so the radius has to stay above 1.
  const option = (name, lo, hi) => (v) =>
    setPath(`params.${name}`, clamp(v, lo, hi));
  return html`<div class="studio-group">
      <${Field} label="Julia set" inline=${true} modified=${isModified("params.julia_mode")} onReset=${() => resetPath("params.julia_mode")}
        doc="Every pixel starts at its own z and shares one constant c, which you set below.">
        <${Toggle} value=${params.julia_mode} label=${html`<span class="studio-sr">Julia set</span>`}
          onChange=${(v) => setPath("params.julia_mode", v)} />
      </${Field}>
      <details class="how-made">
        <summary>Escape settings</summary>
        <div role="group" aria-label="Escape radius">
          <${Field} label="Escape radius" doc="How far a point must travel to count as escaped. Equations with sin, cos or exp often need 10 or more.">
            <${Slider} value=${params.bailout ?? 2} min=${1.01} max=${100} log=${true} onInput=${option("bailout", 1.01, MAX_VALUE)} />
          </${Field}>
        </div>
        <div role="group" aria-label="Color smoothing">
          <${Field} label="Color smoothing" doc="Match the highest power of z for the smoothest color. 1 leaves plain steps.">
            <${Slider} value=${params.degree ?? 2} min=${1} max=${8} step=${0.1} onInput=${option("degree", 1, 64)} />
          </${Field}>
        </div>
      </details>
    </div>`;
}

function Coefficient({ name, value }) {
  // Widen only when a typed value needs it; following the value would move the thumb mid-drag.
  const reach = useRef(2);
  if (Math.abs(value) > reach.current)
    reach.current = Math.min(MAX_VALUE, Math.abs(value) * 2);
  const start = startOf(name);
  const set = (v) => setCoefficient(name, v);
  return html`<div role="group" aria-label=${`Slider ${name}`}>
    <${Field} label=${name} modified=${value !== start} onReset=${() => set(start)}>
      <${Slider} value=${value} min=${-reach.current} max=${reach.current} step=${0.01} onInput=${set} />
    </${Field}>
  </div>`;
}

function Evolve({ s }) {
  const source =
    s.equation || templateFor(S.state.params.formula)?.source || "z^2 + c";
  const dirty = checkDraft(s.draft).source !== source;
  const step = s.trail.at(-1);
  let note = "Try a small random change to this equation.";
  if (dirty) note = "Apply or discard your edits to evolve this equation.";
  else if (s.stuck)
    note = "No mutations found for this equation. Edit it and try again.";
  else if (step)
    note = `Mutation ${step.index + 1} of ${step.options.length}. Keep going from here, or undo it.`;
  return html` <div class="studio-group">
    <div class="field-label">Evolve</div>
    <div class="doc" aria-live="polite">${note}</div>
    <div class="row-actions">
      ${
        step
          ? html` <button
                type="button"
                class="btn"
                key="next"
                disabled=${dirty || step.options.length < 2}
                onClick=${nextMutation}
              >
                Try another
              </button>
              <button
                type="button"
                class="btn"
                key="further"
                disabled=${dirty}
                onClick=${() => evolve(source)}
              >
                Evolve this one
              </button>
              <button
                type="button"
                class="btn"
                key="undo"
                onClick=${undoMutation}
              >
                Undo mutation
              </button>`
          : html`<button
              type="button"
              class="btn"
              key="next"
              disabled=${dirty}
              onClick=${() => evolve(source)}
            >
              Try a mutation
            </button>`
      }
    </div>
  </div>`;
}
