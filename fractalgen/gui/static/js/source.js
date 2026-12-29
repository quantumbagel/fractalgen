// The code view: the look on screen as an editable TOML recipe.
// A draft reaches the picture only through Apply, and a change made elsewhere never replaces it.

import { html, useEffect, useLayoutEffect, useMemo, useRef, useState } from "../vendor/preact-htm.js";
import { Select, Slider, Toggle } from "./controls.js";
import { Icon } from "./icons.js";
import * as store from "./store.js";
import { ApiError, apiJson } from "./util.js";

const { S } = store;
const MOD = /Mac|iP/.test(globalThis.navigator?.platform || "") ? "⌘" : "Ctrl+";
const pretty = (name) => String(name).replace(/_/g, " ");

// ---------------------------------------------------------------- drafts ----

/** The draft and what it is based on. `api` is {look, read, check, commit, changed}. */
export class SourceSession {
  constructor(api) {
    this.api = api;
    this.base = null; // the code the draft started from: {key, name, source}
    this.now = null; // the look on screen as last read: {key, name, source} or {key, name, error}
    this.draft = "";
    this.origin = null;
    this.caret = [0, 0];
    this.verdict = null; // {draft, error}: the server's answer about exactly that text
    this.note = "";
    this.applying = false;
    this.loading = null;
    this.past = [];
    this.future = [];
    this.merge = null;
    this.edited = 0;
  }

  get dirty() {
    return !!this.base && this.draft !== this.base.source;
  }

  /** The look changed after the draft was started, and nobody has decided which one wins. */
  get conflict() {
    return this.dirty && this.now.source != null && this.now.source !== this.base.source;
  }

  // Every edit goes through here, so one undo covers typing, sliders, snippets and Revert.
  edit(draft, caret = this.caret, merge = null) {
    if (!this.base || draft === this.draft) return;
    const time = Date.now();
    if (!merge || merge !== this.merge || time - this.edited > 1000) {
      this.past.push({ draft: this.draft, caret: this.caret, origin: this.origin });
      if (this.past.length > 200) this.past.shift();
    }
    if (!this.dirty) this.origin = this.base.origin;
    Object.assign(this, { draft, caret, merge, edited: time, future: [], note: "" });
    this.api.changed();
  }

  travel(from, to) {
    if (!from.length) return;
    to.push({ draft: this.draft, caret: this.caret, origin: this.origin });
    Object.assign(this, from.pop(), { merge: null, note: "" });
    this.api.changed();
  }

  undo() { this.travel(this.past, this.future); }

  redo() { this.travel(this.future, this.past); }

  /** Keep the draft although the look changed: from here on, Apply replaces the new look. */
  keep() {
    if (!this.conflict) return;
    this.base = this.now;
    this.api.changed();
  }

  /** Go back to the code of the look on screen. Undo brings the draft back. */
  revert() {
    if (!this.dirty) return;
    if (this.now.source != null) this.base = this.now;
    this.verdict = null;
    this.edit(this.base.source);
    this.note = `Edits discarded. ${MOD}Z brings them back.`;
    this.api.changed();
  }

  /** Read the look on screen again if it changed. Safe to call as often as you like. */
  sync() {
    const look = this.api.look();
    if (!look || this.loading || this.applying || look.key === this.now?.key) return;
    this.loading = this.refresh().finally(() => {
      this.loading = null;
      this.api.changed();
    });
  }

  retry() {
    if (!this.now?.error) return;
    this.now = this.base;
    this.api.changed();
    this.sync();
  }

  // One request at a time. Whatever changed meanwhile is picked up by the next round.
  async refresh() {
    for (;;) {
      const look = this.api.look();
      if (!look || look.key === this.now?.key) return;
      if (look.key === this.base?.key) { // an undo went back to where the draft started
        this.now = this.base;
        return;
      }
      const now = { key: look.key, name: look.name, origin: reference(look) };
      try {
        now.source = await this.api.read(look.state);
      } catch (e) {
        now.error = e.message;
      }
      if (this.api.look()?.key !== look.key) continue;
      this.now = now;
      this.settle();
    }
  }

  settle() {
    const { now, base, dirty } = this;
    if (now.error) return;
    if (dirty && now.source !== base.source && now.source !== this.draft) return;
    if (!dirty && now.source !== this.draft) {
      Object.assign(this, { draft: now.source, past: [], future: [], note: "" });
    }
    this.base = now;
  }

  // Keep the frame dimensions current, but retain the exposure and orientation
  // reference of the recipe the user actually started editing.
  draftState(look) {
    if (!this.origin) return look.state;
    const { recipe, generator } = this.origin;
    return { ...look.state, recipe, generator };
  }

  /** Check the draft without applying it. */
  async validate() {
    const { draft } = this;
    const look = this.api.look();
    if (!look || !this.dirty || this.applying || this.verdict?.draft === draft) return;
    let error = null;
    try {
      await this.api.check(this.draftState(look), draft);
    } catch (e) {
      if (!(e instanceof ApiError)) return; // no answer: Apply will report it if it lasts
      error = e.message;
    }
    if (this.draft !== draft || this.applying) return;
    this.verdict = { draft, error };
    this.api.changed();
  }

  /** Put the draft on screen. Does nothing while a change made elsewhere awaits a decision. */
  async apply() {
    if (this.applying || !this.dirty) return false;
    const { draft } = this;
    this.applying = true;
    this.api.changed();
    try {
      await this.loading;
      for (;;) {
        await this.refresh();
        if (this.now.error || this.conflict || !this.dirty) return false;
        const look = this.api.look();
        const reply = await this.api.check(this.draftState(look), draft);
        // The answer belongs to the look it was asked about. If that is gone, start over.
        if (this.api.look()?.key !== look.key) continue;
        await this.api.commit(reply.state, this.origin?.baseline);
        this.applied(draft, reply.source);
        return true;
      }
    } catch (e) {
      this.verdict = { draft, error: e.message };
      return false;
    } finally {
      this.applying = false;
      this.api.changed();
    }
  }

  applied(draft, source) {
    const look = this.api.look();
    this.base = this.now = { key: look.key, name: look.name, source, origin: reference(look) };
    this.verdict = null;
    if (this.draft !== draft) return; // typed on while waiting: that part stays a draft
    this.edit(source);
    const comments = parse(draft).some((l) => l.tokens.some((t) => t.type === "comment"));
    this.note = comments ? "Applied. Comments are not kept." : "Applied";
  }
}

/** Everything the code can depend on. seq, client and computeMode change without the look changing. */
export const lookKey = ({ seq, client, computeMode, ...look }) => JSON.stringify(look);

function reference({ state, baseline }) {
  return { recipe: state.recipe, generator: state.generator, baseline };
}

function currentLook() {
  if (!S.catalog || !S.state) return null;
  const state = store.stateForApi();
  return { key: lookKey(state), name: S.state.recipe || S.state.generator, state, baseline: S.baseline };
}

const ask = (body) => apiJson("/api/source", body).catch((e) => {
  throw e instanceof ApiError ? e : new Error(`No answer from fractalgen (${e.message}). Try again.`);
});

// Outside the component, so a draft also survives a remount.
let rerender = () => {};
S.ui.sourceDirty ??= false;
export const session = new SourceSession({
  look: currentLook,
  read: async (state) => (await ask({ state })).source,
  check: (state, source) => ask({ state, source }),
  commit: (state, baseline) => store.applySourceState(state, baseline),
  changed() {
    if (S.ui.sourceDirty !== session.dirty) {
      S.ui.sourceDirty = session.dirty;
      store.emit();
    }
    rerender();
  },
});

// ---------------------------------------------------------------- reading TOML ----

const HEADER = /^\s*\[\[?\s*recipe\s*\.\s*("[^"]*"|'[^']*'|[\w-]+)\s*(?:\.\s*([\w-]+))?/;
const TOKEN = /(\s+)|(#.*)|("""|''')|("(?:[^"\\]|\\.)*"?|'[^']*'?)|([=,[\]{}])|([^\s#"'=,[\]{}]+)/y;
const unquote = (s) => s.replace(/^["']|["']$/g, "");

/**
 * The lines of a draft as {offset, end, name, table, index, key, header, tokens}, good enough to
 * color and point at half-typed code. Joining the tokens of a line always gives the line back.
 */
export function parse(text) {
  let open = null; // the quotes that end a multi-line string
  let depth = 0; // brackets left open by earlier lines
  let offset = 0;
  let table = "", index = 0;
  const count = {};
  return text.split("\n").map((raw) => {
    const line = { offset, end: offset + raw.length, name: null, key: null, header: false, tokens: [] };
    let at = 0;
    const push = (type, end) => {
      if (end > at) line.tokens.push({ type, at: offset + at, text: raw.slice(at, end) });
      at = end;
    };
    const pushString = (from) => {
      const end = raw.indexOf(open, from);
      push("string", end < 0 ? raw.length : end + 3);
      if (end >= 0) open = null;
    };
    if (open) pushString(0);
    else {
      const header = HEADER.exec(raw);
      if (header || (!depth && /^\s*\[/.test(raw))) {
        depth = 0;
        line.header = true;
        line.name = header?.[1] ?? null;
        table = header ? header[2] ?? "" : null;
        index = /^\s*\[\[/.test(raw) ? (count[table] = (count[table] ?? -1) + 1) : 0;
        push("header", /^[^#]*/.exec(raw)[0].length);
      }
    }
    while (at < raw.length) {
      TOKEN.lastIndex = at;
      const m = TOKEN.exec(raw);
      const end = TOKEN.lastIndex;
      if (m[1]) push("", end);
      else if (m[2]) push("comment", end);
      else if (m[3]) {
        open = m[3];
        pushString(at + 3);
      } else if (m[5]) {
        if ("[{".includes(m[5])) depth++;
        else if ("]}".includes(m[5])) depth = Math.max(0, depth - 1);
        push("punct", end);
      } else if (/^\s*=/.test(raw.slice(end))) {
        if (!depth) line.key ??= unquote(m[0]);
        push("key", end);
      } else if (m[4]) push("string", end);
      else push(/^[+-]?(\d|inf$|nan$)/.test(m[6]) ? "number" : /^(true|false)$/.test(m[6]) ? "bool" : "", end);
    }
    offset += raw.length + 1;
    return Object.assign(line, { table, index });
  });
}

/** Where a server message points: {row, message}, with row -1 when it is about no line in particular. */
export function locate(message, lines) {
  // The web worker returns the last Python traceback line, including its exception class.
  message = message.replace(/^(?:ValueError|TypeError):\s*/, "");
  const syntax = /^Line (\d+), column \d+: (.*)$/s.exec(message);
  if (syntax) return { row: Math.min(syntax[1], lines.length) - 1, message: syntax[2] };
  const path = /^(?:(params|view|tone|background)\b|(post|layers)\[(\d+)\](?: \([^)]*\))?)(?:\.([\w-]+))?/.exec(message);
  const table = path ? path[1] || path[2] : message.startsWith("Generator ") ? "params" : "";
  const index = Number(path?.[3] ?? 0);
  const key = /has no setting '([^']+)'/.exec(message)?.[1] ?? (path ? path[4] : /^[\w-]+/.exec(message)?.[0]);
  const find = (test) => lines.findIndex(test);
  const tries = [
    (l) => key && l.table === table && l.index === index && l.key === key,
    (l) => path && l.header && l.table === table && l.index === index,
    (l) => path && l.table === "" && l.key === table, // written inline: view = { ... }
    (l) => key && !path && l.header && l.table === key,
  ];
  return { row: tries.map(find).find((row) => row >= 0) ?? -1, message };
}

// ---------------------------------------------------------------- linked controls ----

const VIEW = [
  { name: "center", kind: "center", label: "Center", doc: "The point in the middle of the picture." },
  { name: "half_width", label: "Zoom", doc: "From the middle to the side edge. Smaller zooms in." },
  { name: "rotation", label: "Rotation", doc: "Turns the view, in degrees.", range: [-180, 180, 0.5] },
  { name: "fit", label: "Other screen shapes", doc: "How the view adapts to a different screen shape.",
    choices: ["fill", "cover", "contain"] },
];
const PARTS = { center: ["x", "y"], complex: ["real", "imaginary"], color: ["red", "green", "blue"] };
const INLINE = ["view", "params", "tone", "background"];
const MAX_CONTROLS = 6;

function specFor(lines, { table, index }, key, catalog) {
  const text = (t, i, k) => {
    const line = lines.find((l) => l.table === t && l.index === i && l.key === k);
    return unquote(line?.tokens.find((x) => x.type === "string")?.text ?? "");
  };
  const list = {
    "": () => catalog.generators[text("", 0, "generator")]?.params,
    params: () => catalog.generators[text("", 0, "generator")]?.params,
    view: () => VIEW,
    tone: () => catalog.tone_ops,
    background: () => catalog.background_keys,
    post: () => catalog.effects.find((e) => e.name === text(table, index, "op"))?.params,
    layers: () => catalog.layer_types.find((l) => l.name === text(table, index, "type"))?.keys,
  }[table]?.();
  return list?.find((k) => k.name === key);
}

/** Slider bounds that contain `v`; `reach` is the half width of the view. */
function rangeFor(spec, name, v, reach) {
  let [lo, hi, step] = spec?.range || [];
  if (lo === undefined) {
    const size = Math.abs(v);
    if (name === "half_width") [lo, hi] = [(size || 1) / 4, (size || 1) * 4];
    else if (spec?.kind === "center") [lo, hi] = [v - reach, v + reach];
    else if (spec?.kind === "color") [lo, hi] = [0, 1];
    else if (spec?.kind === "complex") [lo, hi] = [-2, 2];
    else if (name === "mix") [lo, hi] = [0, 1];
    else [lo, hi] = [-Math.max(1, 2 * size), Math.max(1, 2 * size)];
  }
  step ||= spec?.kind === "int" ? 1 : 10 ** (Math.floor(Math.log10(hi - lo)) - 2);
  const round = (x, to) => Number((to(Number((x / step).toPrecision(12))) * step).toPrecision(12));
  return { min: round(lo, Math.floor), max: round(hi, Math.ceil), step };
}

/** What can be set on a line without typing: {label, doc, controls}, or null if it holds no setting. */
export function controlsAt(lines, row, catalog, reach = 2) {
  const line = lines[row];
  if (!line?.key || !catalog) return null;
  const spec = specFor(lines, line, line.key, catalog);
  const list = line.tokens.some((t) => t.text === "[" && t.type === "punct");
  const controls = [];
  let inner = null, slot = 0;
  for (const { type, at, text } of line.tokens.slice(line.tokens.findIndex((t) => t.type === "key") + 1)) {
    if (type === "key") {
      inner = unquote(text);
      slot = 0;
    }
    if (!["number", "bool", "string"].includes(type)) continue;
    const nested = inner && line.table === "" && INLINE.includes(line.key);
    const own = nested ? specFor(lines, { table: line.key, index: 0 }, inner, catalog) : inner ? null : spec;
    const label = PARTS[own?.kind]?.[slot] ?? inner ?? (list ? String(slot + 1) : "");
    slot++;
    if (type === "number" && /^[+-]?\d[\d_]*(\.\d[\d_]*)?(e[+-]?\d+)?$/i.test(text)) {
      const value = Number(text.replace(/_/g, ""));
      controls.push({ type, at, text, label, value, int: own?.kind === "int", unit: own?.unit === "deg" ? "°" : own?.unit || "",
                      ...rangeFor(own, inner ?? line.key, value, reach) });
    } else if (type === "bool") {
      controls.push({ type, at, text, label, value: text === "true" });
    } else if (type === "string" && !list && /^(["']).*\1$/.test(text)) {
      const known = own?.kind === "palette" ? catalog.palettes.map((p) => p.name) : own?.choices;
      const value = text.slice(1, -1);
      if (known) controls.push({ type, at, text, label, value, options: known.includes(value) ? known : [value, ...known] });
    }
  }
  return { label: spec?.label || pretty(line.key), doc: spec?.doc || "", controls: controls.length > MAX_CONTROLS ? [] : controls };
}

// ---------------------------------------------------------------- snippets ----

const toml = (v) => (typeof v === "string" ? JSON.stringify(v) : Array.isArray(v) ? `[${v.map(toml).join(", ")}]` : String(v));

export function snippets(catalog, lines) {
  const list = [
    ...catalog.effects.map((e) => ({ group: "Effects", label: e.label, table: "post", values: { op: e.name, ...e.start } })),
    // An image layer needs an uploaded file, which the Layers tab takes care of.
    ...catalog.layer_types.filter((l) => !l.keys.some((k) => k.kind === "path"))
      .map((l) => ({ group: "Layers", label: l.label, table: "layers", values: { type: l.name, ...l.start } })),
  ];
  if (!lines.some((l) => l.table === "tone" || (l.table === "" && l.key === "tone"))) {
    const levels = catalog.tone_ops.filter((t) => t.kind === "float").map((t) => [t.name, t.neutral]);
    list.push({ group: "Tone", label: "Levels", table: "tone", single: true, values: Object.fromEntries(levels) });
  }
  return list;
}

/** `text` with a snippet after the last block of its kind, and the caret on its first value. */
export function addBlock(text, lines, { table, values, single = false }) {
  const path = `recipe.${lines.find((l) => l.name)?.name ?? "current"}.${table}`;
  const rows = [single ? `[${path}]` : `[[${path}]]`, ...Object.entries(values).map(([k, v]) => `${k} = ${toml(v)}`)];
  const last = lines.findLast((l) => l.table === table && l.tokens.some((t) => t.type && t.type !== "comment"));
  const before = text.slice(0, last?.end ?? text.length).trimEnd();
  const after = text.slice(last?.end ?? text.length).trimStart();
  const start = before ? `${before}\n\n` : "";
  const first = rows.slice(0, single ? 2 : 3).join("\n");
  return { text: `${start}${rows.join("\n")}\n${after && `\n${after}`}`, caret: start.length + first.length };
}

// ---------------------------------------------------------------- components ----

/** Fills its container, which needs a height. Keep it mounted and hide it when `active` is false. */
export function SourceEditor({ active }) {
  store.useStore();
  const [, bump] = useState(0);
  const input = useRef(null);
  const code = useRef(null);
  const notice = useRef(null);
  const { draft, dirty, base, applying, caret } = session;
  const lines = useMemo(() => parse(draft), [draft]);
  const row = draft.slice(0, caret[0]).split("\n").length - 1;

  useLayoutEffect(() => {
    rerender = () => bump((n) => n + 1);
    return () => { rerender = () => {}; };
  }, []);
  useEffect(() => { if (active) session.retry(); }, [active]);
  useEffect(() => { if (active) session.sync(); });
  useEffect(() => {
    if (!active || !dirty) return undefined;
    const timer = setTimeout(() => session.validate(), 600);
    return () => clearTimeout(timer);
  }, [active, dirty, draft, applying]);
  useEffect(() => {
    if (!dirty) return undefined;
    const warn = (e) => { e.preventDefault(); e.returnValue = true; };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  useEffect(() => {
    const moved = () => {
      const el = input.current;
      if (document.activeElement !== el) return;
      const [start, end] = session.caret;
      if (el.selectionStart === start && el.selectionEnd === end) return;
      session.caret = [el.selectionStart, el.selectionEnd];
      rerender();
    };
    document.addEventListener("selectionchange", moved);
    return () => document.removeEventListener("selectionchange", moved);
  }, []);

  // Setting a textarea's value moves its caret to the end. Skip no-ops: they can cancel an IME.
  const place = () => {
    const el = input.current;
    const [start, end] = session.caret;
    if (document.activeElement !== el || (el.selectionStart === start && el.selectionEnd === end)) return;
    el.setSelectionRange(start, end);
  };
  useLayoutEffect(place, [draft]);

  const reveal = (r) => requestAnimationFrame(() => code.current?.children[r]?.scrollIntoView({ block: "nearest" }));
  const goTo = (offset) => {
    session.caret = [offset, offset];
    input.current.focus({ preventScroll: true });
    place();
    rerender();
    reveal(session.draft.slice(0, offset).split("\n").length - 1);
  };
  const insert = (snippet) => {
    const next = addBlock(draft, lines, snippet);
    session.edit(next.text, [next.caret, next.caret]);
    goTo(next.caret);
  };
  const apply = async () => {
    await session.apply();
    requestAnimationFrame(() => {
      if (session.conflict) notice.current?.querySelector("button").focus();
      else if (session.verdict?.error) reveal(locate(session.verdict.error, parse(session.draft)).row);
    });
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(draft);
      store.toast("Code copied to the clipboard", "ok");
    } catch (_) {
      input.current.focus();
      input.current.select();
      store.toast(`The browser blocked copying. The code is selected: press ${MOD}C.`);
    }
  };
  const onKeyDown = (e) => {
    if (!(e.metaKey || e.ctrlKey) || e.altKey || e.isComposing) return;
    const key = e.key.toLowerCase();
    if (key === "enter") {
      if (e.target.type === "number") e.target.blur(); // hands over a value still being typed
      apply();
    } else if (key === "y" || (key === "z" && e.shiftKey)) session.redo();
    else if (key === "z") session.undo();
    else return;
    e.preventDefault();
    e.stopPropagation(); // the page's own undo is for the picture
  };

  const { verdict } = session;
  const fresh = verdict?.draft === draft;
  const problem = dirty && verdict?.error ? locate(verdict.error, lines) : null;
  const badRow = fresh && problem ? problem.row : -1;
  const tuned = useMemo(() => controlsAt(lines, row, S.catalog, S.state?.view?.half_width || 2), [lines, row, S.catalog]);
  const colored = useMemo(() => lines.map((l) => html`<div class="source-line">
    ${l.tokens.map((t) => (t.type ? html`<span class=${`source-${t.type}`}>${t.text}</span>` : t.text))}</div>`), [lines]);

  return html`<section class="source" aria-label="Recipe code" onKeyDown=${onKeyDown}>
    <header class="source-bar">
      <span class="source-file" title=${`${base?.name ?? "look"}.toml`}>${base?.name ?? "look"}<span class="muted">.toml</span></span>
      ${dirty ? html`<span class="source-unsaved" role="img" aria-label="Unapplied edits" title="Unapplied edits"></span>` : null}
      <span class="grow"></span>
      <${Insert} lines=${lines} disabled=${!base} onPick=${insert} />
      <button type="button" class="icon-btn" title="Copy the code" aria-label="Copy the code" disabled=${!base} onClick=${copy}><${Icon} name="copy" /></button>
      <button type="button" class="btn small ghost" title="Go back to the code of the picture" disabled=${!dirty || applying}
        onClick=${() => session.revert()}>Revert</button>
      <button type="button" class="btn small primary" title=${`Apply to the picture (${MOD}↵)`}
        disabled=${!dirty || applying || session.conflict} onClick=${apply}>Apply</button>
    </header>
    ${session.conflict ? html`<${Conflict} box=${notice} />` : null}
    <div class="source-scroll">
      <div class="source-sheet">
        <span class="source-mark" style=${{ "--row": row }}></span>
        ${badRow >= 0 ? html`<span class="source-mark bad" style=${{ "--row": badRow }}></span>` : null}
        <pre class="source-gutter" aria-hidden="true">${lines.map((_, i) => i + 1).join("\n")}</pre>
        <div class="source-code">
          ${tuned?.controls.map((c) => html`<span class="source-link"
            style=${{ "--row": row, "--col": c.at - lines[row].offset, "--len": c.text.length }}></span>`)}
          <pre ref=${code} aria-hidden="true">${colored}</pre>
          <textarea ref=${input} aria-label="Recipe code" aria-describedby="source-state" aria-invalid=${badRow >= 0 ? "true" : "false"}
            value=${draft} readOnly=${!base} wrap="off" spellcheck=${false} autocomplete="off" autocapitalize="off" autocorrect="off"
            onBeforeInput=${(e) => {
              if (e.inputType !== "historyUndo" && e.inputType !== "historyRedo") return;
              e.preventDefault();
              if (e.inputType === "historyUndo") session.undo(); else session.redo();
            }}
            onInput=${(e) => {
              const { value, selectionStart, selectionEnd } = e.currentTarget;
              const merge = ["insertText", "insertCompositionText", "deleteContentBackward"].includes(e.inputType) ? e.inputType : null;
              session.edit(value, [selectionStart, selectionEnd], merge);
            }} />
        </div>
      </div>
    </div>
    <${Tune} tuned=${tuned} spot=${`${base?.key}|${row}|${lines[row]?.key}|${tuned?.controls.length}`} />
    <footer class="source-foot">
      <${Status} problem=${problem} fresh=${fresh} goTo=${(r) => goTo(lines[r].end)} />
      <span class="source-place">Ln ${row + 1}, Col ${caret[0] - (lines[row]?.offset ?? 0) + 1}</span>
    </footer>
  </section>`;
}

function Insert({ lines, disabled, onPick }) {
  const list = S.catalog ? snippets(S.catalog, lines) : [];
  const groups = [...new Set(list.map((s) => s.group))];
  return html`<select class="source-insert" aria-label="Insert a block" title="Insert a block" value="" disabled=${disabled}
    onChange=${(e) => {
      const snippet = list[e.currentTarget.value];
      e.currentTarget.value = "";
      onPick(snippet);
    }}>
    <option value="" disabled hidden>Insert</option>
    ${groups.map((g) => html`<optgroup label=${g}>
      ${list.map((s, i) => (s.group === g ? html`<option value=${String(i)}>${s.label}</option>` : null))}
    </optgroup>`)}
  </select>`;
}

function Conflict({ box }) {
  const { base, now } = session;
  return html`<div class="source-notice" role="alert" ref=${box}>
    <p><b>${base.name === now.name ? "The look changed while you had unapplied edits."
      : `The picture is now ${pretty(now.name)}, but this draft is from ${pretty(base.name)}.`}</b>
      ${" "}Your draft is safe. If you keep it, Apply will replace the current look.</p>
    <button type="button" class="btn small" onClick=${() => session.keep()}>Keep my draft</button>
    <button type="button" class="btn small ghost" onClick=${() => session.revert()}>Load current code</button>
  </div>`;
}

/** Sliders and menus for the values on the caret's line. They edit the draft, not the picture. */
function Tune({ tuned, spot }) {
  // Bounds that follow the value would run away from the pointer, so they hold while you stay on the line.
  const held = useRef({});
  const controls = tuned?.controls ?? [];
  if (held.current.spot !== spot) held.current = { spot, ranges: controls.map(({ min, max, step }) => ({ min, max, step })) };
  const put = (c, i, text) => {
    const { draft } = session;
    const end = c.at + text.length;
    session.edit(draft.slice(0, c.at) + text + draft.slice(c.at + c.text.length), [end, end], `${spot}|${i}`);
  };
  const body = (c, i) => {
    if (c.type === "bool") return html`<${Toggle} value=${c.value} label=${c.value ? "On" : "Off"} onChange=${(v) => put(c, i, String(v))} />`;
    if (c.type === "string") return html`<${Select} title=${c.label || tuned.label} value=${c.value} options=${c.options} onChange=${(v) => put(c, i, toml(v))} />`;
    return html`<${Slider} value=${c.value} ...${held.current.ranges[i]} int=${c.int} unit=${c.unit}
      onInput=${(v) => put(c, i, String(Number(v.toPrecision(12))))} />`;
  };
  return html`<div class=${`source-tune${controls.length ? "" : " empty"}`} role="group" aria-label="Linked controls">
    <div class="source-tune-head">
      ${tuned ? html`<b>${tuned.label}</b> <span title=${tuned.doc}>${tuned.doc}</span>`
        : html`<span>Put the cursor on a setting to adjust it here.</span>`}
    </div>
    ${controls.length ? html`<div class="source-knobs">
      ${controls.map((c, i) => html`<div class="source-knob" key=${`${spot}|${i}`} role="group" aria-label=${c.label || tuned.label}>
        ${c.label && html`<span class="source-knob-name">${c.label}</span>`}${body(c, i)}</div>`)}
    </div>` : null}
  </div>`;
}

function Status({ problem, fresh, goTo }) {
  const { applying, base, conflict, dirty, note, now, verdict } = session;
  let kind = "", text;
  if (applying) text = "Applying…";
  else if (now?.error) [kind, text] = ["bad", `Could not read this look: ${now.error}`];
  else if (!base) text = "Reading the look…";
  else if (problem) [kind, text] = [fresh ? "bad" : "", problem.message];
  else if (conflict) [kind, text] = ["warn", "Choose what to do with your draft"];
  else if (dirty) [kind, text] = fresh && verdict ? ["ok", "Valid, not applied yet"] : ["warn", "Not applied yet"];
  else [kind, text] = ["ok", note || "Matches the picture"];
  return html`<div id="source-state" class=${`source-state ${kind}`} role="status">
    ${problem?.row >= 0 && !applying ? html`<button type="button" class="link" onClick=${() => goTo(problem.row)}>Line ${problem.row + 1}</button>` : null}
    <span>${text}</span>
    ${now?.error && !applying ? html`<button type="button" class="link" onClick=${() => session.retry()}>Try again</button>` : null}
  </div>`;
}
