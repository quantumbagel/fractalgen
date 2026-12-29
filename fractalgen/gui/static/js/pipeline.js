// Branches: more generators, effects of their own and blends, all before the first layer.
//
// S.state.pipeline is {} or {nodes, output}. A node names what it reads by id, and "base" is the
// colored picture of the main generator. Every edit here changes a copy, checks it, and only then
// commits it, so an edit that is refused (an Error) leaves the look as it was.

import { S, commit, effectSpec, previewDims } from "./store.js";
import { apiJson, deepClone } from "./util.js";

export const BASE = "base";
export const MAX_NODES = 16,
  MAX_SOURCES = 4;
/** What each type of node reads, in the order of its ports. Only a mask can be left out. */
export const REFS = {
  source: [],
  effect: ["input"],
  blend: ["input", "top", "mask"],
};

const NODES_FULL = `The branches of a look can have up to ${MAX_NODES} blocks.`;
const SOURCES_FULL = `A look can have up to ${MAX_SOURCES} added generators.`;

const isTable = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const isSource = (n) => n.type === "source";

// ---------------------------------------------------------------- reading ----

/** The nodes with each one after everything it reads. Throws when they form a loop. */
function inOrder(nodes) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const open = new Set(),
    done = new Set();
  const visit = (n) => {
    if (!n || done.has(n)) return;
    if (open.has(n)) throw new Error(`Block “${n.id}” can’t feed itself.`);
    open.add(n);
    for (const key of REFS[n.type]) visit(byId.get(n[key]));
    done.add(n);
  };
  nodes.forEach(visit);
  return [...done];
}

/** Throws an Error for a pipeline that can't run: broken references, loops, or too many nodes. */
export function validatePipeline(pipeline) {
  const check = (ok, text) => {
    if (!ok) throw new Error(text);
  };
  if (pipeline == null) return;
  check(isTable(pipeline), "The pipeline must be an object.");
  const nodes = pipeline.nodes ?? [];
  check(
    Array.isArray(nodes) && nodes.every(isTable),
    "The pipeline’s nodes must be a list of objects.",
  );
  check(nodes.length <= MAX_NODES, NODES_FULL);
  check(nodes.filter(isSource).length <= MAX_SOURCES, SOURCES_FULL);
  const ids = new Set([BASE]);
  for (const { id } of nodes) {
    check(typeof id === "string" && id, "Every pipeline node needs an id.");
    check(
      !ids.has(id),
      id === BASE
        ? `“${BASE}” is the main picture, so no node can use it as its id.`
        : `Two pipeline nodes are called “${id}”.`,
    );
    ids.add(id);
  }
  const known = (ref) => typeof ref === "string" && ids.has(ref);
  for (const n of nodes) {
    const name = `Block “${n.id}”`;
    check(
      typeof n.type === "string" && Object.hasOwn(REFS, n.type),
      `${name} needs a type: ${Object.keys(REFS).join(", ")}.`,
    );
    for (const key of REFS[n.type])
      check(
        known(n[key]) || (key === "mask" && n.mask == null),
        `${name} has no valid ${key}: ${JSON.stringify(n[key]) ?? "it is missing"}.`,
      );
    if (isSource(n)) {
      check(
        n.generator && typeof n.generator === "string",
        `${name} needs a generator.`,
      );
      for (const key of ["params", "view", "tone"])
        check(
          n[key] == null || isTable(n[key]),
          `${name}: ${key} must be an object.`,
        );
    } else if (n.type === "effect")
      check(
        isTable(n.effect) && n.effect.op && typeof n.effect.op === "string",
        `${name} needs an effect.`,
      );
    else {
      check(
        n.mode == null || typeof n.mode === "string",
        `${name}: mode must be a blend mode.`,
      );
      check(
        n.mix == null || (Number.isFinite(n.mix) && n.mix >= 0 && n.mix <= 1),
        `${name}: mix must be from 0 to 1.`,
      );
    }
  }
  check(
    known(pipeline.output) || (!nodes.length && pipeline.output == null),
    `The pipeline has no valid output: ${JSON.stringify(pipeline.output) ?? "it is missing"}.`,
  );
  inOrder(nodes);
}

/** `{nodes, output}` for a look, upstream first. One that isn't valid reads as empty: a shared link
 *  can hold anything, and the page has to survive until the renderer reports it. */
export function pipelineOf(state = S.state) {
  const pipeline = state.pipeline;
  try {
    validatePipeline(pipeline);
  } catch (_) {
    return { nodes: [], output: BASE };
  }
  return {
    nodes: inOrder(pipeline?.nodes ?? []),
    output: pipeline?.output ?? BASE,
  };
}

/** The ids of everything that `ref` is made from, itself included. */
export function upstream(nodes, ref) {
  const found = new Set([ref]);
  for (const id of found) {
    const n = nodes.find((m) => m.id === id);
    if (n) for (const key of REFS[n.type]) if (n[key]) found.add(n[key]);
  }
  return found;
}

// ---------------------------------------------------------------- editing ----

const current = () =>
  S.state.pipeline?.nodes?.length
    ? deepClone(S.state.pipeline)
    : { nodes: [], output: BASE };

function edit(change, key = null) {
  const p = current();
  const result = change(p);
  validatePipeline(p);
  // Explicitly {}: the server reads a missing pipeline as "keep the recipe's".
  S.state.pipeline = p.nodes.length ? { ...p, nodes: inOrder(p.nodes) } : {};
  commit(key);
  return result;
}

function find(p, id) {
  const node = p.nodes.find((n) => n.id === id);
  if (!node) throw new Error(`There is no block “${id}” in the branches.`);
  return node;
}

/** An id made from `name`, readable in the code: julia_dragon, then julia_dragon_2. */
function freeId(p, name) {
  const slug =
    String(name)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "") || "node";
  let id = slug;
  for (let i = 2; id === BASE || p.nodes.some((n) => n.id === id); i++)
    id = `${slug}_${i}`;
  return id;
}

/** Add `node` between its input and what reads that: all of it, or just `only` ({id, key}; no id is the output). */
function insert(p, node, only) {
  const readers = [
    { id: null, owner: p, keys: ["output"] },
    ...p.nodes.map((n) => ({ id: n.id, owner: n, keys: REFS[n.type] })),
  ];
  let found = false;
  for (const { id, owner, keys } of readers)
    for (const key of keys) {
      if (owner[key] !== node.input) continue;
      if (only && ((only.id ?? null) !== id || only.key !== key)) continue;
      owner[key] = node.id;
      found = true;
    }
  if (only && !found)
    throw new Error("That connection has changed. Try adding the block again.");
  p.nodes.push(node);
  return node.id;
}

/** Merge `patch` into a node, one level deep; null removes a key. `key` names the setting for undo. */
export function updateNode(id, patch, key = Object.keys(patch).join()) {
  edit((p) => {
    const node = find(p, id);
    for (const [k, v] of Object.entries(patch)) {
      if ((k === "id" || k === "type") && v !== node[k])
        throw new Error(`The ${k} of block “${id}” can’t change.`);
      if (v == null) delete node[k];
      else node[k] = deepClone(v);
    }
  }, `pipe.${id}.${key}`);
}

/** One setting of an effect node, with the rules of setEffect: null, full strength and "on" are left out. */
export function setNodeEffect(id, key, value) {
  const effect = { ...find(current(), id).effect };
  if (
    value == null ||
    (key === "mix" && value >= 1) ||
    (key === "enabled" && value)
  )
    delete effect[key];
  else effect[key] = value;
  updateNode(id, { effect }, `effect.${key}`);
}

/** Make a node, or "base", the picture that goes on to the layers. */
export function setOutput(id) {
  if (current().output === id) return;
  edit((p) => {
    p.output = id;
  });
}

/**
 * Remove a node and join up what it connected. Returns the id that took its place.
 *
 * An effect or a blend is replaced by its input. Nothing can replace a generator, so effects that
 * worked on it go with it, a blend that loses one picture becomes the other, and a mask is dropped.
 */
export function removeNode(id) {
  return edit((p) => {
    const gone = new Map([[id, find(p, id).input ?? null]]);
    for (const n of inOrder(p.nodes)) {
      if (n.id === id || isSource(n)) continue;
      for (const key of REFS[n.type])
        if (gone.has(n[key])) n[key] = gone.get(n[key]);
      if (n.mask === null) delete n.mask;
      if (n.input === null || n.top === null)
        gone.set(n.id, n.input ?? n.top ?? null);
    }
    p.nodes = p.nodes.filter((n) => !gone.has(n.id));
    if (gone.has(p.output)) p.output = gone.get(p.output) ?? BASE;
    return gone.get(id) ?? p.output;
  });
}

/** Add an effect after `input` ("base" or a node's id), ahead of everything that reads it, or just `only`. */
export function addEffectNode(input, op, only = null) {
  const spec = effectSpec(op);
  if (!spec) throw new Error(`There is no effect called “${op}”.`);
  return edit((p) =>
    insert(
      p,
      {
        id: freeId(p, op),
        type: "effect",
        input,
        effect: { op, ...deepClone(spec.start || {}) },
      },
      only,
    ),
  );
}

/** Why another look can't be blended in, or null when it can. */
export function lookLimit() {
  const { nodes } = current();
  if (nodes.filter(isSource).length >= MAX_SOURCES) return SOURCES_FULL;
  return nodes.length + 2 > MAX_NODES ? NODES_FULL : null;
}

/** `v` without unset (null) keys. A list with an unset item is unset itself: closing the gap would shift the rest. */
function compact(v) {
  if (Array.isArray(v)) {
    const items = v.map(compact);
    return items.includes(undefined) ? undefined : items;
  }
  if (!isTable(v)) return v ?? undefined;
  return Object.fromEntries(
    Object.entries(v)
      .map(([k, x]) => [k, compact(x)])
      .filter(([, x]) => x !== undefined),
  );
}

/**
 * Blend a look from the catalog over the picture, as a generator of its own. Returns the blend's id.
 *
 * The generator is a copy of the look as it is now, for the current frame, without its layers,
 * effects and branches. `at` ({input, only}, see addEffectNode) blends it in somewhere else than at
 * the output. Returns null when another look was opened while this one was loading.
 */
export async function addLook(name, at = null) {
  const full = lookLimit();
  if (full) throw new Error(full);
  const editing = S.state;
  const { w, h } = previewDims();
  const { generator, palette, params, view, tone } = await apiJson(
    `/api/state?recipe=${encodeURIComponent(name)}&w=${w}&h=${h}`,
  );
  if (S.state !== editing) return null;
  const look = compact({ generator, palette, params, view, tone });
  for (const key of ["params", "tone"])
    if (look[key] && !Object.keys(look[key]).length) delete look[key];
  return edit((p) => {
    const { input, only = null } = at || {
      input: p.output,
      only: { key: "output" },
    };
    const top = freeId(p, name);
    p.nodes.push({ id: top, type: "source", ...look });
    const id = freeId(p, "blend");
    return insert(
      p,
      { id, type: "blend", input, top, mode: "screen", mix: 0.5 },
      only,
    );
  });
}
