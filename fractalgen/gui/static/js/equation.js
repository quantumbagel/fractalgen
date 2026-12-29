// Formula checks and mutations for the Formula Studio, with no DOM and no dependencies.
//
// The grammar, limits and meaning mirror fractalgen/equations.py, which has the final say
// when rendering. Formula text is only ever parsed into a tree, never run as JavaScript.

const MAX_LENGTH = 256;
const MAX_DEPTH = 32;
const MAX_OPS = 128;
const MAX_POWER = 8;
const MAX_PARAMS = 8;
const MAX_ABS_VALUE = 1e6;

const VARIABLES = new Set(["z", "c", "zp", "k", "n"]);
const FUNCTIONS = new Set([
  "sin",
  "cos",
  "exp",
  "abs",
  "conj",
  "re",
  "im",
  "fold",
]);
const CONSTANTS = new Map([
  ["pi", Math.PI],
  ["e", Math.E],
]);
const BINARY = new Map([
  ["+", "add"],
  ["-", "sub"],
  ["*", "mul"],
  ["/", "div"],
]);
const isNamed = (name) =>
  VARIABLES.has(name) || CONSTANTS.has(name) || name === "i" || name === "j";

// What Python's str.split() treats as blank, which is not quite JavaScript's \s.
const SPACE =
  /[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/;
const TOKEN =
  /((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|\*\*|[-+*/^()]/y;

/** The sorted slider names in `source`. Throws an Error that says what to fix, and where. */
export function analyzeEquation(source) {
  return parse(source).names;
}

// ---------------------------------------------------------------- parser ----

function fail(message, index, hint = "") {
  throw new Error(`${message} at position ${index + 1}${hint && `; ${hint}`}`);
}

/** `{tree, names, program}`; `program` is the postfix form equations.py produces. */
function parse(source) {
  if (typeof source !== "string") throw new Error("Formula must be text");
  if (source.length > MAX_LENGTH) {
    throw new Error(
      `Formula is ${source.length} characters long; the limit is ${MAX_LENGTH}`,
    );
  }
  const { tokens, names } = lex(source);
  if (!tokens.length) throw new Error("Formula is empty; try 'z^2 + c'");
  const tree = buildTree(tokens);
  return { tree, names, program: compile(tree, names) };
}

function lex(source) {
  const tokens = [];
  const names = new Set();
  const open = [];
  let previous = null;
  let index = 0;
  while (index < source.length) {
    if (SPACE.test(source[index])) {
      index++;
      continue;
    }
    TOKEN.lastIndex = index;
    const match = TOKEN.exec(source);
    if (!match) characterError(source, index);
    const text = match[0];
    const kind = match[1] ? "number" : match[2] ? "name" : "op";
    if (kind === "name") checkName(text, index);
    if (FUNCTIONS.has(previous?.text) && text !== "(")
      needsParentheses(previous);
    const afterValue =
      previous && (previous.text === ")" || previous.kind !== "op");
    if (
      afterValue &&
      !FUNCTIONS.has(previous.text) &&
      (kind !== "op" || text === "(")
    ) {
      fail(
        `Missing operator between '${previous.text}' and '${text}'`,
        index,
        "write multiplication with '*', e.g. 2*z",
      );
    }
    if (text === "(") {
      open.push(index);
      if (open.length > MAX_DEPTH)
        fail(
          `Formula has more than ${MAX_DEPTH} nested parentheses`,
          index,
          "simplify it",
        );
    } else if (text === ")") {
      if (!open.length) fail("Formula has a ')' without a matching '('", index);
      open.pop();
    } else if (kind === "name" && !FUNCTIONS.has(text) && !isNamed(text)) {
      names.add(text);
      if (names.size > MAX_PARAMS) {
        fail(
          `Formula uses more than ${MAX_PARAMS} sliders (${[...names].sort().join(", ")})`,
          index,
          "remove one",
        );
      }
    }
    previous = { kind, text: text === "**" ? "^" : text, index };
    tokens.push(previous);
    index += text.length;
  }
  if (FUNCTIONS.has(previous?.text)) needsParentheses(previous);
  if (open.length)
    fail(
      `Formula is missing ${open.length} closing ')' for the '('`,
      open.at(-1),
    );
  return { tokens, names: [...names].sort() };
}

function needsParentheses({ text, index }) {
  fail(`Function '${text}' needs parentheses`, index, `write ${text}(z)`);
}

function characterError(source, index) {
  const code = source.codePointAt(index);
  const char = String.fromCodePoint(code);
  const shown = /[\p{C}\p{Z}]/u.test(char)
    ? `U+${code.toString(16).toUpperCase().padStart(4, "0")}`
    : `'${char}'`;
  let hint = "use numbers, names, parentheses and + - * / ^";
  if (char === "|") hint = "write abs(z) instead of |z|";
  else if ("[]{}".includes(char)) hint = "use parentheses ( )";
  else if (char === ",") hint = "functions take one value, e.g. sin(z)";
  fail(`Unsupported character ${shown}`, index, hint);
}

function checkName(name, index) {
  if (FUNCTIONS.has(name) || isNamed(name) || /^[a-z]$/.test(name)) return;
  const lower = name.toLowerCase();
  if (
    name !== lower &&
    (lower.length === 1 || FUNCTIONS.has(lower) || isNamed(lower))
  ) {
    fail(
      `Unknown name '${name}'`,
      index,
      `names are lowercase, use '${lower}'`,
    );
  }
  const close =
    lower.length > 2 &&
    [...FUNCTIONS].find((known) => oneEditApart(lower, known));
  fail(
    `Unknown name '${name}'`,
    index,
    `${close ? `did you mean '${close}'? ` : ""}Sliders are single letters a-z, ` +
      `products need '*', and functions are ${[...FUNCTIONS].join(", ")}`,
  );
}

function oneEditApart(a, b) {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  const rest = (text, from) => text.slice(from);
  return (
    rest(a, i + 1) === rest(b, i + 1) ||
    rest(a, i) === rest(b, i + 1) ||
    rest(a, i + 1) === rest(b, i)
  );
}

// Tree nodes are {op, args} plus `value` (const, pow), `text` (const) or `name` (param).
// They are never modified, so mutated trees can share branches.
const leaf = (op) => ({ op, args: [] });
const call = (op, arg) => ({ op, args: [arg] });
const join = (op, left, right) => ({ op, args: [left, right] });
const raise = (base, value) => ({ op: "pow", value, args: [base] });
const number = (value, text = String(value)) => ({
  op: "const",
  value,
  text,
  args: [],
});

/** Precedence as in Python: `-z^2` is -(z^2), `z^2^2` groups right, the rest group left. */
function buildTree(tokens) {
  let at = 0;
  const peek = () => tokens[at]?.text;
  const mark = (node, token) => ({ ...node, index: token.index });

  const chain = (operators, operand) => () => {
    let left = operand();
    while (operators.includes(peek())) {
      const token = tokens[at++];
      left = mark(join(BINARY.get(token.text), left, operand()), token);
    }
    return left;
  };
  const product = chain(["*", "/"], signed);
  const sum = chain(["+", "-"], product);

  function signed() {
    if (peek() !== "-") return power();
    const token = tokens[at++];
    return mark(call("neg", signed()), token);
  }

  function power() {
    const base = value();
    if (peek() !== "^") return base;
    const token = tokens[at++];
    const start = tokens[at] || token;
    const exponent = signed();
    const whole = exponent.op === "const" && /^\d+$/.test(exponent.text);
    if (!whole || exponent.value < 1 || exponent.value > MAX_POWER) {
      fail(
        "Unsupported power",
        start.index,
        `powers must be whole numbers from 1 to ${MAX_POWER}, e.g. z^2; write 1/z^2 for negative powers and (z^2)^3 for stacked ones`,
      );
    }
    return mark(raise(base, exponent.value), token);
  }

  function value() {
    const token = tokens[at];
    const before = tokens[at - 1];
    if (!token)
      fail(`Formula needs a value after '${before.text}'`, before.index);
    at++;
    const { kind, text } = token;
    if (kind === "number") return mark(number(Number(text), text), token);
    if (FUNCTIONS.has(text)) {
      at++; // lex() has checked that a '(' follows
      if (peek() === ")")
        fail(
          `Function '${text}' needs exactly one value`,
          token.index,
          `write ${text}(z)`,
        );
      return mark(call(text, group()), token);
    }
    if (kind === "name") return mark(named(text), token);
    if (text === "(") {
      if (peek() === ")")
        fail(
          "Empty parentheses",
          token.index,
          "put a value inside or remove them",
        );
      return group();
    }
    if (text === "+" && (!before || before.text !== "+")) {
      fail("A leading '+' is not supported", token.index, "remove it");
    }
    return fail(
      `Formula needs a value before '${text}'`,
      token.index,
      "check that every operator has a value on each side",
    );
  }

  function group() {
    const inside = sum();
    at++; // lex() has balanced the parentheses, so this is the ')'
    return inside;
  }

  return sum();
}

function named(name) {
  if (VARIABLES.has(name)) return leaf(name);
  if (CONSTANTS.has(name)) return number(CONSTANTS.get(name), name);
  return name === "i" || name === "j"
    ? leaf("i")
    : { op: "param", name, args: [] };
}

function compile(tree, names) {
  const program = [];
  const emit = (node, depth) => {
    if (depth > MAX_DEPTH) {
      fail(
        `Formula chains or nests more than ${MAX_DEPTH} levels of operations`,
        node.index,
        "simplify it",
      );
    }
    for (const arg of node.args) emit(arg, depth + 1);
    if (node.op === "const" && !(node.value <= MAX_ABS_VALUE)) {
      fail(
        `Number ${node.text} is too large`,
        node.index,
        `the limit is ${MAX_ABS_VALUE}`,
      );
    }
    program.push([
      node.op,
      node.op === "param" ? names.indexOf(node.name) : (node.value ?? 0),
    ]);
    if (program.length > MAX_OPS)
      fail(
        `Formula needs more than ${MAX_OPS} operations`,
        node.index,
        "simplify it",
      );
  };
  emit(tree, 1);
  return program;
}

// ---------------------------------------------------------------- printer ----

const SUM = 1,
  PRODUCT = 2,
  SIGN = 3,
  POWER = 4,
  VALUE = 5;
const SYMBOLS = { add: " + ", sub: " - ", mul: "*", div: "/" };

function print(node) {
  const [text] = printed(node);
  return text.length > MAX_LENGTH ? text.replaceAll(" ", "") : text;
}

/** `[text, precedence]`, with only the parentheses that keep the tree the same (or readable). */
function printed({ op, args, value, text, name }) {
  const wrap = (arg, least) => {
    const [inner, level] = printed(arg);
    return level < least ? `(${inner})` : inner;
  };
  if (op === "const") return [text, VALUE];
  if (op === "param") return [name, VALUE];
  if (!args.length) return [op, VALUE];
  if (op === "neg") return [`-${wrap(args[0], POWER)}`, SIGN];
  if (op === "pow") return [`${wrap(args[0], VALUE)}^${value}`, POWER];
  if (!(op in SYMBOLS)) return [`${op}(${printed(args[0])[0]})`, VALUE];
  const level = op === "add" || op === "sub" ? SUM : PRODUCT;
  const right = args[1].op === "neg" ? VALUE : level + 1;
  return [wrap(args[0], level) + SYMBOLS[op] + wrap(args[1], right), level];
}

// ---------------------------------------------------------------- evaluation ----

const RE = new Float64Array(MAX_DEPTH + 1);
const IM = new Float64Array(MAX_DEPTH + 1);

/**
 * One step of the formula into RE[0], IM[0]. `at` holds the real and imaginary parts of
 * z, c and zp, then k and n. False when it divides by zero, which counts as an escape.
 */
function step(program, at, params) {
  let top = -1;
  for (const [op, value] of program) {
    const a = RE[top],
      b = IM[top];
    switch (op) {
      case "z":
        RE[++top] = at[0];
        IM[top] = at[1];
        break;
      case "c":
        RE[++top] = at[2];
        IM[top] = at[3];
        break;
      case "zp":
        RE[++top] = at[4];
        IM[top] = at[5];
        break;
      case "k":
        RE[++top] = at[6];
        IM[top] = 0;
        break;
      case "n":
        RE[++top] = at[7];
        IM[top] = 0;
        break;
      case "i":
        RE[++top] = 0;
        IM[top] = 1;
        break;
      case "const":
        RE[++top] = value;
        IM[top] = 0;
        break;
      case "param":
        RE[++top] = params[value];
        IM[top] = 0;
        break;
      case "add":
        top--;
        RE[top] += a;
        IM[top] += b;
        break;
      case "sub":
        top--;
        RE[top] -= a;
        IM[top] -= b;
        break;
      case "mul": {
        const x = RE[--top],
          y = IM[top];
        RE[top] = x * a - y * b;
        IM[top] = x * b + y * a;
        break;
      }
      case "div": {
        const size = a * a + b * b;
        if (size === 0) return false;
        const x = RE[--top],
          y = IM[top];
        RE[top] = (x * a + y * b) / size;
        IM[top] = (y * a - x * b) / size;
        break;
      }
      case "pow": {
        let x = a,
          y = b;
        for (let left = value; left > 1; left--)
          [x, y] = [x * a - y * b, x * b + y * a];
        RE[top] = x;
        IM[top] = y;
        break;
      }
      case "neg":
        RE[top] = -a;
        IM[top] = -b;
        break;
      case "sin":
        RE[top] = Math.sin(a) * Math.cosh(b);
        IM[top] = Math.cos(a) * Math.sinh(b);
        break;
      case "cos":
        RE[top] = Math.cos(a) * Math.cosh(b);
        IM[top] = -Math.sin(a) * Math.sinh(b);
        break;
      case "exp":
        RE[top] = Math.exp(a) * Math.cos(b);
        IM[top] = Math.exp(a) * Math.sin(b);
        break;
      case "abs":
        RE[top] = Math.hypot(a, b);
        IM[top] = 0;
        break;
      case "conj":
        IM[top] = -b;
        break;
      case "re":
        IM[top] = 0;
        break;
      case "im":
        RE[top] = b;
        IM[top] = 0;
        break;
      case "fold":
        RE[top] = Math.abs(a);
        IM[top] = Math.abs(b);
        break;
      default:
        throw new Error(`Unknown opcode ${op}`);
    }
  }
  return true;
}

/**
 * For the parameter explorer's sketches: `next(at, params)` moves `at`, laid out as for `step`,
 * on by one iteration. It returns false on a division by zero.
 */
export const orbit = (source) => {
  const { names, program } = parse(source);
  const next = (at, params) => {
    if (!step(program, at, params)) return false;
    at[4] = at[0];
    at[5] = at[1];
    at[0] = RE[0];
    at[1] = IM[0];
    return true;
  };
  return { names, program, next };
};

// Points with every mix of signs, so formulas that differ anywhere usual differ here.
const SAMPLES = [
  [0.61, 0.37, -0.43, 0.29, 0.17, -0.53, -0.7, 2],
  [-0.47, 0.71, 0.31, -0.59, -0.67, 0.23, 0.6, 3],
  [0.83, -0.41, -0.73, -0.19, 0.39, 0.57, 0.4, 5],
  [-0.29, -0.89, 0.53, 0.67, -0.13, -0.31, -0.9, 7],
];

/** Equal for formulas that compute the same thing however they are written. */
function fingerprint({ program, names }) {
  const params = names.map((name) => 0.3 + name.charCodeAt(0) * 0.0137);
  return SAMPLES.map((at) =>
    step(program, at, params)
      ? `${RE[0].toPrecision(9)},${IM[0].toPrecision(9)}`
      : "zero",
  ).join(";");
}

// Small test renders with the studio's defaults: k = -0.5 and new sliders at 1. Formulas
// with sin, cos or exp are normally used with a wide view and a large escape radius.
const STEPS = 20;
const COLUMNS = 12;
const ROWS = 10;
const PROBES = [
  { x: -0.2, width: 1.8, height: 1.5, bailout: 2 },
  { x: 0, width: 1.6, height: 1.5, bailout: 2, julia: [-0.7269, 0.1889] },
];
const WAVE_PROBE = {
  x: 0,
  width: 4,
  height: 2.5,
  bailout: 50,
  julia: [1, 0.3],
};

/** Whether a test render has structure, rather than hardly escaping or escaping all at once. */
function isLively(
  { program, names },
  { x, width, height, bailout, julia },
  budget,
) {
  const params = names.map(() => 1);
  const total = COLUMNS * ROWS;
  const levels = new Set();
  let inside = 0,
    slow = 0;
  const at = new Float64Array(8);
  for (let cell = 0; cell < total; cell++) {
    // Off-center samples stay clear of the axes, where orbits are often special.
    const px = x + width * ((((cell % COLUMNS) + 0.57) * 2) / COLUMNS - 1);
    const py = height * (((Math.floor(cell / COLUMNS) + 0.54) * 2) / ROWS - 1);
    at.set(
      julia ? [px, py, ...julia, 0, 0, -0.5, 0] : [0, 0, px, py, 0, 0, -0.5, 0],
    );
    let n = 0;
    for (; n < STEPS; n++) {
      if (!(at[0] * at[0] + at[1] * at[1] <= bailout * bailout)) break; // NaN escapes too
      at[7] = n;
      budget.left -= program.length;
      if (!step(program, at, params)) break;
      at[4] = at[0];
      at[5] = at[1];
      at[0] = RE[0];
      at[1] = IM[0];
    }
    if (n === STEPS) inside++;
    else levels.add(n);
    if (n > 3) slow++;
  }
  return inside <= total * 0.7 && slow >= total * 0.08 && levels.size >= 4;
}

// ---------------------------------------------------------------- mutations ----

const chance = (p) => Math.random() < p;
const pick = (list) => list[Math.floor(Math.random() * list.length)];
const amount = (lo, hi) =>
  number(Number((lo + Math.random() * (hi - lo)).toFixed(2)));
const Z = leaf("z"),
  C = leaf("c"),
  ZP = leaf("zp"),
  I = leaf("i");

const uses = (node, ...ops) =>
  ops.includes(node.op) || node.args.some((arg) => uses(arg, ...ops));
const moves = (node) => uses(node, "z", "zp");
const times = (left, right) => join("mul", left, right);
const plus = (left, right) => join("add", left, right);
const nudge = (tree, term) => join(chance(0.65) ? "add" : "sub", tree, term);

/** Every node, as `{node, parent, swap}` where `swap(next)` is the tree with it replaced. */
function sites(node, parent = null, swap = (next) => next) {
  const below = node.args.flatMap((arg, i) =>
    sites(arg, node, (next) =>
      swap({
        ...node,
        args: node.args.map((old, j) => (j === i ? next : old)),
      }),
    ),
  );
  return [{ node, parent, swap }, ...below];
}

const at = (tree, test, change) => {
  const site = pick(sites(tree).filter(test));
  return site ? site.swap(change(site.node)) : null;
};
const isZ = ({ node }) => node.op === "z";
const isTerm = ({ node }) =>
  ["z", "pow", "sin", "cos", "exp", "fold", "conj"].includes(node.op) &&
  moves(node);

/** Each family makes one random change to a tree, or returns null when it does not apply. */
const FAMILIES = {
  power(tree) {
    const changed = at(
      tree,
      ({ node }) => node.op === "pow" && moves(node),
      (node) =>
        raise(
          node.args[0],
          pick(
            [-2, -1, 1, 1, 2]
              .map((d) => node.value + d)
              .filter((p) => p >= 2 && p <= MAX_POWER),
          ),
        ),
    );
    if (changed && chance(0.8)) return changed;
    return (
      at(
        tree,
        (site) =>
          isTerm(site) && site.node.op !== "pow" && site.parent?.op !== "pow",
        (node) => raise(node, pick([2, 2, 3])),
      ) || changed
    );
  },

  symmetry(tree) {
    const mirrored = ({ op }) => op === "conj" || op === "fold";
    // Mirroring the whole formula with conj only flips the picture.
    return (
      at(
        tree,
        (site) => isTerm(site) && site.parent && !mirrored(site.parent),
        (node) => {
          if (mirrored(node))
            return chance(0.3)
              ? node.args[0]
              : call(node.op === "conj" ? "fold" : "conj", node.args[0]);
          const re = call("re", node),
            im = call("im", node);
          return pick([
            () => call("conj", node),
            () => call("fold", node),
            () => plus(call("abs", re), times(I, im)),
            () => plus(re, times(I, call("abs", im))),
          ])();
        },
      ) || call("fold", tree)
    );
  },

  wave(tree) {
    return pick([
      () =>
        at(
          tree,
          ({ node }) => node.op === "sin" || node.op === "cos",
          (node) => call(node.op === "sin" ? "cos" : "sin", node.args[0]),
        ),
      () => at(tree, isZ, (node) => call("sin", node)),
      () =>
        at(tree, isTerm, (node) =>
          times(node, call("cos", times(amount(0.3, 1.2), Z))),
        ),
      () =>
        nudge(
          tree,
          times(
            amount(0.15, 0.6),
            call(pick(["sin", "cos"]), times(number(pick([2, 3, 4])), Z)),
          ),
        ),
      () =>
        nudge(
          tree,
          times(
            amount(0.1, 0.4),
            call("exp", chance(0.5) ? call("neg", Z) : times(I, Z)),
          ),
        ),
    ])();
  },

  perturb(tree) {
    return pick([
      () =>
        at(
          tree,
          ({ node }) =>
            node.op === "const" && !CONSTANTS.has(node.text) && node.value > 0,
          ({ value }) =>
            number(
              Number(
                Math.min(
                  MAX_ABS_VALUE,
                  value * pick([0.6, 0.75, 1.25, 1.5]),
                ).toPrecision(3),
              ),
            ),
        ),
      () => nudge(tree, times(amount(0.15, 0.6), raise(Z, pick([3, 4, 5])))),
      () => nudge(tree, times(times(amount(0.2, 0.7), C), Z)),
      () => nudge(tree, times(amount(0.2, 0.6), raise(C, 2))),
      () => at(tree, isZ, (node) => plus(node, times(amount(0.15, 0.5), C))),
      () =>
        at(tree, isTerm, (node) =>
          join(
            "div",
            node,
            plus(number(1), times(amount(0.1, 0.4), raise(Z, 2))),
          ),
        ),
    ])();
  },

  memory(tree) {
    return pick([
      () => nudge(tree, times(amount(0.2, 0.6), ZP)),
      () =>
        nudge(tree, times(amount(0.2, 0.6), call(pick(["conj", "fold"]), ZP))),
      () => nudge(tree, times(amount(0.2, 0.6), raise(ZP, 2))),
      () => at(tree, isZ, (node) => plus(node, times(amount(0.15, 0.45), ZP))),
      () =>
        at(
          tree,
          ({ node }) =>
            node.op === "pow" && node.args[0].op === "z" && node.value > 1,
          ({ value }) => times(value > 2 ? raise(Z, value - 1) : Z, ZP),
        ),
    ])();
  },

  swirl(tree) {
    const size = call("abs", Z);
    return pick([
      () =>
        at(tree, isTerm, (node) =>
          times(node, call("exp", times(times(amount(0.3, 1.2), I), size))),
        ),
      () => nudge(tree, times(times(amount(0.2, 0.6), I), size)),
      () => nudge(tree, times(amount(0.2, 0.6), size)),
      () =>
        nudge(
          tree,
          times(times(amount(0.3, 0.9), call("re", Z)), call("im", Z)),
        ),
    ])();
  },
};

/** Keeps a formula from only ever growing as it is evolved again and again. */
function simplify(tree) {
  return at(
    tree,
    ({ node }) => node.args.length > 0 && node.args.some(moves),
    (node) => pick(node.args.filter(moves)),
  );
}

/** A formula that never makes a picture, such as `z`, gets the parts it lacks. */
function anchor(tree) {
  let out = tree;
  if (!sites(tree).some(({ node }) => node.op === "pow" && moves(node)))
    out = plus(out, raise(Z, 2));
  return uses(out, "c") ? out : plus(out, C);
}

/**
 * Up to `count` different variations of `source`, in random order, spread over the
 * families above. Every one is valid, computes something new and, in small test renders,
 * keeps escaping wherever `source` does. Work is capped, so an unusual formula can get
 * fewer. Throws like `analyzeEquation` when `source` is invalid.
 */
export function mutations(source, count = 6) {
  const original = parse(source);
  const wanted = Math.max(0, Math.min(24, Math.floor(Number(count)) || 0));
  const budget = { left: 2e6 + wanted * 1e6 }; // opcodes, roughly 10 ns each
  const probes = uses(original.tree, "sin", "cos", "exp")
    ? [...PROBES, WAVE_PROBE]
    : PROBES;
  const lively = probes.filter((probe) => isLively(original, probe, budget));
  const survives = (made) =>
    lively.length
      ? lively.every((probe) => isLively(made, probe, budget))
      : probes.some((probe) => isLively(made, probe, budget));

  const tree = lively.length ? original.tree : anchor(original.tree);
  const longest = Math.max(120, print(original.tree).length);
  const mostOps = Math.max(48, original.program.length);
  const families = Object.values(FAMILIES);
  if (original.program.length > 12) families.push(simplify);
  const pool = families.map((mutate) => ({ mutate, made: 0, tries: 0 }));

  const seen = new Set([fingerprint(original)]);
  const found = [];
  for (
    let tries = wanted * 24;
    tries > 0 && found.length < wanted && budget.left > 0;
    tries--
  ) {
    // Favor families with little to show so far, but let a stubborn one wait its turn.
    const score = (f) => f.made * 8 + f.tries;
    const least = Math.min(...pool.map(score));
    const family = pick(pool.filter((f) => score(f) === least));
    family.tries++;

    let next = family.mutate(tree);
    if (next && chance(0.25)) next = pick(families)(next) || next;
    if (!next || !uses(next, "z") || (uses(tree, "c") && !uses(next, "c")))
      continue;
    const text = print(next);
    if (text.length > longest) continue;
    let made;
    try {
      made = parse(text);
    } catch (_) {
      continue;
    } // grew past a limit
    if (made.program.length > mostOps) continue;
    const key = fingerprint(made);
    if (seen.has(key)) continue;
    seen.add(key);
    if (!survives(made)) continue;
    family.made++;
    found.push(text);
  }
  return found;
}
