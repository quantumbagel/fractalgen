// Flat, row-major views borrowed from web_buffers for the duration of each call.
// Keep the recurrence order in sync with fractalgen/kernels.py. All arithmetic
// is on JS numbers (double), even when the input view holds narrower values.

// fractalgen.kernels.KIND
const MANDELBROT = 0, JULIA = 1, BURNING_SHIP = 2, BUFFALO = 3, TRICORN = 4;
const PHOENIX = 5, CELTIC = 6, MULTIBROT3 = 7, MULTIBROT4 = 8;

export function escapeKernel(h, w, cr, ci, maxIter, kind, jcr, jci, pk, done, smooth, escaped) {
    const seeded = kind === JULIA || kind === PHOENIX;
    for (let y = 0; y < h; y++) {
        const end = (y + 1) * w;
        for (let p = y * w; p < end; p++) {
            let cx = cr[p], cy = ci[p];
            smooth[p] = 0;
            escaped[p] = 0;
            if (kind === MANDELBROT && cx > -1.25 && cx < 0.38 && Math.abs(cy) < 0.66) {
                // Strict cardioid / period-two bulb interior, with the native margin.
                const yy = cy * cy, dx = cx - 0.25, q = dx * dx + yy;
                if (q * (q + dx) < 0.25 * yy - 1e-12 ||
                    (cx + 1) * (cx + 1) + yy < 0.0625 - 1e-12) continue;
            }
            let zr = 0, zi = 0;
            if (seeded) {
                zr = cx;
                zi = cy;
                cx = jcr;
                cy = kind === PHOENIX ? 0 : jci;
            }
            let pr = 0, pi = 0;
            let sr = 0, si = 0, spr = 0, spi = 0;
            let count = 0, limit = 8;
            for (let n = 0; n < maxIter; n++) {
                if (kind === BURNING_SHIP || kind === BUFFALO) {
                    zr = Math.abs(zr);
                    zi = Math.abs(zi);
                } else if (kind === TRICORN) {
                    zi = -zi;
                }
                const rr = zr * zr, ii = zi * zi, mag2 = rr + ii;
                if (mag2 > 4) {
                    const nu = n + 1 - Math.log(Math.log(Math.sqrt(mag2))) / Math.LN2;
                    smooth[p] = Math.max(0, Math.min(maxIter, nu));
                    escaped[p] = 1;
                    break;
                }
                let nr, ni;
                switch (kind) {
                    case PHOENIX:
                        nr = rr - ii + cx + pk * pr;
                        ni = 2 * zr * zi + pk * pi;
                        pr = zr;
                        pi = zi;
                        break;
                    case CELTIC:
                        nr = Math.abs(rr - ii) + cx;
                        ni = 2 * zr * zi + cy;
                        break;
                    case BUFFALO:
                        nr = rr - ii - zr + cx;
                        ni = 2 * zr * zi - zi + cy;
                        break;
                    case MULTIBROT3:
                        nr = zr * (rr - 3 * ii) + cx;
                        ni = zi * (3 * rr - ii) + cy;
                        break;
                    case MULTIBROT4: {
                        const ar = rr - ii, ai = 2 * zr * zi;
                        nr = ar * ar - ai * ai + cx;
                        ni = 2 * ar * ai + cy;
                        break;
                    }
                    default:
                        nr = rr - ii + cx;
                        ni = 2 * zr * zi + cy;
                }
                zr = nr;
                zi = ni;
                // Brent checkpoints start after eight steps. Phoenix also needs z[n-1].
                if (n >= 8 && zr === sr && zi === si && pr === spr && pi === spi) break;
                if (++count === limit) {
                    sr = zr;
                    si = zi;
                    spr = pr;
                    spi = pi;
                    count = 0;
                    limit *= 2;
                }
            }
        }
        done[y] = 1;
    }
}

// The shipped expression formula uses ordinary iteration counts, not smoothing.
export function sineJulia(h, w, cr, ci, maxIter, cx, cy, bailout2, done, counts, escaped) {
    for (let y = 0; y < h; y++) {
        for (let p = y * w; p < (y + 1) * w; p++) {
            let zr = cr[p], zi = ci[p];
            counts[p] = 0;
            escaped[p] = 0;
            for (let i = 0; i < maxIter; i++) {
                if (zr * zr + zi * zi > bailout2) {
                    counts[p] = i + 1;
                    escaped[p] = 1;
                    break;
                }
                const a = Math.sin(zr) * Math.cosh(zi), b = Math.cos(zr) * Math.sinh(zi);
                zr = cx * a - cy * b;
                zi = cx * b + cy * a;
            }
        }
        done[y] = 1;
    }
}

// Formula Studio (fractalgen/equation_kernel.py). A formula is data: its postfix
// program selects the fixed functions below and never becomes source text. Each
// step runs over a batch of pixels, which spreads the cost of dispatching it, or
// is compiled to WebAssembly by compileEquation when STEP_CODE covers the formula.
const LANES = 128, MAX_OPS = 128, MAX_POWER = 8;

// Steps take the live lane count, then output registers, then input registers.
// Every input of a lane is read before its outputs are written.
function addStep(m, x, a, b) {
    for (let j = 0; j < m; j++) x[j] = a[j] + b[j];
}

function subStep(m, x, a, b) {
    for (let j = 0; j < m; j++) x[j] = a[j] - b[j];
}

function mulStep(m, x, a, b) {
    for (let j = 0; j < m; j++) x[j] = a[j] * b[j];
}

function divStep(m, x, a, b) {
    for (let j = 0; j < m; j++) x[j] = a[j] / b[j];
}

function negStep(m, x, a) {
    for (let j = 0; j < m; j++) x[j] = -a[j];
}

function absStep(m, x, a) {
    for (let j = 0; j < m; j++) x[j] = Math.abs(a[j]);
}

function expStep(m, x, a) {
    for (let j = 0; j < m; j++) x[j] = Math.exp(a[j]);
}

function sinStep(m, x, a) {
    for (let j = 0; j < m; j++) x[j] = Math.sin(a[j]);
}

function cosStep(m, x, a) {
    for (let j = 0; j < m; j++) x[j] = Math.cos(a[j]);
}

function hypotStep(m, x, ar, ai) {
    for (let j = 0; j < m; j++) {
        const r = ar[j], i = ai[j], s = r * r + i * i;
        // Math.hypot is slow and only needed where the squares leave double range.
        x[j] = s > 1e-280 && s < 1e300 ? Math.sqrt(s) : Math.hypot(r, i);
    }
}

function squareStep(m, x, y, ar, ai) {
    for (let j = 0; j < m; j++) {
        const r = ar[j], i = ai[j], t = r * i;
        x[j] = r * r - i * i;
        y[j] = t + t;
    }
}

function complexMulStep(m, x, y, ar, ai, br, bi) {
    for (let j = 0; j < m; j++) {
        const r = ar[j], i = ai[j], s = br[j], t = bi[j];
        x[j] = r * s - i * t;
        y[j] = r * t + i * s;
    }
}

// Smith's method. zeroStep has already marked the lanes that divide by zero.
function complexDivStep(m, x, y, ar, ai, br, bi) {
    for (let j = 0; j < m; j++) {
        const r = ar[j], i = ai[j], s = br[j], t = bi[j];
        if (Math.abs(s) >= Math.abs(t)) {
            const ratio = t / s, scale = s + t * ratio;
            x[j] = (r + i * ratio) / scale;
            y[j] = (i - r * ratio) / scale;
        } else {
            const ratio = s / t, scale = s * ratio + t;
            x[j] = (r * ratio + i) / scale;
            y[j] = (i * ratio - r) / scale;
        }
    }
}

function zeroStep(m, dead, br, bi) {
    for (let j = 0; j < m; j++) if (br[j] === 0 && bi[j] === 0) dead[j] = 1;
}

function complexExpStep(m, x, y, ar, ai) {
    for (let j = 0; j < m; j++) {
        const size = Math.exp(ar[j]), i = ai[j];
        x[j] = size * Math.cos(i);
        y[j] = size * Math.sin(i);
    }
}

function complexSinStep(m, x, y, ar, ai) {
    for (let j = 0; j < m; j++) {
        const r = ar[j], i = ai[j];
        x[j] = Math.sin(r) * Math.cosh(i);
        y[j] = Math.cos(r) * Math.sinh(i);
    }
}

function complexCosStep(m, x, y, ar, ai) {
    for (let j = 0; j < m; j++) {
        const r = ar[j], i = ai[j];
        x[j] = Math.cos(r) * Math.cosh(i);
        y[j] = -Math.sin(r) * Math.sinh(i);
    }
}

// Lower postfix to steps, as _Emitter does. A value is its [real, imaginary]
// registers. Null marks a known real value: treating it as x + 0i would turn
// infinities into NaNs and could pick another branch of the arithmetic.
function lowerEquation(program, values, leaves, dead) {
    if (!Array.isArray(program) || program.length > MAX_OPS) throw new Error('Invalid equation program');
    const steps = [], stack = [];
    const register = (value = 0) => new Float64Array(LANES).fill(value);
    const zero = register();
    const emit = (run, outputs, ...args) => {
        steps.push({ run, outputs, args });
    };
    const real = (run, a, b) => {
        const x = register();
        emit(run, 1, x, a, b);
        return x;
    };
    const complex = (run, ...args) => {
        const x = register(), y = register();
        emit(run, 2, x, y, ...args);
        return [x, y];
    };
    const pop = () => {
        if (!stack.length) throw new Error('Equation program is not valid postfix');
        return stack.pop();
    };
    const mul = ([ar, ai], [br, bi]) => {
        if (ai && bi)
            return ar === br && ai === bi ? complex(squareStep, ar, ai) : complex(complexMulStep, ar, ai, br, bi);
        const x = real(mulStep, ar, br);
        if (ai) return [x, real(mulStep, ai, br)];
        return [x, bi && real(mulStep, bi, ar)];
    };
    for (const [op, argument] of program) {
        if (leaves.has(op)) {
            stack.push(leaves.get(op));
            continue;
        }
        if (op === 'const' || op === 'param') {
            const value = op === 'const' ? argument : Number.isInteger(argument) ? values[argument] : null;
            if (typeof value !== 'number') throw new Error(`Invalid equation ${op}`);
            stack.push([register(value), null]);
            continue;
        }
        const b = pop(), [br, bi] = b;
        switch (op) {
            case 'add': {
                const [ar, ai] = pop();
                stack.push([real(addStep, ar, br), ai && bi ? real(addStep, ai, bi) : ai || bi]);
                break;
            }
            case 'sub': {
                const [ar, ai] = pop(), x = real(subStep, ar, br);
                stack.push([x, !bi ? ai : ai ? real(subStep, ai, bi) : real(negStep, bi)]);
                break;
            }
            case 'mul':
                stack.push(mul(pop(), b));
                break;
            case 'div': {
                const [ar, ai] = pop();
                emit(zeroStep, 1, dead, br, bi || zero);
                stack.push(
                    bi
                        ? complex(complexDivStep, ar, ai || zero, br, bi)
                        : [real(divStep, ar, br), ai && real(divStep, ai, br)],
                );
                break;
            }
            case 'pow': {
                if (!Number.isInteger(argument) || argument < 1 || argument > MAX_POWER)
                    throw new Error('Invalid equation power');
                let result = null, base = b;
                for (let e = argument; ; base = mul(base, base)) {
                    if (e & 1) result = result ? mul(result, base) : base;
                    e >>= 1;
                    if (!e) break;
                }
                stack.push(result);
                break;
            }
            case 'neg':
                stack.push([real(negStep, br), bi && real(negStep, bi)]);
                break;
            case 'conj':
                stack.push([br, bi && real(negStep, bi)]);
                break;
            case 'fold':
                stack.push([real(absStep, br), bi && real(absStep, bi)]);
                break;
            case 're':
                stack.push([br, null]);
                break;
            case 'im':
                stack.push([bi || zero, null]);
                break;
            case 'abs':
                stack.push([bi ? real(hypotStep, br, bi) : real(absStep, br), null]);
                break;
            case 'exp':
                stack.push(bi ? complex(complexExpStep, br, bi) : [real(expStep, br), null]);
                break;
            case 'sin':
                stack.push(bi ? complex(complexSinStep, br, bi) : [real(sinStep, br), null]);
                break;
            case 'cos':
                stack.push(bi ? complex(complexCosStep, br, bi) : [real(cosStep, br), null]);
                break;
            default:
                throw new Error('Unknown equation opcode');
        }
    }
    const [re, im] = pop();
    if (stack.length) throw new Error('Equation program is not valid postfix');
    return { steps, real: re, imag: im || zero };
}

// The same steps in WebAssembly, for one pixel. Modules consist of these fixed
// instruction sequences: formula text and names never reach them. Numbers and
// sliders are read from memory, so changing them reuses the compiled code.
const F64 = 0x7c, I32 = 0x7f, VOID = 0x40;
const OP = {
    block: 0x02, loop: 0x03, if: 0x04, else: 0x05, end: 0x0b, br: 0x0c, brIf: 0x0d, call: 0x10,
    get: 0x20, set: 0x21, load: 0x2b, store: 0x39, i32: 0x41, f64: 0x44,
    i32Not: 0x45, i32Less: 0x49, i32Add: 0x6a, and: 0x71,
    eq: 0x61, lt: 0x63, gt: 0x64, le: 0x65, ge: 0x66,
    abs: 0x99, neg: 0x9a, sqrt: 0x9f, add: 0xa0, sub: 0xa1, mul: 0xa2, div: 0xa3,
};
// Locals: the parameters, the byte offset of the pixel, then doubles.
const BYTES = 0, MAX_ITER = 1, BAILOUT2 = 2, AT = 3, N = 4, ZR = 5, ZI = 6, PR = 7, PI = 8, CR = 9, CI = 10;
const SR = 11, SI = 12, SPR = 13, SPI = 14, NEXT = 15, S = 16, T = 17, FREE = 18;
// The only functions a module can call, with their number of arguments.
const IMPORTS = [['exp', 1], ['sin', 1], ['cos', 1], ['hypot', 2]];

function u32(value) {
    const bytes = [];
    for (; value > 127; value >>>= 7) bytes.push((value & 127) | 128);
    return [...bytes, value];
}

const get = (...locals) => locals.flatMap((local) => [OP.get, ...u32(local)]);
const set = (local, ...code) => [...code.flat(), OP.set, ...u32(local)];
const number = (value) => [OP.f64, ...new Uint8Array(new Float64Array([value]).buffer)];
const call = (name) => [OP.call, IMPORTS.findIndex(([known]) => known === name)];
const products = (a, b, op, c, d) => [...get(a, b), OP.mul, ...get(c, d), OP.mul, op];
const unary = (...code) => (x, a) => set(x, get(a), code);
const binary = (op) => (x, a, b) => set(x, get(a, b), op);

// Complex exp, sin and cos are missing on purpose. They need three or four calls
// into JavaScript, which cost more per pixel than the batched steps above.
const STEP_CODE = new Map([
    [addStep, binary(OP.add)],
    [subStep, binary(OP.sub)],
    [mulStep, binary(OP.mul)],
    [divStep, binary(OP.div)],
    [negStep, unary(OP.neg)],
    [absStep, unary(OP.abs)],
    [expStep, unary(...call('exp'))],
    [sinStep, unary(...call('sin'))],
    [cosStep, unary(...call('cos'))],
    [hypotStep, (x, r, i) => [
        ...set(S, products(r, r, OP.add, i, i)),
        ...get(S), ...number(1e-280), OP.gt, ...get(S), ...number(1e300), OP.lt, OP.and,
        OP.if, F64, ...get(S), OP.sqrt, OP.else, ...get(r, i), ...call('hypot'), OP.end,
        ...set(x),
    ]],
    [squareStep, (x, y, r, i) => [
        ...set(x, products(r, r, OP.sub, i, i)),
        ...set(T, get(r, i), OP.mul), ...set(y, get(T, T), OP.add),
    ]],
    [complexMulStep, (x, y, r, i, s, t) => [
        ...set(x, products(r, s, OP.sub, i, t)), ...set(y, products(r, t, OP.add, i, s)),
    ]],
    [complexDivStep, (x, y, r, i, s, t) => [
        ...get(s), OP.abs, ...get(t), OP.abs, OP.ge, OP.if, VOID,
        ...set(S, get(t, s), OP.div), ...set(T, get(s, t, S), OP.mul, OP.add),
        ...set(x, get(r, i, S), OP.mul, OP.add, get(T), OP.div),
        ...set(y, get(i, r, S), OP.mul, OP.sub, get(T), OP.div),
        OP.else,
        ...set(S, get(s, t), OP.div), ...set(T, get(s, S), OP.mul, get(t), OP.add),
        ...set(x, get(r, S), OP.mul, get(i), OP.add, get(T), OP.div),
        ...set(y, get(i, S), OP.mul, get(r), OP.sub, get(T), OP.div),
        OP.end,
    ]],
    // Leaves like a nonfinite result of this step, which gets the same count.
    [zeroStep, (dead, r, i) => [
        ...get(r), ...number(0), OP.eq, ...get(i), ...number(0), OP.eq, OP.and, OP.if, VOID,
        ...set(ZR, number(NaN)), ...set(N, get(N), number(1), OP.add), OP.br, 2, OP.end,
    ]],
]);

// Compiled code sees this page only, never the borrowed views: z, c and n for a
// batch of pixels, then the numbers of the formula. Engines may switch to
// optimized code only between calls, so batches are small.
const BATCH = 512, MAX_KERNELS = 32;
const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
const [pageZr, pageZi, pageCr, pageCi, pageN, pageNumbers] =
    [0, 1, 2, 3, 4, 5].map((i) => new Float64Array(memory.buffer, 8 * BATCH * i, BATCH));
const kernels = new Map(); // by formula structure, least recently used first

// One pixel after another, with the semantics of _KERNEL. Leaves n and z of the last
// step in the page. Orbits that cycle count as finished, with n = maxIter.
function equationCode(steps, result, constants, cyclic, twoStep) {
    const load = (index) => [OP.load, 3, ...u32(pageZr.byteLength * index)];
    const store = (index, local) => [...get(AT, local), OP.store, 3, ...u32(pageZr.byteLength * index)];
    const same = (a, b) => [...get(a, b), OP.eq];
    // Brent checkpoints after 8, 8 + 16, 8 + 16 + 32, ... steps.
    const cycleCheck = [
        ...same(ZR, SR), ...same(ZI, SI), OP.and,
        ...(twoStep ? [...same(PR, SPR), OP.and, ...same(PI, SPI), OP.and] : []),
        OP.if, VOID, ...set(N, get(MAX_ITER)), OP.br, 2, OP.end,
        ...same(N, NEXT), OP.if, VOID,
        ...set(SR, get(ZR)), ...set(SI, get(ZI)), ...set(SPR, get(PR)), ...set(SPI, get(PI)),
        ...set(NEXT, get(NEXT, NEXT), OP.add, number(8), OP.add), OP.end,
    ];
    return [
        ...constants.flatMap((local, i) => set(local, [OP.i32, 0], [OP.load, 3, ...u32(pageNumbers.byteOffset + 8 * i)])),
        OP.loop, VOID,
        ...[ZR, ZI, CR, CI].flatMap((local, i) => set(local, get(AT), load(i))),
        ...[PR, PI, N].flatMap((local) => set(local, number(0))),
        ...set(SR, number(NaN)), ...set(NEXT, number(8)),
        OP.block, VOID, OP.loop, VOID,
        ...get(N, MAX_ITER), OP.ge, OP.brIf, 1,
        ...products(ZR, ZR, OP.add, ZI, ZI), ...get(BAILOUT2), OP.le, OP.i32Not, OP.brIf, 1, // also NaN
        ...steps,
        // The result may be the zp being replaced: read it first.
        ...get(...result), ...set(PR, get(ZR)), ...set(PI, get(ZI)), ...set(ZI), ...set(ZR),
        ...set(N, get(N), number(1), OP.add),
        ...(cyclic ? cycleCheck : []),
        OP.br, 0, OP.end, OP.end,
        ...store(0, ZR), ...store(1, ZI), ...store(4, N),
        ...set(AT, get(AT), [OP.i32, 8, OP.i32Add]),
        ...get(AT, BYTES), OP.i32Less, OP.brIf, 0, OP.end,
        OP.end,
    ];
}

function equationModule(code, locals) {
    const vector = (items) => [...u32(items.length), ...items.flat()];
    const section = (id, items) => [id, ...vector(vector(items))];
    const name = (text) => vector([...text].map((char) => char.charCodeAt(0)));
    const body = [...vector([[1, I32], [...u32(locals - N), F64]]), ...code];
    return new WebAssembly.Module(new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
        ...section(1, [
            ...IMPORTS.map(([, count]) => [0x60, ...vector(new Array(count).fill(F64)), 1, F64]),
            [0x60, 3, I32, F64, F64, 0],
        ]),
        ...section(2, [
            ...IMPORTS.map(([math], type) => [...name('math'), ...name(math), 0, type]),
            [...name('page'), ...name('memory'), 2, 0, 1],
        ]),
        ...section(3, [[IMPORTS.length]]),
        ...section(7, [[...name('run'), 0, IMPORTS.length]]),
        ...section(10, [vector(body)]),
    ]));
}

// Returns the compiled loop with its numbers in place, or null if a step has no code.
// state lists the registers of N, ZR, ZI, ... in order. Any other register that no
// step writes before it is read holds a number.
function compileEquation(shape, steps, state, result, cyclic, twoStep) {
    if (!steps.every(({ run }) => STEP_CODE.has(run))) return null;
    const locals = new Map(state.map((register, i) => [register, N + i])), constants = [];
    let free = FREE;
    const read = (register) => {
        if (!locals.has(register)) {
            pageNumbers[constants.length] = register[0];
            constants.push(free);
            locals.set(register, free++);
        }
        return locals.get(register);
    };
    const code = steps.flatMap(({ run, args, outputs }) => {
        const inputs = args.slice(outputs).map((arg) => arg && read(arg));
        for (const register of args.slice(0, outputs)) locals.set(register, free++);
        return STEP_CODE.get(run)(...args.slice(0, outputs).map((arg) => locals.get(arg)), ...inputs);
    });
    const last = result.map(read);
    let run = kernels.get(shape);
    if (run) {
        kernels.delete(shape);
    } else {
        const module = equationModule(equationCode(code, last, constants, cyclic, twoStep), free);
        run = new WebAssembly.Instance(module, { math: Math, page: { memory } }).exports.run;
        if (kernels.size === MAX_KERNELS) kernels.delete(kernels.keys().next().value);
    }
    kernels.set(shape, run);
    return run;
}

// Count for a z that failed the bailout test at the start of step n.
function equationCount(n, zr, zi, mag2, maxIter, logBailout, logDegree) {
    if (!Number.isFinite(zr) || !Number.isFinite(zi)) return Math.max(n, 1); // step n - 1 produced it
    let count = n + 1;
    if (logDegree > 0) {
        const mag = Math.max(Math.sqrt(mag2), 1.0000001);
        count -= Math.log(Math.log(mag) / logBailout) / logDegree;
    }
    return Math.min(Math.max(count, 0), maxIter);
}

// Structures whose step is f(z)^2 + c, where f only changes signs.
const PLAIN = 0, CONJUGATE = 1, FOLDED = 2;
const QUADRATICS = new Map([
    ['z pow2 c add', PLAIN],
    ['c z pow2 add', PLAIN],
    ['z z mul c add', PLAIN],
    ['z conj pow2 c add', CONJUGATE],
    ['z fold pow2 c add', FOLDED],
]);

function quadraticEquation(size, cr, ci, maxIter, kind, julia, jcr, jci, bailout2, logBailout,
                           logDegree, counts, escaped) {
    for (let p = 0; p < size; p++) {
        let zr = 0, zi = 0, cx = cr[p], cy = ci[p];
        if (julia) {
            zr = cx;
            zi = cy;
            cx = jcr;
            cy = jci;
        } else if (kind === PLAIN && bailout2 >= 4 && cx > -1.25 && cx < 0.38 && Math.abs(cy) < 0.66) {
            // Interior points as in escapeKernel. Their orbits stay within |z| <= 2.
            const yy = cy * cy, dx = cx - 0.25, q = dx * dx + yy;
            if (q * (q + dx) < 0.25 * yy - 1e-12 || (cx + 1) * (cx + 1) + yy < 0.0625 - 1e-12) continue;
        }
        let sr = NaN, si = NaN, count = 0, limit = 8, n = 0;
        for (; n < maxIter; n++) {
            const rr = zr * zr, ii = zi * zi, mag2 = rr + ii;
            if (!(mag2 <= bailout2)) {
                counts[p] = equationCount(n, zr, zi, mag2, maxIter, logBailout, logDegree);
                escaped[p] = 1;
                break;
            }
            let t = zr * zi;
            if (kind === CONJUGATE) t = -t;
            else if (kind === FOLDED) t = Math.abs(t);
            zr = rr - ii + cx;
            zi = t + t + cy;
            if (zr === sr && zi === si) break;
            if (++count === limit) {
                sr = zr;
                si = zi;
                count = 0;
                limit *= 2;
            }
        }
        if (n >= maxIter && !(Number.isFinite(zr) && Number.isFinite(zi))) {
            counts[p] = maxIter;
            escaped[p] = 1;
        }
    }
}

export function equationKernel(h, w, cr, ci, maxIter, programJson, values, julia, jcr, jci, k,
                               bailout2, logDegree, done, counts, escaped) {
    const size = h * w, program = JSON.parse(programJson);
    const register = (value = 0) => new Float64Array(LANES).fill(value);
    const zr = register(), zi = register(), pr = register(), pi = register();
    const cx = register(jcr), cy = register(jci), step = register();
    const sr = register(), si = register(), spr = register(), spi = register();
    const pixel = new Uint32Array(LANES), dead = new Uint8Array(LANES);
    const leaves = new Map([
        ['z', [zr, zi]],
        ['c', [cx, cy]],
        ['zp', [pr, pi]],
        ['k', [register(k), null]],
        ['n', [step, null]],
        ['i', [register(), register(1)]],
    ]);
    const { steps, real, imag } = lowerEquation(program, values, leaves, dead);
    const used = new Set(program.map(([op]) => op));
    // With n in the formula, z repeating does not mean the orbit repeats.
    const cyclic = !used.has('n'), twoStep = used.has('zp');
    const logBailout = logDegree > 0 ? Math.log(Math.sqrt(bailout2)) : 1;
    counts.fill(0);
    escaped.fill(0);

    const shape = program.map(([op, value]) => (op === 'pow' ? op + value : op)).join(' ');
    const kind = QUADRATICS.get(shape);
    if (kind !== undefined) {
        quadraticEquation(size, cr, ci, maxIter, kind, julia, jcr, jci, bailout2, logBailout,
                          logDegree, counts, escaped);
        done.fill(1, 0, h);
        return;
    }

    const run = compileEquation(shape, steps, [step, zr, zi, pr, pi, cx, cy], [real, imag], cyclic, twoStep);
    if (run) {
        const [pageR, pageI, otherR, otherI] =
            julia ? [pageZr, pageZi, pageCr, pageCi] : [pageCr, pageCi, pageZr, pageZi];
        for (let start = 0; start < size; start += BATCH) {
            const end = Math.min(start + BATCH, size);
            pageR.set(cr.subarray(start, end));
            pageI.set(ci.subarray(start, end));
            otherR.fill(julia ? jcr : 0);
            otherI.fill(julia ? jci : 0);
            run(8 * (end - start), maxIter, bailout2);
            for (let p = start, j = 0; p < end; p++, j++) {
                const n = pageN[j], r = pageZr[j], i = pageZi[j];
                if (n >= maxIter && Number.isFinite(r) && Number.isFinite(i)) continue;
                // At most maxIter, even if that is zero and the pixel is not finite.
                counts[p] = Math.min(maxIter, equationCount(n, r, i, r * r + i * i, maxIter, logBailout, logDegree));
                escaped[p] = 1;
            }
        }
        done.fill(1, 0, h);
        return;
    }

    for (let start = 0; start < size; start += LANES) {
        let live = Math.min(LANES, size - start);
        for (let j = 0; j < live; j++) {
            const p = start + j;
            pixel[j] = p;
            zr[j] = julia ? cr[p] : 0;
            zi[j] = julia ? ci[p] : 0;
            cx[j] = julia ? jcr : cr[p];
            cy[j] = julia ? jci : ci[p];
            pr[j] = pi[j] = 0;
            sr[j] = si[j] = spr[j] = spi[j] = NaN;
        }
        // Lanes are visited last to first, so the lane that replaces a finished one
        // has already been handled. dead, real and imag need no copy for that reason.
        const drop = (j) => {
            live--;
            pixel[j] = pixel[live];
            zr[j] = zr[live];
            zi[j] = zi[live];
            pr[j] = pr[live];
            pi[j] = pi[live];
            cx[j] = cx[live];
            cy[j] = cy[live];
            sr[j] = sr[live];
            si[j] = si[live];
            spr[j] = spr[live];
            spi[j] = spi[live];
        };
        // All lanes are at the same n, so they share the Brent checkpoints.
        let count = 0, limit = 8;
        for (let n = 0; n < maxIter; n++) {
            for (let j = live - 1; j >= 0; j--) {
                const r = zr[j], i = zi[j], mag2 = r * r + i * i;
                if (mag2 <= bailout2) continue;
                counts[pixel[j]] = equationCount(n, r, i, mag2, maxIter, logBailout, logDegree);
                escaped[pixel[j]] = 1;
                drop(j);
            }
            if (!live) break;
            if (!cyclic) step.fill(n, 0, live);
            for (let s = 0; s < steps.length; s++) {
                const { run, args } = steps[s];
                run(live, args[0], args[1], args[2], args[3], args[4], args[5]);
            }
            for (let j = live - 1; j >= 0; j--) {
                if (dead[j]) {
                    dead[j] = 0;
                    counts[pixel[j]] = n + 1;
                    escaped[pixel[j]] = 1;
                    drop(j);
                    continue;
                }
                // The result may be the zp being replaced: read it first.
                const r = real[j], i = imag[j];
                pr[j] = zr[j];
                pi[j] = zi[j];
                zr[j] = r;
                zi[j] = i;
                if (r === sr[j] && i === si[j] && (!twoStep || (pr[j] === spr[j] && pi[j] === spi[j]))) drop(j);
            }
            if (cyclic && ++count === limit) {
                sr.set(zr);
                si.set(zi);
                spr.set(pr);
                spi.set(pi);
                count = 0;
                limit *= 2;
            }
        }
        for (let j = 0; j < live; j++) {
            if (Number.isFinite(zr[j]) && Number.isFinite(zi[j])) continue;
            counts[pixel[j]] = maxIter;
            escaped[pixel[j]] = 1;
        }
    }
    done.fill(1, 0, h);
}

export function orbitTrapKernel(h, w, cr, ci, maxIter, trapId, done, out) {
    for (let y = 0; y < h; y++) {
        const end = (y + 1) * w;
        for (let p = y * w; p < end; p++) {
            const cx = cr[p], cy = ci[p];
            let zr = 0, zi = 0, best = 10;
            let sr = 0, si = 0, count = 0, limit = 8;
            for (let n = 0; n < maxIter; n++) {
                const rr = zr * zr, ii = zi * zi, mag2 = rr + ii;
                if (mag2 > 4) break;
                // The starting point lies on both the cross and point traps.
                if (trapId === 0) {
                    best = Math.min(best, Math.abs(Math.sqrt(mag2) - 0.5));
                } else if (trapId === 2) {
                    const dx = zr - 0.35;
                    best = Math.min(best, Math.abs(Math.sqrt(dx * dx + ii) - 0.7));
                } else if (n > 0) {
                    const d = trapId === 1 ? Math.min(Math.abs(zr), Math.abs(zi)) : Math.sqrt(mag2);
                    best = Math.min(best, d);
                }
                if (best <= 1e-8) break;
                zi = 2 * zr * zi + cy;
                zr = rr - ii + cx;
                if (n >= 8 && zr === sr && zi === si) break;
                if (++count === limit) {
                    sr = zr;
                    si = zi;
                    count = 0;
                    limit *= 2;
                }
            }
            out[p] = Math.max(1e-8, best);
        }
        done[y] = 1;
    }
}

export function newtonKernel(h, w, zr0, zi0, power, maxIter, tol, done, rootIx, iters) {
    const tol2 = tol * tol;
    const rootsR = new Float64Array(power), rootsI = new Float64Array(power);
    for (let i = 0; i < power; i++) {
        const angle = 2 * Math.PI * i / power;
        rootsR[i] = Math.cos(angle);
        rootsI[i] = Math.sin(angle);
    }
    for (let y = 0; y < h; y++) {
        const end = (y + 1) * w;
        for (let p = y * w; p < end; p++) {
            let zr = zr0[p], zi = zi0[p], it = 0;
            for (let k = 1; k <= maxIter; k++) {
                let pr = 1, pi = 0;
                for (let j = 1; j < power; j++) {
                    const nr = pr * zr - pi * zi;
                    pi = pr * zi + pi * zr;
                    pr = nr;
                }
                const fr = zr * pr - zi * pi - 1, fi = zr * pi + zi * pr;
                const dr = power * pr, di = power * pi;
                const den = dr * dr + di * di;
                if (den < 1e-30) break;
                zr -= (fr * dr + fi * di) / den;
                zi -= (fi * dr - fr * di) / den;
                if (fr * fr + fi * fi < tol2) {
                    it = k;
                    break;
                }
            }
            let best = 1e30, index = 0;
            for (let i = 0; i < power; i++) {
                const dr = zr - rootsR[i], di = zi - rootsI[i];
                const d2 = dr * dr + di * di;
                if (d2 < best) {
                    best = d2;
                    index = i;
                }
            }
            rootIx[p] = index;
            iters[p] = it;
        }
        done[y] = 1;
    }
}

export function lyapunovKernel(h, w, a, b, seq, warmup, samples, done, out) {
    const total = warmup + samples;
    for (let y = 0; y < h; y++) {
        const end = (y + 1) * w;
        for (let p = y * w; p < end; p++) {
            const ra = a[p], rb = b[p];
            let x = 0.5, acc = 0, count = 0, j = 0;
            for (let i = 0; i < total; i++) {
                const r = seq[j] !== 0 ? rb : ra;
                if (++j === seq.length) j = 0;
                x = Math.max(1e-12, Math.min(1 - 1e-12, r * x * (1 - x)));
                if (i >= warmup) {
                    acc += Math.log(Math.abs(r * (1 - 2 * x)) + 1e-12);
                    count++;
                }
            }
            out[p] = count ? acc / count : 0;
        }
        done[y] = 1;
    }
}

export function popcornKernel(h, w, zr, zi, steps, hstep, done, dx, dy) {
    for (let row = 0; row < h; row++) {
        const end = (row + 1) * w;
        for (let p = row * w; p < end; p++) {
            const x0 = zr[p], y0 = zi[p];
            let x = x0, y = y0, ok = true;
            for (let s = 0; s < steps; s++) {
                const ty = Math.tan(3 * y), tx = Math.tan(3 * x);
                if (!Number.isFinite(ty) || !Number.isFinite(tx)) {
                    ok = false;
                    break;
                }
                const nx = x - hstep * Math.sin(y + ty);
                y -= hstep * Math.sin(x + tx);
                x = nx;
            }
            ok = ok && Number.isFinite(x) && Number.isFinite(y);
            dx[p] = ok ? x - x0 : 0;
            dy[p] = ok ? y - y0 : 0;
        }
        done[row] = 1;
    }
}

export function polyNewtonKernel(h, w, zr0, zi0, cr, ci, dcr, dci, maxIter, tol, done, outR, outI, iters) {
    for (let y = 0; y < h; y++) {
        const end = (y + 1) * w;
        for (let p = y * w; p < end; p++) {
            let zr = zr0[p], zi = zi0[p], it = 0;
            for (let k = 1; k <= maxIter; k++) {
                // Horner evaluation of the polynomial and its supplied derivative.
                let pr = 0, pi = 0;
                for (let j = 0; j < cr.length; j++) {
                    const tr = pr * zr - pi * zi;
                    pi = pr * zi + pi * zr + ci[j];
                    pr = tr + cr[j];
                }
                let dr = 0, di = 0;
                for (let j = 0; j < dcr.length; j++) {
                    const tr = dr * zr - di * zi;
                    di = dr * zi + di * zr + dci[j];
                    dr = tr + dcr[j];
                }
                // Smith division as in _cdiv. A zero derivative produces a nonfinite
                // update, so keep the last finite iterate in that case too.
                let nr, ni;
                if (Math.abs(dr) >= Math.abs(di)) {
                    const ratio = di / dr, scale = 1 / (dr + di * ratio);
                    nr = zr - (pr + pi * ratio) * scale;
                    ni = zi - (pi - pr * ratio) * scale;
                } else {
                    const ratio = dr / di, scale = 1 / (di + dr * ratio);
                    nr = zr - (pr * ratio + pi) * scale;
                    ni = zi - (pi * ratio - pr) * scale;
                }
                if (Number.isFinite(nr) && Number.isFinite(ni)) {
                    zr = nr;
                    zi = ni;
                }
                if (Math.hypot(pr, pi) < tol) {
                    it = k;
                    break;
                }
            }
            outR[p] = zr;
            outI[p] = zi;
            iters[p] = it;
        }
        done[y] = 1;
    }
}

export function pendulumKernel(h, w, x0, y0, mx, my, steps, dt, g, friction, strength, softening,
                               done, outX, outY, outVx, outVy) {
    for (let row = 0; row < h; row++) {
        const end = (row + 1) * w;
        for (let p = row * w; p < end; p++) {
            let x = x0[p], y = y0[p], vx = 0, vy = 0;
            for (let s = 0; s < steps; s++) {
                let ax = -g * x - friction * vx;
                let ay = -g * y - friction * vy;
                for (let i = 0; i < mx.length; i++) {
                    const dx = mx[i] - x, dy = my[i] - y;
                    const r2 = dx * dx + dy * dy + softening;
                    const inv = strength / (r2 * Math.sqrt(r2));
                    ax += dx * inv;
                    ay += dy * inv;
                }
                vx += ax * dt;
                vy += ay * dt;
                x += vx * dt;
                y += vy * dt;
            }
            outX[p] = x;
            outY[p] = y;
            outVx[p] = vx;
            outVy[p] = vy;
        }
        done[row] = 1;
    }
}
