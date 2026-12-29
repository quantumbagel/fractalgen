// Each invocation starts at an actual coordinate from View.plane(). The shader
// never approximates framing, portrait overrides, rotation or strip boundaries.
const source = `
struct Params {
    size: vec2u,
    iterations: u32,
    kind: u32,
    constant: vec2f,
    k: f32,
    tol: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> points: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2f>;

// Negative first component requests a targeted double-precision CPU replay.
const retry = vec2f(-1.0, 0.0);

fn escapePoint(point: vec2f) -> vec2f {
    let kind = p.kind;
    var c = point;
    var z = vec2f(0.0);
    if (kind == 1u || kind == 5u) {
        z = point;
        c = p.constant;
        if (kind == 5u) { c.y = 0.0; }
    } else if (kind == 0u) {
        let dx = c.x - 0.25;
        let yy = c.y * c.y;
        let q = dx * dx + yy;
        if (q * (q + dx) < 0.25 * yy - 0.000001 ||
            (c.x + 1.0) * (c.x + 1.0) + yy < 0.062499) { return vec2f(0.0); }
    }
    var previous = vec2f(0.0);
    var uncertainty = 1.2e-7;
    var prevError = 0.0;
    for (var n = 0u; n < p.iterations; n++) {
        if (kind == 2u || kind == 3u) { z = abs(z); }
        if (kind == 4u) { z.y = -z.y; }
        let sq = z * z;
        let mag = sq.x + sq.y;
        // Estimate amplification of f32 roundoff by the local derivative.
        // Unstable orbits and ambiguous bailout comparisons use the JS kernel.
        if (uncertainty > 0.0005 || abs(mag - 4.0) < 5.0 * uncertainty) { return retry; }
        if (mag > 4.0) {
            let nu = f32(n + 1u) - log2(log(sqrt(mag)));
            return vec2f(clamp(nu, 0.0, f32(p.iterations)), 1.0);
        }
        let square = vec2f(sq.x - sq.y, 2.0 * z.x * z.y);
        var next = square + c;
        var gain = 2.0 * sqrt(mag);
        var extra = 0.0;
        switch kind {
            case 3u: { next = square - z + c; gain += 1.0; }
            case 5u: { next += p.k * previous; extra = abs(p.k) * prevError; }
            case 6u: { next.x = abs(square.x) + c.x; }
            case 7u: {
                next = z * vec2f(sq.x - 3.0 * sq.y, 3.0 * sq.x - sq.y) + c;
                gain = 3.0 * mag;
            }
            case 8u: {
                next = vec2f(square.x * square.x - square.y * square.y, 2.0 * square.x * square.y) + c;
                gain = 4.0 * mag * sqrt(mag);
            }
            default: {}
        }
        previous = z;
        prevError = uncertainty;
        uncertainty = gain * uncertainty + extra + 2.4e-7 * (1.0 + mag);
        z = next;
    }
    return vec2f(0.0);
}

fn newtonPoint(point: vec2f) -> vec2f {
    var z = point;
    let power = f32(p.kind);
    for (var n = 1u; n <= p.iterations; n++) {
        if (dot(z,z) > 64.0) { return retry; }
        var q = vec2f(1.0, 0.0);
        for (var j = 1u; j < p.kind; j++) {
            q = vec2f(q.x * z.x - q.y * z.y, q.x * z.y + q.y * z.x);
        }
        let f = vec2f(z.x * q.x - z.y * q.y - 1.0, z.x * q.y + z.y * q.x);
        let derivative = power * q;
        let den = dot(derivative, derivative);
        if (den < 1e-14) { return retry; }
        z -= vec2f(dot(f, derivative), f.y * derivative.x - f.x * derivative.y) / den;
        let residual = length(f);
        if (abs(residual - p.tol) < 8e-8 * power) { return retry; }
        if (residual < p.tol) {
            // A converged point is close to a root of unity. Difficult basins
            // and ties are handled by the original solver instead.
            if (n > 32u) { return retry; }
            let angle = atan2(z.y, z.x) * power / 6.28318530718;
            return vec2f(f32(u32(round(angle) + power) % p.kind), f32(n));
        }
    }
    return retry;
}

@compute @workgroup_size(8, 8)
fn escapeMain(@builtin(global_invocation_id) pos: vec3u) {
    if (any(pos.xy >= p.size)) { return; }
    let i = pos.y * p.size.x + pos.x;
    result[i] = escapePoint(points[i]);
}

@compute @workgroup_size(8, 8)
fn newtonMain(@builtin(global_invocation_id) pos: vec3u) {
    if (any(pos.xy >= p.size)) { return; }
    let i = pos.y * p.size.x + pos.x;
    result[i] = newtonPoint(points[i]);
}`;

// Formula Studio. Values are vec3f(re, im, e): e bounds the distance to the exact
// value, so it also covers the double-precision orbit. WGSL may assume NaN and
// infinity away, so nothing here tests for them: operands stay below LIMIT, which
// keeps every result finite, and larger results set bad before they are used.
const MAX_VALUES = 72,
  MAX_OPS = 128,
  MAX_POWER = 8,
  CACHE_SIZE = 32;
const WORK = 5e9; // operations * iterations * pixels per submission
const equationSource = `
struct Params {
    iterations: u32,
    julia: u32,
    bailout: f32,
    logBailout: f32,
    logDegree: f32,
    values: array<vec4f, ${MAX_VALUES + 2}>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> points: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2f>;

const retry = vec2f(-1.0, 0.0);
const LIMIT = 1e18;
const ROUND = 2.4e-7; // two f32 epsilons, relative to the operands
var<private> bad: bool;

fn size(a: vec3f) -> f32 { return length(a.xy) * 1.000001 + 1e-18; }
fn bounded(v: vec2f, e: f32) -> vec3f {
    bad = bad || max(abs(v.x), abs(v.y)) > LIMIT || e > LIMIT;
    return vec3f(v, e * 1.000001 + 1e-30);
}
// Rounding is charged to the operands, not the sum: compilers may reassociate.
fn op_add(a: vec3f, b: vec3f) -> vec3f {
    return bounded(a.xy + b.xy, a.z + b.z + ROUND * dot(abs(a.xy) + abs(b.xy), vec2f(1.0)));
}
fn op_sub(a: vec3f, b: vec3f) -> vec3f { return op_add(a, op_neg(b)); }
fn op_mul(a: vec3f, b: vec3f) -> vec3f {
    let r = size(a);
    let s = size(b);
    return bounded(vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x),
                   r * b.z + s * a.z + a.z * b.z + ROUND * r * s);
}
fn op_div(a: vec3f, b: vec3f) -> vec3f {
    let s = length(b.xy);
    let low = s * 0.999999 - b.z;
    // The CPU decides whether a small divisor is exactly zero. The absolute limit
    // also stops the division from magnifying products that underflowed.
    if (low < max(1e-4, 0.5 * s)) { bad = true; return vec3f(0.0); }
    let q = vec2f(dot(a.xy, b.xy), a.y * b.x - a.x * b.y) / dot(b.xy, b.xy);
    let r = size(a) / low;
    return bounded(q, a.z / low + r * (b.z / low) + 3.0 * ROUND * r);
}
fn op_neg(a: vec3f) -> vec3f { return vec3f(-a.xy, a.z); }
fn op_conj(a: vec3f) -> vec3f { return vec3f(a.x, -a.y, a.z); }
fn op_fold(a: vec3f) -> vec3f { return vec3f(abs(a.xy), a.z); }
fn op_re(a: vec3f) -> vec3f { return vec3f(a.x, 0.0, a.z); }
fn op_im(a: vec3f) -> vec3f { return vec3f(a.y, 0.0, a.z); }
fn op_abs(a: vec3f) -> vec3f {
    return bounded(vec2f(length(a.xy), 0.0), a.z + 3.0 * ROUND * size(a) + 1e-18);
}

fn orbit(point: vec2f) -> vec2f {
    bad = false;
    var z = vec3f(0.0);
    var zp = vec3f(0.0);
    var c = vec3f(point, 6e-8 * size(vec3f(point, 0.0)) + 1e-30);
    if (p.julia != 0u) {
        z = c;
        c = p.values[0].xyz;
    }
    for (var n = 0u; n < p.iterations; n++) {
        let mag = length(z.xy);
        if (abs(mag - p.bailout) <= z.z + 1e-6 * (mag + p.bailout)) { return retry; }
        if (mag > p.bailout) {
            var count = f32(n + 1u);
            if (p.logDegree > 0.0) {
                let level = log(mag);
                // Replay when the smooth count could be off by more than 0.0005.
                if ((z.z / mag + 1e-6) / level + 3e-6 > 0.0005 * p.logDegree) { return retry; }
                count -= log(level / p.logBailout) / p.logDegree;
            }
            return vec2f(clamp(count, 0.0, f32(p.iterations)), 1.0);
        }
        //STEP
        if (bad) { return retry; }
        zp = z;
        z = next;
    }
    return vec2f(0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) pos: vec3u) {
    if (pos.x < arrayLength(&result)) { result[pos.x] = orbit(points[pos.x]); }
}`;

const LEAVES = new Map([
  ['z', 'z'],
  ['c', 'c'],
  ['zp', 'zp'],
  ['k', 'p.values[1].xyz'],
  ['n', 'vec3f(f32(n), 0.0, 0.0)'],
  ['i', 'vec3f(0.0, 1.0, 0.0)'],
]);
const UNARY = new Set(['neg', 'conj', 'fold', 're', 'im', 'abs']);
const BINARY = new Set(['add', 'sub', 'mul', 'div']);
const index = (value, low, high) => Number.isInteger(value) && value >= low && value <= high;

/** WGSL for a postfix program. Only whitelisted names and checked indices reach the source. */
export function equationShader(program) {
  if (!Array.isArray(program) || program.length > MAX_OPS) {
    throw new Error('Invalid equation program');
  }
  const lines = [],
    stack = [];
  const pop = () => {
    if (!stack.length) throw new Error('Equation program is not valid postfix');
    return stack.pop();
  };
  const emit = (op, ...args) => {
    const name = `t${lines.length}`;
    lines.push(`let ${name} = op_${op}(${args.join(', ')});`);
    return name;
  };
  for (const [op, argument] of program) {
    if (LEAVES.has(op)) stack.push(LEAVES.get(op));
    else if (op === 'value' && index(argument, 0, MAX_VALUES - 1)) {
      stack.push(`p.values[${argument + 2}].xyz`);
    } else if (op === 'pow' && index(argument, 1, MAX_POWER)) {
      let base = pop(),
        result = null;
      for (let e = argument;; base = emit('mul', base, base)) {
        if (e & 1) result = result ? emit('mul', result, base) : base;
        e >>= 1;
        if (!e) break;
      }
      stack.push(result);
    } else if (UNARY.has(op)) stack.push(emit(op, pop()));
    else if (BINARY.has(op)) {
      const right = pop();
      stack.push(emit(op, pop(), right));
    } else throw new Error('Unsupported equation opcode');
  }
  const next = pop();
  if (stack.length) throw new Error('Equation program is not valid postfix');
  return {
    code: equationSource.replace(
      '//STEP',
      [...lines, `let next = ${next};`].join('\n        '),
    ),
    work: lines.length + 1,
  };
}

// Copy before yielding: a growing WebAssembly heap detaches borrowed views.
function pack(real, imag, count) {
  const packed = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    packed[2 * i] = real[i];
    packed[2 * i + 1] = imag[i];
  }
  return packed;
}

const fits = ({ limits }, bytes) => bytes <= limits.maxStorageBufferBindingSize && bytes <= limits.maxBufferSize;

function compile(device, code, entryPoint) {
  const module = device.createShaderModule({ code });
  return device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module, entryPoint },
  });
}

// Replaces packed points with results. Each band of bytes is one submission.
async function run(device, pipeline, uniform, packed, band, groups) {
  const { queue } = device,
    bytes = packed.byteLength,
    buffers = [];
  function alloc(size, usage) {
    const b = device.createBuffer({ size, usage });
    buffers.push(b);
    return b;
  }
  try {
    const { UNIFORM, STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
    const params = alloc(uniform.byteLength, UNIFORM | COPY_DST);
    const input = alloc(bytes, STORAGE | COPY_DST);
    const output = alloc(bytes, STORAGE | COPY_SRC);
    const staging = alloc(bytes, MAP_READ | COPY_DST);
    queue.writeBuffer(params, 0, uniform);
    queue.writeBuffer(input, 0, packed);
    for (let offset = 0; offset < bytes; offset += band) {
      const size = Math.min(band, bytes - offset);
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { buffer: params },
          { buffer: input, offset, size },
          { buffer: output, offset, size },
        ].map((resource, binding) => ({ binding, resource })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...groups(size));
      pass.end();
      encoder.copyBufferToBuffer(output, offset, staging, offset, size);
      queue.submit([encoder.finish()]);
    }
    await staging.mapAsync(GPUMapMode.READ);
    packed.set(new Float32Array(staging.getMappedRange()));
    staging.unmap();
    return packed;
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

export function createOrbits(device) {
  const pipelines = new Map();
  return async function orbits(
    op,
    w,
    h,
    iterations,
    kind,
    cx,
    cy,
    k,
    tol,
    real,
    imag,
  ) {
    if (
      !fits(device, w * h * 8) ||
      Math.ceil(Math.max(w, h) / 8) >
        device.limits.maxComputeWorkgroupsPerDimension
    ) {
      return;
    }
    const packed = pack(real, imag, w * h);
    if (!pipelines.has(op)) {
      pipelines.set(op, await compile(device, source, op + 'Main'));
    }
    const data = new ArrayBuffer(32);
    new Uint32Array(data).set([w, h, iterations, kind]);
    new Float32Array(data, 16).set([cx, cy, k, tol]);
    return run(
      device,
      pipelines.get(op),
      data,
      packed,
      packed.byteLength,
      () => [Math.ceil(w / 8), Math.ceil(h / 8)],
    );
  };
}

export function createEquations(device) {
  const pipelines = new Map(); // least recently used first, keyed by structure alone
  return async function equations(
    w,
    h,
    iterations,
    program,
    julia,
    jcr,
    jci,
    k,
    bailout,
    logDegree,
    values,
    real,
    imag,
  ) {
    if (!fits(device, w * h * 8) || values.length > MAX_VALUES) return;
    const packed = pack(real, imag, w * h);
    const data = new ArrayBuffer(32 + 16 * (MAX_VALUES + 2));
    new Uint32Array(data).set([iterations, julia ? 1 : 0]);
    new Float32Array(data, 8).set([bailout, Math.log(bailout), logDegree]);
    const table = new Float32Array(data, 32);
    [[jcr, jci], [k, 0], ...Array.from(values, (value) => [value, 0])].forEach(
      ([re, im], i) => {
        const error = Math.hypot(re - Math.fround(re), im - Math.fround(im));
        table.set([re, im, error && error * 1.000001 + 1e-30], 4 * i);
      },
    );
    let entry = pipelines.get(program);
    if (!entry) {
      const { code, work } = equationShader(JSON.parse(program));
      entry = { pipeline: await compile(device, code, 'main'), work };
    }
    pipelines.delete(program);
    pipelines.set(program, entry);
    if (pipelines.size > CACHE_SIZE) {
      pipelines.delete(pipelines.keys().next().value);
    }
    // Whole workgroups of 64 points also satisfy the 256-byte binding alignment.
    const most = Math.min(
      WORK / (64 * iterations * entry.work),
      device.limits.maxComputeWorkgroupsPerDimension,
    );
    const band = 512 * Math.max(1, Math.floor(most));
    return run(device, entry.pipeline, data, packed, band, (size) => [
      Math.ceil(size / 512),
    ]);
  };
}
