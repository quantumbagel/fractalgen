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

export function createOrbits(device) {
  const pipelines = new Map();
  return async function orbits(op, w, h, iterations, kind, cx, cy, k, tol, real, imag) {
    const count = w * h, bytes = count * 8;
    const { limits, queue } = device;
    if (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize ||
        Math.ceil(Math.max(w, h) / 8) > limits.maxComputeWorkgroupsPerDimension) return;
    // Copy before yielding: a growing WebAssembly heap detaches borrowed views.
    const packed = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      packed[2 * i] = real[i];
      packed[2 * i + 1] = imag[i];
    }
    if (!pipelines.has(op)) {
      const module = device.createShaderModule({ code: source });
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto', compute: { module, entryPoint: op + 'Main' },
      });
      pipelines.set(op, pipeline);
    }
    const pipeline = pipelines.get(op);
    const buffers = [];
    function alloc(size, usage) {
      const b = device.createBuffer({ size, usage });
      buffers.push(b);
      return b;
    }
    try {
      const { UNIFORM, STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
      const params = alloc(32, UNIFORM | COPY_DST);
      const input = alloc(bytes, STORAGE | COPY_DST);
      const output = alloc(bytes, STORAGE | COPY_SRC);
      const staging = alloc(bytes, MAP_READ | COPY_DST);
      const data = new ArrayBuffer(32);
      new Uint32Array(data).set([w, h, iterations, kind]);
      new Float32Array(data, 16).set([cx, cy, k, tol]);
      queue.writeBuffer(params, 0, data);
      queue.writeBuffer(input, 0, packed);
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [params, input, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      encoder.copyBufferToBuffer(output, 0, staging, 0, bytes);
      queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      packed.set(new Float32Array(staging.getMappedRange()));
      staging.unmap();
      return packed;
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}
