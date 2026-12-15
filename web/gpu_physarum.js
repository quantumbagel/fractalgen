const workgroupSize = 256;
const paramsBytes = 48;

const shader = `
struct Params {
    size: vec2u,
    n: u32,
    seed: u32,
    sensorAngle: f32,
    turn: f32,
    sensorDistance: f32,
    stride: f32,
    deposit: f32,
}

// WebGPU zero-initializes both the step index and the per-cell counts.
struct Scratch {
    iteration: u32,
    counts: array<atomic<u32>>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> state: array<f32>; // x, y, heading, trail
@group(0) @binding(2) var<storage, read_write> scratch: Scratch;

fn cell(x: f32, size: u32) -> u32 {
    let i = i32(floor(x));
    if (i >= 0 && i < i32(size)) { return u32(i); }
    let r = i % i32(size);
    return u32(select(r, r + i32(size), r < 0));
}

fn indexOf(pos: vec2f) -> u32 {
    return cell(pos.y, p.size.y) * p.size.x + cell(pos.x, p.size.x);
}

fn direction(angle: f32) -> vec2f {
    return vec2f(cos(angle), sin(angle));
}

fn sense(pos: vec2f, dir: vec2f) -> f32 {
    return state[3u * p.n + indexOf(pos + dir * p.sensorDistance)];
}

fn tieTurn(i: u32) -> f32 {
    // Unsigned arithmetic reproduces Math.imul and >>> in fields.js.
    let salt = (p.seed + scratch.iteration) * 2246822519u;
    let r = (i * 2654435761u) ^ salt;
    let hash = (r ^ (r >> 15u)) * 2246822519u;
    return select(-p.turn, p.turn, ((hash >> 16u) & 1u) != 0u);
}

@compute @workgroup_size(${workgroupSize})
fn moveAgents(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= p.n) { return; }
    var pos = vec2f(state[i], state[p.n + i]);
    var heading = state[2u * p.n + i];
    var dir = direction(heading);
    let left = sense(pos, direction(heading + p.sensorAngle));
    let front = sense(pos, dir);
    let right = sense(pos, direction(heading - p.sensorAngle));
    if (!(front >= left && front >= right)) {
        if (left > right) { heading += p.turn; }
        else if (right > left) { heading -= p.turn; }
        else { heading += tieTurn(i); }
        dir = direction(heading);
    }
    pos += dir * p.stride;
    let size = vec2f(p.size);
    pos = select(pos, pos - size, pos >= size);
    pos = select(pos, pos + size, pos < vec2f(0.0));
    state[i] = pos.x;
    state[p.n + i] = pos.y;
    state[2u * p.n + i] = heading;
    atomicAdd(&scratch.counts[indexOf(pos)], 1u);
}

// Only publish deposits after every agent has sensed the previous trail.
@compute @workgroup_size(${workgroupSize})
fn addDeposits(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= p.size.x * p.size.y) { return; }
    if (i == 0u) { scratch.iteration += 1u; }
    // Rebuild from cumulative hits so equal deposits stay tied regardless of
    // which steps they arrived in. Repeated f32 additions can break those ties.
    let count = atomicLoad(&scratch.counts[i]);
    if (count != 0u) {
        let j = 3u * p.n + i;
        state[j] = state[j + p.size.x * p.size.y] + f32(count) * p.deposit;
    }
}`;

export function createPhysarum(device) {
  let pipelines;
  return async function physarum(
    width,
    height,
    sa,
    ra,
    sd,
    step,
    deposit,
    steps,
    seed,
    x,
    y,
    heading,
    trail,
  ) {
    const n = x.length,
      cells = width * height;
    if (
      ![width, height].every((v) => Number.isSafeInteger(v) && v > 0) ||
      !Number.isSafeInteger(steps) ||
      steps < 0 ||
      !Number.isSafeInteger(seed)
    ) {
      throw new RangeError("Invalid Physarum dimensions, step count or seed");
    }
    if (
      ![sa, ra, sd, step, deposit].every(
        (v) => Number.isFinite(v) && Number.isFinite(Math.fround(v)),
      )
    ) {
      throw new RangeError("Expected finite Physarum parameters");
    }
    const { limits, queue } = device;
    const length = 3 * n + cells,
      bytes = length * 4;
    const stateBytes = (length + cells) * 4,
      scratchBytes = (cells + 1) * 4;
    const agents = Math.ceil(n / workgroupSize),
      grid = Math.ceil(cells / workgroupSize);
    // In the worst case all agents hit the same u32 counter every step.
    if (
      length + cells > 0xffffffff ||
      n * steps > 0xffffffff ||
      stateBytes > limits.maxBufferSize ||
      stateBytes > limits.maxStorageBufferBindingSize ||
      paramsBytes > limits.maxUniformBufferBindingSize ||
      limits.maxStorageBuffersPerShaderStage < 2 ||
      workgroupSize > limits.maxComputeWorkgroupSizeX ||
      workgroupSize > limits.maxComputeInvocationsPerWorkgroup ||
      Math.max(agents, grid) > limits.maxComputeWorkgroupsPerDimension
    )
      return;
    if (y.length !== n || heading.length !== n || trail.length !== cells) {
      throw new RangeError(
        "Physarum input lengths must match the agent count and grid",
      );
    }

    // Pyodide can detach all four borrowed views on the first await.
    const packed = new Float32Array(length);
    packed.set(x);
    packed.set(y, n);
    packed.set(heading, 2 * n);
    packed.set(trail, 3 * n);
    if (!steps || !n) return packed;

    if (!pipelines) {
      const module = device.createShaderModule({ code: shader });
      pipelines = await Promise.all(
        ["moveAgents", "addDeposits"].map((entryPoint) =>
          device.createComputePipelineAsync({
            layout: "auto",
            compute: { module, entryPoint },
          }),
        ),
      );
    }
    const [move, add] = pipelines;
    const buffers = [];
    function alloc(size, usage) {
      const buffer = device.createBuffer({ size, usage });
      buffers.push(buffer);
      return buffer;
    }
    try {
      const { UNIFORM, STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
      const params = alloc(paramsBytes, UNIFORM | COPY_DST);
      const state = alloc(stateBytes, STORAGE | COPY_DST | COPY_SRC);
      const scratch = alloc(scratchBytes, STORAGE);
      const readback = alloc(bytes, COPY_DST | MAP_READ);
      const data = new ArrayBuffer(paramsBytes);
      new Uint32Array(data).set([width, height, n, seed]);
      new Float32Array(data, 16).set([sa, ra, sd, step, deposit]);
      queue.writeBuffer(params, 0, data);
      queue.writeBuffer(state, 0, packed);
      // Keep the chunk's initial trail after the packed output region.
      queue.writeBuffer(state, bytes, packed, 3 * n);

      const entries = [params, state, scratch].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      }));
      const [moveGroup, addGroup] = pipelines.map((pipeline) =>
        device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries,
        }),
      );

      // Bound work in flight even for large user-specified chunks.
      const batch = Math.max(
        1,
        Math.min(128, Math.floor((64 * 1024 * 1024) / (n + cells))),
      );
      for (let start = 0; start < steps; start += batch) {
        const end = Math.min(start + batch, steps);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (let s = start; s < end; s++) {
          pass.setPipeline(move);
          pass.setBindGroup(0, moveGroup);
          pass.dispatchWorkgroups(agents);
          pass.setPipeline(add);
          pass.setBindGroup(0, addGroup);
          pass.dispatchWorkgroups(grid);
        }
        pass.end();
        if (end === steps)
          encoder.copyBufferToBuffer(state, 0, readback, 0, bytes);
        queue.submit([encoder.finish()]);
        if (end < steps) await queue.onSubmittedWorkDone();
      }
      await readback.mapAsync(GPUMapMode.READ);
      packed.set(new Float32Array(readback.getMappedRange()));
      readback.unmap();
      return packed;
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}
