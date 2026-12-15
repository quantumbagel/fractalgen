const tileX = 16, tileY = 8;

const shader = `
struct Params {
    size: vec2u,
    feed: f32,
    kill: f32,
    diffusion: vec2f,
    dt: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2f>;

@compute @workgroup_size(${tileX}, ${tileY})
fn stepCell(@builtin(global_invocation_id) pos: vec3u) {
    let w = p.size.x;
    let h = p.size.y;
    if (pos.x >= w || pos.y >= h) { return; }

    let i = pos.y * w + pos.x;
    let up = select(i - w, (h - 1u) * w + pos.x, pos.y == 0u);
    let down = select(i + w, pos.x, pos.y + 1u == h);
    let left = select(i - 1u, i + w - 1u, pos.x == 0u);
    let right = select(i + 1u, i + 1u - w, pos.x + 1u == w);
    let c = src[i];
    let lap = src[up] + src[down] + src[left] + src[right] - 4.0 * c;
    let uvv = c.x * c.y * c.y;
    let du = p.diffusion.x * lap.x - uvv + p.feed * (1.0 - c.x);
    let dv = p.diffusion.y * lap.y + uvv - (p.feed + p.kill) * c.y;
    dst[i] = clamp(c + p.dt * vec2f(du, dv), vec2f(0.0), vec2f(1.0));
}`;

export function createReaction(device) {
    let pipeline;
    return async function reaction(width, height, feed, kill, steps, du, dv, dt, u, v, progress) {
        if (![width, height, steps].every(n => Number.isSafeInteger(n) && n > 0)) {
            throw new RangeError('Expected positive integer dimensions and step count');
        }
        if (![feed, kill, du, dv, dt].every(n => Number.isFinite(n) && Number.isFinite(Math.fround(n)))) {
            throw new RangeError('Expected finite scalar Gray–Scott parameters');
        }
        const cells = width * height, bytes = cells * 8;
        const nx = Math.ceil(width / tileX), ny = Math.ceil(height / tileY);
        const { limits, queue } = device;
        if (cells > 0xffffffff || bytes > limits.maxBufferSize || bytes > limits.maxStorageBufferBindingSize ||
            Math.max(nx, ny) > limits.maxComputeWorkgroupsPerDimension ||
            tileX > limits.maxComputeWorkgroupSizeX || tileY > limits.maxComputeWorkgroupSizeY ||
            tileX * tileY > limits.maxComputeInvocationsPerWorkgroup) {
            throw new RangeError('Gray–Scott grid exceeds WebGPU limits');
        }
        if (u.length !== cells || v.length !== cells) {
            throw new RangeError('Gray–Scott input lengths must match the grid');
        }

        // Both borrowed views can detach as soon as this function yields.
        const packed = new Float32Array(2 * cells);
        for (let i = 0; i < cells; i++) {
            packed[2 * i] = u[i];
            packed[2 * i + 1] = v[i];
        }
        if (!pipeline) {
            pipeline = await device.createComputePipelineAsync({
                layout: 'auto',
                compute: { module: device.createShaderModule({ code: shader }), entryPoint: 'stepCell' },
            });
        }

        const buffers = [];
        function buffer(size, usage) {
            const result = device.createBuffer({ size, usage });
            buffers.push(result);
            return result;
        }
        try {
            const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
            const params = buffer(32, UNIFORM | COPY_DST);
            const states = [buffer(bytes, STORAGE | COPY_SRC | COPY_DST), buffer(bytes, STORAGE | COPY_SRC)];
            const readback = buffer(bytes, MAP_READ | COPY_DST);
            const data = new ArrayBuffer(32);
            new Uint32Array(data, 0, 2).set([width, height]);
            new Float32Array(data, 8).set([feed, kill, du, dv, dt]);
            queue.writeBuffer(params, 0, data);
            queue.writeBuffer(states[0], 0, packed);

            const layout = pipeline.getBindGroupLayout(0);
            const groups = states.map((src, i) => device.createBindGroup({
                layout,
                entries: [params, src, states[1 - i]].map((buffer, binding) => ({ binding, resource: { buffer } })),
            }));

            // Bound both dispatch count and work per submission on larger grids.
            const batch = Math.max(1, Math.min(256, Math.floor(64 * 1024 * 1024 / cells)));
            let previous;
            for (let start = 0; start < steps; start += batch) {
                const end = Math.min(start + batch, steps);
                const encoder = device.createCommandEncoder();
                const pass = encoder.beginComputePass();
                pass.setPipeline(pipeline);
                for (let s = start; s < end; s++) {
                    pass.setBindGroup(0, groups[s % 2]);
                    pass.dispatchWorkgroups(nx, ny);
                }
                pass.end();
                if (end === steps) encoder.copyBufferToBuffer(states[end % 2], 0, readback, 0, bytes);
                queue.submit([encoder.finish()]);

                // Keep one batch running while the previous completion reaches JS.
                if (previous) {
                    await previous;
                    progress?.(start / steps);
                }
                if (end < steps) previous = queue.onSubmittedWorkDone();
            }
            await readback.mapAsync(GPUMapMode.READ);
            packed.set(new Float32Array(readback.getMappedRange()));
            readback.unmap();
            progress?.(1);
            return packed;
        } finally {
            for (const b of buffers) b.destroy();
        }
    };
}
