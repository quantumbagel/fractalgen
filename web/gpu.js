// One device per editor worker. The request queue serializes all error scopes.
import { createEquations, createOrbits } from './gpu_orbits.js';
import { createPhysarum } from './gpu_physarum.js';
import { createReaction } from './gpu_reaction.js';

export async function createGPU(gpu = navigator.gpu) {
  if (!gpu) return { reason: 'WebGPU unavailable in this browser or context' };
  if (typeof WebAssembly.Suspending !== 'function' || typeof WebAssembly.promising !== 'function') {
    return { reason: 'Browser lacks WebAssembly promise integration' };
  }
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return { reason: 'No WebGPU adapter available' };
    const info = adapter.info || {};
    const name = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ');
    if (info.isFallbackAdapter || adapter.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(name)) {
      return { reason: 'Only a software adapter is available' };
    }
    const device = await adapter.requestDevice();
    const reaction = createReaction(device), orbits = createOrbits(device);
    const physarum = createPhysarum(device), equations = createEquations(device);
    const state = { name: name || 'WebGPU', compute };
    device.lost.then(() => { state.reason = 'GPU device lost'; });
    async function compute(op, ...args) {
      if (state.reason) throw new Error(state.reason);
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('internal');
      try {
        // These calls pack WASM views before the first await.
        if (op === 'reaction') return await reaction(...args);
        if (op === 'physarum') return await physarum(...args);
        if (op === 'equation') return await equations(...args);
        return await orbits(op, ...args);
      } finally {
        const errors = await Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()]);
        const error = errors.find(Boolean);
        if (error || state.reason) throw new Error(error?.message || state.reason);
      }
    }
    return state;
  } catch (e) {
    return { reason: e.message || 'Could not start WebGPU' };
  }
}
