// Borrowed flat, row-major NumPy views. Keep the sample order and recurrences
// in sync with fractalgen/kernels.py, including the two different orbit layouts.
const TAU = 2 * Math.PI;
const WORD = 4294967296;

// Upper word of an unsigned 32 x 32 product. The two cross products and carry
// fit exactly in a double. Math.imul supplies the low word throughout.
function mulHigh(a, b) {
  const al = a & 65535,
    ah = a >>> 16,
    bl = b & 65535,
    bh = b >>> 16;
  return ah * bh + Math.floor((ah * bl + al * bh + ((al * bl) >>> 16)) / 65536);
}

// SplitMix64 finalizer using pairs of 32-bit words: no BigInt allocations in
// the walker loop. Only the standalone _mix64 wrapper needs the low 11 bits.
function mix(lo, hi, words) {
  lo ^= (lo >>> 30) | (hi << 2);
  hi ^= hi >>> 30;
  hi =
    (mulHigh(lo, 0x1ce4e5b9) +
      Math.imul(hi, 0x1ce4e5b9) +
      Math.imul(lo, 0xbf58476d)) |
    0;
  lo = Math.imul(lo, 0x1ce4e5b9);
  lo ^= (lo >>> 27) | (hi << 5);
  hi ^= hi >>> 27;
  hi =
    (mulHigh(lo, 0x133111eb) +
      Math.imul(hi, 0x133111eb) +
      Math.imul(lo, 0x94d049bb)) |
    0;
  lo = Math.imul(lo, 0x133111eb);
  lo ^= (lo >>> 31) | (hi << 1);
  hi ^= hi >>> 31;
  if (words) {
    words[0] = lo;
    words[1] = hi;
  }
  return ((hi >>> 0) * 2097152 + (lo >>> 11)) / 9007199254740992;
}

export function mix64(z, words) {
  const value = BigInt(z);
  mix(Number(value & 0xffffffffn), Number((value >> 32n) & 0xffffffffn), words);
}

// Factor key ^ (i * 0x9e3779b97f4a7c15) out of all draws for a walker.
class Random {
  constructor(key) {
    const value = BigInt(key);
    this.keyLo = Number(value & 0xffffffffn);
    this.keyHi = Number((value >> 32n) & 0xffffffffn);
  }

  select(i) {
    this.lo = this.keyLo ^ Math.imul(i, 0x7f4a7c15);
    this.hi =
      this.keyHi ^
      (mulHigh(i, 0x7f4a7c15) +
        Math.imul(i, 0x9e3779b9) +
        Math.imul(Math.floor(i / WORD), 0x7f4a7c15));
  }

  draw(t) {
    const lo = this.lo ^ Math.imul(t, 0xd192ed03);
    const hi =
      this.hi ^
      (mulHigh(t, 0xd192ed03) +
        Math.imul(t, 0xd1b54a32) +
        Math.imul(Math.floor(t / WORD), 0xd192ed03));
    return mix(lo, hi);
  }
}

export function rand01(key, i0, t, out) {
  const rng = new Random(key);
  for (let k = 0; k < out.length; k++) {
    rng.select(i0 + k);
    out[k] = rng.draw(t);
  }
}

function addRgb(acc, p, r, g, b) {
  acc[p] += 1;
  acc[p + 1] += r;
  acc[p + 2] += g;
  acc[p + 3] += b;
}

export function splatRgb(acc, h, w, x, y, c, lut, ax, bx, cx, ay, by, cy) {
  const last = lut.length / 3 - 1;
  for (let i = 0; i < x.length; i++) {
    const px = x[i],
      py = y[i];
    const fx = ax * px + bx * py + cx + 0.5;
    const fy = ay * px + by * py + cy + 0.5;
    if (!(fx >= 0 && fy >= 0 && fx < w && fy < h)) continue;
    const k = 3 * Math.max(0, Math.min(last, Math.trunc(c[i] * last + 0.5)));
    addRgb(
      acc,
      4 * (Math.trunc(fy) * w + Math.trunc(fx)),
      lut[k],
      lut[k + 1],
      lut[k + 2],
    );
  }
}

// The flame convention is atan2(x, y), not atan2(y, x).
function variation(v, x, y, rng, t, out) {
  const r2 = x * x + y * y + 1e-12,
    r = Math.sqrt(r2);
  const th = v >= 5 && v <= 13 ? Math.atan2(x, y) : 0;
  let a, b, f;
  switch (v) {
    case 1: // sinusoidal
      a = Math.sin(x);
      b = Math.sin(y);
      break;
    case 2: // spherical
      a = x / r2;
      b = y / r2;
      break;
    case 3: {
      // swirl
      const s = Math.sin(r2),
        c = Math.cos(r2);
      a = x * s - y * c;
      b = x * c + y * s;
      break;
    }
    case 4: // horseshoe
      a = ((x - y) * (x + y)) / r;
      b = (2 * x * y) / r;
      break;
    case 5: // polar
      a = th / Math.PI;
      b = r - 1;
      break;
    case 6: // handkerchief
      a = r * Math.sin(th + r);
      b = r * Math.cos(th - r);
      break;
    case 7: // heart
      a = r * Math.sin(th * r);
      b = -r * Math.cos(th * r);
      break;
    case 8: // disc
      a = (th / Math.PI) * Math.sin(Math.PI * r);
      b = (th / Math.PI) * Math.cos(Math.PI * r);
      break;
    case 9: // spiral
      a = (Math.cos(th) + Math.sin(r)) / r;
      b = (Math.sin(th) - Math.cos(r)) / r;
      break;
    case 10: // hyperbolic
      a = Math.sin(th) / r;
      b = r * Math.cos(th);
      break;
    case 11: // diamond
      a = Math.sin(th) * Math.cos(r);
      b = Math.cos(th) * Math.sin(r);
      break;
    case 12: {
      // ex
      const p = Math.sin(th + r),
        q = Math.cos(th - r);
      a = r * (p * p * p + q * q * q);
      b = r * (p * p * p - q * q * q);
      break;
    }
    case 13: {
      // julia
      const angle = th * 0.5 + (rng.draw(t * 7 + 3) < 0.5 ? Math.PI : 0);
      a = Math.sqrt(r) * Math.cos(angle);
      b = Math.sqrt(r) * Math.sin(angle);
      break;
    }
    case 14: // bent
      a = x < 0 ? 2 * x : x;
      b = y < 0 ? 0.5 * y : y;
      break;
    case 15: // fisheye
      f = 2 / (r + 1);
      a = f * y;
      b = f * x;
      break;
    case 16: // exponential
      f = Math.exp(x - 1);
      a = f * Math.cos(Math.PI * y);
      b = f * Math.sin(Math.PI * y);
      break;
    case 17: // cosine
      a = Math.cos(Math.PI * x) * Math.cosh(y);
      b = -Math.sin(Math.PI * x) * Math.sinh(y);
      break;
    case 18: // eyefish
      f = 2 / (r + 1);
      a = f * x;
      b = f * y;
      break;
    case 19: // bubble
      f = 4 / (r2 + 4);
      a = f * x;
      b = f * y;
      break;
    case 20: // cylinder
      a = Math.sin(x);
      b = y;
      break;
    default: // linear
      a = x;
      b = y;
  }
  out[0] = a;
  out[1] = b;
}

export function flameVariation(v, x, y, key, i, t, out) {
  const rng = new Random(key);
  rng.select(i);
  variation(v, x, y, rng, t, out);
}

export function flameChunk(
  x,
  y,
  col,
  outX,
  outY,
  outC,
  t0,
  steps,
  coefs,
  varw,
  nv,
  cum,
  xcol,
  speed,
  sym,
  key,
) {
  const rng = new Random(key),
    pair = new Float64Array(2);
  // A transform generally uses only one or two of the 21 variations.
  const active = new Int32Array(varw.length),
    start = new Int32Array(cum.length + 1);
  let count = 0;
  for (let j = 0; j < cum.length; j++) {
    for (let v = 0; v < nv; v++) {
      if (varw[j * nv + v] !== 0) active[count++] = v;
    }
    start[j + 1] = count;
  }
  for (let i = 0; i < x.length; i++) {
    rng.select(i);
    let px = x[i],
      py = y[i],
      pc = col[i];
    for (let s = 0; s < steps; s++) {
      const t = t0 + s;
      if (sym > 1 && rng.draw(t * 4) < 0.5) {
        const k = 1 + Math.trunc(rng.draw(t * 4 + 1) * (sym - 1));
        const angle = (TAU * k) / sym,
          ca = Math.cos(angle),
          sa = Math.sin(angle);
        const nx = ca * px - sa * py;
        py = sa * px + ca * py;
        px = nx;
      } else {
        const u = rng.draw(t * 4 + 2);
        let j = 0;
        while (j < cum.length - 1 && cum[j] <= u) j++;
        const p = j * 6;
        const tx = coefs[p] * px + coefs[p + 1] * py + coefs[p + 4];
        const ty = coefs[p + 2] * px + coefs[p + 3] * py + coefs[p + 5];
        px = py = 0;
        for (let k = start[j]; k < start[j + 1]; k++) {
          const v = active[k],
            weight = varw[j * nv + v];
          variation(v, tx, ty, rng, t, pair);
          px += weight * pair[0];
          py += weight * pair[1];
        }
        pc += (xcol[j] - pc) * speed;
      }
      if (!(Math.abs(px) <= 1e8 && Math.abs(py) <= 1e8)) {
        px = rng.draw(t * 4 + 3) * 2 - 1;
        rng.select(i ^ 0x5555);
        py = rng.draw(t * 4 + 3) * 2 - 1;
        rng.select(i);
      }
      const p = s * x.length + i;
      outX[p] = px;
      outY[p] = py;
      outC[p] = pc;
    }
    x[i] = px;
    y[i] = py;
    col[i] = pc;
  }
}

// Both Buddhabrot passes use the same step and reuse a single complex pair.
function bbStep(z, cr, ci, kind) {
  let x = z[0],
    y = z[1];
  if (kind === 2 || kind === 3) {
    x = Math.abs(x);
    y = Math.abs(y);
  } else if (kind === 4) {
    y = -y;
  }
  const xx = x * x,
    yy = y * y;
  if (kind === 7) {
    z[0] = x * (xx - 3 * yy) + cr;
    z[1] = y * (3 * xx - yy) + ci;
  } else {
    const a = xx - yy,
      b = 2 * x * y;
    if (kind === 8) {
      z[0] = a * a - b * b + cr;
      z[1] = 2 * a * b + ci;
    } else if (kind === 3) {
      z[0] = a - x + cr;
      z[1] = b - y + ci;
    } else {
      z[0] = (kind === 6 ? Math.abs(a) : a) + cr;
      z[1] = b + ci;
    }
  }
}

export function buddhabrotEscape(
  cr,
  ci,
  out,
  key,
  i0,
  x0,
  x1,
  y0,
  y1,
  maxIter,
  bailout2,
  kind,
) {
  const rng = new Random(key),
    z = new Float64Array(2);
  out.fill(-1n);
  for (let k = 0; k < cr.length; k++) {
    rng.select(i0 + k);
    const a = x0 + (x1 - x0) * rng.draw(0),
      b = y0 + (y1 - y0) * rng.draw(1);
    cr[k] = a;
    ci[k] = b;
    if (kind === 0) {
      const dx = a - 0.25,
        q = dx * dx + b * b;
      if (q * (q + dx) <= 0.25 * b * b || (a + 1) * (a + 1) + b * b <= 0.0625)
        continue;
    }
    z[0] = z[1] = 0;
    let sr = 0,
      si = 0,
      limit = 8,
      count = 0;
    for (let it = 0; it < maxIter; it++) {
      bbStep(z, a, b, kind);
      if (z[0] * z[0] + z[1] * z[1] > bailout2) {
        out[k] = BigInt(it + 1);
        break;
      }
      // Brent cycle check, armed only after the first saved state.
      if (limit > 8 && z[0] === sr && z[1] === si) break;
      if (++count === limit) {
        sr = z[0];
        si = z[1];
        count = 0;
        limit *= 2;
      }
    }
  }
}

export function buddhabrotOrbits(
  pix,
  cr,
  ci,
  steps,
  offsets,
  kind,
  ax,
  bx,
  cx,
  ay,
  by,
  cy,
  w,
  h,
) {
  const z = new Float64Array(2),
    big = pix instanceof BigInt64Array;
  for (let k = 0; k < cr.length; k++) {
    z[0] = z[1] = 0;
    const offset = Number(offsets[k]),
      n = Number(steps[k]);
    for (let s = 0; s < n; s++) {
      bbStep(z, cr[k], ci[k], kind);
      const fx = ax * z[0] + bx * z[1] + cx + 0.5;
      const fy = ay * z[0] + by * z[1] + cy + 0.5;
      const p =
        fx >= 0 && fy >= 0 && fx < w && fy < h
          ? Math.trunc(fy) * w + Math.trunc(fx)
          : -1;
      pix[offset + s] = big ? BigInt(p) : p;
    }
  }
}

export function buddhabrotSplat(acc, nch, size, pix, steps, offsets, mask) {
  const channels = new Int32Array(nch);
  for (let k = 0; k < steps.length; k++) {
    const offset = Number(offsets[k]),
      n = Number(steps[k]);
    let count = 0;
    // Decode once per orbit; converting the full int64 mask to Number
    // would lose low bits for images with many channels.
    const m = mask[k];
    let bits = typeof m === "bigint" ? Number(BigInt.asUintN(32, m)) : m;
    for (let ch = 0; ch < nch; ch++) {
      if (ch === 32) bits = Number(BigInt(m) >> 32n);
      if (bits & 1) channels[count++] = ch * size;
      bits >>= 1;
    }
    for (let s = 0; s < n; s++) {
      const p = Number(pix[offset + s]);
      if (p < 0) continue;
      for (let j = 0; j < count; j++) acc[channels[j] + p] += 1;
    }
  }
}

export function symplecticOrbits(
  outX,
  outY,
  cov,
  x0,
  y0,
  steps,
  kind,
  k,
  box,
  grid,
) {
  const ck = Math.cos(k),
    sk = Math.sin(k);
  const dx = box[1] - box[0],
    dy = box[3] - box[2];
  const seen = new Uint8Array(grid * grid);
  for (let i = 0; i < x0.length; i++) {
    seen.fill(0);
    let hits = 0,
      x = x0[i],
      y = y0[i];
    const end = (i + 1) * steps;
    for (let p = i * steps; p < end; p++) {
      if (kind === 0) {
        y += k * Math.sin(x);
        y -= TAU * Math.floor(y / TAU);
        x += y;
        x -= TAU * Math.floor(x / TAU);
      } else {
        const q = y - x * x,
          nx = x * ck - q * sk;
        y = x * sk + q * ck;
        x = nx;
        if (Math.abs(x) > 10 || Math.abs(y) > 10) {
          outX.fill(NaN, p, end);
          outY.fill(NaN, p, end);
          break;
        }
      }
      outX[p] = x;
      outY[p] = y;
      const gx = Math.trunc(((x - box[0]) / dx) * grid);
      const gy = Math.trunc(((y - box[2]) / dy) * grid);
      if (gx >= 0 && gy >= 0 && gx < grid && gy < grid) {
        const cell = gy * grid + gx;
        if (!seen[cell]) {
          seen[cell] = 1;
          hits++;
        }
      }
    }
    cov[i] = hits / seen.length;
  }
}

export function splatPeriodic(
  acc,
  h,
  w,
  xs,
  ys,
  steps,
  rgb,
  period,
  i0,
  i1,
  j0,
  j1,
  ax,
  bx,
  cx,
  ay,
  by,
  cy,
) {
  for (let o = 0; o < rgb.length / 3; o++) {
    const r = rgb[3 * o],
      g = rgb[3 * o + 1],
      b = rgb[3 * o + 2];
    const end = (o + 1) * steps;
    for (let p = o * steps; p < end; p++) {
      const x = xs[p],
        y = ys[p];
      if (!Number.isFinite(x)) continue;
      for (let i = i0; i <= i1; i++) {
        const px = x + i * period;
        for (let j = j0; j <= j1; j++) {
          const py = y + j * period;
          const fx = ax * px + bx * py + cx + 0.5;
          const fy = ay * px + by * py + cy + 0.5;
          if (!(fx >= 0 && fy >= 0 && fx < w && fy < h)) continue;
          addRgb(acc, 4 * (Math.trunc(fy) * w + Math.trunc(fx)), r, g, b);
        }
      }
    }
  }
}

export function causticRays(
  outX,
  outY,
  py0,
  py1,
  wLo,
  wHi,
  ss,
  inv,
  fwd,
  waves,
  drops,
  depths,
) {
  const cols = (wHi - wLo) * ss,
    rows = (py1 - py0) * ss,
    plane = rows * cols;
  for (let r = 0; r < rows; r++) {
    const fy = py0 + (r + 0.5) / ss - 0.5;
    for (let c = 0; c < cols; c++) {
      const fx = wLo + (c + 0.5) / ss - 0.5;
      const x = inv[0] * fx + inv[1] * fy + inv[2];
      const y = inv[3] * fx + inv[4] * fy + inv[5];
      let gx = 0,
        gy = 0;
      for (let q = 0; q < waves.length; q += 5) {
        const kx = waves[q],
          ky = waves[q + 1];
        const d = waves[q + 2] * Math.cos(kx * x + ky * y + waves[q + 3]);
        gx += d * kx;
        gy += d * ky;
      }
      for (let q = 0; q < drops.length; q += 5) {
        const dx = x - drops[q],
          dy = y - drops[q + 1];
        const rr = Math.sqrt(dx * dx + dy * dy) + 1e-9,
          k = drops[q + 2];
        const d =
          (drops[q + 3] * k * Math.cos(k * rr + drops[q + 4])) /
          Math.sqrt(1 + k * rr);
        gx += (d * dx) / rr;
        gy += (d * dy) / rr;
      }
      for (let m = 0; m < depths.length; m++) {
        const lx = x + depths[m] * gx,
          ly = y + depths[m] * gy;
        const p = m * plane + r * cols + c;
        outX[p] = fwd[0] * lx + fwd[1] * ly + fwd[2];
        outY[p] = fwd[3] * lx + fwd[4] * ly + fwd[5];
      }
    }
  }
}

export function splatBilinear(dens, h, w, px, py, weight) {
  for (let i = 0; i < px.length; i++) {
    const fx = px[i],
      fy = py[i];
    if (!(fx > -1 && fy > -1 && fx < w && fy < h)) continue;
    const x = Math.floor(fx),
      y = Math.floor(fy),
      p = y * w + x;
    const tx = fx - x,
      ty = fy - y;
    if (y >= 0) {
      if (x >= 0) dens[p] += weight * (1 - tx) * (1 - ty);
      if (x + 1 < w) dens[p + 1] += weight * tx * (1 - ty);
    }
    if (y + 1 < h) {
      if (x >= 0) dens[p + w] += weight * (1 - tx) * ty;
      if (x + 1 < w) dens[p + w + 1] += weight * tx * ty;
    }
  }
}
