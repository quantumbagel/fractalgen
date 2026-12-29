// All views are flat, row-major and borrowed only for the duration of the call.
const clip = x => Math.min(Math.max(x, 0), 1);

export function grayScott(u, v, done, h, w, feed, kill, steps, du, dv, dt, nextU, nextV) {
    const field = typeof feed !== 'number';
    for (let s = 0; s < steps; s++) {
        for (let y = 0; y < h; y++) {
            const row = y * w, end = row + w;
            let up = y === 0 ? (h - 1) * w : row - w;
            let down = y === h - 1 ? 0 : end;
            for (let i = row; i < end; i++, up++, down++) {
                const left = i === row ? end - 1 : i - 1;
                const right = i + 1 === end ? row : i + 1;
                const a = u[i], b = v[i];
                const lu = u[up] + u[down] + u[left] + u[right] - 4 * a;
                const lv = v[up] + v[down] + v[left] + v[right] - 4 * b;
                const uvv = a * b * b;
                const f = field ? feed[i] : feed, k = field ? kill[i] : kill;
                nextU[i] = clip(a + dt * (du * lu - uvv + f * (1 - a)));
                nextV[i] = clip(b + dt * (dv * lv + uvv - (f + k) * b));
            }
        }
        [u, nextU] = [nextU, u];
        [v, nextV] = [nextV, v];
        done[s] = 1;
    }
}

function cell(x, n) {
    const i = Math.floor(x);
    if (i >= 0 && i < n) return i;
    const r = i % n;
    return r < 0 ? r + n : r;
}

export function physarumSteps(x, y, heading, trail, done, h, w, sa, ra, sd, step, deposit, steps, seed) {
    const cells = new Int32Array(x.length);
    for (let s = 0; s < steps; s++) {
        const salt = Math.imul(s + seed, 2246822519);
        for (let i = 0; i < x.length; i++) {
            let hd = heading[i], px = x[i], py = y[i];
            const cos = Math.cos(hd), sin = Math.sin(hd);
            const fl = trail[cell(py + Math.sin(hd + sa) * sd, h) * w + cell(px + Math.cos(hd + sa) * sd, w)];
            const ff = trail[cell(py + sin * sd, h) * w + cell(px + cos * sd, w)];
            const fr = trail[cell(py + Math.sin(hd - sa) * sd, h) * w + cell(px + Math.cos(hd - sa) * sd, w)];
            if (ff >= fl && ff >= fr) {
                px += cos * step;
                py += sin * step;
            } else {
                if (fl > fr) hd += ra;
                else if (fr > fl) hd -= ra;
                else {
                    let r = Math.imul(i, 2654435761) ^ salt;
                    r = Math.imul(r ^ (r >>> 15), 2246822519);
                    hd += (r >>> 16) & 1 ? ra : -ra;
                }
                px += Math.cos(hd) * step;
                py += Math.sin(hd) * step;
            }
            if (px < 0) px += w;
            else if (px >= w) px -= w;
            if (py < 0) py += h;
            else if (py >= h) py -= h;
            x[i] = px;
            y[i] = py;
            heading[i] = hd;
            cells[i] = cell(py, h) * w + cell(px, w);
        }
        // All agents must sense the same pre-deposit trail.
        for (let i = 0; i < cells.length; i++) trail[cells[i]] += deposit;
        done[s] = 1;
    }
}

export function poincare(done, h, w, p, q, maxFold, depth, edge, sector) {
    const aspect = w / h, pip = Math.PI / p, piq = Math.PI / q;
    const angle = 2 * pip;
    const num = Math.cos(piq) * (1 + Math.cos(angle));
    const den = Math.sin(piq) * Math.sin(angle) + 1e-12;
    const ch = Math.max(num / den, 1.05);
    const rho = Math.tanh(0.5 * Math.log(ch + Math.sqrt(ch * ch - 1)));
    const center = (rho * rho + 1) / (2 * rho * Math.cos(pip));
    const radius = Math.sqrt(Math.max(center * center - 1, 1e-8));
    const scale = 1.06 * Math.min(1, aspect);
    const dw = Math.max(w - 1, 1), dh = Math.max(h - 1, 1);
    for (let y = 0; y < h; y++) {
        const v = (1 - 2 * y / dh) / scale;
        for (let x = 0; x < w; x++) {
            const i = y * w + x;
            let zr = (2 * x / dw - 1) * aspect / scale, zi = v;
            if (zr * zr + zi * zi >= 0.999) {
                depth[i] = -1;
                continue;
            }
            let folds = 0, acc = 0, last = 1e9;
            for (let k = 0; k < maxFold; k++) {
                let a = Math.atan2(zi, zr);
                const sec = Math.floor(a / angle + 0.5);
                a -= sec * angle;
                acc += sec;
                const r = Math.sqrt(zr * zr + zi * zi);
                const dx = r * Math.cos(a) - center, dy = r * Math.sin(a);
                const dist = Math.sqrt(dx * dx + dy * dy);
                last = dist - radius;
                if (dist >= radius - 1e-8) break;
                const inv = radius * radius / (dist * dist + 1e-14);
                zr = center + dx * inv;
                zi = dy * inv;
                folds++;
            }
            depth[i] = folds;
            edge[i] = last;
            sector[i] = acc;
        }
        done[y] = 1;
    }
}

export function scatterAdd2(a, b, h, w, iy, ix, wb) {
    for (let i = 0; i < iy.length; i++) {
        const y = iy[i], x = ix[i];
        const p = (y < 0 ? y + h : y) * w + (x < 0 ? x + w : x);
        a[p] += 1;
        b[p] += wb[i];
    }
}

// Right-biased search, except that the final bin includes its upper edge.
function bin(edges, x) {
    let lo = 0, hi = edges.length - 1;
    if (!(x >= edges[0] && x <= edges[hi])) return -1;
    while (lo + 1 < hi) {
        const mid = (lo + hi) >>> 1;
        if (x < edges[mid]) hi = mid;
        else lo = mid;
    }
    return lo;
}

export function histogram2dCounts(x, y, xe, ye, out) {
    const ny = ye.length - 1;
    for (let i = 0; i < x.length; i++) {
        const ix = bin(xe, x[i]), iy = bin(ye, y[i]);
        if (ix >= 0 && iy >= 0) out[ix * ny + iy]++;
    }
}

export function depositKernel(density, hue, h, w, x, y, xmin, xmax, ymin, ymax, hueT) {
    const sx = (w - 1) / (xmax - xmin), sy = (h - 1) / (ymax - ymin);
    for (let i = 0; i < x.length; i++) {
        const ix = Math.trunc((x[i] - xmin) * sx), iy = Math.trunc((ymax - y[i]) * sy);
        if (ix >= 0 && ix < w && iy >= 0 && iy < h) {
            const p = iy * w + ix;
            density[p] += 1;
            hue[p] += hueT;
        }
    }
}

export function splatBokeh(img, h, w, px, py, depth, focus, aperture, weight, cr, cg, cb, keep) {
    for (let i = 0; i < px.length; i++) {
        const x = px[i], y = py[i];
        if (keep[i] < 0.5 || !Number.isFinite(x) || !Number.isFinite(y)) continue;
        const rad = Math.min(14, 0.55 + aperture * Math.abs(depth[i] - focus));
        if (rad < 1.35) {
            const ix = Math.trunc(x + 0.5), iy = Math.trunc(y + 0.5);
            if (ix >= 0 && ix < w && iy >= 0 && iy < h) {
                const p = 3 * (iy * w + ix);
                img[p] += weight[i] * cr[i];
                img[p + 1] += weight[i] * cg[i];
                img[p + 2] += weight[i] * cb[i];
            }
            continue;
        }
        const r = Math.trunc(rad + 0.999), ca = 0.35 + 0.12 * rad;
        const wr = weight[i] / (rad * rad);
        const red = wr * cr[i], green = wr * cg[i], blue = wr * cb[i];
        for (let dy = -r; dy <= r; dy++) {
            const iy = Math.trunc(y + dy + 0.5);
            if (iy < 0 || iy >= h) continue;
            const row = 3 * iy * w, span = Math.floor(Math.sqrt(r * r - dy * dy));
            for (let dx = -span; dx <= span; dx++) {
                const xx = x + dx;
                const ir = Math.trunc(xx + ca + 0.5), ig = Math.trunc(xx + 0.5), ib = Math.trunc(xx - ca + 0.5);
                if (ir >= 0 && ir < w) img[row + 3 * ir] += red;
                if (ig >= 0 && ig < w) img[row + 3 * ig + 1] += green;
                if (ib >= 0 && ib < w) img[row + 3 * ib + 2] += blue;
            }
        }
    }
}

export function toppleCentered(grid, n, maxIter) {
    const center = Math.floor(n / 2), grains = grid[center * n + center];
    if (grains < 4 || maxIter <= 0) return;
    // Pack the remainder (low two bits) and last transfer (upper bits) in
    // one word. Above/left already sent this sweep; below/right sent last sweep.
    // Only x >= y is needed by reflection; the outer halo absorbs grains.
    const stride = n + 2, state = new Int32Array(stride * stride);
    // Initial grains have not sent anything yet. Inject them at the first visit.
    for (let s = 0; s < maxIter; s++) {
        let transfers = 0;
        for (let y = 0; y < n; y++) {
            const row = (y + 1) * stride + 1, diag = row + y;
            let value = (state[diag] & 3) + 2 * ((state[diag - stride] >> 2) + (state[diag + 1] >> 2));
            if (s === 0 && y === center) value += grains;
            state[diag] = value;
            transfers |= value;
            for (let i = diag + 1; i < row + n; i++) {
                value = (state[i] & 3) + (state[i - stride] >> 2) + (state[i - 1] >> 2)
                    + (state[i + stride] >> 2) + (state[i + 1] >> 2);
                state[i] = value;
                transfers |= value;
            }
        }
        if (transfers < 4) break;
    }
    // Include transfers received after the last visit, even for capped runs.
    for (let y = 0; y < n; y++) {
        for (let x = y; x < n; x++) {
            const i = (y + 1) * stride + x + 1;
            const right = state[i + 1] >> 2, down = x === y ? right : state[i + stride] >> 2;
            grid[y * n + x] = grid[x * n + y] = (state[i] & 3) + right + down;
        }
    }
}

export function escapeLabels(values, escaped, lo, hi, labels, counts) {
    for (let p = 0; p < values.length; p++) {
        if (!escaped[p]) continue;
        const t = (values[p] - lo) / (hi - lo);
        const i = t > 0 ? Math.trunc(Math.min(t, 1) * 4095) : 0;
        labels[p] = i + 1;
        counts[i]++;
    }
}

export function quantize(values, out) {
    // ToUint8Clamp uses round-to-nearest-even, like np.rint, not Math.round.
    const bytes = new Uint8ClampedArray(out.buffer, out.byteOffset, out.length);
    for (let i = 0; i < values.length; i++) bytes[i] = values[i] * 255;
}

export function hsv(hue, saturation, value, out) {
    for (let j = 0; j < hue.length; j++) {
        let u = hue[j];
        if (!(u >= 0 && u < 1)) {
            u %= 1;
            if (u < 0) u += 1;
        }
        u *= 6;
        const i = Number.isFinite(u) ? Math.trunc(u) : 4;
        const f = u - i, s = clip(saturation[j]), v = clip(value[j]);
        const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
        const k = 3 * j;
        switch (i) {
            case 0: case 6: out[k] = v; out[k + 1] = t; out[k + 2] = p; break;
            case 1: out[k] = q; out[k + 1] = v; out[k + 2] = p; break;
            case 2: out[k] = p; out[k + 1] = v; out[k + 2] = t; break;
            case 3: out[k] = p; out[k + 1] = q; out[k + 2] = v; break;
            case 4: out[k] = t; out[k + 1] = p; out[k + 2] = v; break;
            default: out[k] = v; out[k + 1] = p; out[k + 2] = q;
        }
    }
}

const over = (base, mixed, alpha) => clip(base * (1 - alpha) + mixed * alpha);

// One loop per mode, numbered like _MODES in fractalgen/composite.py.
function blendBlock(base, top, alpha, mode, out, start, stop) {
    let i = start, k = 0;
    switch (mode) {
        case 0:
            for (; i < stop; i++, k++) out[i] = over(base[i], top[i], alpha[k]);
            break;
        case 1:
            for (; i < stop; i++, k++) out[i] = over(base[i], clip(base[i]) * top[i], alpha[k]);
            break;
        case 2:
            for (; i < stop; i++, k++) out[i] = over(base[i], 1 - (1 - clip(base[i])) * (1 - top[i]), alpha[k]);
            break;
        case 3:
            for (; i < stop; i++, k++) {
                // Pick a half by multiplying with 0 or 1, which is exact. Noisy pictures
                // make a branch here several times slower.
                const a = clip(base[i]), b = top[i], high = Math.min(Math.floor(2 * a), 1);
                out[i] = over(base[i], 2 * a * b * (1 - high) + (1 - 2 * (1 - a) * (1 - b)) * high, alpha[k]);
            }
            break;
        case 4:
            for (; i < stop; i++, k++) {
                const a = clip(base[i]), b = top[i];
                out[i] = over(base[i], (1 - 2 * b) * a * a + 2 * b * a, alpha[k]);
            }
            break;
        case 5:
            for (; i < stop; i++, k++) out[i] = over(base[i], clip(base[i]) + top[i], alpha[k]);
            break;
        case 6:
            for (; i < stop; i++, k++) out[i] = over(base[i], Math.abs(clip(base[i]) - top[i]), alpha[k]);
            break;
        case 7:
            for (; i < stop; i++, k++) out[i] = over(base[i], Math.max(clip(base[i]), top[i]), alpha[k]);
            break;
        case 8:
            for (; i < stop; i++, k++) out[i] = over(base[i], Math.min(clip(base[i]), top[i]), alpha[k]);
            break;
        default:
            throw new RangeError('Unknown blend mode ' + mode);
    }
}

export function composite(base, top, mask, mix, mode, out) {
    const alpha = new Float64Array(Math.min(3072, out.length)).fill(mix);
    for (let start = 0; start < out.length; start += alpha.length) {
        const stop = Math.min(start + alpha.length, out.length);
        if (mask) {
            for (let i = start, k = 0; i < stop; i += 3, k += 3) {
                const luma = 0.2126 * mask[i] + 0.7152 * mask[i + 1] + 0.0722 * mask[i + 2];
                alpha[k] = alpha[k + 1] = alpha[k + 2] = clip(luma) * mix;
            }
        }
        blendBlock(base, top, alpha, mode, out, start, stop);
    }
}

export function uniform(stops, values, out, gain, bg) {
    const n = stops.length / 3 - 1;
    for (let k = 0; k < values.length; k++) {
        const pos = clip(values[k]) * n;
        const i = pos > 0 ? Math.min(Math.trunc(pos), n - 1) : 0;
        const f = pos - i;
        for (let c = 0; c < 3; c++) {
            const j = 3 * i + c;
            let color = stops[j] * (1 - f) + stops[j + 3] * f;
            if (gain) {
                color *= gain[k];
                if (bg) color = bg[c] * (1 - gain[k]) + color;
                color = clip(color);
            }
            out[3 * k + c] = color;
        }
    }
}
