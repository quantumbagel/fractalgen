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
