"""Install the browser particle kernels on an existing fractalgen.kernels module."""

from functools import lru_cache

import numpy as np


def _view(value):
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    return value.item() if isinstance(value, np.generic) else value


def install(kernels, js):
    from web_buffers import call

    def run(fn, *args, mutable=()):
        # The generator buffers are already contiguous. Only strided destinations
        # need a temporary and a copy back into the caller's original view.
        buffers = tuple(map(_view, mutable))
        call(fn, *buffers, *map(_view, args))
        for dest, buf in zip(mutable, buffers):
            if dest is not buf:
                dest[...] = buf

    def _mix64(z):
        words = np.empty(2, np.uint32)
        call(js.mix64, str(z), words)
        return np.uint64(int(words[0]) | (int(words[1]) << 32))

    # flame._run seeds consecutive walkers through the scalar API. Batch these
    # stateless draws so only one in 1024 needs to cross the Pyodide bridge.
    block_size = 1024

    @lru_cache(maxsize=1)
    def rand_block(key, block, t):
        samples = np.empty(block_size)
        call(js.rand01, str(key), block * block_size, t, samples)
        return samples

    def _rand01(key, i, t):
        block, offset = divmod(int(i), block_size)
        return float(rand_block(int(key), block, int(t))[offset])

    def _flame_variation(v, x, y, key, i, t):
        pair = np.empty(2)
        run(js.flameVariation, v, x, y, str(key), i, t, pair)
        return float(pair[0]), float(pair[1])

    def splat_rgb(acc, x, y, c, lut, ax, bx, cx, ay, by, cy):
        run(
            js.splatRgb,
            *acc.shape[:2],
            x,
            y,
            c,
            lut,
            ax,
            bx,
            cx,
            ay,
            by,
            cy,
            mutable=(acc,),
        )

    def flame_chunk(
        x,
        y,
        col,
        t0,
        n_steps,
        coefs,
        varw,
        cum,
        xcol,
        cspeed,
        sym,
        key,
        out_x,
        out_y,
        out_c,
    ):
        run(
            js.flameChunk,
            t0,
            n_steps,
            coefs,
            varw,
            varw.shape[1],
            cum,
            xcol,
            cspeed,
            sym,
            str(key),
            mutable=(x, y, col, out_x, out_y, out_c),
        )

    def buddhabrot_escape(n, key, i0, x0, x1, y0, y1, max_iter, bailout2, kind):
        cr, ci, esc = np.empty(n), np.empty(n), np.empty(n, np.int64)
        run(
            js.buddhabrotEscape,
            cr,
            ci,
            esc,
            str(key),
            i0,
            x0,
            x1,
            y0,
            y1,
            max_iter,
            bailout2,
            kind,
        )
        return cr, ci, esc

    def buddhabrot_orbits(
        cr, ci, steps, offsets, kind, ax, bx, cx, ay, by, cy, w, h, pix
    ):
        run(
            js.buddhabrotOrbits,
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
            mutable=(pix,),
        )

    def buddhabrot_splat(acc, pix, steps, offsets, chan_mask):
        run(
            js.buddhabrotSplat,
            *acc.shape,
            pix,
            steps,
            offsets,
            chan_mask,
            mutable=(acc,),
        )

    def symplectic_orbits(x0, y0, steps, kind, k, cov_box, cov_n, out_x, out_y):
        cov = np.empty(len(x0))
        run(
            js.symplecticOrbits,
            cov,
            x0,
            y0,
            steps,
            kind,
            k,
            np.asarray(cov_box, dtype=np.float64),
            cov_n,
            mutable=(out_x, out_y),
        )
        return cov

    def splat_periodic(
        acc, xs, ys, rgb, period, i0, i1, j0, j1, ax, bx, cx, ay, by, cy
    ):
        run(
            js.splatPeriodic,
            *acc.shape[:2],
            xs,
            ys,
            xs.shape[1],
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
            mutable=(acc,),
        )

    def caustic_rays(
        py0, py1, w_lo, w_hi, ss, inv, fwd, waves, drops, depths, out_x, out_y
    ):
        run(
            js.causticRays,
            py0,
            py1,
            w_lo,
            w_hi,
            ss,
            inv,
            fwd,
            waves,
            drops,
            depths,
            mutable=(out_x, out_y),
        )

    def splat_bilinear(dens, px, py, weight):
        run(js.splatBilinear, *dens.shape, px, py, weight, mutable=(dens,))

    kernels._mix64 = _mix64
    kernels._rand01 = _rand01
    kernels._flame_variation = _flame_variation
    kernels.splat_rgb = splat_rgb
    kernels.flame_chunk = flame_chunk
    kernels.buddhabrot_escape = buddhabrot_escape
    kernels.buddhabrot_orbits = buddhabrot_orbits
    kernels.buddhabrot_splat = buddhabrot_splat
    kernels.symplectic_orbits = symplectic_orbits
    kernels.splat_periodic = splat_periodic
    kernels.caustic_rays = caustic_rays
    kernels.splat_bilinear = splat_bilinear
