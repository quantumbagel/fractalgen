"""Install browser field, particle-deposit and pixel kernels."""

import numpy as np


def _view(a):
    if isinstance(a, np.ndarray):
        if a.dtype == np.bool_:
            return np.ascontiguousarray(a).view(np.uint8)
        # JS int64 views contain BigInts. Image indices and sandpile heights
        # fit exactly in Number, including when supplied as native intp.
        if a.dtype.kind in "iu" and a.itemsize == 8:
            return np.ascontiguousarray(a, dtype=np.float64)
        return np.ascontiguousarray(a)
    return a.item() if isinstance(a, np.generic) else a


def install(kernels, js):
    from web_buffers import call

    from fractalgen import _pixels
    from fractalgen.generators import _reaction_kernels

    def run(fn, *args, mutable=()):
        # Only strided or converted in-place arguments need copying back.
        buffers = tuple(map(_view, mutable))
        call(fn, *buffers, *map(_view, args))
        for original, view in zip(mutable, buffers):
            if original is not view:
                original[...] = view

    def gray_scott(u, v, F, k, steps, Du, Dv, dt, done):
        if steps <= 0:
            return u, v
        u2 = np.empty_like(u, order="C")
        v2 = np.empty_like(v, order="C")
        run(
            js.grayScott,
            *u.shape,
            F,
            k,
            steps,
            Du,
            Dv,
            dt,
            u2,
            v2,
            mutable=(u, v, done),
        )
        # The native loop swaps buffers each step, including the caller's pair.
        return (u2, v2) if steps % 2 else (u, v)

    def physarum_steps(
        x, y, heading, trail, sa, ra, sd, step, deposit, n_steps, seed, done
    ):
        run(
            js.physarumSteps,
            *trail.shape,
            sa,
            ra,
            sd,
            step,
            deposit,
            n_steps,
            seed,
            mutable=(x, y, heading, trail, done),
        )

    def poincare_kernel(h, w, p_gon, q_star, max_fold, done):
        outputs = tuple(np.zeros((h, w)) for _ in range(3))
        run(js.poincare, h, w, p_gon, q_star, max_fold, *outputs, mutable=(done,))
        return outputs

    def scatter_add2(a, b, iy, ix, wb):
        run(js.scatterAdd2, *a.shape, iy, ix, wb, mutable=(a, b))

    def histogram2d_counts(x, y, xe, ye):
        out = np.zeros((len(xe) - 1, len(ye) - 1))
        run(js.histogram2dCounts, x, y, xe, ye, out)
        return out

    def deposit_kernel(density, hue, x, y, xmin, xmax, ymin, ymax, hue_t):
        run(
            js.depositKernel,
            *density.shape,
            x,
            y,
            xmin,
            xmax,
            ymin,
            ymax,
            hue_t,
            mutable=(density, hue),
        )

    def splat_bokeh(img, px, py, depth, z_focus, aperture, weight, cr, cg, cb, keep):
        run(
            js.splatBokeh,
            *img.shape[:2],
            px,
            py,
            depth,
            z_focus,
            aperture,
            weight,
            cr,
            cg,
            cb,
            keep,
            mutable=(img,),
        )

    def topple_centered(grid, max_iter):
        run(js.toppleCentered, len(grid), max_iter, mutable=(grid,))
        return grid

    def expand(colors, labels):
        return np.asarray(colors, dtype=np.float64)[labels]

    def shade_basins(colors, brightness, radial, roots, steps):
        i = steps.astype(np.intp, copy=False)
        rgb = np.asarray(colors, dtype=np.float64)[roots, i]
        gain = brightness[i] * radial
        np.clip(gain, 0, 1, out=gain)
        rgb *= gain[..., None]
        return rgb

    def escape_labels(values, escaped, lo, hi):
        labels = np.zeros(values.shape, dtype=np.uint16)
        counts = np.zeros(4096)
        run(js.escapeLabels, values, escaped, lo, hi, labels, counts)
        return labels, counts

    def quantize(values):
        out = np.empty(values.size, dtype=np.uint8)
        run(js.quantize, values, out)
        return out

    def hsv(hue, saturation, value):
        out = np.empty((*hue.shape, 3))
        run(js.hsv, hue, saturation, value, out)
        return out

    def uniform(stops, values):
        out = np.empty((values.size, 3))
        run(js.uniform, stops, values, out)
        return out

    def shade_uniform(stops, t, gain, bg):
        out = np.empty((*t.shape, 3))
        run(js.uniform, stops, t, out, gain, bg)
        return out

    def composite(base, top, mask, mix, mode, out):
        run(js.composite, base, top, mask, mix, mode, out)

    kernels.gray_scott_kernel = gray_scott
    kernels.gray_scott_field_kernel = gray_scott
    kernels.physarum_steps = physarum_steps
    kernels.poincare_kernel = poincare_kernel
    kernels.scatter_add2 = scatter_add2
    kernels.histogram2d_counts = histogram2d_counts
    kernels.deposit_kernel = deposit_kernel
    kernels.splat_bokeh = splat_bokeh
    _reaction_kernels.topple_centered = topple_centered
    _reaction_kernels.shade_uniform = shade_uniform
    _pixels.expand = expand
    _pixels.shade_basins = shade_basins
    _pixels.escape_labels = escape_labels
    _pixels.quantize = quantize
    _pixels.hsv = hsv
    _pixels.uniform = uniform
    _pixels.composite = composite  # used by fractalgen.composite when present
