"""Optional browser compute kernels. Only called on real field-cache misses."""

import math

import numpy as np


class GPUError(Exception):
    """Retry the whole frame on CPU, including any completed simulation phases."""


def precise_enough(x, y):
    # Planes are affine, even with rotation. Compare the pixel pitch to f32
    # spacing at the largest coordinate, not just to the zoom at the origin.
    h, w = x.shape
    if min(w, h) < 2:
        return False
    corners = (a[:: h - 1, :: w - 1] for a in (x, y))
    scale = max(1.0, *(float(np.max(np.abs(a))) for a in corners))
    pitch = math.hypot(x[0, 1] - x[0, 0], y[0, 1] - y[0, 0])
    return scale <= 64 and pitch > 128 * np.finfo(np.float32).eps * scale


class Accelerator:
    def __init__(self, kernels, compute):
        self.compute = compute
        self.mode = "cpu"
        self.used = False
        self.refined = 0
        self.cpu_escape = kernels.escape_kernel
        self.cpu_newton = kernels.newton_kernel
        self.cpu_gray = kernels.gray_scott_kernel
        self.cpu_agents = kernels.physarum_steps
        kernels.escape_kernel = self.escape
        kernels.newton_kernel = self.newton
        kernels.gray_scott_kernel = self.gray_scott
        kernels.physarum_steps = self.physarum

    def begin(self, mode):
        if self.mode != mode:
            # Don't let an f32 field, tone anchor or finished RGB satisfy an
            # explicit request for the original double-precision renderer.
            from fractalgen import fieldcache, simcache, tone

            fieldcache.clear()
            simcache.clear()
            tone.clear()
        self.mode = mode
        self.used = False
        self.refined = 0

    def run(self, shape, *args):
        try:
            result = self.compute(*args)
            if result is None:  # unsupported adapter limits
                return None
            output = np.frombuffer(result, dtype=np.float32).reshape(shape)
            if not np.isfinite(output).all():
                raise ValueError("Nonfinite GPU output")
        except Exception as exc:
            raise GPUError(str(exc)) from exc
        self.used = True
        return output

    def plane(self, op, x, y, *params):
        h, w = x.shape
        return self.run((h, w, 2), op, w, h, *params, x, y)

    def orbit(
        self, op, x, y, iterations, kind, cx, cy, k, tol, done, cpu, args, dtypes
    ):
        if (
            self.mode == "cpu"
            or x.size < 65536
            or not 1 <= iterations <= 5000
            or not precise_enough(x, y)
            or not all(abs(p) <= 64 for p in (cx, cy, k))
        ):
            return cpu(x, y, *args, done)
        pair = self.plane(op, x, y, iterations, kind, cx, cy, k, tol)
        if pair is None:
            return cpu(x, y, *args, done)
        out = tuple(pair[..., i].astype(dtype) for i, dtype in enumerate(dtypes))
        # Pack only unstable pixels into one contiguous row for the existing
        # double-precision JS kernel. This includes bailout and root ties.
        retry = np.flatnonzero(pair[..., 0] < 0)
        if retry.size:
            self.refined += retry.size
            fixed = cpu(
                x.ravel()[retry][None, :],
                y.ravel()[retry][None, :],
                *args,
                np.zeros(1, np.uint8),
            )
            for dest, values in zip(out, fixed, strict=True):
                dest.ravel()[retry] = values[0]
        done[:] = 1
        return out

    def escape(self, x, y, iterations, kind, cx, cy, k, done):
        args = (iterations, kind, cx, cy, k)
        if not 0 <= kind <= 8:
            return self.cpu_escape(x, y, *args, done)
        return self.orbit(
            "escape",
            x,
            y,
            *args,
            0.0,
            done,
            self.cpu_escape,
            args,
            (np.float64, np.uint8),
        )

    def newton(self, x, y, power, iterations, tol, done):
        args = (power, iterations, tol)
        if not 2 <= power <= 10 or not 1e-6 <= tol <= 0.01:
            return self.cpu_newton(x, y, *args, done)
        return self.orbit(
            "newton",
            x,
            y,
            iterations,
            power,
            0.0,
            0.0,
            0.0,
            tol,
            done,
            self.cpu_newton,
            args,
            (np.int32, np.float64),
        )

    def gray_scott(self, u, v, feed, kill, steps, du, dv, dt, done):
        if (
            self.mode != "cpu"
            and np.isscalar(feed)
            and np.isscalar(kill)
            and u.size <= 8_388_608
            and 0 < steps <= 50_000
            and steps * u.size >= 1_000_000
        ):
            pair = self.plane("reaction", u, v, feed, kill, steps, du, dv, dt)
            if pair is not None:
                done[:] = 1
                return pair[..., 0].astype(np.float64), pair[..., 1].astype(np.float64)
        return self.cpu_gray(u, v, feed, kill, steps, du, dv, dt, done)

    def physarum(
        self, x, y, heading, trail, sa, ra, sd, step, deposit, steps, seed, done
    ):
        n = x.size
        if self.mode == "fast" and 1 <= steps <= 256 and n * steps >= 250_000:
            h, w = trail.shape
            data = self.run(
                (3 * n + trail.size,),
                "physarum",
                w,
                h,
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
            )
            if data is not None:
                x[:] = data[:n]
                y[:] = data[n : 2 * n]
                heading[:] = data[2 * n : 3 * n]
                trail[:] = data[3 * n :].reshape(trail.shape)
                done[:] = 1
                return
        self.cpu_agents(
            x, y, heading, trail, sa, ra, sd, step, deposit, steps, seed, done
        )
