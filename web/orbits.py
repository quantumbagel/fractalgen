"""Install the browser orbit kernels on an existing fractalgen.kernels module.

The Formula Studio kernel is installed on fractalgen.equation_kernel, which has
to be looked up there at render time.
"""

import json
import math

import numpy as np


def install(kernels, js, sine_step=None, *, equations=None):
    from web_buffers import call

    def run(fn, first, second, done, *params, dtypes=(np.float64,)):
        h, w = first.shape
        inputs = tuple(
            np.ascontiguousarray(arg) if isinstance(arg, np.ndarray) else arg
            for arg in (first, second, *params)
        )
        outputs = tuple(np.empty((h, w), dtype=dtype) for dtype in dtypes)
        flags = np.ascontiguousarray(done)
        call(fn, h, w, *inputs, flags, *outputs)
        if flags is not done:
            done[...] = flags
        return outputs[0] if len(outputs) == 1 else outputs

    def escape_kernel(cr, ci, max_iter, kind, jcr, jci, pk, done):
        return run(
            js.escapeKernel,
            cr,
            ci,
            done,
            max_iter,
            kind,
            jcr,
            jci,
            pk,
            dtypes=(np.float64, np.uint8),
        )

    def orbit_trap_kernel(cr, ci, max_iter, trap_id, done):
        return run(js.orbitTrapKernel, cr, ci, done, max_iter, trap_id)

    def newton_kernel(zr0, zi0, power, max_iter, tol, done):
        return run(
            js.newtonKernel,
            zr0,
            zi0,
            done,
            power,
            max_iter,
            tol,
            dtypes=(np.int32, np.float64),
        )

    def lyapunov_kernel(a, b, seq, warmup, samples, done):
        return run(js.lyapunovKernel, a, b, done, seq, warmup, samples)

    def popcorn_kernel(zr, zi, steps, hstep, done):
        return run(
            js.popcornKernel, zr, zi, done, steps, hstep, dtypes=(np.float64,) * 2
        )

    def poly_newton_kernel(zr0, zi0, cr, ci, dcr, dci, max_iter, tol, done):
        return run(
            js.polyNewtonKernel,
            zr0,
            zi0,
            done,
            cr,
            ci,
            dcr,
            dci,
            max_iter,
            tol,
            dtypes=(np.float64,) * 3,
        )

    def pendulum_kernel(
        X, Y, mx, my, steps, dt, g, friction, strength, softening, done
    ):
        return run(
            js.pendulumKernel,
            X,
            Y,
            done,
            mx,
            my,
            steps,
            dt,
            g,
            friction,
            strength,
            softening,
            dtypes=(np.float64,) * 4,
        )

    def equation_kernel(
        cr, ci, max_iter, program, values, julia, jc, k, bailout2, log_degree, done
    ):
        # Same argument checks as the native kernel.
        cr = np.ascontiguousarray(cr, dtype=np.float64)
        ci = np.ascontiguousarray(ci, dtype=np.float64)
        values = np.ascontiguousarray(values, dtype=np.float64)
        if cr.ndim != 2 or cr.shape != ci.shape:
            raise ValueError(
                f"cr and ci must be matching 2D arrays, got {cr.shape} and {ci.shape}"
            )
        if done.shape[0] < cr.shape[0]:
            raise ValueError(f"done needs {cr.shape[0]} flags, got {done.shape[0]}")
        if not 0.0 <= bailout2 < math.inf:
            raise ValueError(
                f"bailout2 must be finite and not negative, got {bailout2!r}"
            )
        if log_degree > 0.0 and bailout2 <= 1.0:
            raise ValueError(
                f"bailout2 must be > 1 for smooth counts, got {bailout2!r}"
            )
        equations._split(program, values.size)  # rejects invalid programs
        jc = complex(jc)
        # Plain Python scalars: Pyodide would pass numpy ones as proxies.
        return run(
            js.equationKernel,
            cr,
            ci,
            done,
            int(max_iter),
            json.dumps(program, allow_nan=False),
            values,
            bool(julia),
            jc.real,
            jc.imag,
            float(k),
            float(bailout2),
            float(log_degree),
            dtypes=(np.float64, np.uint8),
        )

    if equations is not None:
        equations.equation_kernel = equation_kernel

    if sine_step is not None:
        generic = kernels.escape_kernel_generic

        def escape_generic(
            cr, ci, max_iter, step, julia, jc, k, bailout2, log_degree, done
        ):
            if step is sine_step and julia and not log_degree:
                return run(
                    js.sineJulia,
                    cr,
                    ci,
                    done,
                    max_iter,
                    jc.real,
                    jc.imag,
                    bailout2,
                    dtypes=(np.float64, np.uint8),
                )
            return generic(
                cr, ci, max_iter, step, julia, jc, k, bailout2, log_degree, done
            )

        kernels.escape_kernel_generic = escape_generic

    kernels.escape_kernel = escape_kernel
    kernels.orbit_trap_kernel = orbit_trap_kernel
    kernels.newton_kernel = newton_kernel
    kernels.lyapunov_kernel = lyapunov_kernel
    kernels.popcorn_kernel = popcorn_kernel
    kernels.poly_newton_kernel = poly_newton_kernel
    kernels.pendulum_kernel = pendulum_kernel
