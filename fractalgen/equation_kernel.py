"""Native escape-time kernel for Formula Studio programs (see ``equations.py``).

Each formula *structure* gets its own compiled kernel. Its source is assembled
from the fixed templates below, selected by whitelisted opcodes: no formula
text, name or number is ever part of it. Numbers and sliders are runtime
arguments, so changing them reuses the compiled code.

Unlike the kernels in ``kernels.py`` this one is strict IEEE (no ``fastmath``),
because it has to recognize the infinities and NaNs a formula can produce. It is
also serial, with rows shared out to threads from Python: numba's ``parallel``
pipeline would multiply the compile time that every new formula pays. Being
serial, it does not need the ``kernels._PARALLEL`` lock.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from numba import get_num_threads, njit

from . import parallel
from .equations import MAX_OPS, MAX_POWER, Instruction

CACHE_SIZE = 32  # compiled formula structures kept per process

Structure = tuple[tuple[str, int], ...]
Value = tuple[str, str | None]  # expressions for (real, imaginary); None: known real

_LEAVES: dict[str, Value] = {
    "z": ("zr", "zi"),
    "c": ("c_r", "c_i"),
    "zp": ("zpr", "zpi"),
    "k": ("k", None),
    "n": ("float(n)", None),
    "i": ("0.0", "1.0"),
}
_UNARY = ("neg", "sin", "cos", "exp", "abs", "conj", "re", "im", "fold")
_BINARY = ("add", "sub", "mul", "div")

_SIGNATURE = (
    "void(Array(float64, 2, 'C', True), Array(float64, 2, 'C', True), int64,"
    " Array(float64, 1, 'C', True), Array(float64, 1, 'C', True), boolean,"
    " float64, float64, float64, float64, float64, int64, int64,"
    " float64[:, ::1], uint8[:, ::1], uint8[::1])"
)

# The bailout test is written so NaN fails it: one branch per iteration catches
# both ordinary escapes and a nonfinite z from the previous step.
_KERNEL = """
def equation_rows(cr, ci, max_iter, params, consts, julia, jcr, jci, k,
                  bailout2, log_degree, first, last, counts, escaped, done):
    log_bailout = math.log(math.sqrt(bailout2)) if log_degree > 0.0 else 1.0
{load}
    for y in range(first, last):
        for x in range(cr.shape[1]):
            if julia:
                zr = cr[y, x]
                zi = ci[y, x]
                c_r = jcr
                c_i = jci
            else:
                zr = 0.0
                zi = 0.0
                c_r = cr[y, x]
                c_i = ci[y, x]
            zpr = 0.0
            zpi = 0.0
            count = 0.0
            did = 0
{cycle_init}
            for n in range(max_iter):
                mag2 = zr * zr + zi * zi
                if not mag2 <= bailout2:
                    did = 1
                    if not (math.isfinite(zr) and math.isfinite(zi)):
                        count = float(max(n, 1))  # step n - 1 produced it
                        break
                    count = n + 1.0
                    if log_degree > 0.0:
                        mag = max(math.sqrt(mag2), 1.0000001)
                        count -= math.log(math.log(mag) / log_bailout) / log_degree
                    count = min(max(count, 0.0), float(max_iter))
                    break
{step}
                zpr = zr
                zpi = zi
                zr = {real}
                zi = {imag}
{cycle_check}
            if did == 0 and not (math.isfinite(zr) and math.isfinite(zi)):
                did = 1
                count = float(max_iter)
            counts[y, x] = count
            escaped[y, x] = did
        done[y] = 1
"""

# Brent cycle check (see kernels.escape_kernel): a repeated state cannot escape.
_CYCLE_INIT = """
            sr = si = spr = spi = math.nan
            limit = 8
            steps = 0
"""
_CYCLE_CHECK = """
                if zr == sr and zi == si{previous}:
                    break
                steps += 1
                if steps == limit:
                    sr = zr
                    si = zi
                    spr = zpr
                    spi = zpi
                    steps = 0
                    limit *= 2
"""


class _Emitter:
    """Turns stack operations into assignments to fresh local variables."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._count = 0

    def name(self) -> str:
        self._count += 1
        return f"t{self._count}"

    def let(self, expression: str) -> str:
        name = self.name()
        self.lines.append(f"{name} = {expression}")
        return name

    def add(self, a: Value, b: Value) -> Value:
        real = self.let(f"{a[0]} + {b[0]}")
        if a[1] is None or b[1] is None:
            return real, a[1] or b[1]
        return real, self.let(f"{a[1]} + {b[1]}")

    def neg(self, a: Value) -> Value:
        return self.let(f"-{a[0]}"), a[1] and self.let(f"-{a[1]}")

    def sub(self, a: Value, b: Value) -> Value:
        real = self.let(f"{a[0]} - {b[0]}")
        if b[1] is None:
            return real, a[1]
        return real, self.let(f"-{b[1]}" if a[1] is None else f"{a[1]} - {b[1]}")

    def mul(self, a: Value, b: Value) -> Value:
        if a[1] is None:
            a, b = b, a
        (ar, ai), (br, bi) = a, b
        if bi is None:
            return self.let(f"{ar} * {br}"), ai and self.let(f"{ai} * {br}")
        return (
            self.let(f"{ar} * {br} - {ai} * {bi}"),
            self.let(f"{ar} * {bi} + {ai} * {br}"),
        )

    def div(self, a: Value, b: Value) -> Value:
        (ar, ai), (br, bi) = a, b
        self.lines += [
            f"if {br} == 0.0:" if bi is None else f"if {br} == 0.0 and {bi} == 0.0:",
            "    did = 1",
            "    count = n + 1.0",
            "    break",
        ]
        if bi is None:
            return self.let(f"{ar} / {br}"), ai and self.let(f"{ai} / {br}")
        # Smith's method, as numba's complex division: no overflow in |b|^2.
        ai = ai or "0.0"
        real, imag, ratio, scale = (self.name() for _ in range(4))
        self.lines += [
            f"if abs({br}) >= abs({bi}):",
            f"    {ratio} = {bi} / {br}",
            f"    {scale} = {br} + {bi} * {ratio}",
            f"    {real} = ({ar} + {ai} * {ratio}) / {scale}",
            f"    {imag} = ({ai} - {ar} * {ratio}) / {scale}",
            "else:",
            f"    {ratio} = {br} / {bi}",
            f"    {scale} = {br} * {ratio} + {bi}",
            f"    {real} = ({ar} * {ratio} + {ai}) / {scale}",
            f"    {imag} = ({ai} * {ratio} - {ar}) / {scale}",
        ]
        return real, imag

    def pow(self, base: Value, exponent: int) -> Value:
        result = None
        while True:
            if exponent & 1:
                result = base if result is None else self.mul(result, base)
            exponent >>= 1
            if not exponent:
                return result
            base = self.mul(base, base)

    def unary(self, opcode: str, a: Value) -> Value:
        re, im = a
        match opcode:
            case "neg":
                return self.neg(a)
            case "re":
                return re, None
            case "im":
                return im or "0.0", None
            case "conj":
                return re, im and self.let(f"-{im}")
            case "fold":
                return self.let(f"abs({re})"), im and self.let(f"abs({im})")
            case "abs":
                return self.let(f"math.hypot({re}, {im})" if im else f"abs({re})"), None
            case "exp" | "sin" | "cos" if im is None:
                return self.let(f"math.{opcode}({re})"), None
            case "exp":
                size = self.let(f"math.exp({re})")
                return (
                    self.let(f"{size} * math.cos({im})"),
                    self.let(f"{size} * math.sin({im})"),
                )
            case "sin":
                return (
                    self.let(f"math.sin({re}) * math.cosh({im})"),
                    self.let(f"math.cos({re}) * math.sinh({im})"),
                )
            case "cos":
                return (
                    self.let(f"math.cos({re}) * math.cosh({im})"),
                    self.let(f"-math.sin({re}) * math.sinh({im})"),
                )
        raise AssertionError(opcode)


def _split(
    program: Sequence[Instruction], n_values: int
) -> tuple[Structure, np.ndarray]:
    """Validate ``program`` and separate its numbers from its structure."""
    if len(program) > MAX_OPS:
        raise ValueError(f"Equation program has more than {MAX_OPS} operations")
    structure: list[tuple[str, int]] = []
    constants: list[float] = []
    depth = 0
    for opcode, argument in program:
        index = 0
        if opcode in _LEAVES:
            depth += 1
        elif opcode == "const":
            index = len(constants)
            constants.append(float(argument))
            depth += 1
        elif opcode == "param":
            if argument not in range(n_values):
                raise ValueError(f"Equation parameter {argument!r} has no value")
            index = int(argument)
            depth += 1
        elif opcode == "pow":
            if argument not in range(1, MAX_POWER + 1):
                raise ValueError(f"Equation power {argument!r} is not 1 to {MAX_POWER}")
            index = int(argument)
        elif opcode in _BINARY:
            depth -= 1
        elif opcode not in _UNARY:
            raise ValueError(f"Unknown equation opcode {opcode!r}")
        if depth < 1:
            raise ValueError("Equation program is not valid postfix")
        structure.append((opcode, index))
    if depth != 1:
        raise ValueError("Equation program is not valid postfix")
    return tuple(structure), np.array(constants, dtype=np.float64)


def _source(structure: Structure) -> str:
    out = _Emitter()
    load: dict[str, str] = {}
    stack: list[Value] = []
    for opcode, index in structure:
        if opcode in _LEAVES:
            stack.append(_LEAVES[opcode])
        elif opcode in ("const", "param"):
            name = f"{opcode}{index:d}"
            load[name] = f"    {name} = {opcode}s[{index:d}]"
            stack.append((name, None))
        elif opcode == "pow":
            stack.append(out.pow(stack.pop(), index))
        elif opcode in _BINARY:
            right = stack.pop()
            stack.append(getattr(out, opcode)(stack.pop(), right))
        else:
            stack.append(out.unary(opcode, stack.pop()))
    ((real, imag),) = stack
    # Simultaneous update: the result may refer to the zp being replaced.
    real, imag = out.let(real), out.let(imag or "0.0")

    used = {opcode for opcode, _ in structure}
    # With n in the formula, z repeating does not mean the orbit repeats.
    cyclic = "n" not in used
    previous = " and zpr == spr and zpi == spi" if "zp" in used else ""
    return _KERNEL.format(
        load="\n".join(load.values()),
        step="\n".join(" " * 16 + line for line in out.lines),
        real=real,
        imag=imag,
        cycle_init=_CYCLE_INIT if cyclic else "",
        cycle_check=_CYCLE_CHECK.format(previous=previous) if cyclic else "",
    )


@lru_cache(maxsize=CACHE_SIZE)
def _compile(structure: Structure) -> Callable[..., None]:
    namespace: dict[str, Any] = {"math": math}
    exec(compile(_source(structure), "<equation kernel>", "exec"), namespace)  # noqa: S102 - fixed templates
    return njit(_SIGNATURE, nogil=True, error_model="numpy")(namespace["equation_rows"])


_compile_lock = threading.Lock()  # concurrent renders of a new formula compile it once


def equation_kernel(
    cr: np.ndarray,
    ci: np.ndarray,
    max_iter: int,
    program: Sequence[Instruction],
    values: np.ndarray,
    julia: bool,
    jc: complex,
    k: float,
    bailout2: float,
    log_degree: float,
    done: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Escape time of ``Equation.program`` with slider ``values``.

    Returns ``(count, escaped)`` as float64 and uint8, with the semantics of
    ``kernels.escape_kernel_generic``. In addition, a step that divides by zero
    or yields a nonfinite z escapes at once with the plain count ``n + 1``.
    """
    cr = np.ascontiguousarray(cr, dtype=np.float64)
    ci = np.ascontiguousarray(ci, dtype=np.float64)
    values = np.ascontiguousarray(values, dtype=np.float64)
    if cr.ndim != 2 or cr.shape != ci.shape:
        raise ValueError(
            f"cr and ci must be matching 2D arrays, got {cr.shape} and {ci.shape}"
        )
    height, width = cr.shape
    if done.shape[0] < height:
        raise ValueError(f"done needs {height} flags, got {done.shape[0]}")
    if not 0.0 <= bailout2 < math.inf:
        raise ValueError(f"bailout2 must be finite and not negative, got {bailout2!r}")
    if log_degree > 0.0 and bailout2 <= 1.0:
        raise ValueError(f"bailout2 must be > 1 for smooth counts, got {bailout2!r}")

    structure, constants = _split(program, values.size)
    with _compile_lock:
        kernel = _compile(structure)

    jc = complex(jc)
    counts = np.empty((height, width), dtype=np.float64)
    escaped = np.empty((height, width), dtype=np.uint8)
    workers = min(get_num_threads(), height)
    # Small blocks keep threads busy when a few rows hold most of the interior.
    block = min(8, max(1, height // (16 * max(1, workers))))

    def rows(first: int) -> None:
        kernel(
            cr,
            ci,
            int(max_iter),
            values,
            constants,
            bool(julia),
            jc.real,
            jc.imag,
            float(k),
            float(bailout2),
            float(log_degree),
            first,
            min(first + block, height),
            counts,
            escaped,
            done,
        )

    parallel.share(rows, range(0, height, block), workers)
    return counts, escaped
