"""Safe parser for user-written escape-time formulas, e.g. ``"z^2 + c + a*sin(zp)"``.

:func:`parse_equation` turns a formula into a postfix program for a stack
machine. Nothing is ever evaluated as Python: a lexer admits only known names,
real numbers and arithmetic symbols, then ``ast`` supplies operator precedence
and a node whitelist emits the opcodes.

Every instruction is ``(opcode, value)``. ``value`` is the number for
``const``, the index into ``Equation.names`` for ``param``, the exponent for
``pow`` and ``0.0`` otherwise. Running a program never needs more than
:data:`MAX_DEPTH` stack slots.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache
from numbers import Real

import numpy as np

MAX_LENGTH = 256
MAX_DEPTH = 32
MAX_OPS = 128
MAX_POWER = 8
MAX_PARAMS = 8
MAX_ABS_VALUE = 1e6

VARIABLES = ("z", "c", "zp", "k", "n")
FUNCTIONS = ("sin", "cos", "exp", "abs", "conj", "re", "im", "fold")

Instruction = tuple[str, float]

_NAMED: dict[str, Instruction] = {
    **{name: (name, 0.0) for name in VARIABLES},
    "i": ("i", 0.0),
    "j": ("i", 0.0),
    "pi": ("const", math.pi),
    "e": ("const", math.e),
}
_BINARY: dict[type[ast.operator], str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
}
_TOKEN = re.compile(
    r"(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<op>\*\*|[-+*/^()])",
    re.ASCII,
)


@dataclass(frozen=True, slots=True)
class Equation:
    """A parsed formula: its postfix program and its sorted slider names."""

    program: tuple[Instruction, ...]
    names: tuple[str, ...]

    def values(self, mapping: Mapping[str, float]) -> np.ndarray:
        """Slider values as float64 in ``names`` order; missing sliders are 0."""
        unknown = [key for key in mapping if key not in self.names]
        if unknown:
            listed = ", ".join(sorted(map(repr, unknown)))
            available = ", ".join(self.names) or "none"
            raise ValueError(
                f"Unknown slider(s) {listed}; this formula's sliders: {available}"
            )
        return np.array(
            [_slider_value(name, mapping.get(name, 0.0)) for name in self.names],
            dtype=np.float64,
        )


def _slider_value(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(  # noqa: TRY004 - contract: all bad input is ValueError
            f"Slider {name!r} must be a real number, got {type(value).__name__}"
        )
    # Written so NaN fails too, and huge ints are rejected before float() can overflow.
    if not abs(value) <= MAX_ABS_VALUE:
        raise ValueError(
            f"Slider {name!r} must be finite and between -{MAX_ABS_VALUE:g} and {MAX_ABS_VALUE:g}"
        )
    return float(value)


def parse_equation(source: str) -> Equation:
    """Parse ``source``, raising ``ValueError`` with a fixable message if it is invalid."""
    if not isinstance(source, str):
        raise ValueError(  # noqa: TRY004 - contract: all bad input is ValueError
            f"Formula must be text, got {type(source).__name__}"
        )
    if len(source) > MAX_LENGTH:
        raise ValueError(
            f"Formula is {len(source)} characters long; the limit is {MAX_LENGTH}"
        )
    text = " ".join(source.split())
    if not text:
        raise ValueError("Formula is empty; try 'z^2 + c'")
    return _parse(text)


@lru_cache(maxsize=128)
def _parse(text: str) -> Equation:
    python_source, names = _lex(text)
    try:
        tree = ast.parse(python_source, mode="eval")
    except (SyntaxError, RecursionError, MemoryError):
        raise ValueError(
            f"Could not read formula {text!r}; check that every operator has a value on each side"
        ) from None
    program: list[Instruction] = []
    _emit(tree.body, names, program, 1)
    return Equation(tuple(program), names)


def _lex(text: str) -> tuple[str, tuple[str, ...]]:
    """Validate tokens and return equivalent Python source plus sorted slider names."""
    parts: list[str] = []
    names: set[str] = set()
    open_parens = 0
    previous = ""
    after_value = False
    position = 0
    while position < len(text):
        if text[position] == " ":
            position += 1
            continue
        match = _TOKEN.match(text, position)
        if match is None:
            raise ValueError(_character_error(text[position], position))
        token = match.group()
        kind = match.lastgroup
        position = match.end()

        if kind == "name":
            _check_name(token)
        if previous in FUNCTIONS and token != "(":
            raise ValueError(
                f"Function {previous!r} needs parentheses, e.g. {previous}(z)"
            )
        if after_value and (kind != "op" or token == "("):
            raise ValueError(
                f"Missing operator between {previous!r} and {token!r}; write multiplication with '*', e.g. 2*z"
            )

        if token == "(":
            open_parens += 1
            if open_parens > MAX_DEPTH:
                raise ValueError(
                    f"Formula has more than {MAX_DEPTH} nested parentheses; simplify it"
                )
        elif token == ")":
            open_parens -= 1
            if open_parens < 0:
                raise ValueError("Formula has a ')' without a matching '('")
        elif kind == "name" and token not in FUNCTIONS and token not in _NAMED:
            names.add(token)

        if token == "^":
            parts.append("**")
        elif token.isdigit():
            parts.append(str(int(token)))  # Python rejects leading zeros such as 02
        else:
            parts.append(token)
        after_value = token == ")" or (kind != "op" and token not in FUNCTIONS)
        previous = token

    if previous in FUNCTIONS:
        raise ValueError(f"Function {previous!r} needs parentheses, e.g. {previous}(z)")
    if open_parens:
        raise ValueError(f"Formula is missing {open_parens} closing ')'")
    if len(names) > MAX_PARAMS:
        raise ValueError(
            f"Formula uses {len(names)} sliders ({', '.join(sorted(names))}); the limit is {MAX_PARAMS}"
        )
    return " ".join(parts), tuple(sorted(names))


def _character_error(char: str, position: int) -> str:
    message = f"Unsupported character {char!r} at position {position + 1}"
    if char == "|":
        return f"{message}; write abs(z) instead of |z|"
    if char in "[]{}":
        return f"{message}; use parentheses ( )"
    return f"{message}; use numbers, names, parentheses and + - * / ^"


def _check_name(name: str) -> None:
    if name in FUNCTIONS or name in _NAMED or (len(name) == 1 and "a" <= name <= "z"):
        return
    lower = name.lower()
    if name != lower and (len(lower) == 1 or lower in FUNCTIONS or lower in _NAMED):
        raise ValueError(f"Unknown name {name!r}; names are lowercase, use {lower!r}")
    close = get_close_matches(lower, (*FUNCTIONS, "zp", "pi"), n=1)
    hint = f"did you mean {close[0]!r}? " if close else ""
    raise ValueError(
        f"Unknown name {name!r}; {hint}Sliders are single letters a-z, products need '*', "
        f"and functions are {', '.join(FUNCTIONS)}"
    )


def _emit(
    node: ast.expr, names: tuple[str, ...], program: list[Instruction], depth: int
) -> None:
    if depth > MAX_DEPTH:
        raise ValueError(
            f"Formula chains or nests more than {MAX_DEPTH} levels of operations; simplify it"
        )

    match node:
        case ast.Constant(value=value) if type(value) in (int, float):
            if not value <= MAX_ABS_VALUE:
                raise ValueError(
                    f"Number {value:g} is too large; the limit is {MAX_ABS_VALUE:g}"
                )
            instruction = ("const", float(value))
        case ast.Name(id=name) if name in _NAMED:
            instruction = _NAMED[name]
        case ast.Name(id=name) if name in names:
            instruction = ("param", float(names.index(name)))
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            _emit(operand, names, program, depth + 1)
            instruction = ("neg", 0.0)
        case ast.UnaryOp(op=ast.UAdd()):
            raise ValueError("A leading '+' is not supported; remove it")
        case ast.BinOp(left=base, op=ast.Pow(), right=exponent):
            power = _power(exponent)
            _emit(base, names, program, depth + 1)
            instruction = ("pow", power)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            _emit(left, names, program, depth + 1)
            _emit(right, names, program, depth + 1)
            instruction = (_BINARY[type(op)], 0.0)
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if (
            name in FUNCTIONS
        ):
            if len(args) != 1:
                raise ValueError(
                    f"Function {name!r} needs exactly one value, e.g. {name}(z)"
                )
            _emit(args[0], names, program, depth + 1)
            instruction = (name, 0.0)
        case _:
            raise ValueError(
                "Unsupported syntax; use numbers, names, functions, parentheses and + - * / ^"
            )

    program.append(instruction)
    if len(program) > MAX_OPS:
        raise ValueError(f"Formula needs more than {MAX_OPS} operations; simplify it")


def _power(node: ast.expr) -> float:
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 1 <= node.value <= MAX_POWER
    ):
        return float(node.value)
    raise ValueError(
        f"Powers must be whole numbers from 1 to {MAX_POWER}, e.g. z^2; "
        "write 1/z^2 for negative powers and (z^2)^3 for stacked ones"
    )
