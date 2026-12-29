"""Every function in ``_core.pyi`` states the type of each parameter and of its result.

A parameter without an annotation, or one typed ``Any``, is accepted by every type checker and hides
a wrong call. ``mypy.stubtest`` compares the stub with the built module; this test holds the stub to
a strictness that stubtest does not check.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_STUB = Path(__file__).resolve().parents[2] / "python" / "spectrafit_core" / "_core.pyi"
_FUNCTIONS = ast.FunctionDef | ast.AsyncFunctionDef


def _problems(source: str) -> list[str]:
    """Return every use of ``Any`` and every missing annotation in a stub."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        match node:
            case (
                ast.Name(id="Any")
                | ast.Attribute(attr="Any")
                | ast.alias(name="Any")
                | ast.Constant(value="Any")
            ):
                found.append(f"line {node.lineno}: Any")
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                args = node.args
                named = [*args.posonlyargs, *args.args, *args.kwonlyargs]
                named += [arg for arg in (args.vararg, args.kwarg) if arg is not None]
                found += [
                    f"{node.name}: parameter {arg.arg} is not annotated"
                    for arg in named
                    if arg.annotation is None and arg.arg not in {"self", "cls"}
                ]
                if node.returns is None:
                    found.append(f"{node.name}: the return is not annotated")
            case _:
                pass
    return found


def test_the_stub_is_fully_typed() -> None:
    source = _STUB.read_text(encoding="utf-8")
    functions = [n for n in ast.walk(ast.parse(source)) if isinstance(n, _FUNCTIONS)]
    assert len(functions) >= 16
    assert _problems(source) == []


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        (
            "def capabilities() -> str:",
            "def capabilities():",
            "capabilities: the return is not annotated",
        ),
        (
            "def canonicalize(graph_json: str)",
            "def canonicalize(graph_json)",
            "canonicalize: parameter graph_json is not annotated",
        ),
        ("threads: int | None", "threads: Any", ": Any"),
        ("threads: int | None", "threads: typing.Any", ": Any"),
        ("import numpy as np\n", "import numpy as np\nfrom typing import Any\n", ": Any"),
    ],
)
def test_a_planted_gap_is_found(old: str, new: str, problem: str) -> None:
    source = _STUB.read_text(encoding="utf-8")
    assert old in source
    found = _problems(source.replace(old, new, 1))
    assert len(found) == 1
    assert found[0].endswith(problem)


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("def f(a: str) -> str: ...", None),
        ("def f(a: str): ...", "f: the return is not annotated"),
        ("def f(a) -> str: ...", "f: parameter a is not annotated"),
        ("def f(a: str, *, b=None) -> str: ...", "f: parameter b is not annotated"),
        ("def f(*a) -> str: ...", "f: parameter a is not annotated"),
        ("from typing import Any", "line 1: Any"),
        ("def f(a: typing.Any) -> str: ...", "line 1: Any"),
        ('def f(a: "Any") -> str: ...', "line 1: Any"),
    ],
)
def test_the_check_finds_each_kind_of_gap(source: str, problem: str | None) -> None:
    assert _problems(source) == ([] if problem is None else [problem])
