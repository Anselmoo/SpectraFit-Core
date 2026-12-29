"""The ``_core.pyi`` stub matches the compiled ``_core`` extension.

``stubtest`` makes the full comparison (``test_core_stubtest.py``). This one needs only
``ast`` and ``inspect`` and names the function that differs: the stub's top-level functions are the extension's public
callables, and each stub signature has the extension's parameter names, order, kinds
and defaults. PyO3 sets ``__text_signature__``, which ``inspect.signature`` reads.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable
from pathlib import Path

import pytest
from spectrafit_core import _core

_STUB = Path(__file__).resolve().parents[3] / "python" / "spectrafit_core" / "_core.pyi"


def _stub_functions() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(_STUB.read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _stub_parameters(fn: ast.FunctionDef) -> list[tuple[str, str, bool]]:
    """``(name, kind, has_default)`` per parameter, in declaration order."""
    args = fn.args
    positional = [*args.posonlyargs, *args.args]
    n_default = len(args.defaults)
    out = [
        (a.arg, "POSITIONAL_OR_KEYWORD", i >= len(positional) - n_default)
        for i, a in enumerate(positional)
    ]
    out += [
        (a.arg, "KEYWORD_ONLY", d is not None)
        for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)
    ]
    return out


def _runtime_parameters(fn: Callable[..., object]) -> list[tuple[str, str, bool]]:
    return [
        (p.name, p.kind.name, p.default is not inspect.Parameter.empty)
        for p in inspect.signature(fn).parameters.values()
    ]


def _public_callables() -> set[str]:
    return {n for n in dir(_core) if not n.startswith("_") and callable(getattr(_core, n))}


def test_stub_functions_equal_the_extension_callables() -> None:
    """No function exists on only one side."""
    assert set(_stub_functions()) == _public_callables()


@pytest.mark.parametrize("name", sorted(_public_callables()))
def test_stub_signature_matches_runtime(name: str) -> None:
    """Parameter names, kinds and default presence agree."""
    stub = _stub_functions()[name]
    assert _stub_parameters(stub) == _runtime_parameters(getattr(_core, name))


def test_kernel_jacobian_stub_types() -> None:
    """The stub types the new function as the contract states."""
    fn = _stub_functions()["kernel_jacobian"]
    annotations = {a.arg: ast.unparse(a.annotation) for a in fn.args.args if a.annotation}
    assert annotations == {
        "kind": "str",
        "params_json": "str",
        "x": "NDArray[np.float64]",
    }
    assert fn.returns is not None
    assert ast.unparse(fn.returns) == "tuple[str, NDArray[np.float64]]"
