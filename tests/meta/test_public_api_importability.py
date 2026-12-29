"""Gate: every spectrafit_core.__all__ symbol is importable and present in dir().

Catches renames, deletions, or forward-reference errors in the public API before
a user encounters them at runtime.
"""

from __future__ import annotations

import importlib

import pytest


def _get_module():
    return importlib.import_module("spectrafit_core")


_MODULE = _get_module()
_ALL: list[str] = list(_MODULE.__all__)


@pytest.mark.parametrize("name", _ALL)
def test_all_symbol_is_reachable_via_getattr(name: str) -> None:
    """Every __all__ entry must be retrievable via getattr without raising."""
    obj = getattr(_MODULE, name)
    assert obj is not None


def test_all_symbols_subset_of_dir() -> None:
    """set(__all__) must be a subset of set(dir(spectrafit_core))."""
    missing = set(_ALL) - set(dir(_MODULE))
    assert not missing, f"__all__ names absent from dir(): {sorted(missing)}"


def test_all_has_expected_count() -> None:
    """__all__ must list exactly 40 symbols — catches accidental growth or deletion.

    Was 17 until the exception taxonomy landed (080112a), which added
    ``SpectraFitError`` and ``SpecificationError`` to the public surface without
    updating this count. That is exactly the growth this test exists to catch —
    it did its job; the number simply was not moved with the change.

    Was 19 until ``MeasurementInput`` — the declared parameter type of every
    public entrypoint (``fit``, ``fit_fast``, ``evaluate``,
    ``evaluate_components``, ``FitGraph.eval``) — was exported so a
    caller can type-annotate against it.

    Was 20 until ``__version__`` was exported so a caller can query the
    running version for reproducibility.

    Was 21 until ``DerivedQuantity`` (the type of ``FitResult.derived``) was
    exported so a caller can type-annotate against it.

    Was 22 until ``Stationarity`` (the type of ``FitResult.stationarity``) was
    exported for the same reason.

    Was 23 until ``RngRecord`` (the type of ``FitResult.rng``) was exported
    for the same reason.

    Was 24 until ``ResultWarning`` (the item type of ``FitResult.warnings``)
    was exported for the same reason.

    Was 25 until the engine raised typed exceptions: ``SpecError``,
    ``ParseError``, ``EngineError`` and ``InternalError`` were exported
    (``SpecificationError`` is kept as the same class as ``SpecError``).

    Was 29 until ``Budget`` (the type of ``FitOptions.budget``) was exported.

    Was 30 until ``describe`` and its models ``FitDescription`` and
    ``RequestProblem`` were added.

    Was 33 until ``ReferenceTable``, the curve of a ``reference`` node, and
    ``OutOfTableError`` were added.

    Was 35 until ``Operator`` (the item type of ``FitGraph.operators``) and
    ``OperatorRun`` (that of ``FitResult.operators``) were added.

    Was 37 until ``Regularisation`` (the type of ``FitResult.regularisation``) was exported.

    Was 38 until ``OdeSolve`` (the item type of ``FitResult.ode_solves``) was exported.

    Was 39 until ``WireEnvelope`` (a stored payload with the hash of its schema) was added.

    Was 40 until ``PayloadTooLargeError`` was added.

    Was 41 until ``bands`` and its model ``Bands`` were added.

    Was 43 until ``Relation`` (the item type of ``FitGraph.relations``) and ``RelationResult``
    (that of ``FitResult.relations``) were added.

    Was 45 until ``SearchMinimum`` (the item type of ``FitResult.minima``) was added.

    Was 46 until ``BandedNoise`` (the type of ``MeasurementData.noise``) was added.

    Was 47 until ``IterationRecord`` (the item type of ``FitResult.iterations``) was added.
    """
    assert len(_ALL) == 48, f"Expected 48 symbols in __all__, got {len(_ALL)}: {sorted(_ALL)}"
