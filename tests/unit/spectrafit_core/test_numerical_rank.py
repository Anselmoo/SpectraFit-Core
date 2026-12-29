"""``numerical_rank``: how many free parameters the data determine."""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    ResultWarning,
    fit,
)

_X = np.linspace(-5.0, 5.0, 101)
_Y = 3.0 * np.exp(-0.5 * _X**2) + 0.5 + 0.01 * np.random.default_rng(7).standard_normal(_X.size)
_DATA = MeasurementData(x=_X.tolist(), y=_Y.tolist(), sigma=[0.01] * _X.size)
_NOTE = "; rank_deficient (numerical rank 2 of 3 free parameters)"


def _peak(node: str, amplitude: Parameter, center: float = 0.0) -> ModelNodeSpec:
    fixed = {
        "center": Parameter(value=center, vary=False),
        "sigma": Parameter(value=1.0, vary=False),
    }
    return ModelNodeSpec(
        id=node,
        model_type="gaussian",
        parameters={"amplitude": amplitude} | fixed,
    )


def _fit(
    second_center: float,
    solver: str = "lm",
    second: Parameter | None = None,
    **options: str,
) -> FitResult:
    """Two amplitudes and a constant; at ``second_center`` 0 the peaks are the same."""
    peaks = [
        _peak("a", Parameter(value=1.0)),
        _peak("b", second or Parameter(value=1.0), second_center),
    ]
    level = ModelNodeSpec(id="k", model_type="constant", parameters={"c": Parameter(value=0.0)})
    return fit(FitGraph(nodes=[*peaks, level]), _DATA, FitOptions(solver=solver, **options))


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro"])
def test_two_equal_columns_of_three_give_rank_two(solver: str) -> None:
    result = _fit(0.0, solver)
    assert result.numerical_rank == 2
    assert result.message.endswith(_NOTE)
    assert result.success is True, "the curve is at its minimum"
    assert [result.parameters[k].stderr is None for k in ("a.amplitude", "b.amplitude")] == [
        True,
    ] * 2
    assert result.parameters["k.c"].stderr is not None
    assert "parameter_unidentified" in {w.kind for w in result.warnings}


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "irls"])
def test_full_rank_is_the_number_of_free_parameters(solver: str) -> None:
    result = _fit(2.0, solver)
    assert result.numerical_rank == 3
    assert "rank_deficient" not in result.message


def test_the_rank_drops_at_the_stated_limit() -> None:
    r"""Equal peaks a small shift $d$ apart.

    To first order in $d$ the columns, each of unit length and with the part along the
    other ones left in, differ by $d\\,\\|g'\\|/\\|g\\| = d/\\sqrt 2$. The smallest
    singular value of the three is $d/2$ and the largest is that of the matrix with two
    equal columns, $\\sqrt{(3 + \\sqrt{1 + 8 c^2})/2}$ for the cosine $c$ between a peak
    and the constant.
    """
    peak, level = np.exp(-0.5 * _X**2), np.ones_like(_X)
    cosine = peak @ level / np.sqrt((peak @ peak) * (level @ level))
    largest = np.sqrt((3.0 + np.sqrt(1.0 + 8.0 * cosine**2)) / 2.0)
    limit = 2.0 * 2.0**10 * 3 * np.finfo(float).eps * largest
    assert _fit(0.9 * limit).numerical_rank == 2
    assert _fit(1.1 * limit).numerical_rank == 3


def test_a_parameter_on_a_bound_counts_as_determined() -> None:
    result = _fit(0.0, second=Parameter(value=0.4, min=0.0, max=0.5))
    assert result.parameters["b.amplitude"].at_bound == "upper"
    assert result.numerical_rank == 3
    held_result = _fit(2.0, second=Parameter(value=1.0, min=0.7, max=2.0))
    assert held_result.parameters["b.amplitude"].at_bound == "lower"
    assert held_result.numerical_rank == 3


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "irls"])
def test_explain_names_a_lower_rank(solver: str) -> None:
    result = _fit(0.0, solver)
    assert result.condition_number is None
    said = "Covariance is ill-conditioned — parameters poorly identified (numerical rank 2 of 3)."
    assert said in result.explain()
    assert "conditioned" not in _fit(2.0, "varpro").explain(), "full rank, no condition number"


def test_the_rank_goes_before_the_condition_number_in_explain() -> None:
    r"""A finite $\kappa(J)$ of the unweighted Jacobian does not hide a lower rank."""
    result = _fit(2.0).model_copy(update={"numerical_rank": 2, "condition_number": 4.0})
    assert "poorly identified (numerical rank 2 of 3, κ(J) = 2)." in result.explain()
    assert "well-conditioned" not in result.explain()


@pytest.mark.parametrize(
    ("kind", "named"),
    [
        ("parameter_unidentified", True),
        ("parameter_poorly_determined", True),
        ("covariance_ill_conditioned", False),
        ("parameter_at_bound", False),
    ],
)
def test_explain_names_the_parameters_of_a_warning_at_full_rank(kind: str, named: bool) -> None:
    """A peak that has run away: full rank, and no condition number."""
    fields = {"kind": kind, "message": "text", "parameters": ("a.amplitude", "k.c")}
    warning = ResultWarning.model_validate(fields)
    update = {"condition_number": None, "warnings": [warning]}
    said = _fit(2.0).model_copy(update=update).explain()
    assert ("the data determine a.amplitude, k.c poorly or not at all." in said) is named


def test_a_stored_result_without_the_field_is_read() -> None:
    result = _fit(2.0)
    stored = result.model_dump(exclude={"numerical_rank"})
    assert FitResult.model_validate(stored).numerical_rank is None
    assert FitResult.model_validate_json(result.model_dump_json()).numerical_rank == 3


def test_no_free_parameter_has_no_rank() -> None:
    graph = FitGraph(nodes=[_peak("a", Parameter(value=1.0, vary=False))])
    assert fit(graph, _DATA).numerical_rank is None
