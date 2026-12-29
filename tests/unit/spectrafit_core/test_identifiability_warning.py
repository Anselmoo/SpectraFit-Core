"""The two identifiability warnings through the Python boundary.

``parameter_unidentified`` names parameters the data do not determine at
working precision, also when a covariance was computed: a column of the
weighted Jacobian is zero, the column-equilibrated Jacobian has a direction
whose singular value is at most 2**10 * p times machine epsilon times the
largest one, or a finite standard error exceeds the parameter's magnitude
(the largest of its value, its start and its scale) by the factor 2**26.
``covariance_ill_conditioned`` names parameters whose covariance fails for a
numerical reason (a non-finite Jacobian, a ``numerical_error`` stop). A
result never carries both.

Seven results of the request corpus, where they stop short of a minimum, have an
equilibrated condition number of 4.5e7 to 6.8e8 (mpmath): nearly collinear,
but far below the rank cut 1/(2**10 * p * eps) (7e11 for six parameters,
1.5e12 for three). Their standard errors, equal to the mpmath covariance at
their end points to about kappa * eps, are below the 2**26 size rule, so they
carry neither warning, and the errors (up to 1.5e6) are withheld. Six of the seven
fit a line and two exponentials. From their start, rounding decides whether the fit
reaches the minimum or runs out of iterations in a flat valley beside it: a start
moved by a few units in the last place changes the end. In both cases the two curves
differ by 2 % of the noise. The data of the corpus are synthetic: curves on an even
axis with normal noise of 0.02 or 0.01.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import FitResult, ResultWarning, _core

_CORPUS = json.loads((Path(__file__).parent / "fixtures" / "near_singular_corpus.json").read_text())
_KINDS = ("parameter_unidentified", "covariance_ill_conditioned")


def _options(solver: str) -> str:
    return json.dumps({"solver": solver, "max_iterations": 200, "tolerance": 1e-10})


def _named(result: FitResult, kind: str) -> list[list[str]]:
    """The keys each warning of ``kind`` names, in order."""
    out: list[list[str]] = []
    for w in result.warnings:
        if w.kind == kind:
            keys = w.message.split(": ", 1)[1].split(";", 1)[0]
            out.append(keys.split(", "))
    return out


def _assert_disjoint(result: FitResult) -> None:
    unidentified = {k for keys in _named(result, _KINDS[0]) for k in keys}
    ill = {k for keys in _named(result, _KINDS[1]) for k in keys}
    assert not unidentified & ill, result.warnings
    assert not (unidentified and ill), result.warnings


def _box(graph: dict[str, object], kind: str) -> dict[str, object]:
    """``kind`` "amp0": amplitudes bounded below by 0; "box": every free parameter in a wide box."""
    g = json.loads(json.dumps(graph))
    for node in g["nodes"]:
        for name, p in node["parameters"].items():
            if not p.get("vary", True):
                continue
            if kind == "amp0" and ("amplitude" in name or "height" in name):
                p["min"] = 0.0
            if kind == "box":
                w = 10.0 * max(abs(p["value"]), 1.0)
                p["min"] = p["value"] - w
                p["max"] = p["value"] + w
    return g


# Variant "box_start": the "box" bounds, with the values replaced by the best
# candidate the global search ranks first in that box (seed 42). LM from there
# ends on a noise spike of width 0.009 on the 0.04 grid, the marginal case. The
# global fit itself refines several candidates and ends on a lower spike (see
# the test of the "box" variant below).
_BOX_STARTS: dict[str, dict[str, float]] = {
    "tiny_lm": {"amplitude": -0.9053332328290444, "center": 10.0, "sigma": -0.5822168488450299},
}


def _corpus_fit(name: str, variant: str) -> FitResult:
    r = _CORPUS[name]
    x = np.array([float.fromhex(v) for v in r["x"]])
    y = np.array([float.fromhex(v) for v in r["y"]])
    s = None if r["sigma"] is None else np.array([float.fromhex(v) for v in r["sigma"]])
    graph = r["graph"]
    options = dict(r["options"])
    mask = None
    if variant == "allfalse":
        mask = np.zeros(y.size, bool)
    elif variant == "box_start":
        graph = json.loads(json.dumps(_box(graph, "box")))
        for node in graph["nodes"]:
            for key, value in _BOX_STARTS[name].items():
                node["parameters"][key]["value"] = value
    elif variant != "none":
        options["solver"] = "global"
        options["seed"] = 42
        if variant != "unb":
            graph = _box(graph, variant)
    raw = _core.fit_arrays(
        json.dumps(graph),
        x,
        y,
        s,
        r["sizes"],
        1,
        json.dumps(options),
        mask=mask,
    )
    return FitResult.model_validate_json(raw)


@pytest.mark.parametrize(
    ("name", "variant", "minimum"),
    [
        ("nopeak_lin_exp_lm", "none", 0.195095976),
        ("nopeak_lin_exp_lm", "allfalse", 0.195095976),
        ("nopeak_lin_exp_lm_sigma", "none", 487.73994),
        ("nopeak_lin_exp_lm_sigma", "allfalse", 487.73994),
        ("nopeak_lin_exp_lm_sigma", "unb", 487.73994),
        ("nopeak_lin_exp_lm_sigma", "amp0", 487.73994),
        ("tiny_lm", "box_start", None),
    ],
)
def test_nearly_collinear_corpus_results_are_not_called_unidentified(
    name: str,
    variant: str,
    minimum: float | None,
) -> None:
    r"""One warning, ``parameter_poorly_determined``, and standard errors only at a minimum.

    ``minimum`` is the lowest $\chi^2$ of the problem, found with ``scipy`` over the two rates.
    Whether a fit reaches it is left open: rounding decides. Without a value the fit
    ends on a noise spike, never at a minimum.
    """
    result = _corpus_fit(name, variant)
    assert result.stationarity is not None
    at_minimum = result.stationarity.stationary
    assert result.success is at_minimum
    assert (result.covariance is not None) is at_minimum
    assert all((p.stderr is not None) is at_minimum for p in result.parameters.values())
    if minimum is None:
        assert not at_minimum
    else:
        assert result.chi2 == pytest.approx(minimum, rel=1e-8 if at_minimum else 2e-4)
    assert [w.kind for w in result.warnings] == ["parameter_poorly_determined"]
    assert _named(result, "parameter_unidentified") == [], result.warnings
    assert _named(result, "covariance_ill_conditioned") == [], result.warnings


def test_global_in_the_box_ends_at_the_fit_from_the_start() -> None:
    """In the box no candidate of the global search converges on ``tiny_lm``.

    They end on a noise spike at chi2 0.0424, where the Gauss-Newton step still predicts a
    decrease. The fit from the start values reaches a stationary point below that.
    """
    result = _corpus_fit("tiny_lm", "box")
    assert result.success, result.message
    assert result.chi2 < 0.0383
    assert result.stationarity is not None
    assert result.stationarity.stationary


def _xas(scale: float, sigma: bool) -> tuple[str, np.ndarray, np.ndarray, np.ndarray | None]:
    """Two Gaussians on a line on x near 7100 eV, scaled by ``scale``, and a start 3 % off."""
    x = np.linspace(7080.0, 7180.0, 501)

    def graph(f: float, dc: float) -> str:
        def par(v: float) -> dict[str, float | bool | None]:
            return {"value": v, "vary": True, "min": None, "max": None}

        def gauss(i: str, a: float, c: float, s: float) -> dict[str, object]:
            p = {"amplitude": par(a * f * scale), "center": par(c + dc), "sigma": par(s * f)}
            return {"id": i, "model_type": "gaussian", "parameters": p}

        line = {"slope": par(0.001 * f * scale), "intercept": par(-6.9 * f * scale)}
        nodes = [
            gauss("g1", 1.0, 7112.0, 0.6),
            gauss("g2", 0.5, 7114.5, 0.8),
            {"id": "bg", "model_type": "linear", "parameters": line},
        ]
        return json.dumps({"schema_version": "0.1", "expr_edges": [], "nodes": nodes})

    truth = graph(1.0, 0.0)
    flat = {
        f"{n['id']}.{k}": p["value"]
        for n in json.loads(truth)["nodes"]
        for k, p in n["parameters"].items()
    }
    data = json.dumps({"x": [[float(v)] for v in x], "y": [0.0] * x.size})
    clean = np.array(json.loads(_core.evaluate(truth, json.dumps(flat), data)))
    sd = 0.02 * scale
    y = clean + sd * np.random.default_rng(101).standard_normal(x.size)
    s = np.full(x.size, sd) if sigma else None
    return graph(1.03, 0.3), x, y, s


@pytest.mark.parametrize("scale", [1e154, 1e-155])
def test_data_near_the_limits_of_double_precision_keep_their_stderrs(scale: float) -> None:
    graph, x, y, _ = _xas(scale, sigma=False)
    raw = _core.fit_arrays(graph, x, y, None, [x.size], 1, _options("lm"))
    # Read the result off the wire: at this scale the gradient-norm history
    # can hold a non-finite entry, which ``FitResult`` does not load.
    wire = json.loads(raw)
    warnings = [ResultWarning.model_validate(w) for w in wire.get("warnings", [])]
    assert [w for w in warnings if w.kind in _KINDS] == [], warnings
    stderr = {k: p["stderr"] for k, p in wire["parameters"].items() if p["vary"]}
    assert all(v is not None and np.isfinite(v) for v in stderr.values()), stderr


@pytest.mark.parametrize("sigma", [True, False])
def test_a_well_conditioned_xas_fit_does_not_warn(sigma: bool) -> None:
    graph, x, y, s = _xas(1.0, sigma=sigma)
    for solver in ("lm", "trf", "varpro"):
        raw = _core.fit_arrays(graph, x, y, s, [x.size], 1, _options(solver))
        result = FitResult.model_validate_json(raw)
        assert result.success, (solver, result.message)
        assert [w for w in result.warnings if w.kind in _KINDS] == [], (solver, result.warnings)


def test_a_numerical_error_stop_is_ill_conditioned_only() -> None:
    x = np.linspace(-1.0, 5.0, 121)
    bad = x + 0.12 <= 0.0
    y = np.where(bad, 0.0, 2.0 * np.abs(x + 0.1) ** (-1 / 1.5))
    y = y + 0.3 * np.exp(-((x - 3.0) ** 2) / (2 * 0.4**2)) + 5.0

    def par(v: float) -> dict[str, float | bool | None]:
        return {"value": v, "vary": True, "min": None, "max": None}

    graph = {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "p",
                "model_type": "power_law_offset",
                "parameters": {"amplitude": par(1.8), "offset": par(0.12), "shape": par(1.4)},
            },
            {
                "id": "g",
                "model_type": "gaussian",
                "parameters": {"amplitude": par(0.2), "center": par(3.0), "sigma": par(0.5)},
            },
        ],
    }
    raw = _core.fit_arrays(json.dumps(graph), x, y, None, [x.size], 1, _options("lm"))
    result = FitResult.model_validate_json(raw)
    assert result.termination == "numerical_error"
    assert _named(result, "parameter_unidentified") == [], result.warnings
    assert len(_named(result, "covariance_ill_conditioned")) == 1, result.warnings


def test_the_mirror_loads_both_kinds_and_nothing_else() -> None:
    for kind in _KINDS:
        assert ResultWarning(kind=kind, message="g.amplitude").kind == kind
        loaded = ResultWarning.model_validate_json(json.dumps({"kind": kind, "message": "m"}))
        assert loaded.kind == kind
    with pytest.raises(ValidationError):
        ResultWarning.model_validate({"kind": "covariance_singular", "message": ""})
    with pytest.raises(ValidationError):
        ResultWarning.model_validate(
            {"kind": "covariance_ill_conditioned", "message": "", "keys": []},
        )
