"""spectrafit backend — the subject under test (the Rust kernel via spectrafit_core).

Times the solve via ``fit_fast`` (compact path) so per-point array serialization
never inflates the timing, and surfaces the real per-iteration convergence history
the faer drivers now record. Model dispatch goes through the shared registry
(:mod:`oracles.models`) — no per-backend model map.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, override

import numpy as np

from oracles.backends._base import Backend, BackendOutcome
from oracles.backends._tolerance import StopTolerances
from oracles.cases import BenchCase
from oracles.exceptions import BackendError
from oracles.models import get_model

if TYPE_CHECKING:
    from spectrafit_core import FitResult

_KAPPA_CAP = 1e16

GLOBAL_SEED = 42
"""Seed of every ``"global"`` case: fixed, so benchmark runs repeat and stay
comparable with earlier runs (42 was the engine's implicit seed before an unseeded
global fit drew its seed from entropy)."""


def _jacobian_kappa(condition_number: float | None) -> float | None:
    r"""Convert Rust's $\kappa(J^T J)$ to $\kappa(J)$ for the benchmark axis.

    The Rust kernel records the *Gram* condition number $\kappa(J^T J) = \kappa(J)^2$.
    scipy's ``np.linalg.cond(jac)`` returns $\kappa(J)$ directly, so to put both
    backends on the same axis we take the square root here.

    Returns ``None`` for ``None``, negative, non-finite, or imaginary inputs.
    The result is capped at ``_KAPPA_CAP`` (1e16, mirroring
    ``oracles.backends._scipy_ls._KAPPA_CAP`` so both backends share the same
    axis ceiling) to protect downstream aggregations from ``inf`` contamination.
    """
    if condition_number is None:
        return None
    if not math.isfinite(condition_number) or condition_number < 0.0:
        return None
    kappa = math.sqrt(condition_number)
    return min(kappa, _KAPPA_CAP)


def _kappa_of_fit(result: FitResult, solver: str) -> float | None:
    r"""$\kappa(J)$ of a fit, ``_KAPPA_CAP`` where it is beyond working precision.

    The engine reports no condition number when the smallest singular value of $J$ cannot
    be told from zero. That is the worst conditioning there is and not a missing value, so
    it is reported as the cap, as scipy's $\kappa(J)$ is for such a Jacobian. ``None``
    stays for a Jacobian that is not finite, and for a ``"varpro"`` fit of full rank
    (``"auto"`` can be one), which computes no condition number.
    """
    if result.condition_number is not None or result.numerical_rank is None:
        return _jacobian_kappa(result.condition_number)
    deficient = result.numerical_rank < len(result.covariance_param_order or [])
    return _KAPPA_CAP if deficient or solver not in {"varpro", "auto"} else None


def _param(value: float, name: str) -> Any:
    """Build a spectrafit Parameter with name-appropriate bounds."""
    from spectrafit_core import Parameter

    match name:
        case "sigma" | "gamma":
            return Parameter(value=value, min=1e-6)
        case "fraction":
            return Parameter(value=value, min=0.0, max=1.0)
        case _:
            return Parameter(value=value)


class SpectraFitBackend(Backend):
    """Fit a case with the spectrafit Rust kernel.

    ``jacobian="finite_difference"`` is the Jacobian-ablation variant
    ``spectrafit_fd``: the same solver, options and timing path, with every
    kernel's analytic Jacobian replaced by the forward difference of the residual
    vector (``FitOptions.jacobian``). Comparing it with ``spectrafit`` and the
    comparators splits the measured speed-up into the share of the analytic
    Jacobians and the share of everything else. It is opt-in (see
    :func:`oracles.backends.get_backends`), so default runs are unchanged.
    """

    name = "spectrafit"

    def __init__(
        self,
        jacobian: Literal["analytic", "finite_difference"] = "analytic",
        tolerances: StopTolerances | None = None,
    ) -> None:
        """Choose the Jacobian mode and keep the library defaults (``None``) or a common stopping setting.

        Raises:
            BackendError: ``tolerances`` has unequal ftol/xtol/gtol; spectrafit-core
                sets all three tests from the one ``FitOptions.tolerance``.
        """
        self._jacobian: Literal["analytic", "finite_difference"] = jacobian
        match jacobian:
            case "analytic":
                self.name = "spectrafit"
            case "finite_difference":
                self.name = "spectrafit_fd"
        if tolerances is not None and len({tolerances.ftol, tolerances.xtol, tolerances.gtol}) > 1:
            msg = (
                "spectrafit-core sets ftol = xtol = gtol from one tolerance "
                f"(FitOptions.tolerance); got {tolerances}"
            )
            raise BackendError(msg)
        self.tolerances = tolerances

    @override
    def build(self, case: BenchCase) -> Any:
        """Build (FitGraph, MeasurementData, FitOptions) from the case guess."""
        from spectrafit_core import (
            ExprEdge,
            FitGraph,
            FitOptions,
            MeasurementData,
            ModelNodeSpec,
            ModelType,
            Parameter,
        )
        from spectrafit_core.options import KEEP_MAX_ITERATIONS

        # Fixed param names per node index: {"p0": ["center"]} → {0: ["center"]}
        fixed_by_node: dict[str, list[str]] = case.spec.fixed_params

        nodes = []
        for i, comp in enumerate(case.comp_guess):
            pm = get_model(comp.model)
            mt = getattr(ModelType, pm.spectrafit_type)
            cp = comp.to_params()
            fixed_names = fixed_by_node.get(f"p{i}", [])
            parameters: dict[str, Any] = {}
            for n in pm.param_names:
                val = float(cp[n])
                if n in fixed_names:
                    parameters[n] = Parameter(value=val, vary=False)
                else:
                    parameters[n] = _param(val, n)
            nodes.append(
                ModelNodeSpec(
                    id=f"p{i}",
                    model_type=mt,
                    parameters=parameters,
                ),
            )

        # Materialise expr_edges from the case spec into typed ExprEdge objects.
        expr_edges = [
            ExprEdge(
                target_node=e["target_node"],
                target_param=e["target_param"],
                expression=e["expression"],
            )
            for e in case.spec.expr_edges
        ]

        graph = FitGraph(nodes=nodes, expr_edges=expr_edges)
        data = MeasurementData(x=case.x.tolist(), y=case.y.tolist())
        match case.solver_hint:
            case "global":
                max_iter = 500
            case _:
                max_iter = 2000
        settings: dict[str, Any] = {"solver": case.solver_hint, "max_iterations": max_iter}
        if case.solver_hint == "global":
            settings["seed"] = GLOBAL_SEED
        if self._jacobian != "analytic":
            settings["jacobian"] = self._jacobian
        if self.tolerances is not None:
            settings["tolerance"] = self.tolerances.ftol
        options = FitOptions.model_validate(settings, context=KEEP_MAX_ITERATIONS)
        return graph, data, options

    @override
    def run(self, model: Any, case: BenchCase) -> Any:
        """Run the timed solve via ``fit_fast`` (compact, returns best_fit array)."""
        from spectrafit_core import fit_fast

        graph, data, options = model
        return fit_fast(graph, data, options)

    @override
    def extract(self, raw: Any, case: BenchCase) -> BackendOutcome:
        """Map (FitResult, best_fit) to a normalized outcome."""
        result, best_fit = raw
        # result.dof = n_data - n_free_params (from Rust); clamp to $\ge$ 1.
        fit_dof = max(int(result.dof), 1)
        return BackendOutcome(
            backend=self.name,
            success=bool(result.success),
            r2=float(result.r_squared),
            chi2=float(result.chi2),
            reduced_chi2=float(result.reduced_chi2),
            aic=float(result.aic),
            bic=float(result.bic),
            n_iter=int(result.n_iter),
            params={k: v.value for k, v in result.parameters.items()},
            param_stderr={k: v.stderr for k, v in result.parameters.items()},
            best_fit=np.asarray(best_fit, dtype=float),
            cost_history=list(result.cost_history),
            gradient_norm_history=list(result.gradient_norm_history),
            history_source="real" if result.cost_history else "reconstructed",
            params_history=[list(theta) for theta in result.params_history],
            params_param_order=list(result.covariance_param_order or []),
            # Rust emits $\kappa(J^T J) = \kappa(J)^2$; take sqrt to match scipy's $\kappa(J)$ axis.
            jacobian_condition_number=_kappa_of_fit(result, case.solver_hint),
            fit_dof=fit_dof,
        )
