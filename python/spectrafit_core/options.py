"""Solver-configuration contract for [`spectrafit_core.fit`][spectrafit_core.fit]."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Final, Literal, override

import numpy as np
import pydantic
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from .exceptions import SpecificationError
from .wire import EXTENDED_INPUT_SCHEMA_VERSION, INPUT_SCHEMA_VERSION, check_schema_version

_SKIP_FRAMES: Final = (str(Path(__file__).parent), str(Path(pydantic.__file__).parent))
"""Files that are not the caller a warning points at."""

_DEFAULT_MAX_ITERATIONS: Final = 200

KEEP_MAX_ITERATIONS: Final = {"keep_max_iterations": True}
"""Validation context for options that set ``max_iterations`` on purpose, without the warning."""


class Budget(BaseModel):
    r"""What one fit may spend, over all its passes.

    A fit that reaches a limit before it converged ends with
    ``termination="budget_exhausted"`` and ``success=False`` at the best point it has. The
    limits hold for the whole call: the reweighting passes of ``"irls"``, those of
    ``objective="poisson"``, the repetitions for
    estimated noise levels and the restart of an under-resolved peak share one budget. The counts in
    a result are those of the last of these passes, with ``objective="poisson"`` those of all its passes.

    Attributes:
        max_iter (int | None): Most accepted steps, the count of
            [`FitResult.n_iter`][spectrafit_core.FitResult]. ``"lm-legacy"`` counts evaluations
            there, so for it this limits evaluations. For ``"global"`` it limits the generations of
            the search and the steps of each refinement.
        max_nfev (int | None): Most evaluations of the model over the data, the start included,
            the count of ``FitResult.n_func_evals``. Evaluations for a finite-difference
            Jacobian are not counted, there or here. ``"global"`` gives at most half of them to the search and
            the rest in equal parts to its refinements, and refuses a limit that does not
            pay for two populations. ``None`` leaves the limit at ``max_iterations`` (or
            ``max_iter`` when it is larger) times $n_\text{free} + 1$.

    Examples:
        >>> Budget(max_iter=2).max_nfev is None
        True

    """

    max_iter: int | None = Field(default=None, ge=1, lt=2**64)
    max_nfev: int | None = Field(default=None, ge=1, lt=2**64)

    model_config = ConfigDict(extra="forbid")


class FitOptions(BaseModel):
    r"""Solver configuration for [`fit`][spectrafit_core.fit].

    See ``docs/how-to/choosing-a-solver.md`` for the primary-reference
    citations and per-solver complexity analysis behind the summaries
    below; this docstring deliberately does not duplicate them.

    Attributes:
        schema_version (str): IR schema version (do not change).
        solver (str): Which solver to use.  Supported values, in canonical
            order (``lm`` (default), ``lm-legacy``, ``trf``, ``geodesic``,
            ``dogleg``, ``newton-cg``, ``irls[:huber|bisquare|cauchy]``,
            ``global``, ``varpro``, ``nnls``, ``auto``):

            ``"lm"``
                Levenberg-Marquardt (default), on the faer-native trust-region
                core (pure-Rust SIMD, no BLAS).  Regime-adaptive: normal
                equations for tall-skinny problems, SVD for many parameters.
                Fast, gradient-based; best for well-conditioned, unimodal fits.

            ``"lm-legacy"``
                The previous ``levenberg-marquardt`` (nalgebra) implementation,
                retained as a parity/regression oracle.  Slower than ``"lm"``;
                use only to cross-check results.

            ``"trf"``
                The ``"lm"`` core with bound-distance scaling: the damping
                scale of every parameter with two finite bounds is divided by
                $\sqrt{v_i}$, where $v_i \in [10^{-9}, 1]$ is the distance to
                the bound the descent direction points toward over the bound
                span (Coleman–Li), so its steps shrink near that bound.
                Parameters with one or no finite bound have $v_i = 1$; with
                only such bounds ``"trf"`` takes the same steps as ``"lm"``.
                Trial points are projected onto the bounds as in ``"lm"``; it
                is not a trust-region-reflective method.

            ``"geodesic"`` (alias ``"lm-geodesic"``)
                Levenberg-Marquardt with geodesic acceleration (Transtrum).
                Adds a second-order correction; faster on sloppy / degenerate
                surfaces typical of overlapping multi-peak spectra.

            ``"dogleg"``
                Powell's dogleg trust-region method.  Interpolates between the
                Gauss-Newton and steepest-descent steps within an explicit trust
                radius.  Robust, cheap (one Cholesky per iteration); a solid
                alternative to ``"lm"`` on mildly nonlinear fits.

            ``"newton-cg"`` (aliases ``"newton_cg"``, ``"newtoncg"``,
            ``"steihaug"``)
                Matrix-free Newton-CG (Steihaug-Toint truncated conjugate
                gradients) trust-region method.  Never forms $J^\mathsf{T}J$ —
                its per-iteration cost scales with the residual count, not the
                squared parameter count — so it is the choice for large-scale /
                many-parameter or ill-conditioned fits.

            ``"irls"`` (i.e. ``"irls:huber"``)
                Iteratively Re-weighted Least Squares with Huber weights.
                Robust against mild outliers.

            ``"irls:bisquare"``
                IRLS with Tukey bisquare weights.  Recommended for heavy
                outlier contamination (> 5–10 % of data points corrupted).

            ``"irls:cauchy"``
                IRLS with Cauchy weights.  Very heavy-tailed noise / extreme
                outliers.

            ``"global"``
                Differential Evolution + LM refinement.  Explores the full
                parameter space before refining with LM.  Use for multi-modal
                surfaces (Ackley, Rastrigin) or when initial guesses are poor.

            ``"varpro"``
                Variable Projection.  Separates linear coefficients from
                nonlinear parameters, solving them analytically at each step.
                Fastest for models where amplitudes are the only linear params.

            ``"nnls"``
                Bounded linear least squares, for a curve that is linear in every
                free parameter: weights of known curves.  Exact and independent
                of the start; with ``min=0`` it is non-negative least squares.
                Any other graph is refused.

            ``"auto"``
                Structure-based routing.  Picks ``"varpro"`` when the graph is
                separable with no tied parameters and no finite bound on a free
                parameter (heights included), or when ``ridge`` is set; otherwise uses ``"trf"``
                (the ``"lm"`` core with bound-distance scaling).  Data-dependent strategies (``"global"`` for multimodal,
                ``"irls"`` for heavy outliers) are *not* auto-selected — choose
                them explicitly when the data calls for them.

        budget (Budget | None): Limits of the whole call in steps and evaluations of the
            model, see [`Budget`][spectrafit_core.Budget]. ``None`` (default) sets none beside
            ``max_iterations``. With a budget, ``"varpro"`` without bounds uses the solver it
            has for bounds, since the other one cannot be limited; the result can differ in
            the last digits.
        max_iterations (int): Solver patience (default 200). Deprecated: a value other than the
            default gives a ``DeprecationWarning``; set ``budget`` instead. It is a factor and
            limits evaluations, not iterations. The
            function-evaluation budget is ``max_iterations × (n_free + 1)``;
            the LM family stops with a ``max_iterations`` termination when it
            is exhausted. ``"irls"`` gives this budget to each of its
            reweighting passes (up to 100, and one that may confirm the last), and
            ``objective="poisson"`` to each of its passes (up to 200).
            A fit that estimates a noise level per dataset is repeated until the
            levels settle. Each repetition gets at most this budget, and all of them together
            20 times the budget of ``max(max_iterations, 200)``, where evaluations of
            the Jacobian count too. ``"varpro"`` without bounds has a fixed limit
            of its own per repetition, whatever ``max_iterations`` says, and all
            repetitions together get 20 times that. ``"global"`` gives that to every fit that refines a
            candidate, and a multi-start fit to every start.
            Must be ``>= 1`` — ``max_iterations=0`` would
            silently produce a no-op fit.
        tolerance (float): Convergence tolerance of the deterministic
            solvers (default 1e-12), used for all three stopping tests of the
            Levenberg-Marquardt and trust-region drivers: the relative cost
            decrease (``ftol``), the relative step (``xtol``) and the
            first-order test (``gtol``), which is the MINPACK cosine
            $\max_i |v_i (J^\top r)_i| / (\lVert J_i \rVert \, \lVert r \rVert)$
            between the residual vector and each Jacobian column ($v$ the
            bound scaling). The cosine has no units, so the same tolerance
            gives the same fit whatever the units of the data.  Smaller
            values produce tighter convergence at the cost of more
            iterations.  Set to ``0.0`` to use the built-in default (the
            lower bound is inclusive zero for exactly this reason).
            ``"lm-legacy"`` passes it to MINPACK ``lmder1`` semantics
            (``ftol = xtol = tolerance``, ``gtol = 0``).  The
            differential-evolution stall test of ``"global"`` reads the
            default 1e-12 as $10^{-8}$ (its threshold under the former
            default), uses any other positive value as given, and keeps its
            own $10^{-7}$ for ``0.0``. The request carries no "unset" state
            for this field, so an explicit ``tolerance=1e-12`` also gives the
            stall test $10^{-8}$; pass e.g. ``0.99e-12`` for a tighter stall.
        delta0 (float | None): Initial trust-region radius $\Delta$ for
            ``"dogleg"`` and ``"newton-cg"``.  ``None`` (default) keeps the
            library default (problem-derived from the initial scaled-gradient
            norm). Set explicitly for research / debugging on ill-conditioned
            problems. Must be strictly positive — a radius of zero blocks all
            trust-region progress. Plumbs through
            ``crates/spectrafit-types::FitOptionsSpec`` to
            ``dispatch.rs::TrustRegionConfig``. Read only on the ``"dogleg"``
            / ``"newton-cg"`` dispatch arm; setting it alongside any other
            ``solver`` (including ``"trf"``) is silently ignored rather than
            raising an error.
        max_delta (float | None): Hard upper bound on the trust-region radius
            for ``"dogleg"`` and ``"newton-cg"``.  ``None`` keeps the library
            default (1e3). Lower values cap step size for noisy / sloppy
            surfaces. Must be strictly positive, for the same reason as
            ``delta0``. Read only on the ``"dogleg"`` / ``"newton-cg"``
            dispatch arm; setting it alongside any other ``solver``
            (including ``"trf"``) is silently ignored rather than raising an
            error.
        eta (float | None): Step-acceptance threshold for ``"dogleg"`` and
            ``"newton-cg"`` — accept the trial step when $\rho > \eta$.
            ``None`` keeps the library default (1e-4).  Lower values accept
            smaller improvements (faster but less robust); higher values
            reject borderline steps. A probability-like ratio, so it is
            bounded to $[0, 0.25)$: the trust-region driver only shrinks
            $\Delta$ when $\rho < 0.25$, so an ``eta >= 0.25`` would open a
            band in which a step is rejected without shrinking the radius,
            and the solver could spin to ``max_nfev`` instead of failing
            cleanly — enforced on the Rust side by a
            ``debug_assert!(eta < 0.25)`` in the trust-region driver. Read
            only on the ``"dogleg"`` / ``"newton-cg"`` dispatch arm; setting
            it alongside any other ``solver`` (including ``"trf"``) is
            silently ignored rather than raising an error.
        jacobian (str): Jacobian source for the Levenberg-Marquardt family
            (``"analytic"`` (default) or ``"finite_difference"``).
            ``"analytic"`` uses each kernel's own Jacobian and the exact chain
            rule through ties.
            ``"finite_difference"`` replaces it, for every kernel, with the
            forward difference of the weighted residual vector $r$,
            $J_{ik} \approx (r_i(\theta + h_k e_k) - r_i(\theta)) / h_k$ with
            $h_k = \sqrt{\epsilon}\,L_k$ (one residual evaluation per free parameter). $L_k$ is the
            length over which the curve changes with the parameter: the width for a position or
            a width, the parameter's own size for a rate or an exponent, and at least the
            range of the data for a height or another parameter the curve is linear in. A step
            whose effect is lost in rounding is taken once more, longer. It exists to measure
            how much of the solver's speed comes from the analytic Jacobians
            (benchmark backend ``spectrafit_fd``). Honoured by ``"lm"``,
            ``"lm-legacy"``, ``"trf"``, ``"geodesic"``, ``"dogleg"``,
            ``"newton-cg"``, ``"irls"`` and the LM refinement of ``"global"``;
            ``"varpro"`` rejects it, and ``"auto"`` does not route to VarPro
            when it is set.
        seed (int | None): Seed of the random-number generator of the
            stochastic solver ``"global"`` (``0 <= seed < 2**64``). ``None``
            (default) draws a seed from operating-system entropy, so two
            unseeded fits differ; the result's ``rng`` record holds the seed
            with ``seed_drawn=True``, and passing that seed here replays the
            fit bit for bit. Ignored by the deterministic solvers.
        noise_scale (str): What a fit of several datasets without ``sigma``
            assumes about their noise. ``"common"`` (default): one noise level
            for all of them, estimated from all residuals; choose it when they share
            a unit and an accuracy. ``"per_dataset"``: one for each, estimated
            from its own residuals, and the fit weights each dataset by it. The result
            then does not depend on the units of any dataset. It has no effect on a single
            dataset or when every dataset carries ``sigma``. When only some carry it,
            each of the others has its own noise level whatever this option says.
        ridge (float | None): Weight $\lambda > 0$ of a penalty on the parameters that
            ``"varpro"`` solves for linearly, heights and backgrounds alike: the fit minimises
            $\chi^2 + \lambda \sum_j c_j^2$. ``None`` (default) adds nothing. It
            tames heights that the data hardly tell apart, such as the spectra of species with almost
            the same lifetime, and it pulls every one of them towards zero. The result therefore names it in
            ``FitResult.regularisation`` and has no standard errors and no covariance. $\lambda$
            is in the units of $\chi^2$ per squared height, so it depends on ``sigma`` and on the
            units of the data. ``"auto"`` takes ``"varpro"`` with it, and every other solver
            refuses it. At most $10^{300}$.
        return_leverage (bool): Give the leverage of every point in ``FitResult.leverage``. Off by
            default, and refused together with ``ridge``.
        return_jacobian (bool): Give the weighted Jacobian at the solution in ``FitResult.jacobian``. Off by
            default. More than $2^{24}$ bytes, 8 for each point and free parameter, raise
            [`PayloadTooLargeError`][spectrafit_core.PayloadTooLargeError] before the fit. The text
            the result comes in is about 2.5 times as large. In a batch or multi-start fit the limit holds for each fit.
        jacobian_mode (str): How much of the Jacobian the fit holds at a time. ``"dense"`` (default): all of it, a
            number of 8 bytes for each point and free parameter. ``"chunked"``: the rows of 4096 points per
            thread. The solver then needs memory for the points and not for points times
            parameters. Take it with [`fit_fast`][spectrafit_core.fit_fast]: the result of
            [`fit`][spectrafit_core.fit] lists the residuals and the curve of every node at all points, which
            can need as much memory as was saved. The result is bit for bit the same on any number of threads,
            and that of ``"dense"`` up to rounding where the data determine the parameters.
            It takes up to 40 free parameters and nodes that belong to all datasets. A graph with a node of one
            dataset raises [`SpecError`][spectrafit_core.SpecError] of the kind ``chunked_unsupported_scoped``, more
            free parameters ``chunked_unsupported_svd``. ``"block_arrow"``: for a joint fit of several datasets in
            which each free parameter belongs to a node of one dataset or to a node of all. It forms the rows of a
            dataset with the columns that act on it, and a step eliminates the parameters of one dataset
            after the other, so thousands of them are possible. Any other graph, one with ties or shared parameters
            included, raises the kind ``block_arrow_unsupported``. Both are for ``"lm"``, ``"trf"`` and ``"auto"``,
            which then takes ``"trf"``. Whatever needs all rows at once is refused as
            ``unsupported_by_solver``: the other solvers, ``jacobian="finite_difference"``,
            ``objective="poisson"``, ``return_leverage``, ``return_jacobian``, ``ridge``, correlated noise, a noise
            level estimated for each dataset, operators, relations and ``kinetic_ode``.
        objective (str): What the fit minimises. ``"least_squares"`` (default): the sum of the squared
            residuals, over ``sigma`` where it is given. ``"poisson"``: the deviance of counts $y_i$ around the
            curve $m_i$, $2 \sum_i (m_i - y_i + y_i \ln(y_i/m_i))$, whose minimum is the curve of the largest
            Poisson likelihood. Take it for raw counts: least squares with $\sigma_i = \sqrt{y_i}$ gives
            bins that happen to be low too much weight, and an area comes out too small, by a quarter at 5 counts
            and still by some percent at 20. Every ``y`` the fit uses has to be a whole number of at least 0, not scaled
            and without a background subtracted; ``sigma``, ``noise_scale="per_dataset"`` and ``ridge`` are
            refused beside it. For ``"lm"``, ``"lm-legacy"``, ``"trf"``, ``"geodesic"``, ``"dogleg"``,
            ``"newton-cg"`` and ``"auto"``, which then takes ``"trf"``; the others refuse it. The curve must not
            fall below 0, so give a background ``min=0``. The result says ``noise_model="poisson"``, which
            tells what its statistics mean.
        de_update (str): When a better trial of the search of ``"global"`` replaces its candidate. ``"immediate"``
            (default): at once, one candidate after the other. ``"generational"``: after the generation. All
            its trials are then made from the population before it and evaluated in parallel on ``threads``, which
            pays when one evaluation of the model takes long. Each is bitwise the same with any
            number of threads, but the two take different ways for one seed, and the generational one can need
            more generations. ``FitResult.global_algorithm`` names the one that ran. Every other solver,
            ``"auto"`` included, refuses the option.
        de_init (list[list[float]] | None): The first population of the search of ``"global"``, in place of a random
            one: an array of at least 4 rows with one value for every free parameter, in the order of
            ``FitResult.covariance_param_order`` (``free_order`` of [`describe`][spectrafit_core.describe] tells it before a
            fit). The rows are used as they are, so each value lies within the bounds of its parameter.
            About 15 rows per parameter are the size of a random population. The search makes new points
            from differences between rows only, so rows that are all alike lead nowhere. The start values of the graph
            are refined besides, as one more candidate.
            Refused for a graph with relations and by every other solver.
        de_refine_top_k (int | None): List up to this many distinct minima of the search of ``"global"`` in
            ``FitResult.minima``, at least 1. They come from the refinements: those of 12 candidates, or of as many
            as this number if it is larger, and that of the start values. Up to 12 the fit itself is the same as without the option.
            Fewer are listed when the refinements ended in fewer. ``None`` (default) lists none.
            Every other solver refuses it.

    """

    schema_version: str = INPUT_SCHEMA_VERSION
    solver: str = "lm"
    budget: Budget | None = None
    max_iterations: int = Field(default=_DEFAULT_MAX_ITERATIONS, ge=1)
    tolerance: float = Field(default=1e-12, ge=0.0)
    delta0: float | None = Field(default=None, gt=0.0)
    max_delta: float | None = Field(default=None, gt=0.0)
    eta: float | None = Field(default=None, ge=0.0, lt=0.25)
    jacobian: Literal["analytic", "finite_difference"] = "analytic"
    seed: int | None = Field(default=None, ge=0, lt=2**64)
    noise_scale: Literal["common", "per_dataset"] = "common"
    ridge: float | None = Field(default=None, gt=0.0, le=1e300, allow_inf_nan=False)
    return_leverage: bool = False
    return_jacobian: bool = False
    jacobian_mode: Literal["dense", "chunked", "block_arrow"] = "dense"
    objective: Literal["least_squares", "poisson"] = "least_squares"
    de_update: Literal["immediate", "generational"] = "immediate"
    de_init: list[list[FiniteFloat]] | None = None
    de_refine_top_k: int | None = Field(default=None, ge=1, lt=2**64)

    model_config = ConfigDict(extra="forbid")

    @field_validator("schema_version")
    @classmethod
    def _schema_version_supported(cls, value: str) -> str:
        return check_schema_version(value, "options")

    @field_validator("de_init", mode="before")
    @classmethod
    def _rows_of_an_array(cls, value: object) -> object:
        return value.tolist() if isinstance(value, np.ndarray) else value

    @model_validator(mode="before")
    @classmethod
    def _max_iterations_is_deprecated(cls, data: object, info: ValidationInfo) -> object:
        """Warn about ``max_iterations``, unless it is the default or the context keeps it."""
        given = data.get("max_iterations") if isinstance(data, dict) else None
        if given in (None, _DEFAULT_MAX_ITERATIONS) or info.context == KEEP_MAX_ITERATIONS:
            return data
        warnings.warn(
            "FitOptions.max_iterations is deprecated: it limits evaluations, not iterations. Use "
            "budget=Budget(max_iter=...) or budget=Budget(max_nfev=...).",
            DeprecationWarning,
            skip_file_prefixes=_SKIP_FRAMES,
        )
        return data

    @override
    def __eq__(self, other: object) -> bool:
        """Compare all fields, the ``schema_version`` as the one that the JSON has.

        Options with a newer field are written with a higher version than they hold, so options read back from
        their JSON are equal to those that wrote it.
        """
        if not isinstance(other, FitOptions):
            return NotImplemented
        mine, theirs = (
            options.model_copy(update={"schema_version": options._written_version()})
            for options in (self, other)
        )
        return super(FitOptions, mine).__eq__(theirs)

    def _written_version(self) -> str:
        """The ``schema_version`` in the JSON: a newer field needs the one that introduced it."""
        newer = any(value is not None for value in self._newer().values())
        return EXTENDED_INPUT_SCHEMA_VERSION if newer else self.schema_version

    def _newer(self) -> dict[str, object]:
        """The fields the first version did not have, ``None`` where one is not used."""
        return {
            "budget": self.budget,
            "ridge": self.ridge,
            "return_leverage": self.return_leverage or None,
            "return_jacobian": self.return_jacobian or None,
            "jacobian_mode": None if self.jacobian_mode == "dense" else self.jacobian_mode,
            "objective": None if self.objective == "least_squares" else self.objective,
            "de_update": None if self.de_update == "immediate" else self.de_update,
            "de_init": self.de_init,
            "de_refine_top_k": self.de_refine_top_k,
        }

    @model_serializer(mode="wrap")
    def _written(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Options that use none of the newer fields are written as before these existed."""
        written: dict[str, object] = handler(self)
        for name in (name for name, value in self._newer().items() if value is None):
            written.pop(name, None)
        if "schema_version" in written:
            written["schema_version"] = self._written_version()
        return written


def _as_options(options: FitOptions | None) -> FitOptions:
    """``options`` validated, the defaults for ``None``.

    Raises:
        SpecificationError: If ``options`` is an array or a list of values, as in ``fit(graph, x, y)``.
    """
    if hasattr(options, "__array__") or (options and isinstance(options, (list, tuple))):
        msg = (
            "options must be a FitOptions, got an array or a list of values; give the data of a spectrum as "
            "one argument, MeasurementData(x=..., y=...)"
        )
        raise SpecificationError(msg, kind="invalid_option")
    return FitOptions.model_validate(options or FitOptions())
