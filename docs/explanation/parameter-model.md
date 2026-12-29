---
icon: lucide/sliders
description: The Parameter model's fields (value, min/max, vary, expr, scale), the three binding kinds they compile to, and how bounds are enforced (projected onto the box by the faer LM family, reflected by lm-legacy, dogleg and newton-cg).
tags:
  - Models
  - Solvers
---

# Parameter Model

```python
class Parameter(BaseModel):
    value: float                # initial value
    min: float = -inf
    max: float = inf
    vary: bool = True           # False → fixed constant; ignored when expr is set
    expr: str | None = None     # constraint expression; evaluated every solver iteration
    scale: float | None = None  # solver step-size hint; None → 1.0 (identity, no-op)
```

`name` is the dict key in `ModelNodeSpec.parameters` — not duplicated as a field.

!!! note "`vary` is ignored when `expr` is set"

    `vary` is **ignored** whenever `expr` is set — the engine always derives the
    value from the expression and excludes the parameter from the free set
    regardless of `vary`'s value. There is no validator requiring `vary=True`
    when `expr` is set; `vary` simply has no effect in that case.

Three binding kinds resolved at compile time (`free_mask = vary AND expr is
None`, `spectrafit-graph::compiler`):

| Kind    | vary  | expr | Behaviour                                    |
|---------|-------|------|-----------------------------------------------|
| Free    | True  | None | Element of the optimisation vector           |
| Fixed   | False | None | Constant; never updated                      |
| Expr    | any   | set  | Derived from expression every iteration (Rust `TiedPlan`) — `vary` is ignored |

!!! note "Bounds are projected or reflected, depending on the solver"

    How the bounds (min, max) of a free parameter are enforced depends on the solver. The faer
    Levenberg–Marquardt family (`lm`, `trf`, `geodesic`, `auto` when it does not
    route to VarPro, and the LM refinement inside `global` and `irls`) projects
    every trial point onto the box: a step that overshoots a bound is clamped onto
    it. A parameter on a bound whose descent direction points out of the box is
    then held there by the active-set step, which solves the damped step for the
    other parameters (module doc of
    `crates/spectrafit-levenberg-marquardt/src/driver.rs`). `varpro` on a graph
    with a finite bound does the same for the shape parameters, on the same
    driver, and solves the linear coefficients (amplitudes, background
    coefficients) by bounded-variable least squares, which puts a coefficient
    exactly on its bound when the bound binds
    (`crates/spectrafit-varpro/src/projected.rs`). `lm-legacy`, `dogleg`
    and `newton-cg` instead reflect an overshooting step back into range
    (`p < lo` → `2*lo - p`, and symmetrically at `hi`), with an extreme overshoot
    parked at the violated bound instead of reflecting past the opposite one. The
    reflection runs in `LmProblem::apply_free_params`
    (`crates/spectrafit-solver/src/lm_problem.rs`), called from both solver
    front-ends' `set_params`, not inside `residuals()`; on the faer LM path the
    point already lies in the box, so it changes nothing there.
    Every one of these solvers starts from the start projected onto the box:
    a `value` outside `[min, max]` is clamped onto the violated bound before the
    first evaluation, as `lmfit` does with an out-of-range value (`scipy`'s
    `least_squares` refuses such a start instead). `varpro` projects its shape
    parameters the same way; its linear coefficients have no start. `init_fit`
    is the model at the start as given.
    `scale` is applied as an internal change-of-variables preconditioning: the
    solver works on `theta' = theta / scale` (`LmProblem::scales`,
    `apply_free_params`/`scale_columns_rowmajor` in
    `crates/spectrafit-solver/src/lm_problem.rs`), not forwarded to any external
    `x_scale` field — the `levenberg-marquardt` crate this workspace vendors has
    no such field.

## A width that comes back negative

A peak such as `gaussian` or `lorentzian` depends on the square of `sigma`, so $-\sigma$ gives the same curve as
$\sigma$. Without a bound a fit can end at a negative width, also from a positive start, with `success=True` and no warning.
Area, FWHM and the standard errors are right, and the absolute value is the width. Give the width `sigma_min=0`, or a small positive
number, to rule it out. This does not hold for every function: `fano`, `true_voigt`, `doniach_sunjic` and others give a different curve at $-\sigma$ or $-\gamma$.

## A parameter that ends on a bound

A free parameter whose fitted value lies on `min` or `max` (within $10^{-12}$
relative, at least $10^{-12}$ absolute) is reported with
`ParameterResult.at_bound` (`"lower"` or `"upper"`), `stderr=None` and
`stderr_reason="at_bound"`, and the result carries a `parameter_at_bound`
warning naming it. The bound is binding: the fit is the best one inside the
box, and the sampling distribution of that parameter is cut off at the bound,
so no symmetric standard error describes it. The other standard errors, the
covariance and the derived quantities are computed with that parameter held
at its bound, which is their uncertainty conditional on the bound: the rows
and columns of the held parameter in `covariance` are zero, and a derived
quantity that depends on it has `stderr=None` with `stderr_reason="at_bound"`.
`dof`, AIC and BIC still count it as free, so they do not depend on whether a
particular noise realisation ends on the bound.

With an active bound, `dogleg`, `newton-cg` and `lm-legacy` usually end with `success=False` and
[no standard errors](#no-standard-errors-away-from-a-minimum), whether or not they report the
parameter as `at_bound`. They can succeed, with standard errors for the parameters off the bound, when the
fit starts at the minimum; `dogleg` and `newton-cg` can also succeed when the parameter on the bound is
the only free one. Use `lm` or `trf` when a bound may be active.

### Bounds of a tied parameter

A fit moves the free parameters only, and keeps only them within their bounds. A tied parameter takes the value
of its expression. If that lies outside the `min` or `max` of the tied parameter where the fit ends, the fit raises `SpecError` with
kind `unsupported_by_solver`, naming the parameter, its value and the bound; `node` and `param` of the error name it too. Put the
bound on the parameter that the tie refers to, or free this parameter and tie another one. This holds for every solver, joint fits, batches and
multi-start fits. In `GlobalFitGraph.fit_all_slices` it holds for the fit of each stage, and one refusal ends the whole call. Only the end counts: the start and the steps on the way may lie outside. A fit that fails for
another reason keeps its result, and its `message` contains `tied_outside_limits (...)`. A profile interval is refused when one of its fits ends outside.

### Bounds of the search box

Only the bounds of the request count. `global` searches inside
a box derived from the data on every side the request leaves unbounded (the
observed x-range for a centre, for example). A refinement that reaches an edge of this box goes on beyond it, within
the bounds of the request, so the result can lie outside the box. The box is internal: the result
reports the request's `min` and `max`, and a parameter that ends on an edge of
the box is not `at_bound` and is not held: the covariance and the standard
errors are those of the full fit, as for any other solver on the same point.
They exist only where the fit determines every free parameter; a collapsed
peak (amplitude 0), whose centre and width the data no longer fix, leaves no
covariance.

## No standard errors away from a minimum

Standard errors and the covariance describe the neighbourhood of a minimum. When
`result.stationarity.stationary` is `False`, the fit did not end at one: every `stderr` and
`covariance` are `None`, and `stderr_reason` says why:

| Parameter or quantity | `stderr_reason` |
|---|---|
| free | `"not_stationary"` |
| free, on a bound | `"at_bound"` |
| free, held by a relation | `"relation_active"` |
| fixed | `None` |
| tied | `"tied_source_without_stderr"`, or another `tied_*` reason as in any fit, such as `"tied_no_free_dependency"` if its tie depends on no free parameter |
| derived quantity | `"fit_failed"` |

`success` is then `False` too, also where `message` names the test on which the solver stopped, such as
`converged_ftol`: the solver made no more progress, but the end point is no minimum. Values, statistics and warnings
stay, so the warnings below still name the parameters the data do not determine. `result.explain()` says it in a
sentence and names the first of these parameters:

> No standard errors: the fit did not end at a minimum, so they would describe a point that is none; the values are kept.

If the check could not be computed, for example after an overflow, or a parameter ended outside its bounds,
`stationarity.gn_decrease_rel` is `None`. The reason is the same, and the sentence says that the end point could not be
shown to be a minimum.

`"not_stationary"` stands only for this rule. A free parameter can lack a standard error at a stationary point too, for
example since the data do not determine it. Its `stderr_reason` is then `None`, and a `parameter_unidentified` or
`covariance_ill_conditioned` warning names it. A fit with a `ridge` has no standard errors either; `regularisation`
is then set.

A fit can end away from a minimum, for example, when

- two identical peaks start from the same values: the solver moves them together and can stop where they
  coincide, although two different peaks would fit better. Start them apart, or remove one. Such a
  fit can also end at a stationary point with `success=True`. It then usually has no standard errors, for another
  reason: [the data do not determine the parameters](#a-parameter-the-data-do-not-determine);
- `budget` or `max_iterations` stops the fit on the way. If you stop early on purpose, fit again from
  the returned values to get standard errors. A fit stopped by its budget at a stationary point
  keeps them, although its `success` is `False`.

## A parameter the data do not determine

A free parameter that is not on a bound can still be left undetermined by the
data: the amplitude of a peak collapses to 0, so its centre and width no
longer change the model; a peak sits outside the measured range, so only its
far tail reaches the data; a pseudo-Voigt `fraction` sits where the model is
clipped; two components have the same shape and position, so only their sum
is fixed. The result then carries a `parameter_unidentified` warning naming
the parameters involved, on every solver.

The covariance, the standard errors and this test come from one
decomposition: each column of the weighted Jacobian $J_w$ is scaled to unit
length, so the units of the parameters do not matter, and the scaled matrix
$A$ is factored by a thin SVD, $A = U S V^\top$. The covariance is never
inverted from the Gram matrix $J^\top J$, which squares the condition number
and loses about twice as many digits. A parameter is named when

- its Jacobian column is exactly zero;
- it has a share above rounding level ($2^{-42} \approx 2.3\times10^{-13}$ for
  an analytic Jacobian, with ties or without, $2^{-26}$ for a forced
  finite-difference one) in a null direction, one
  whose singular value is at most $2^{10}\,k\,\varepsilon\,s_{\max}$ ($k$
  parameters), the level to which the SVD resolves a singular value (for a
  finite-difference Jacobian, whose own error is about $\sqrt{\varepsilon}$,
  a squared singular value at most $k\,\varepsilon\,s_{\max}^2$). A nearly
  collinear pair above that level, such as raw polynomial terms on an offset
  axis or two peaks a hair apart, keeps its standard errors, however large (for two close peaks they can also be
  far too small, see [Limitations](../limitations.md#standard-errors));
  the next rule decides whether they are named;
- or its standard error, though finite, exceeds $2^{26} = 1/\sqrt{\varepsilon}$
  times the largest of the magnitudes of its value, its start and its
  `scale` (1 when unset): the data do not fix even its order of magnitude,
  as for a peak whose tail barely reaches the data.

In the first two cases the parameter has no standard error, and its row and
column of the covariance are `null`. The covariance is still reported, on the
identifiable subspace: the pseudo-inverse with the null directions dropped,
which for a parameter with no share in them is its variance up to rounding
(without $\sigma$, the residual variance is divided by $n$ minus the rank).
An `irls` fit without $\sigma$ and with one noise level reports Huber's covariance of an M-estimator,
$K^2 s^2 \,[\sum\psi(u_i)^2/(n-h-r)] / [\sum\psi'(u_i)/n]^2 \,(J^\top J)^{-1}$,
with the robust scale $s$, $u_i = r_i/s$, $h$ parameters held on a bound and
the numerical rank $r$; when every residual lies where $\psi(u) = u$ it is the
covariance of `lm`. When the fit is exact, in the sense of the exact-fit property
of robust regression (Rousseeuw and Leroy 1987: more than half of the points lie
on the model), its robust scale vanishes. Either of two tests detects it, and
neither an offset nor a common factor of the data changes them:

- the MAD scale is at most $10^{-12}\,(\max y - \min y)$, so it vanishes against
  the spread of the data (background-free counts, noise-free data);
- the MAD scale is at most $10^{-6}$ times the root mean square of the final
  residuals, $\sqrt{\operatorname{mean} r_i^2}$, so it vanishes against the
  residuals themselves (low-count spectra with a free background, where the fit
  pulls the background to 0 and the scale stops just above the floor of the
  first test). Exactly fitted data, all residuals 0, count as exact.

The value $10^{-6}$ is measured, not derived. On 27 000 robust fits of low-count
Poisson spectra with more than half of the channels at 0 (a Gaussian of 3 to 50
counts on a background of 0 to 0.2 counts per channel, free or bounded, Huber,
bisquare and Cauchy) the ratio was at most $2.6\times10^{-7}$ at backgrounds up to
0.05 counts per channel. With 45 % gross outliers at $\pm10^4$ noise SD it was at
least $2.9\times10^{-4}$, with 30 % one-sided outliers at least
$2.3\times10^{-2}$, and with Gaussian noise alone it is about 1. Then no
covariance and no standard error is reported, and the fit warns
`covariance_ill_conditioned` with an exact-fit message.

Known limit: `irls` with the Huber weight at about 0.2 background counts per
channel. The fit pulls the background toward 0 by about half per reweighting
pass, and some fits stop before it has vanished. 10 of the 27 000 low-count fits
(all Huber at 0.2 counts per channel) end with a ratio between $10^{-6}$ and
$10^{-4}$ and are released with standard errors far below the true spread.
So the live peak next to a dead one keeps its standard errors. Near the rank
tolerance, when a kept and a null singular value lie within a few per cent of
each other, rounding can mix them and withhold a parameter that is not
coupled; its standard error would have at most three correct digits there. The
`null` entries make `np.asarray(result.covariance)` an object array; use
`np.asarray(result.covariance, dtype=float)`. In the third case the
standard error is reported, huge. The warning names exactly the parameters of
the three cases. A nearly collinear basis that the SVD still resolves, such
as raw monomials $x, x^2, x^3$ on $x \approx 7100$ eV over 100 eV
(equilibrated condition number about $2\times10^8$), keeps every standard
error; its coefficients are strongly correlated, and a centred axis or
orthogonal polynomials remove that. In every
case the fitted values of the named parameters are one point of a set of
fits equally good at that precision, so `success=True` does not make them
estimates; remove the undetermined component, fix or bound its parameters, or
start it where the data constrain it.

The scaling and the SVD cannot overflow or underflow, so data of order
$10^{154}$ or $10^{-155}$, with or without $\sigma$, keep their standard
errors. A warning of the other kind, `covariance_ill_conditioned`, says the
covariance cannot be computed for a numerical reason: the Jacobian at the
solution is not finite, the solver stopped with `numerical_error` (it then
names every free parameter, because the end point is not a fit), or, without
$\sigma$, the $\chi^2$ that scales the covariance overflows. A start where
the model is defined, or rescaled data, usually resolves it. A result carries at most one
of the two kinds.

A peak far outside the data can leave derivatives so small that its columns of the Jacobian are nearly dead without
being zero. In a joint fit such a peak still widens the standard errors of the parameters it is coupled to, in one
measured case by about 1.3 %. That is the correct error of the joint fit, not a rounding effect, so the columns are not dropped.
To get the errors without the far peak, remove it from the model or fix its parameters.

### The numerical rank

`FitResult.numerical_rank` is the number of columns of $A$ less its null directions: how many of the free
parameters, or combinations of them, the data determine. It equals the number of free parameters when nothing is
left open. Below it the message of the result ends with the key `rank_deficient`, for example
`converged_ftol; rank_deficient (numerical rank 2 of 3 free parameters)`, whatever `success` is: the curve can be
at its best although the parameters are not fixed. A parameter that ends on a bound counts as determined, by its
bound, so the rank of a fit with parameters on a bound still reaches the number of free parameters.

Two equal columns among three give the rank 2. A parameter named only by the last rule above, for its large
standard error, does not lower the rank.

## A parameter the data determine poorly

Between a parameter the data do not determine at all and one with a useful error lies
one whose standard error is finite but larger than the parameter itself is big: the centre
of a faint extra peak that is open by four peak widths, or the height of a peak whose
tail barely reaches the data. The result then carries a
`parameter_poorly_determined` warning, on every solver. The standard error stays
reported (except [away from a minimum](#no-standard-errors-away-from-a-minimum)), `success` does not depend on the warning, and the message gives for each
parameter the ratio of its standard error to its size and, when the result has a covariance, the
parameter it is most correlated with if that correlation is at least 0.9.

The size is not the value. A centre at 0, or a background of 0, has a standard error above its value
however precisely it is known. It is

- for a position, a width, a shape, a rate or an exponent: the length over which
  the curve changes with it, at the solution. That is the width of the peak for its position,
  and the value itself for a width or a rate; the skewness of `skewed_gaussian` and a
  mixing `fraction` have the length 1;
- for a parameter the curve is linear in: the range of $y$ over the change of the
  curve per unit of the parameter. A height or an offset is measured against the
  range of $y$, a slope against the range of $y$ over the range of $x$, and the curvature
  `c2` of `polynomial2` against the range of $y$ over the square of the range of $x$. Where
  `amplitude` is not the height of the feature (`fano`, `breit_wigner`, `exp_gaussian`,
  `harmonic_ir`), the height per unit of it is taken into account.

The ranges are those of the points the fit used: masked points do not count, and a node
with a `dataset_index` is measured against its own dataset. A node that sees several
datasets takes the largest of the sizes they give. A parameter without a positive finite
size, such as a height on data that are constant, is not judged. A tied parameter
is not judged either, since its source is. A parameter another warning names is not named again.

What to keep in mind:

- The threshold, a standard error of one size, is a convention and not a rate of
  false alarms.
- A small peak next to a large one is measured against the range of all data, so an
  uncertain height can pass without a warning. Its position usually does not.
- The intercept of a line is its value at $x = 0$. On an axis around 7100 that is far from the
  data, its standard error is large, and the warning names it although the line is
  well known where the data are. Use `polynomial2` with `x0` in the middle of the axis, or
  shift the axis.
- A width that vanishes, such as the Gaussian width of a Voigt profile that is purely
  Lorentzian, is measured against its own small value, and the warning names it.
- Without $\sigma$ the standard errors grow with the misfit, and the warning with them. In
  a curved valley of $\chi^2$ the linear standard error itself can mislead.

## Standard errors that rest on an uncertain noise level

A fit that [estimates a noise level per dataset](solver-selection.md#a-noise-level-per-dataset)
warns `noise_scale_uncertain` when a dataset has fewer than 10 spare points, or when the `sigma` given
for the others are far too small for the misfit. The standard errors stay reported but are
probably too small. The warning names the parameters that act on those datasets.

With `irls` the misfit is judged by the robust scale of the residuals over `sigma`, not by `reduced_chi2`, which outliers raise
although the `sigma` are right.

## The parameters a warning names

Every entry of `FitResult.warnings` has a field `parameters` with the parameters it is
about, as keys of `FitResult.parameters`, so there is no need to read them from the text:

```python
for warning in result.warnings:
    for key in warning.parameters:
        print(warning.kind, key, result.parameters[key].stderr)
```

It is empty for `dof_clamped`, which is about the whole fit.

## Quantities you ask for

Besides height, area and FWHM of the peaks a graph can ask for its own quantities:

```python
graph = FitGraph(
    nodes=[a, b],
    derived={"ratio": "a.amplitude / b.amplitude", "percent": "100 * ratio / (1 + ratio)"},
)
result = fit(graph, data)
result.derived["percent"].value, result.derived["percent"].stderr
```

The expressions have the [grammar of ties](../reference/models/index.md), and a name on its own refers to another
quantity. They have no part in the fit. Each is calculated once from the fitted parameters, with the standard error
$\sqrt{g^\top C g}$ of the delta method: $C$ is the full covariance, correlations included, and $g$ the exact
gradient over the free parameters, taken through ties and through other quantities. This is a linear estimate; it
misleads where the expression is strongly curved within the errors, such as a ratio whose denominator is not clearly
different from 0. `stderr` is `None` with a `stderr_reason` under the same rules as for the built-in quantities, for
example `at_bound` when a free parameter it depends on ends on a bound. A quantity without a finite value at the
fitted parameters has no entry in `result.derived`.

An unknown name and quantities that refer to each other in a circle are refused when the graph is built
(`unknown_derived_name` and `derived_cycle` from the engine). A graph with quantities is written with
`schema_version` 0.2; one without is written as before.

## Limits on the gap or the ratio of two parameters

Two equal peaks have no names of their own: a fit, or a sampler, can give either centre to either peak. An order
settles it, and a ratio can hold a doublet near its expected intensities:

```python
from spectrafit_core import FitGraph, Relation

graph = FitGraph(
    nodes=[a, b],
    relations=[
        Relation.ordered("a.center", "b.center"),
        Relation.ratio("b.amplitude", "a.amplitude", 0.4, 0.6),
    ],
)
result = fit(graph, data)
result.relations[0].value, result.relations[0].stderr, result.relations[0].active
```

`Relation.ordered(lower, upper, gap)` asks for a distance of at least `gap`. A fixed gap or ratio is a tie, not a relation.

**How it is kept.** A solver fits a hidden variable, the gap or the ratio, in place of one of the two parameters, and the limits are
the bounds of that variable. So every step keeps them, not only the last one. When the replaced parameter
has a bound of its own on the side that the relation leaves open, as two centres in one window do, the variable is the share of
the way from the limit to that bound. Between the limits this changes neither the best fit nor its covariance.

**What a result says.** Everything speaks of your parameters: `parameters`, `covariance`, `params_history`, `derived`, `bands`,
`describe` and the warnings. The hidden variables show in two places only, `condition_number` and
`gradient_norm_history`, which describe the work of the solver.

**A relation on its limit** has `active` set to `"lower"` or `"upper"` and no `stderr`, and the result has the warning
`relation_active`. The fit is then a minimum within the limits, a local one like that of every fit, and all standard errors are conditional on the limit: both
parameters keep one, and that of `b = 0.6 a` is 0.6 times that of `a`. `bands` refuses such a result, since its band would be
too narrow. A ratio calculated from the two reported values can miss the limit by the last digit. As with a parameter on a bound, the
`leverage` of all points still adds up to the number of all free parameters.

**Where several limits meet**, for example both centres at the end of their window, the hidden variable alone cannot show a way out. The
end point is therefore tested again in your parameters. If a step within all limits lowers $\chi^2$, the fit starts again from
there, and `n_iter`, `n_func_evals` and the histories are those of the last run. If that does not help, or the budget is used up, the
result has `success=False` and a message that begins with `not_stationary_within_relations`.

**Bounds hold too**, those of both parameters. Where they cannot, the graph is refused, and the message names the bound to leave
out. This is the case when the limit of the relation and the own bound of a parameter take turns in being the tighter one. Three common
inputs are refused for that reason or a similar one:

- a gap with both `min` and `max` between two centres in one window: give the window to one of them only, or leave out the `max` of the gap;
- a ratio range that contains 1 for two heights with the same `max`: leave out the `max` of one height;
- a ratio of two heights with `max=0`: a ratio needs a parameter with a `min` of at least 0.

A relation to
a parameter with `vary=False` is a bound of the other one; a parameter that ends there has
`stderr_reason="relation_active"`.

**Starts.** If the starts of ordered parameters are the wrong way round, they are sorted. Any other start outside
the limits is moved to the nearest one. Start ordered centres apart: two peaks of equal width that start at the same place pull in the same
way, and the fit can stop where both coincide, or almost, although a better one exists. `relation_active` or `success=False` is then the sign to look for. `init_fit` is the curve at the start as given.

**Refused before any curve is calculated** are an unknown parameter (`unknown_relation_parameter`), an order that contradicts itself
(`relation_cycle`) and everything else that cannot be kept (`invalid_relation`): two relations that connect the same
parameters twice, a ratio with a negative limit, limits without a value between them, and a tie between the parameters.
`solver="varpro"` and `"nnls"` refuse every graph with relations (`unsupported_by_solver`), and `"auto"` takes `trf`. As with a
[bound](#a-parameter-that-ends-on-a-bound), `dogleg`, `newton-cg` and `lm-legacy` usually end with `success=False` when a relation is on
its limit; use `lm` or `trf`. A graph with relations is written with `schema_version` 0.2.

For a sampler of your own, `relation.holds(values)` is the prior and `relation.value(values)` the gap or ratio.

## See also

- **Related examples**: [`fixed_params.md`](../tutorials/gallery/fixed_params.md)
  (holding a parameter with `vary=False`),
  [`shared_params.md`](../tutorials/gallery/shared_params.md) (binding one
  parameter to another with `expr`),
  [`bounded_fitting.md`](../tutorials/gallery/bounded_fitting.md) (`min`/`max`
  in use).
- **Related explanation**: [Model Composition — DAG IR](model-composition-dag.md)
  (the graph whose nodes declare these parameters).
